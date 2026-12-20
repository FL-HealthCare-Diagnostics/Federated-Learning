"""Read-only Heart FedProx validation. Usage: python heart_fedprox_validation.py <repo_root> <out_dir>.
Reads checkpoints and run records; writes only into <out_dir>."""
import copy, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
from flamby.datasets.fed_heart_disease import Baseline
from flamby.strategies.utils import compute_model_diff_squared_norm
from src.common.config import load_config
from src.heart_disease.data_loader import build_task
from src.common.task import predict

out = {}
# 1. gradient check of FLamby's proximal term
torch.manual_seed(0)
w_t = Baseline()
w = copy.deepcopy(w_t)
with torch.no_grad():
    for p in w.parameters():
        p.add_(torch.randn_like(p) * 0.05)
ref_before = [p.detach().clone() for p in w_t.parameters()]
mu = 0.001
loss = mu / 2 * compute_model_diff_squared_norm(w_t, w)
loss.backward()
expected = [mu * (a.detach() - b.detach()) for a, b in zip(w.parameters(), w_t.parameters())]
out["grad_check_max_abs_error"] = max(float((p.grad - e).abs().max()) for p, e in zip(w.parameters(), expected))
out["grad_check_grad_norm"] = float(torch.sqrt(sum((p.grad ** 2).sum() for p in w.parameters())))
out["reference_unchanged_after_backward"] = all(torch.equal(a, b.detach()) for a, b in zip(ref_before, w_t.parameters()))
out["reference_in_optimizer"] = "no: model_initial is a deepcopy made inside _prox_local_train and is never passed to the optimizer"

# 2. checkpoints
key = "heart_disease"
ck = ROOT / "checkpoints" / key
task = build_task(load_config("heart", "full"), "test")
rows = []
for s in range(5):
    a = torch.load(ck / f"{key}_fedavg_s{s}.pt", map_location="cpu", weights_only=True)
    b = torch.load(ck / f"{key}_fedprox_mu0.001_s{s}.pt", map_location="cpu", weights_only=True)
    dw = max(float((a[k] - b[k]).abs().max()) for k in a)
    wn = float(torch.sqrt(sum((a[k] ** 2).sum() for k in a)))
    dn = float(torch.sqrt(sum(((a[k] - b[k]) ** 2).sum() for k in a)))
    ma, mb = Baseline(), Baseline()
    ma.load_state_dict(a); mb.load_state_dict(b)
    pmax, flips, closest = 0.0, 0, 1.0
    for k in range(task.n_clients):
        _, pa, _ = predict(task, ma, task.test[k]); _, pb, _ = predict(task, mb, task.test[k])
        pmax = max(pmax, float(np.abs(pa - pb).max()))
        flips += int(((pa > 0.5) != (pb > 0.5)).sum())
        closest = min(closest, float(np.abs(pa - 0.5).min()), float(np.abs(pb - 0.5).min()))
    ra = json.loads((ROOT / f"results/{key}/runs/{key}_fedavg_s{s}.json").read_text(encoding="utf-8"))
    rb = json.loads((ROOT / f"results/{key}/runs/{key}_fedprox_mu0.001_s{s}.json").read_text(encoding="utf-8"))
    tl = [abs(x["train_loss"] - y["train_loss"]) for x, y in zip(ra["round_log"], rb["round_log"])]
    rows.append({"seed": s, "weights_bit_identical": dw == 0.0, "max_abs_weight_diff": dw,
                 "weight_diff_l2": dn, "weight_l2": wn, "relative_diff": dn / wn,
                 "max_abs_test_prob_diff": pmax, "test_prediction_flips": flips,
                 "closest_test_prob_to_threshold": closest,
                 "round0_train_loss_diff": tl[0], "max_round_train_loss_diff": max(tl),
                 "final_round_train_loss_diff": tl[-1],
                 "recorded_mu_fedprox": rb["mu"], "recorded_hp_mu": rb["hyperparameters"]["mu"]})
out["checkpoints"] = rows
pilot = json.loads((ROOT / f"results/{key}/mu_range_pilot.json").read_text(encoding="utf-8"))
out["pilot"] = {k: pilot[k] for k in ("median_squared_drift_D", "median_train_loss_L", "mu_ref", "learning_rate", "mu_grid")}
D = pilot["median_squared_drift_D"]
out["magnitude"] = {"typical_end_of_round_drift_norm": float(np.sqrt(D)),
                    "proximal_grad_norm_at_typical_drift": mu * float(np.sqrt(D)),
                    "per_step_parameter_change_lr_x_grad": pilot["learning_rate"] * mu * float(np.sqrt(D)),
                    "proximal_term_value_at_typical_drift": mu / 2 * D,
                    "ratio_to_median_train_loss": (mu / 2 * D) / pilot["median_train_loss_L"]}
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "fedprox_heart_validation_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
import pandas as pd
pd.DataFrame(rows).to_csv(OUT / "fedprox_heart_checkpoint_comparison.csv", index=False, encoding="utf-8")
print(json.dumps(out, indent=1))
