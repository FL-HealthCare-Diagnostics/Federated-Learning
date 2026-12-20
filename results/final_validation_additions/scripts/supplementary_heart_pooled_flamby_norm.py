"""SUPPLEMENTARY (approved 2026-12-20): Heart pooled baseline with FLamby's pooled-mode normalisation.

Identical to the project's pooled baseline (src.common.training.train_centralized: Adam lr 1e-3, batch 4,
50 epochs, seeds 0-4, same model, loss and data order logic) except for feature standardisation:
  * original baseline : each client standardised with its own training statistics
  * this run          : all clients standardised with POOLED training statistics, as FLamby's
                        FedHeartDisease(pooled=True) does (dataset.py l. 169-176).
Evaluation protocols reported:
  A "pooled-norm"     : test sets standardised with the pooled training statistics (consistent with training;
                        FLamby's "Pooled Test" protocol)
  B "per-centre-norm" : test sets standardised per centre (what FLamby's benchmark uses for client_test_k of
                        its pooled model)
Does NOT replace or modify the existing pooled baseline. Writes only into <out_dir>.
Usage: python supplementary_heart_pooled_flamby_norm.py <repo_root> <out_dir>
"""
import dataclasses, json, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
from src.common.config import load_config  # noqa: E402
from src.common.reproducibility import environment_info  # noqa: E402
from src.common.task import evaluate  # noqa: E402
from src.common.training import train_centralized  # noqa: E402
from src.heart_disease.data_loader import CLIENT_NAMES, build_task, load_raw, standardize  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "checkpoints").mkdir(exist_ok=True)
cfg = load_config("heart", "full")
base = build_task(cfg, "test")  # per-centre standardised (the project's preprocessing)

raw_tr = [load_raw(c, True) for c in range(len(CLIENT_NAMES))]
raw_te = [load_raw(c, False) for c in range(len(CLIENT_NAMES))]
pool_norm = standardize(torch.cat([X for X, _ in raw_tr]))  # pooled training statistics only
train_p = [TensorDataset(pool_norm(X), y) for X, y in raw_tr]
test_p = [TensorDataset(pool_norm(X), y) for X, y in raw_te]
task = dataclasses.replace(base, train=train_p, train_eval=train_p, test=test_p)

# check against FLamby's own pooled tensors, if FLamby's dataset can be loaded
flamby_check = "not run"
try:
    from flamby.datasets.fed_heart_disease import FedHeartDisease
    for train_flag, ours in ((True, train_p), (False, test_p)):
        fd = FedHeartDisease(train=train_flag, pooled=True)
        Xf = torch.stack([fd[i][0] for i in range(len(fd))])
        Xo = torch.cat([d.tensors[0] for d in ours])
        flamby_check = (flamby_check if isinstance(flamby_check, dict) else {})
        flamby_check["train" if train_flag else "test"] = {
            "n_flamby": len(fd), "n_ours": int(Xo.shape[0]),
            "max_abs_diff_sorted_rows": float((torch.sort(Xf, 0).values - torch.sort(Xo, 0).values).abs().max())
            if Xf.shape == Xo.shape else "shape mismatch"}
except Exception as e:  # report, do not hide
    flamby_check = f"failed: {e!r}"


def summ(ev):
    ev = {"per_client": ev[0], "pooled": ev[1]}  # evaluate() returns (per_client, pooled)
    return {"pooled": {k: ev["pooled"][k] for k in ("accuracy", "balanced_accuracy", "roc_auc", "ece", "macro_f1")},
            "per_client": {c: {k: m[k] for k in ("n", "accuracy", "balanced_accuracy", "roc_auc", "ece")}
                           for c, m in ev["per_client"].items()}}


records = []
for seed in range(5):
    t0 = time.time(); start = datetime.now().isoformat(timespec="seconds")
    model, hist, n_train = train_centralized(task, seed)
    exp_id = f"heart_disease_supp_pooled_flambynorm_s{seed}"
    ck = OUT / "checkpoints" / f"{exp_id}.pt"
    torch.save(model.state_dict(), ck)
    rec = {"experiment_id": exp_id, "label": "SUPPLEMENTARY: pooled baseline with FLamby pooled-mode normalisation",
           "profile": "full", "dataset": "Fed-HeartDisease", "method": "pooled", "seed": seed,
           "train_clients": CLIENT_NAMES, "n_train_samples": n_train, "hyperparameters": cfg["pooled"],
           "normalisation": "pooled training statistics (FLamby FedHeartDisease(pooled=True))",
           "environment": environment_info(), "start_time": start,
           "eval_A_pooled_norm": summ(evaluate(task, model)),
           "eval_B_per_centre_norm": summ(evaluate(base, model)),
           "final_epoch_train_loss": hist[-1]["train_batch_loss_mean"], "checkpoint": str(ck.relative_to(ROOT)).replace("\\", "/"),
           "end_time": datetime.now().isoformat(timespec="seconds"), "duration_seconds": round(time.time() - t0, 2),
           "status": "completed"}
    (OUT / f"{exp_id}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    records.append(rec)
    print(exp_id, "A acc", round(rec["eval_A_pooled_norm"]["pooled"]["accuracy"], 4),
          "bacc", round(rec["eval_A_pooled_norm"]["pooled"]["balanced_accuracy"], 4))

# summary vs original pooled baseline (run records) and FLamby's shipped benchmark
import glob, pandas as pd  # noqa: E402
orig = [json.loads((ROOT / f"results/heart_disease/runs/heart_disease_pooled_s{s}.json").read_text(encoding="utf-8")) for s in range(5)]
fb = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "third_party/FLamby/flamby/results/results_benchmark_fed_heart_disease/*.csv")))])
fbp = fb[fb.Method == "Pooled Training"]
rows = []
for test in ["Pooled Test"] + [f"client_test_{i}" for i in range(4)]:
    c = None if test == "Pooled Test" else CLIENT_NAMES[int(test[-1])]
    def get(recs, key, metric):
        return [((r[key]["pooled"] if c is None else r[key]["per_client"][c])[metric]) for r in recs]
    o_acc = [(r["pooled"] if c is None else r["per_client"][c])["accuracy"] for r in orig]
    o_bacc = [(r["pooled"] if c is None else r["per_client"][c])["balanced_accuracy"] for r in orig]
    f = fbp[fbp.Test == test].Metric.to_numpy()
    rows.append({"test_set": test if c is None else f"{test} ({c})",
                 "original_pooled_acc_mean": np.mean(o_acc), "original_pooled_bacc_mean": np.mean(o_bacc),
                 "supp_A_pooled_norm_acc_mean": np.mean(get(records, "eval_A_pooled_norm", "accuracy")),
                 "supp_A_pooled_norm_acc_std": np.std(get(records, "eval_A_pooled_norm", "accuracy"), ddof=1),
                 "supp_A_pooled_norm_bacc_mean": np.mean(get(records, "eval_A_pooled_norm", "balanced_accuracy")),
                 "supp_B_per_centre_norm_acc_mean": np.mean(get(records, "eval_B_per_centre_norm", "accuracy")),
                 "supp_B_per_centre_norm_bacc_mean": np.mean(get(records, "eval_B_per_centre_norm", "balanced_accuracy")),
                 "flamby_pooled_training_acc_mean": f.mean(), "flamby_pooled_training_acc_std": f.std(ddof=1)})
df = pd.DataFrame(rows)
df.to_csv(OUT / "supplementary_pooled_summary.csv", index=False, encoding="utf-8")
(OUT / "flamby_tensor_check.json").write_text(json.dumps(flamby_check, indent=1), encoding="utf-8")
pd.set_option("display.width", 250)
print(df.round(4).to_string()); print("FLamby tensor check:", flamby_check)
