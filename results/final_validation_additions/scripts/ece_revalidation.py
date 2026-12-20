"""Read-only ECE revalidation for Heart FedAvg vs FedProx (primary, 15 rounds).
Usage: python ece_revalidation.py <repo_root> <out_dir>. Writes only into <out_dir>."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT))
from flamby.datasets.fed_heart_disease import Baseline
from src.common.config import load_config
from src.heart_disease.data_loader import build_task
from src.common.task import predict

key = "heart_disease"
def rec(name): return json.loads((ROOT / f"results/{key}/runs/{name}.json").read_text(encoding="utf-8"))

def ece_independent(p_pos, y, n_bins=15):
    """Independent re-implementation: confidence of the predicted class, 15 equal-width bins (lo, hi]."""
    p_pos = np.asarray(p_pos, np.float64); y = np.asarray(y).astype(int)
    pred = (p_pos > 0.5).astype(int)
    conf = np.where(pred == 1, p_pos, 1 - p_pos)
    correct = (pred == y).astype(float)
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= 0) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total

task = build_task(load_config("heart", "full"), "test")
rows = []
for s in range(5):
    ra, rb = rec(f"{key}_fedavg_s{s}"), rec(f"{key}_fedprox_mu0.001_s{s}")
    out = {"seed": s, "seed_a": ra["seed"], "seed_b": rb["seed"],
           "ece_fedavg_recorded": ra["pooled"]["ece"], "ece_fedprox_recorded": rb["pooled"]["ece"]}
    for lab, name in (("fedavg", f"{key}_fedavg_s{s}"), ("fedprox", f"{key}_fedprox_mu0.001_s{s}")):
        m = Baseline(); m.load_state_dict(torch.load(ROOT / f"checkpoints/{key}/{name}.pt", map_location="cpu", weights_only=True))
        ys, ps = [], []
        for k in range(task.n_clients):
            y, p, _ = predict(task, m, task.test[k]); ys.append(y); ps.append(p)
        out[f"ece_{lab}_recomputed_independent"] = ece_independent(np.concatenate(ps), np.concatenate(ys))
    rows.append(out)
df = pd.DataFrame(rows)
df["diff_recorded"] = df.ece_fedprox_recorded - df.ece_fedavg_recorded
df["diff_recomputed"] = df.ece_fedprox_recomputed_independent - df.ece_fedavg_recomputed_independent
d = df.diff_recorded.to_numpy()
n = len(d); se = d.std(ddof=1) / np.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
t = stats.ttest_rel(df.ece_fedprox_recorded, df.ece_fedavg_recorded)
w = stats.wilcoxon(df.ece_fedprox_recorded, df.ece_fedavg_recorded, method="exact")
orig = pd.read_csv(ROOT / "results/comparison/statistical_tests.csv")
o = orig[(orig.dataset == "Fed-HeartDisease") & (orig.comparison == "FedAvg vs FedProx (primary)") & (orig.metric == "pooled_ece")].iloc[0]
res = {"rows": df.to_dict(orient="records"),
       "all_diffs_exactly_zero": bool(np.all(d == 0)), "n_positive_diffs": int((d > 0).sum()),
       "max_abs_recorded_vs_recomputed": float(max((df.ece_fedavg_recorded - df.ece_fedavg_recomputed_independent).abs().max(),
                                                  (df.ece_fedprox_recorded - df.ece_fedprox_recomputed_independent).abs().max())),
       "recalc": {"mean_a": float(df.ece_fedavg_recorded.mean()), "mean_b": float(df.ece_fedprox_recorded.mean()),
                  "std_a": float(df.ece_fedavg_recorded.std(ddof=1)), "std_b": float(df.ece_fedprox_recorded.std(ddof=1)),
                  "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                  "ci95": [float(d.mean() - tc * se), float(d.mean() + tc * se)],
                  "t": float(t.statistic), "t_p": float(t.pvalue), "df": n - 1,
                  "wilcoxon_W": float(w.statistic), "wilcoxon_p_exact": float(w.pvalue),
                  "relative_diff_of_mean": float(d.mean() / df.ece_fedavg_recorded.mean())},
       "original_csv": {k: (float(o[k]) if isinstance(o[k], (float, np.floating, int, np.integer)) else str(o[k]))
                        for k in ("n_pairs", "mean_a", "std_a", "mean_b", "std_b", "mean_diff_b_minus_a", "ci95_low",
                                  "ci95_high", "t_stat", "t_p", "wilcoxon_stat", "wilcoxon_p", "note")}}
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "ece_heart_revalidation.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
df.to_csv(OUT / "ece_heart_paired_values.csv", index=False, encoding="utf-8", float_format="%.17g")
print(json.dumps(res, indent=1, default=float))
