"""Compare this project's five-seed results with FLamby's own published benchmark CSVs (third_party/FLamby,
commit edacf54). Uses FLamby's metric definition for each dataset. Read-only; if argv[2] is given, writes the
CSV to that path (encoding utf-8)."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(sys.argv[1])
FB = ROOT / "third_party/FLamby/flamby/results"
Z = np.load(ROOT / "results/client_uncertainty/test_predictions.npz")
CL = {"heart_disease": ["Cleveland", "Hungary", "Switzerland", "LongBeachVA"],
      "isic2019": ["BCN", "HAM_vidir_molemax", "HAM_vidir_modern", "HAM_rosendahl", "MSK4", "HAM_vienna_dias"]}
OURS = {"heart_disease": {"Pooled Training": "pooled", "FedAvg100": "fedavg", "FedProx100": "fedprox_mu0.001"},
        "isic2019": {"Pooled Training": "pooled", "FedAvg100": "fedavg", "FedProx100": "fedprox_mu1"}}
FBDIR = {"heart_disease": "results_benchmark_fed_heart_disease", "isic2019": "results_benchmark_fed_isic2019"}
MU = {"heart_disease": "0.001", "isic2019": "1"}


def metric(key, y, pred):
    """pred = stored hard labels (heart: p > 0.5; isic: argmax), as saved by src/evaluation/client_uncertainty.py."""
    y, pred = y.reshape(-1).astype(int), pred.reshape(-1).astype(int)
    if key == "heart_disease":  # FLamby fed_heart_disease/metric.py: ((y_pred > 0.5) == y_true).mean()
        return float((pred == y).mean())
    return float(balanced_accuracy_score(y, pred))  # FLamby fed_isic2019/metric.py: balanced accuracy of argmax


rows = []
for key, clients in CL.items():
    fb = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(FB / FBDIR[key] / "*.csv")))], ignore_index=True)
    mname = "accuracy (threshold 0.5)" if key == "heart_disease" else "balanced accuracy"
    y = {c: Z[f"{key}__y_true__{c}"] for c in clients}

    def ours(exp_c):  # exp_c(seed, client) -> key or None; returns per-seed metric list for each test
        out = {}
        for s in range(5):
            for c in clients:
                k = exp_c(s, c)
                if k is not None and k in Z:
                    out.setdefault(c, []).append(metric(key, y[c], Z[k]))
        return out

    def add(test, method_fb, our_label, fb_vals, our_vals, note):
        rows.append({"dataset": key, "metric_flamby_definition": mname, "test_set": test, "flamby_method": method_fb,
                     "flamby_mu": (fb[fb.Method == method_fb].mu.dropna().unique().tolist() or [""])[0],
                     "flamby_n_seeds": len(fb_vals), "flamby_mean": np.mean(fb_vals), "flamby_std_ddof1": np.std(fb_vals, ddof=1),
                     "this_project_method": our_label, "this_project_n_seeds": len(our_vals),
                     "this_project_mean": np.mean(our_vals) if our_vals else np.nan,
                     "this_project_std_ddof1": np.std(our_vals, ddof=1) if len(our_vals) > 1 else np.nan,
                     "difference_this_minus_flamby": (np.mean(our_vals) - np.mean(fb_vals)) if our_vals else np.nan,
                     "note": note})

    for mfb, ours_exp in OURS[key].items():
        per = ours(lambda s, c: f"{key}__{key}_{ours_exp}_s{s}__{c}")
        pooled = []
        for s in range(5):
            ks = [f"{key}__{key}_{ours_exp}_s{s}__{c}" for c in clients]
            pooled.append(metric(key, np.concatenate([y[c] for c in clients]), np.concatenate([Z[k] for k in ks])))
        lab = ours_exp if ours_exp != "pooled" else "pooled"
        add("Pooled Test", mfb, lab, fb[(fb.Method == mfb) & (fb.Test == "Pooled Test")].Metric.to_numpy(), pooled, "")
        for i, c in enumerate(clients):
            add(f"client_test_{i} ({c})", mfb, lab, fb[(fb.Method == mfb) & (fb.Test == f"client_test_{i}")].Metric.to_numpy(), per[c], "")
    per = ours(lambda s, c: f"{key}__{key}_local_{c}_s{s}__{c}")
    for i, c in enumerate(clients):
        add(f"client_test_{i} ({c})", f"Local {i}", f"local_{c}",
            fb[(fb.Method == f"Local {i}") & (fb.Test == f"client_test_{i}")].Metric.to_numpy(), per[c],
            "local model evaluated on its own client's test set")

df = pd.DataFrame(rows)
# provenance checks: FLamby seeds and hyperparameters
prov = {}
for key in CL:
    fb = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(FB / FBDIR[key] / "*.csv")))], ignore_index=True)
    prov[key] = {"seeds": sorted(int(s) for s in fb.seed.unique()),
                 "lr": {m: float(fb[fb.Method == m].learning_rate.iloc[0]) for m in ("FedAvg100", "FedProx100", "Pooled Training")},
                 "fedprox_mu": float(fb[fb.Method == "FedProx100"].mu.iloc[0])}
pd.set_option("display.width", 250)
print(df[["dataset", "test_set", "flamby_method", "flamby_mean", "flamby_std_ddof1", "this_project_method", "this_project_n_seeds",
          "this_project_mean", "this_project_std_ddof1", "difference_this_minus_flamby"]].round(4).to_string())
print(json.dumps(prov, indent=1))
if len(sys.argv) > 2:
    df.to_csv(sys.argv[2], index=False, encoding="utf-8")
    Path(sys.argv[2]).with_suffix(".provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
