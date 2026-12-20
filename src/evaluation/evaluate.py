"""Phase 7: evaluation tables built only from completed run records.

Evaluation types (kept distinct in every table):
- pooled test: all clients' test sets concatenated
- client-wise: a model evaluated on each client's own test set
- cross-client: a local model trained on client i, evaluated on client j != i
- unseen-client: leave-one-client-out runs (loco_results.csv)
"""
import json

import numpy as np
import pandas as pd

from src.common.config import COMPARISON, results_dir, results_root
from src.common.metrics import client_summary

METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "macro_precision", "macro_recall",
           "macro_f1", "roc_auc", "ece", "loss", "n", "n_classes_present"]
SUMMARY_KEYS = ("balanced_accuracy", "roc_auc", "macro_f1", "accuracy")
DATASET_NAMES = {"heart": "Fed-HeartDisease", "isic": "Fed-ISIC2019"}
KEYS = {"heart": "heart_disease", "isic": "isic2019"}


def load_runs(ds, profile):
    runs = {}
    for p in sorted((results_dir(KEYS[ds], profile) / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("status") == "completed":
            runs[r["experiment_id"]] = r
        else:
            print(f"WARNING: run {r['experiment_id']} status={r.get('status')} excluded from tables")
    return runs


def primary_runs(ds, profile, cfg):
    """{method label: {seed: record}} for the primary comparison (test-mode, all clients)."""
    key = KEYS[ds]
    mu = json.loads((results_dir(key, profile) / "fedprox_selected_mu.json").read_text())["selected_mu"]
    runs = load_runs(ds, profile)
    out = {"Pooled": {}, "FedAvg": {}, f"FedProx": {}}
    local = {}
    for s in cfg["seeds"]:
        for label, eid in (("Pooled", f"{key}_pooled_s{s}"), ("FedAvg", f"{key}_fedavg_s{s}"),
                           ("FedProx", f"{key}_fedprox_mu{mu:g}_s{s}")):
            if eid in runs:
                out[label][s] = runs[eid]
        for eid, r in runs.items():
            if eid.startswith(f"{key}_local_") and r["seed"] == s:
                local.setdefault(s, []).append(r)
    return out, local, mu


def local_own_client(local_runs):
    """Per seed: {client: metrics of the local model trained on that client, on its own test set}."""
    return {s: {r["train_clients"][0]: r["per_client"][r["train_clients"][0]] for r in rs}
            for s, rs in local_runs.items()}


def _replace_rows(path, df, ds_name):
    if path.exists():
        old = pd.read_csv(path)
        old = old[old["dataset"] != ds_name]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


def build_tables(ds, cfg, profile, log=print):
    key, dname = KEYS[ds], DATASET_NAMES[ds]
    out_dir = results_dir(key, profile)
    comp = COMPARISON if profile == "full" else results_root(profile) / "comparison"
    comp.mkdir(parents=True, exist_ok=True)
    prim, local, mu = primary_runs(ds, profile, cfg)
    own = local_own_client(local)

    # ---- extended metrics: every method x seed x evaluation scope
    rows = []
    for method, by_seed in prim.items():
        for s, r in by_seed.items():
            label = method if method != "FedProx" else f"FedProx(mu={mu:g})"
            rows.append({"dataset": dname, "method": label, "seed": s, "evaluation": "pooled test",
                         "client": "ALL", **{k: r["pooled"].get(k) for k in METRICS}})
            for c, m in r["per_client"].items():
                rows.append({"dataset": dname, "method": label, "seed": s, "evaluation": "client-wise",
                             "client": c, **{k: m.get(k) for k in METRICS}})
    for s, rs in local.items():
        for r in rs:
            tc = r["train_clients"][0]
            for c, m in r["per_client"].items():
                rows.append({"dataset": dname, "method": f"Local({tc})", "seed": s,
                             "evaluation": "client-wise (own client)" if c == tc else "cross-client",
                             "client": c, **{k: m.get(k) for k in METRICS}})
            rows.append({"dataset": dname, "method": f"Local({tc})", "seed": s, "evaluation": "pooled test",
                         "client": "ALL", **{k: r["pooled"].get(k) for k in METRICS}})
    ext = pd.DataFrame(rows)
    ext.to_csv(out_dir / "extended_metrics.csv", index=False)

    # per-class metrics (ISIC) on the pooled test set, mean over seeds
    if ds == "isic":
        pc = []
        for method, by_seed in prim.items():
            for s, r in by_seed.items():
                for cname, m in r["pooled"]["per_class"].items():
                    pc.append({"method": method, "seed": s, "class": cname, **m})
        pd.DataFrame(pc).to_csv(out_dir / "per_class_metrics.csv", index=False)

    # ---- client-wise comparison (mean and std across seeds)
    cw = []
    methods = dict(prim)
    for method, by_seed in methods.items():
        label = method if method != "FedProx" else f"FedProx(mu={mu:g})"
        for c in next(iter(by_seed.values()))["per_client"]:
            vals = {k: [r["per_client"][c][k] for r in by_seed.values()] for k in ("balanced_accuracy", "roc_auc",
                                                                                   "macro_f1", "accuracy", "ece")}
            cw.append({"dataset": dname, "method": label, "client": c, "n_seeds": len(by_seed),
                       "n_test": next(iter(by_seed.values()))["per_client"][c]["n"],
                       **{f"{k}_mean": float(np.nanmean(v)) if not np.all(np.isnan(v)) else np.nan
                          for k, v in vals.items()},
                       **{f"{k}_std": float(np.nanstd(v)) if not np.all(np.isnan(v)) else np.nan
                          for k, v in vals.items()}})
    for c in next(iter(own.values())):
        vals = {k: [own[s][c][k] for s in own] for k in ("balanced_accuracy", "roc_auc", "macro_f1", "accuracy", "ece")}
        cw.append({"dataset": dname, "method": "Local (own client)", "client": c, "n_seeds": len(own),
                   "n_test": own[next(iter(own))][c]["n"],
                   **{f"{k}_mean": float(np.nanmean(v)) if not np.all(np.isnan(v)) else np.nan for k, v in vals.items()},
                   **{f"{k}_std": float(np.nanstd(v)) if not np.all(np.isnan(v)) else np.nan for k, v in vals.items()}})
    _replace_rows(comp / "client_wise_comparison.csv", pd.DataFrame(cw), dname)

    # ---- worst-client results, per seed, then summarised
    wc = []
    def add(label, s, per):
        summ = client_summary(per, SUMMARY_KEYS)
        for metric, d in summ.items():
            wc.append({"dataset": dname, "method": label, "seed": s, "metric": metric,
                       "worst_client": d["worst_client"], "worst_value": d["worst"],
                       "best_client": d["best_client"], "best_value": d["best"],
                       "client_mean": d["mean"], "client_std": d["std"],
                       "n_clients_with_defined_metric": d["n_clients"]})
    for method, by_seed in prim.items():
        label = method if method != "FedProx" else f"FedProx(mu={mu:g})"
        for s, r in by_seed.items():
            add(label, s, r["per_client"])
    for s, per in own.items():
        add("Local (own client)", s, per)
    _replace_rows(comp / "worst_client_results.csv", pd.DataFrame(wc), dname)
    log(f"{dname}: wrote extended_metrics.csv, client_wise_comparison.csv, worst_client_results.csv")
