"""Pairwise label divergence and the client-level heterogeneity-performance association
(post-hoc analysis, added 2026-12-20).

No training. The analysis reads existing outputs only:
- the training label counts in results/<dataset>/heterogeneity_report.csv
- the test label counts, from the confusion-matrix row sums in the FedAvg seed-0 run record
- results/comparison/client_wise_comparison.csv
- results/<dataset>/loco_results.csv
- results/stability/per_client_stability.csv (from src/evaluation/stability.py)

The measures and outcomes below were fixed before any association was computed.
Heterogeneity measures, per client, from training data:
  jsd_vs_rest           label JSD between the client and all other clients combined (Phase 4)
  mean_pairwise_jsd     mean label JSD to each other client (from the new pairwise matrix)
  feature_mmd2          feature MMD^2 vs pooled (Phase 4)
  n_train               client size; a confounder, not a heterogeneity measure
Outcomes, per client, mean over 5 seeds, on the client's own test set:
  fedavg_bacc           final FedAvg global model
  fedprox_minus_fedavg  final FedProx (selected mu) minus FedAvg
  fedavg_minus_local    FedAvg minus the client's own local model
  fedavg_minus_pooled   FedAvg minus centralized (pooled) training
  loco_drop             FedAvg in the federation minus FedAvg with the client held out (unseen-client cost)
  fedavg_tail_sd        per-client tail SD of balanced accuracy, extended run (stability analysis, longest window)
Association: Spearman rho within each dataset, with an exact permutation p-value (all n! orderings).
- With n = 4 (Heart) the smallest attainable two-sided p is 1/12 (0.083). With n = 6 (ISIC) it is 1/360.
- 4 measures x 6 outcomes x 2 datasets = 48 associations; no correction is applied.
- The results are descriptive and must not be read as confirmatory tests.
- Across datasets there are only 2 points, so the dataset-level comparison (H1) is a description, not a test.
- Synthetic re-partitions that would vary heterogeneity are excluded by the project rules (official partitions only).

Run: .\\.venv\\Scripts\\python.exe -m src.evaluation.heterogeneity_association
     (writes results/heterogeneity_association/)
"""
import datetime as dt
import hashlib
import itertools
import json
import math
import time

import numpy as np
import pandas as pd
from scipy import stats

from src.common.config import COMPARISON, RESULTS, results_dir, write_json
from src.common.divergence import jsd
from src.common.reproducibility import environment_info

from .evaluate import DATASET_NAMES, KEYS

OUT = RESULTS / "heterogeneity_association"
MEASURES = ["jsd_vs_rest", "mean_pairwise_jsd", "feature_mmd2", "n_train"]
OUTCOMES = ["fedavg_bacc", "fedprox_minus_fedavg", "fedavg_minus_local", "fedavg_minus_pooled", "loco_drop",
            "fedavg_tail_sd"]
CLASSES = {"heart": ["negative", "positive"], "isic": ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]}


# ---------------------------------------------------------------- pure functions
def pairwise_jsd(counts: pd.DataFrame) -> pd.DataFrame:
    """counts: rows = clients, columns = classes. Returns a symmetric client x client JSD matrix (log base 2)."""
    names = list(counts.index)
    M = pd.DataFrame(0.0, index=names, columns=names)
    for a, b in itertools.combinations(names, 2):
        M.loc[a, b] = M.loc[b, a] = jsd(counts.loc[a].to_numpy(float), counts.loc[b].to_numpy(float))
    return M


def spearman_exact(x, y) -> tuple:
    """Spearman rho and the exact two-sided permutation p-value, P(|rho_perm| >= |rho_obs|)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan, np.nan, n
    rho = stats.spearmanr(x, y).statistic
    if n > 8:
        raise ValueError("exact permutation is only used for small n")
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    perms = [stats.pearsonr(rx, ry[list(p)]).statistic for p in itertools.permutations(range(n))]
    p = float(np.mean(np.abs(perms) >= abs(rho) - 1e-12))
    return float(rho), p, n


# ---------------------------------------------------------------- driver
def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyse(log=print):
    t0, start = time.perf_counter(), dt.datetime.now().isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {}

    def read(path):
        inputs[str(path.relative_to(RESULTS.parent))] = _sha(path)
        return pd.read_csv(path) if path.suffix == ".csv" else json.loads(path.read_text(encoding="utf-8"))

    cw = read(COMPARISON / "client_wise_comparison.csv")
    stab = read(RESULTS / "stability" / "per_client_stability.csv")
    final = read(COMPARISON / "final_comparison.csv")
    client_tables, assoc, ds_rows, lines = [], [], [], []
    for ds in ("heart", "isic"):
        key, dname = KEYS[ds], DATASET_NAMES[ds]
        het = read(results_dir(key) / "heterogeneity_report.csv").set_index("client")
        clients = list(het.index)
        train_cols = ["n_negative", "n_positive"] if ds == "heart" else [f"n_{c}" for c in CLASSES[ds]]
        train_counts = het[train_cols].set_axis(CLASSES[ds], axis=1)
        run = read(results_dir(key) / "runs" / f"{key}_fedavg_s0.json")
        test_counts = pd.DataFrame({c: np.asarray(run["per_client"][c]["confusion_matrix"]).sum(1)
                                    for c in clients}).T.set_axis(CLASSES[ds], axis=1)
        Mtr, Mte = pairwise_jsd(train_counts), pairwise_jsd(test_counts)
        Mtr.to_csv(OUT / f"{key}_pairwise_jsd_train.csv", encoding="utf-8")
        Mte.to_csv(OUT / f"{key}_pairwise_jsd_test.csv", encoding="utf-8")
        train_counts.to_csv(OUT / f"{key}_label_counts_train.csv", encoding="utf-8")
        test_counts.to_csv(OUT / f"{key}_label_counts_test.csv", encoding="utf-8")
        # train-test label shift within each client (context for how well the test sets represent the clients)
        within = {c: jsd(train_counts.loc[c].to_numpy(float), test_counts.loc[c].to_numpy(float)) for c in clients}

        def perf(method_prefix):
            g = cw[(cw.dataset == dname) & cw.method.str.startswith(method_prefix)]
            return g.set_index("client").balanced_accuracy_mean
        fa, fp, lo, po = perf("FedAvg"), perf("FedProx"), perf("Local"), perf("Pooled")
        loco = read(results_dir(key) / "loco_results.csv")
        loco_fa = loco[loco.method == "fedavg"].groupby("held_out_client").balanced_accuracy.mean()
        st = stab[(stab.dataset == dname) & (stab.analysis == "extended") & (stab.strategy == "FedAvg")]
        tail_sd = st.groupby("client").tail_sd.mean()
        off = ~np.eye(len(clients), dtype=bool)
        T = pd.DataFrame({
            "dataset": dname, "client": clients, "n_train": het.n_train.values,
            "n_test": test_counts.sum(axis=1).loc[clients].values,
            "jsd_vs_rest": het.jsd_vs_rest.values, "jsd_vs_pooled": het.jsd_vs_pooled.values,
            "mean_pairwise_jsd": [Mtr.loc[c].drop(c).mean() for c in clients],
            "feature_mmd2": het.feature_mmd2_vs_pooled.values,
            "train_test_label_jsd": [within[c] for c in clients],
            "fedavg_bacc": fa.loc[clients].values, "fedprox_bacc": fp.loc[clients].values,
            "local_bacc": lo.loc[clients].values, "pooled_bacc": po.loc[clients].values,
            "loco_fedavg_bacc": loco_fa.loc[clients].values,
            "fedavg_tail_sd": tail_sd.loc[clients].values})
        T["fedprox_minus_fedavg"] = T.fedprox_bacc - T.fedavg_bacc
        T["fedavg_minus_local"] = T.fedavg_bacc - T.local_bacc
        T["fedavg_minus_pooled"] = T.fedavg_bacc - T.pooled_bacc
        T["loco_drop"] = T.fedavg_bacc - T.loco_fedavg_bacc
        client_tables.append(T)
        for m in MEASURES:
            for o in OUTCOMES:
                rho, p, n = spearman_exact(T[m], T[o])
                assoc.append({"dataset": dname, "measure": m, "outcome": o, "n_clients": n, "spearman_rho": rho,
                              "exact_perm_p_two_sided": p,
                              "note": "constant outcome (FedProx identical to FedAvg)" if np.isnan(rho) else ""})
        fr = final[(final.dataset == dname) & (final.strategy == "FedAvg")].iloc[0]
        ds_rows.append({"dataset": dname, "n_clients": len(clients),
                        "mean_pairwise_label_jsd_train": float(Mtr.values[off].mean()),
                        "max_pairwise_label_jsd_train": float(Mtr.values[off].max()),
                        "mean_jsd_vs_rest": float(het.jsd_vs_rest.mean()),
                        "fedavg_client_sd_bacc": fr.client_std_balanced_accuracy_mean,
                        "fedavg_worst_client_bacc": fr.worst_client_balanced_accuracy_mean,
                        "fedavg_client_mean_bacc": fr.client_mean_balanced_accuracy_mean,
                        "fedavg_client_cv": fr.client_std_balanced_accuracy_mean / fr.client_mean_balanced_accuracy_mean})
    clients_df = pd.concat(client_tables, ignore_index=True)
    assoc = pd.DataFrame(assoc)
    # the min attainable two-sided p for Spearman with n distinct values: (number of orderings reaching |rho|=1)/n!
    assoc["min_attainable_p"] = assoc.n_clients.map(lambda n: 2 / math.factorial(n) if n >= 3 else np.nan)
    dsl = pd.DataFrame(ds_rows)

    label = "POST-HOC descriptive heterogeneity analysis from existing outputs (no training)"
    for d in (clients_df, assoc, dsl):
        d.insert(0, "label", label)
    clients_df.to_csv(OUT / "client_heterogeneity_performance.csv", index=False, encoding="utf-8")
    assoc.to_csv(OUT / "associations_spearman.csv", index=False, encoding="utf-8")
    dsl.to_csv(OUT / "dataset_level_summary.csv", index=False, encoding="utf-8")

    lines = [label, "Profile: full. Definitions and caveats: module docstring.", "",
             "Caveats:",
             "- n = 4 (Heart) and 6 (ISIC) clients. Heart's smallest attainable two-sided p is 0.083, so no Heart "
             "association can reach p < 0.05.",
             f"- {len(assoc)} associations are computed and none is corrected; p-values are descriptive.",
             "- Heterogeneity is confounded with client size (n_train, see its rows) and with test-set size.",
             "- Heart FedProx equals FedAvg at the selected mu, so fedprox_minus_fedavg is constant (rho undefined).",
             "- The dataset-level comparison has 2 points. The datasets also differ in task, model and number of classes.", ""]
    for ds in ("heart", "isic"):
        key, dname = KEYS[ds], DATASET_NAMES[ds]
        lines.append(f"=== {dname}: pairwise label JSD, training data (log2, 0-1) ===")
        lines += [pd.read_csv(OUT / f"{key}_pairwise_jsd_train.csv", index_col=0).round(3).to_string(), ""]
        lines.append(f"=== {dname}: per-client heterogeneity and performance (mean over 5 seeds) ===")
        cols = ["client", "n_train", "n_test", "jsd_vs_rest", "mean_pairwise_jsd", "feature_mmd2",
                "train_test_label_jsd"] + OUTCOMES
        lines += [clients_df[clients_df.dataset == dname][cols].round(3).to_string(index=False), ""]
        lines.append(f"=== {dname}: Spearman rho (exact permutation p) ===")
        a = assoc[assoc.dataset == dname]
        tab = a.assign(cell=[("undefined" if np.isnan(r) else f"{r:+.2f} ({p:.3f})")
                             for r, p in zip(a.spearman_rho, a.exact_perm_p_two_sided)]
                       ).pivot(index="measure", columns="outcome", values="cell").loc[MEASURES, OUTCOMES]
        lines += [tab.to_string(), ""]
    lines.append("=== Dataset level (2 points; description only) ===")
    lines += [dsl.drop(columns="label").round(4).to_string(index=False), ""]
    (OUT / "heterogeneity_association.txt").write_text("\n".join(lines), encoding="utf-8")

    write_json(OUT / "heterogeneity_association_record.json", {
        "experiment_id": "heterogeneity_association_posthoc_2026-12-20", "label": label, "profile": "full",
        "purpose": "pairwise label JSD; client-level heterogeneity vs performance/stability (H1, H2)",
        "config": {"measures": MEASURES, "outcomes": OUTCOMES, "association": "Spearman, exact permutation p",
                   "stability_source": "results/stability/per_client_stability.csv, extended, FedAvg"},
        "training": "none", "inputs_sha256": inputs, "environment": environment_info(), "start_time": start,
        "end_time": dt.datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "outputs": sorted(p.name for p in OUT.iterdir() if p.suffix in (".csv", ".txt")), "status": "completed"})
    log(f"wrote {OUT}")
    return clients_df, assoc, dsl


if __name__ == "__main__":
    analyse()
