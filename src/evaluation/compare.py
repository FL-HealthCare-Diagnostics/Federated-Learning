"""Phase 9: final comparison table and paired statistical analysis.

Paired tests are used only where runs are genuinely paired: FedAvg and FedProx with
the same seed share initial weights, client data order and budget. LOCO runs are
paired by (held-out client, seed). We report the mean difference, a t-based 95% CI,
the paired t-test and the exact Wilcoxon signed-rank test. With n = 5 pairs the smallest
achievable two-sided Wilcoxon p-value is 2/2^5 = 0.0625, so that test cannot reach p < 0.05
at this sample size. Statistical power is low and results must be read as such.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from src.common.config import COMPARISON, results_dir, results_root

from .evaluate import DATASET_NAMES, KEYS, _replace_rows, load_runs, local_own_client, primary_runs
from src.common.metrics import client_summary

ROW_METRICS = [
    ("pooled_balanced_accuracy", "Balanced accuracy (pooled test)"),
    ("pooled_macro_f1", "Macro F1 (pooled test)"),
    ("pooled_roc_auc", "ROC-AUC (pooled test)"),
    ("pooled_ece", "ECE (pooled test)"),
    ("client_mean_balanced_accuracy", "Mean client balanced accuracy"),
    ("client_std_balanced_accuracy", "Std of client balanced accuracy (lower = more uniform)"),
    ("worst_client_balanced_accuracy", "Worst-client balanced accuracy"),
    ("worst_client_roc_auc", "Worst-client ROC-AUC (clients with defined AUC)"),
    ("runtime_seconds", "Run time incl. per-round evaluation (s)"),
]


def per_seed_summary(per_client, pooled=None, runtime=None):
    s = client_summary(per_client, ("balanced_accuracy", "roc_auc"))
    out = {"client_mean_balanced_accuracy": s["balanced_accuracy"]["mean"],
           "client_std_balanced_accuracy": s["balanced_accuracy"]["std"],
           "worst_client_balanced_accuracy": s["balanced_accuracy"]["worst"],
           "worst_client_balanced_accuracy_client": s["balanced_accuracy"]["worst_client"],
           "worst_client_roc_auc": s["roc_auc"]["worst"] if "roc_auc" in s else np.nan,
           "worst_client_roc_auc_client": s["roc_auc"]["worst_client"] if "roc_auc" in s else "",
           "runtime_seconds": runtime if runtime is not None else np.nan}
    if pooled is not None:
        out.update({"pooled_balanced_accuracy": pooled["balanced_accuracy"],
                    "pooled_macro_f1": pooled["macro_f1"], "pooled_roc_auc": pooled["roc_auc"],
                    "pooled_ece": pooled["ece"]})
    else:
        out.update({k: np.nan for k in ("pooled_balanced_accuracy", "pooled_macro_f1", "pooled_roc_auc",
                                        "pooled_ece")})
    return out


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    d = b - a
    n = len(d)
    res = {"n_pairs": n, "mean_a": a.mean() if n else np.nan, "std_a": a.std(ddof=1) if n > 1 else np.nan,
           "mean_b": b.mean() if n else np.nan, "std_b": b.std(ddof=1) if n > 1 else np.nan,
           "mean_diff_b_minus_a": d.mean() if n else np.nan}
    if n < 2:
        return {**res, "note": "fewer than 2 pairs"}
    if np.all(np.abs(d) < 1e-6):  # floating-point noise only: no test (avoids spurious p-values)
        return {**res, "ci95_low": 0.0, "ci95_high": 0.0, "t_stat": np.nan, "t_p": np.nan,
                "wilcoxon_stat": np.nan, "wilcoxon_p": np.nan, "note": "all paired differences are zero"}
    se = d.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    t = stats.ttest_rel(b, a)
    try:
        w = stats.wilcoxon(b, a, zero_method="wilcox", method="exact" if n <= 25 else "auto")
        wst, wp = float(w.statistic), float(w.pvalue)
    except ValueError as exc:
        wst, wp = np.nan, np.nan
    return {**res, "ci95_low": d.mean() - tcrit * se, "ci95_high": d.mean() + tcrit * se,
            "t_stat": float(t.statistic), "t_p": float(t.pvalue), "wilcoxon_stat": wst, "wilcoxon_p": wp,
            "note": ""}


def compare(ds, cfg, profile, log=print):
    key, dname = KEYS[ds], DATASET_NAMES[ds]
    out = results_dir(key, profile)
    comp = COMPARISON if profile == "full" else results_root(profile) / "comparison"
    prim, local, mu = primary_runs(ds, profile, cfg)
    own = local_own_client(local)
    per_seed = {}
    for method, by_seed in prim.items():
        label = method if method != "FedProx" else f"FedProx(mu={mu:g})"
        per_seed[label] = {s: per_seed_summary(r["per_client"], r["pooled"], r["duration_seconds"])
                           for s, r in by_seed.items()}
    per_seed["Local (own client)"] = {s: per_seed_summary(per) for s, per in own.items()}
    comm = pd.read_csv(comp / "communication_cost.csv")
    comm = comm[(comm.dataset == dname) & comm.analysis.str.startswith("primary")]

    rows = []
    for label, d in per_seed.items():
        row = {"dataset": dname, "strategy": label, "n_runs": len(d)}
        for m, _ in ROW_METRICS:
            v = np.array([x[m] for x in d.values()], float)
            ok = ~np.isnan(v)
            row[f"{m}_mean"] = v[ok].mean() if ok.any() else np.nan
            row[f"{m}_std"] = v[ok].std(ddof=1) if ok.sum() > 1 else np.nan
            row[m] = (f"{row[f'{m}_mean']:.3f} ± {row[f'{m}_std']:.3f}" if ok.sum() > 1 else
                      "Not applicable" if not ok.any() else f"{row[f'{m}_mean']:.3f}")
        wc = [x["worst_client_balanced_accuracy_client"] for x in d.values()]
        row["worst_client_balanced_accuracy_most_frequent_client"] = max(set(wc), key=wc.count)
        c = comm[comm.strategy == label]
        row["estimated_communication_MB"] = float(c.estimated_total_MB.iloc[0]) if len(c) else np.nan
        rows.append(row)
    final = pd.DataFrame(rows)
    _replace_rows(comp / "final_comparison.csv", final, dname)

    # ---------------- statistics
    fa, fp = per_seed["FedAvg"], per_seed[f"FedProx(mu={mu:g})"]
    seeds = sorted(set(fa) & set(fp))
    lines = [f"=== {dname}: FedAvg (a) vs FedProx mu={mu:g} (b), paired by seed (n={len(seeds)}) ===",
             "mu was selected on validation data held out from the training sets "
             f"(see results/{key}/fedprox_selected_mu.json). Test data was not used for any selection.", ""]
    stat_rows = []
    prim_res = []
    for m, desc in ROW_METRICS:
        r = paired([fa[s][m] for s in seeds], [fp[s][m] for s in seeds])
        stat_rows.append({"dataset": dname, "comparison": "FedAvg vs FedProx (primary)", "metric": m, **r})
        lines.append(_fmt(desc, r))
        prim_res.append((desc, r))
    lines += _summary(prim_res, "FedAvg", "FedProx")
    # pooled vs FedAvg for context
    po = per_seed["Pooled"]
    lines += ["", f"--- Context: Pooled (a) vs FedAvg (b), paired by seed (same initial weights) ---"]
    for m, desc in ROW_METRICS[:7]:
        r = paired([po[s][m] for s in seeds], [fa[s][m] for s in seeds])
        stat_rows.append({"dataset": dname, "comparison": "Pooled vs FedAvg", "metric": m, **r})
        lines.append(_fmt(desc, r))

    # extended-rounds secondary analysis
    runs = load_runs(ds, profile)
    R = cfg["extended_rounds"]["nrounds"]
    ext = {}
    for lab, pre in (("FedAvg", f"{key}_fedavg_R{R}_s"), ("FedProx", f"{key}_fedprox_mu{mu:g}_R{R}_s")):
        ext[lab] = {int(e.rsplit("_s", 1)[1]): per_seed_summary(r["per_client"], r["pooled"], r["duration_seconds"])
                    for e, r in runs.items() if e.startswith(pre)}
    es = sorted(set(ext["FedAvg"]) & set(ext["FedProx"]))
    if es:
        lines += ["", f"--- Secondary (pre-specified): extended training, R={R} rounds, paired by seed (n={len(es)}) ---"]
        ext_res = []
        for m, desc in ROW_METRICS[:8]:
            r = paired([ext["FedAvg"][s][m] for s in es], [ext["FedProx"][s][m] for s in es])
            stat_rows.append({"dataset": dname, "comparison": f"FedAvg vs FedProx (extended R={R})", "metric": m, **r})
            lines.append(_fmt(desc, r))
            ext_res.append((desc, r))
        lines += _summary(ext_res, "FedAvg", "FedProx")
        lines.append("   Extended-round values (FedAvg / FedProx means): " + "; ".join(
            f"{m}: {np.nanmean([ext['FedAvg'][s][m] for s in es]):.3f} / "
            f"{np.nanmean([ext['FedProx'][s][m] for s in es]):.3f}" for m, _ in ROW_METRICS[:3]))

    # LOCO
    lp = out / "loco_results.csv"
    if lp.exists():
        lo = pd.read_csv(lp)
        lines += ["", "--- Unseen-client generalisation (leave-one-client-out), paired by (held-out client, seed) ---"]
        piv = lo.pivot_table(index=["held_out_client", "seed"], columns="method", values="balanced_accuracy")
        for a_, b_ in (("fedavg", "fedprox"), ("pooled", "fedavg")):
            r = paired(piv[a_], piv[b_])
            stat_rows.append({"dataset": dname, "comparison": f"LOCO {a_} vs {b_}", "metric": "held-out balanced_accuracy", **r})
            lines.append(_fmt(f"held-out balanced accuracy, {a_} (a) vs {b_} (b)", r))
        lines.append("   Per held-out client (mean over seeds, balanced accuracy):")
        g = lo.groupby(["held_out_client", "method"]).balanced_accuracy.mean().unstack()
        lines += ["     " + l for l in g.round(3).to_string().splitlines()]
        lines.append("   Note: LOCO pairs within a held-out client share that client's test set, so the pairs are "
                     "not independent across seeds. Treat these p-values as descriptive.")

    lines += ["", "Interpretation guidance: a difference is called significant only if p < 0.05. Even then, "
              "with 5 seeds the evidence is weak, and seed-to-seed variance reflects training randomness only. "
              "It says nothing about variance across new hospitals or datasets. A non-significant result means "
              "no difference was detected at this power, not that the methods are equivalent. "
              "Practical significance is judged separately: a difference below 0.01 in a 0-1 metric is negligible "
              "even when p < 0.05 (for example, differences of order 1e-6 caused by a tiny mu)."]
    txt = comp / "statistical_analysis.txt"
    old = txt.read_text(encoding="utf-8").split("\n\n\n") if txt.exists() else []
    old = [b for b in old if not b.startswith(f"=== {dname}")]
    txt.write_text("\n\n\n".join(old + ["\n".join(lines)]), encoding="utf-8")
    _replace_rows(comp / "statistical_tests.csv", pd.DataFrame(stat_rows), dname)
    log(final[["strategy", "pooled_balanced_accuracy", "worst_client_balanced_accuracy",
               "client_std_balanced_accuracy"]].to_string(index=False))


def _d(x):
    """Signed difference for display. Display only: every calculation uses full precision.
    Non-zero values that would print as +0.0000 or -0.0000 at four decimals use scientific notation."""
    return f"{x:+.3e}" if x != 0 and abs(x) < 5e-5 else f"{x:+.4f}"


def _fmt(desc, r):
    if r["n_pairs"] < 2 or np.isnan(r.get("mean_diff_b_minus_a", np.nan)):
        return f"{desc}: not computable ({r.get('note', '')})"
    s = (f"{desc}: a={r['mean_a']:.4f}±{r['std_a']:.4f}, b={r['mean_b']:.4f}±{r['std_b']:.4f}, "
         f"diff(b-a)={_d(r['mean_diff_b_minus_a'])}")
    if r.get("note") == "all paired differences are zero":
        return s + " (identical in every pair to within 1e-6; no test)"
    return s + (f" [95% CI {_d(r['ci95_low'])}, {_d(r['ci95_high'])}], paired t={r['t_stat']:.3f} "
                f"p={r['t_p']:.4f}, Wilcoxon W={r['wilcoxon_stat']:.1f} p={r['wilcoxon_p']:.4f}, n={r['n_pairs']}")


def _summary(results, name_a="a", name_b="b", tiny=1e-3):
    """One plain-language line when some metrics are identical in every pair and others differ by less
    than `tiny` (a very small numerical difference). Run time is excluded. Returns [] otherwise."""
    same = [d for d, r in results if r.get("note") == "all paired differences are zero"]
    small = [(d, r) for d, r in results if r.get("note") == "" and not d.lower().startswith("run time")
             and abs(r["mean_diff_b_minus_a"]) < tiny]
    if not same or not small:
        return []
    out = ["   Summary: identical in every seed pair (to within 1e-6): " + "; ".join(same) + "."]
    for d, r in small:
        n = r["n_pairs"]
        side = (f"entirely above zero: {name_b} is higher" if r["ci95_low"] > 0 else
                f"entirely below zero: {name_a} is higher" if r["ci95_high"] < 0 else "includes zero")
        out.append(f"   {d} has a very small numerical difference: mean diff(b-a)={_d(r['mean_diff_b_minus_a'])}, "
                   f"95% CI [{_d(r['ci95_low'])}, {_d(r['ci95_high'])}] ({side}); paired t p={r['t_p']:.4f}; "
                   f"exact Wilcoxon p={r['wilcoxon_p']:.4f} (the smallest attainable with n={n} is "
                   f"{2 / 2 ** n:.4f}). This is far below the 0.01 practical-significance threshold.")
    return out
