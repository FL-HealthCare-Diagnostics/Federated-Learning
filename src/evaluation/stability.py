"""Per-client stability across communication rounds (post-hoc analysis, added 2026-12-20).

This analysis was added after the main results, following a read-only audit. It trains nothing. It reads the
existing per-round logs (results/<dataset>/{fedavg,fedprox}_log.csv and *_extended_log.csv). These hold the
global model's balanced accuracy on each client's test set after every round. The metrics were defined before any
of them was computed.

Definitions. b_c(r) is client c's test balanced accuracy after round r, for one seed and one strategy. R is the
number of rounds in the analysis. The tail window is the rounds R//2 < r <= R, the second half of training, where
the model should have settled.
  Per client:
    tail_sd               SD (ddof=1) of b_c(r) over the tail window
    tail_mean_abs_change  mean |b_c(r) - b_c(r-1)| over consecutive rounds inside the tail window
    tail_range            max - min of b_c(r) over the tail window
    frac_rounds_decreasing  fraction of rounds r = 1..R with b_c(r) < b_c(r-1)
    peak_minus_final      max_{1<=r<=R} b_c(r) - b_c(R), the drop from the client's best round
  Per round, across clients:
    xclient_sd(r)         SD (ddof=0, as in the main tables) of b_c(r) across clients
    worst(r)              min_c b_c(r)
  Per seed (inputs to the paired FedAvg vs FedProx comparison):
    client_mean_tail_sd, client_max_tail_sd, client_mean_tail_abs_change,
    xclient_sd_tail_mean, worst_client_tail_mean, worst_client_tail_sd,
    worst_client_switches  (rounds 1..R in which the identity of the worst client changes)

Caveats, which are repeated in the text output:
- The primary and extended analyses are not independent. For every seed the primary log is exactly the first R
  rounds of the extended run.
- Heart: the selected mu (0.001) leaves FedProx's per-round logs identical to FedAvg's, so the comparison is
  degenerate by construction.
- ISIC: dropout randomness depends on the evaluation schedule (docs/error_log.md). Re-runs that changed only that
  schedule shifted client-dispersion metrics by about 0.017. No noise floor of that kind is available for the
  stability metrics, so small differences must not be over-interpreted.
- Balanced accuracy is coarse on tiny test sets: clients with a test class of support <= 5 are flagged.
- p-values are paired by seed (n = 5), Holm-adjusted within each dataset x analysis family, and descriptive only.

Run: .\\.venv\\Scripts\\python.exe -m src.evaluation.stability   (writes results/stability/)
"""
import datetime as dt
import hashlib
import json
import time

import numpy as np
import pandas as pd

from src.common.config import RESULTS, results_dir, write_json
from src.common.reproducibility import environment_info

from .compare import paired
from .evaluate import DATASET_NAMES, KEYS

OUT = RESULTS / "stability"
SMALL_CLASS_SUPPORT = 5
SEED_METRICS = ["client_mean_tail_sd", "client_max_tail_sd", "client_mean_tail_abs_change",
                "xclient_sd_tail_mean", "worst_client_tail_mean", "worst_client_tail_sd", "worst_client_switches"]
CLIENT_METRICS = ["tail_sd", "tail_mean_abs_change", "tail_range", "frac_rounds_decreasing", "peak_minus_final"]
PREFIX = "test_bacc_"


# ---------------------------------------------------------------- metric functions (pure)
def tail_rounds(R: int) -> np.ndarray:
    return np.arange(R // 2 + 1, R + 1)


def client_trajectory_metrics(b: np.ndarray) -> dict:
    """b[r] for r = 0..R (round 0 is the common initial model)."""
    b = np.asarray(b, float)
    R = len(b) - 1
    if R < 2:
        raise ValueError("need at least 2 rounds")
    t = b[tail_rounds(R)]
    steps = np.diff(b)  # steps[r-1] = b[r] - b[r-1], r = 1..R
    return {"tail_sd": float(t.std(ddof=1)) if len(t) > 1 else np.nan,
            "tail_mean_abs_change": float(np.abs(np.diff(t)).mean()) if len(t) > 1 else np.nan,
            "tail_range": float(t.max() - t.min()),
            "frac_rounds_decreasing": float((steps < 0).mean()),
            "peak_minus_final": float(b[1:].max() - b[R])}


def seed_metrics(B: pd.DataFrame) -> tuple:
    """B: rows = rounds 0..R, columns = clients. Returns (per-client dict, per-seed dict)."""
    R = len(B) - 1
    per_client = {c: client_trajectory_metrics(B[c].to_numpy()) for c in B.columns}
    xsd = B.std(axis=1, ddof=0).to_numpy()
    worst = B.min(axis=1).to_numpy()
    worst_id = B.idxmin(axis=1).to_numpy()
    tr = tail_rounds(R)
    tail_sds = np.array([m["tail_sd"] for m in per_client.values()])
    seed = {"client_mean_tail_sd": float(np.nanmean(tail_sds)),
            "client_max_tail_sd": float(np.nanmax(tail_sds)),
            "client_mean_tail_abs_change": float(np.nanmean([m["tail_mean_abs_change"] for m in per_client.values()])),
            "xclient_sd_tail_mean": float(xsd[tr].mean()),
            "worst_client_tail_mean": float(worst[tr].mean()),
            "worst_client_tail_sd": float(worst[tr].std(ddof=1)) if len(tr) > 1 else np.nan,
            "worst_client_switches": int(sum(worst_id[r] != worst_id[r - 1] for r in range(2, R + 1))),
            "final_worst_client": str(worst_id[R])}
    return per_client, seed


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


# ---------------------------------------------------------------- data access
def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def client_test_info(key: str) -> dict:
    """Test-set size and smallest non-zero class support per client, from the FedAvg seed-0 record."""
    r = json.loads((results_dir(key) / "runs" / f"{key}_fedavg_s0.json").read_text(encoding="utf-8"))
    info = {}
    for c, m in r["per_client"].items():
        support = np.asarray(m["confusion_matrix"]).sum(1)
        nz = support[support > 0]
        info[c] = {"n_test": int(m["n"]), "min_class_support": int(nz.min()),
                   "small_class_flag": bool(nz.min() <= SMALL_CLASS_SUPPORT)}
    return info


def load_logs(key: str):
    """Yields (analysis, strategy, path, DataFrame)."""
    d = results_dir(key)
    for analysis, tag in (("primary", ""), ("extended", "_extended")):
        for strategy in ("fedavg", "fedprox"):
            p = d / f"{strategy}{tag}_log.csv"
            yield analysis, strategy, p, pd.read_csv(p)


# ---------------------------------------------------------------- driver
def analyse(log=print):
    t0, start = time.perf_counter(), dt.datetime.now().isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    client_rows, seed_rows, round_rows, inputs = [], [], [], {}
    for ds in ("heart", "isic"):
        key, dname = KEYS[ds], DATASET_NAMES[ds]
        tinfo = client_test_info(key)
        mu = json.loads((results_dir(key) / "fedprox_selected_mu.json").read_text(encoding="utf-8"))["selected_mu"]
        for analysis, strategy, path, df in load_logs(key):
            inputs[str(path.relative_to(RESULTS.parent))] = _sha256(path)
            clients = [c[len(PREFIX):] for c in df.columns if c.startswith(PREFIX) and df[c].notna().any()]
            label = "FedAvg" if strategy == "fedavg" else f"FedProx(mu={mu:g})"
            for seed, g in df.groupby("seed"):
                B = g.sort_values("round").set_index("round")[[PREFIX + c for c in clients]]
                B.columns = clients
                if list(B.index) != list(range(len(B))):
                    raise ValueError(f"{path}: seed {seed} rounds are not 0..R")
                R = len(B) - 1
                per_client, sm = seed_metrics(B)
                base = {"dataset": dname, "analysis": analysis, "strategy": label, "seed": int(seed), "rounds_R": R,
                        "tail_window": f"{R // 2 + 1}-{R}"}
                seed_rows.append({**base, **sm})
                for c, m in per_client.items():
                    client_rows.append({**base, "client": c, **tinfo[c], **m})
                for r in range(R + 1):
                    round_rows.append({**base, "round": r, "xclient_sd": float(B.loc[r].std(ddof=0)),
                                       "worst_client_bacc": float(B.loc[r].min()),
                                       "worst_client": B.loc[r].idxmin(), "mean_client_bacc": float(B.loc[r].mean())})
    per_client = pd.DataFrame(client_rows)
    per_seed = pd.DataFrame(seed_rows)
    per_round = pd.DataFrame(round_rows)

    # summaries: mean and SD across seeds
    cs = (per_client.groupby(["dataset", "analysis", "strategy", "client", "n_test", "min_class_support",
                              "small_class_flag"], sort=False)[CLIENT_METRICS].agg(["mean", "std"]))
    cs.columns = [f"{a}_{b}" for a, b in cs.columns]
    ss = per_seed.groupby(["dataset", "analysis", "strategy"], sort=False)[SEED_METRICS].agg(["mean", "std"])
    ss.columns = [f"{a}_{b}" for a, b in ss.columns]

    # paired FedAvg vs FedProx by seed, per dataset x analysis, Holm within each family
    tests, lines = [], []
    for (dname, analysis), g in per_seed.groupby(["dataset", "analysis"], sort=False):
        a = g[g.strategy == "FedAvg"].set_index("seed")
        b = g[g.strategy != "FedAvg"].set_index("seed")
        seeds = sorted(set(a.index) & set(b.index))
        fam = []
        for m in SEED_METRICS:
            r = paired(a.loc[seeds, m].to_numpy(float), b.loc[seeds, m].to_numpy(float))
            fam.append({"dataset": dname, "analysis": analysis, "comparison": f"FedAvg (a) vs {b.strategy.iloc[0]} (b)",
                        "metric": m, **r})
        adj = holm([x.get("t_p", np.nan) for x in fam])
        for x, h in zip(fam, adj):
            x["t_p_holm"] = h
        tests += fam
        lines.append(f"=== {dname}, {analysis} (R={int(g.rounds_R.iloc[0])}, tail rounds {g.tail_window.iloc[0]}), "
                     f"paired by seed (n={len(seeds)}) ===")
        for x in fam:
            s = (f"{x['metric']}: FedAvg {x['mean_a']:.4f}±{x['std_a']:.4f}, FedProx {x['mean_b']:.4f}±{x['std_b']:.4f}, "
                 f"diff(b-a) {x['mean_diff_b_minus_a']:+.4f}")
            if x.get("note") == "all paired differences are zero":
                s += " (identical in every seed; no test)"
            elif not np.isnan(x.get("t_p", np.nan)):
                s += (f" [95% CI {x['ci95_low']:+.4f}, {x['ci95_high']:+.4f}], t p={x['t_p']:.4f}, "
                      f"Holm p={x['t_p_holm']:.4f}, Wilcoxon p={x['wilcoxon_p']:.4f}")
            lines.append(s)
        lines.append("")
    tests = pd.DataFrame(tests)

    label = "POST-HOC stability analysis from existing round logs (no training); see src/evaluation/stability.py"
    for df_ in (per_client, per_seed, per_round, tests):
        df_.insert(0, "label", label)
    per_client.to_csv(OUT / "per_client_stability.csv", index=False, encoding="utf-8")
    per_seed.to_csv(OUT / "per_seed_stability.csv", index=False, encoding="utf-8")
    per_round.to_csv(OUT / "per_round_cross_client.csv", index=False, encoding="utf-8")
    cs.reset_index().to_csv(OUT / "client_stability_summary.csv", index=False, encoding="utf-8")
    ss.reset_index().to_csv(OUT / "seed_stability_summary.csv", index=False, encoding="utf-8")
    tests.to_csv(OUT / "stability_tests.csv", index=False, encoding="utf-8")

    # per-client table (mean over seeds of tail SD) for the text summary
    t = cs["tail_sd_mean"].reset_index()
    t["strategy"] = np.where(t.strategy == "FedAvg", "FedAvg", "FedProx (selected mu)")
    piv = t.set_index([c for c in t.columns if c != "tail_sd_mean"])["tail_sd_mean"].unstack("strategy")
    head = [label, "Profile: full. Metric definitions: module docstring. Values are mean (±SD) over 5 seeds.", "",
            "Caveats:",
            "- The primary analysis is exactly the first R rounds of the extended runs (same seeds), so the two are not independent.",
            "- Heart: at the selected mu = 0.001 FedProx's round logs equal FedAvg's in every round and seed, so the comparison is degenerate.",
            "- ISIC: dropout randomness depends on the evaluation schedule (docs/error_log.md); re-runs shifted dispersion metrics by about 0.017. "
            "No noise floor is available for these stability metrics; treat small differences as unresolved.",
            f"- Clients with a test class of support <= {SMALL_CLASS_SUPPORT} are flagged (small_class_flag): their balanced accuracy moves in coarse steps.",
            "- p-values: paired t-test by seed (n = 5), Holm-adjusted within each dataset x analysis family of "
            f"{len(SEED_METRICS)} metrics. Exact Wilcoxon cannot go below 0.0625 at n = 5. Descriptive only.", ""]
    body = ["--- Per-client tail SD of balanced accuracy (mean over seeds) ---",
            piv.round(4).to_string(), ""]
    (OUT / "stability_analysis.txt").write_text("\n".join(head + lines + body), encoding="utf-8")

    rec = {"experiment_id": "stability_posthoc_2026-12-20", "label": label, "profile": "full",
           "purpose": "per-client temporal stability, FedAvg vs FedProx (research question, stability part)",
           "config": {"tail_window": "rounds R//2+1..R", "small_class_support": SMALL_CLASS_SUPPORT,
                      "seed_metrics": SEED_METRICS, "client_metrics": CLIENT_METRICS,
                      "tests": "paired t (by seed) and exact Wilcoxon; Holm within dataset x analysis"},
           "seeds": sorted(per_seed.seed.unique().tolist()), "training": "none (reads existing logs only)",
           "inputs_sha256": inputs, "environment": environment_info(), "start_time": start,
           "end_time": dt.datetime.now().isoformat(timespec="seconds"),
           "duration_seconds": round(time.perf_counter() - t0, 3),
           "outputs": sorted(p.name for p in OUT.iterdir() if p.suffix in (".csv", ".txt")), "status": "completed"}
    write_json(OUT / "stability_record.json", rec)
    log(f"wrote {OUT} ({len(per_client)} client rows, {len(per_seed)} seed rows)")
    return per_client, per_seed, tests


# ---------------------------------------------------------------- validation: stability as a function of mu
VAL_OUT = OUT / "validation_mu"
VAL_PREFIX = "val_bacc_"


def _val_runs(key: str):
    """Completed mu-selection runs: (subset tag, mu or None, seed, record)."""
    d = results_dir(key) / "runs"
    for p in sorted(d.glob(f"{key}_val*_s*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("status") != "completed" or r.get("eval_split") != "val":
            continue
        tag = r["experiment_id"][len(key) + 4:].split("_fed")[0].lstrip("-") or "all_clients"
        yield tag, (None if r["method"] == "fedavg" else float(r["mu"])), int(r["seed"]), r, p


def analyse_validation(log=print):
    """Stability vs mu on the VALIDATION split, from the round logs of the mu-selection runs.

    Descriptive only. There are 3 selection seeds; exact Wilcoxon cannot go below 0.25 at n = 3 and a t-test has
    almost no power, so no tests are run. Each mu is compared with FedAvg by the paired difference (same seed, same
    client subset) and by how many seeds it is lower in. Aggregates are computed twice: over all clients (as in mu
    selection) and excluding clients whose validation set has a single class. For those clients balanced accuracy
    is only the recall of that one class.
    """
    t0, start = time.perf_counter(), dt.datetime.now().isoformat(timespec="seconds")
    VAL_OUT.mkdir(parents=True, exist_ok=True)
    seed_rows, client_rows, inputs = [], [], {}
    for ds in ("heart", "isic"):
        key, dname = KEYS[ds], DATASET_NAMES[ds]
        for tag, mu, seed, r, path in _val_runs(key):
            inputs[str(path.relative_to(RESULTS.parent))] = _sha256(path)
            B = pd.DataFrame(r["round_log"]).set_index("round")
            clients = [c[len(VAL_PREFIX):] for c in B.columns if c.startswith(VAL_PREFIX)]
            B = B[[VAL_PREFIX + c for c in clients]]
            B.columns = clients
            if list(B.index) != list(range(len(B))):
                raise ValueError(f"{path}: rounds are not 0..R")
            R = len(B) - 1
            tr = tail_rounds(R)
            info = {c: (int(m["n"]), int(m["n_classes_present"])) for c, m in r["per_client"].items()}
            multi = [c for c in clients if info[c][1] > 1]
            base = {"dataset": dname, "client_subset": tag, "strategy": "FedAvg" if mu is None else "FedProx",
                    "mu": 0.0 if mu is None else mu, "seed": seed, "rounds_R": R, "tail_window": f"{R // 2 + 1}-{R}"}
            per_client, sm_all = seed_metrics(B)
            row = {**base, **{f"{k}": v for k, v in sm_all.items()},
                   "client_mean_val_bacc_tail_mean": float(B.loc[tr].mean(axis=1).mean()),
                   "client_mean_val_bacc_final": float(B.loc[R].mean()),
                   "single_class_clients": "+".join(c for c in clients if c not in multi)}
            if len(multi) < len(clients) and len(multi) >= 2:
                _, sm_multi = seed_metrics(B[multi])
                row.update({f"{k}__multiclass_only": v for k, v in sm_multi.items()})
                row["client_mean_val_bacc_tail_mean__multiclass_only"] = float(B.loc[tr, multi].mean(axis=1).mean())
            seed_rows.append(row)
            for c, m in per_client.items():
                client_rows.append({**base, "client": c, "n_val": info[c][0], "n_classes_present": info[c][1], **m})
    seeds = pd.DataFrame(seed_rows)
    clients = pd.DataFrame(client_rows)
    # fill the multiclass-only columns with the all-client values where no client was dropped
    for m in SEED_METRICS + ["final_worst_client", "client_mean_val_bacc_tail_mean"]:
        col = f"{m}__multiclass_only"
        if col in seeds:
            seeds[col] = seeds[col].where(seeds.single_class_clients != "", seeds[m])
        else:
            seeds[col] = seeds[m]

    metrics = SEED_METRICS + ["client_mean_val_bacc_tail_mean"]
    metrics += [f"{m}__multiclass_only" for m in metrics]
    # paired differences vs FedAvg (same dataset, subset, seed)
    fa = seeds[seeds.strategy == "FedAvg"].set_index(["dataset", "client_subset", "seed"])
    diffs = []
    for _, r in seeds[seeds.strategy == "FedProx"].iterrows():
        a = fa.loc[(r.dataset, r.client_subset, r.seed)]
        diffs.append({"dataset": r.dataset, "client_subset": r.client_subset, "mu": r.mu, "seed": r.seed,
                      **{f"diff_{m}": float(r[m]) - float(a[m]) for m in metrics}})
    diffs = pd.DataFrame(diffs)
    summ = []
    for (dname, tag, mu), g in seeds.groupby(["dataset", "client_subset", "mu"], sort=True):
        row = {"dataset": dname, "client_subset": tag, "mu": mu, "n_seeds": len(g)}
        for m in metrics:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1)
        if mu > 0:
            d = diffs[(diffs.dataset == dname) & (diffs.client_subset == tag) & (diffs.mu == mu)]
            for m in metrics:
                row[f"diff_{m}_mean"] = d[f"diff_{m}"].mean()
                row[f"n_seeds_lower_{m}"] = int((d[f"diff_{m}"] < -1e-12).sum())
                row[f"n_seeds_higher_{m}"] = int((d[f"diff_{m}"] > 1e-12).sum())
        summ.append(row)
    summ = pd.DataFrame(summ)
    # across client subsets (all_clients + every LOCO subset): pairs overlap in clients, so not independent
    pooled = []
    for (dname, mu), d in diffs.groupby(["dataset", "mu"]):
        row = {"dataset": dname, "mu": mu, "n_pairs_subset_x_seed": len(d)}
        for m in metrics:
            row[f"diff_{m}_mean"] = d[f"diff_{m}"].mean()
            row[f"n_pairs_lower_{m}"] = int((d[f"diff_{m}"] < -1e-12).sum())
            row[f"n_pairs_higher_{m}"] = int((d[f"diff_{m}"] > 1e-12).sum())
        pooled.append(row)
    pooled = pd.DataFrame(pooled)

    label = ("POST-HOC stability vs mu on the VALIDATION split, from existing mu-selection round logs "
             "(no training, no test data); see src/evaluation/stability.py")
    for df_ in (seeds, clients, diffs, summ, pooled):
        df_.insert(0, "label", label)
    seeds.to_csv(VAL_OUT / "per_seed_val_stability.csv", index=False, encoding="utf-8")
    clients.to_csv(VAL_OUT / "per_client_val_stability.csv", index=False, encoding="utf-8")
    diffs.to_csv(VAL_OUT / "paired_diff_vs_fedavg.csv", index=False, encoding="utf-8")
    summ.to_csv(VAL_OUT / "val_stability_by_mu.csv", index=False, encoding="utf-8")
    pooled.to_csv(VAL_OUT / "val_stability_by_mu_across_subsets.csv", index=False, encoding="utf-8")

    show = ["client_mean_tail_sd", "client_max_tail_sd", "xclient_sd_tail_mean", "worst_client_tail_mean",
            "client_mean_val_bacc_tail_mean"]
    lines = [label, "Profile: full. Split: validation held out from each client's training data. Test data not used.",
             "Selection seeds (n = 3). Tail window = second half of the rounds. Metric definitions: module docstring.",
             "", "Caveats:",
             "- Descriptive only: n = 3 seeds, no tests. 'lower k/3' counts the seeds in which FedProx(mu) is below FedAvg.",
             "- Validation sets are small. Heart Switzerland: 6 cases, all positive (balanced accuracy = recall of the "
             "positive class); '__multiclass_only' aggregates exclude such clients.",
             "- Lower variability at large mu can come from the model barely moving; read it with the performance column.",
             "- The same seeds produced the mu selection, so this is not independent of that choice.",
             "- Pairs across client subsets overlap in clients and are not independent.", ""]
    for dname, g in summ[summ.client_subset == "all_clients"].groupby("dataset", sort=False):
        has_single = (seeds[(seeds.dataset == dname) & (seeds.client_subset == "all_clients")]
                      .single_class_clients != "").any()
        variants = (("", "all clients"), ("__multiclass_only", "multi-class validation clients only"))
        if not has_single:
            lines.append(f"({dname}: every validation client has more than one class, so only one table is shown.)")
        for suffix, title in variants[:2 if has_single else 1]:
            lines.append(f"=== {dname}, all training clients, aggregates over {title} (mean ± SD over 3 seeds) ===")
            tab = pd.DataFrame({"mu": g.mu.map(lambda v: "FedAvg" if v == 0 else f"{v:g}")})
            for m in show:
                c = f"{m}{suffix}"
                tab[m] = [f"{a:.4f}±{b:.4f}" for a, b in zip(g[f"{c}_mean"], g[f"{c}_std"])]
            tab["tail_sd lower vs FedAvg"] = [
                "" if mu == 0 else f"{int(lo)}/3 (higher {int(hi)}/3)" for mu, lo, hi in
                zip(g.mu, g[f"n_seeds_lower_client_mean_tail_sd{suffix}"].fillna(0),
                    g[f"n_seeds_higher_client_mean_tail_sd{suffix}"].fillna(0))]
            lines += [tab.to_string(index=False), ""]
    lines.append("=== Across all client subsets (all clients + each leave-one-client-out subset), FedProx(mu) - FedAvg ===")
    p = pooled.copy()
    tab = pd.DataFrame({"dataset": p.dataset, "mu": p.mu.map(lambda v: f"{v:g}"), "pairs": p.n_pairs_subset_x_seed})
    for m in ("client_mean_tail_sd", "xclient_sd_tail_mean", "worst_client_tail_mean", "client_mean_val_bacc_tail_mean"):
        tab[m] = [f"{d:+.4f} (lower {int(lo)}, higher {int(hi)})" for d, lo, hi in
                  zip(p[f"diff_{m}_mean"], p[f"n_pairs_lower_{m}"], p[f"n_pairs_higher_{m}"])]
    lines += [tab.to_string(index=False), ""]
    (VAL_OUT / "val_stability_analysis.txt").write_text("\n".join(lines), encoding="utf-8")

    rec = {"experiment_id": "stability_validation_mu_posthoc_2026-12-20", "label": label, "profile": "full",
           "purpose": "FedProx vs FedAvg client-wise stability as a function of mu, on validation data",
           "config": {"tail_window": "rounds R//2+1..R", "seed_metrics": SEED_METRICS,
                      "client_metrics": CLIENT_METRICS, "tests": "none (n = 3 seeds); paired differences and sign counts",
                      "single_class_rule": "aggregates repeated excluding clients with one class in validation"},
           "seeds": sorted(seeds.seed.unique().tolist()), "training": "none (reads existing round logs only)",
           "n_input_runs": len(inputs), "inputs_sha256": inputs, "environment": environment_info(),
           "start_time": start, "end_time": dt.datetime.now().isoformat(timespec="seconds"),
           "duration_seconds": round(time.perf_counter() - t0, 3),
           "outputs": sorted(p.name for p in VAL_OUT.iterdir() if p.suffix in (".csv", ".txt")), "status": "completed"}
    write_json(VAL_OUT / "val_stability_record.json", rec)
    log(f"wrote {VAL_OUT} ({len(inputs)} runs, {len(seeds)} seed rows)")
    return seeds, summ


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Post-hoc stability analyses (no training).")
    ap.add_argument("split", nargs="?", choices=["test", "validation"], default="test",
                    help="test: primary/extended round logs (results/stability); "
                         "validation: mu-selection round logs (results/stability/validation_mu)")
    a = ap.parse_args()
    analyse() if a.split == "test" else analyse_validation()
