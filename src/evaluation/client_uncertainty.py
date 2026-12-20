"""Per-client test-sampling uncertainty from the saved final models (post-hoc analysis, added 2026-12-20).

This is inference only: no training, and no checkpoint or existing result is modified. These choices were fixed
before computing anything:
- Models: the final checkpoints of the primary FedAvg, FedProx (selected mu), Pooled and Local (own client)
  runs, seeds 0-4.
- Sanity check: each client's recomputed balanced accuracy must equal the value in its run record (tolerance
  1e-9). The analysis stops otherwise.
- Bootstrap: stratified by true class within each client's test set, so every resample keeps the class counts
  and the balanced-accuracy definition is unchanged.
  - B = 2000 resamples, seed 20261220.
  - The same resampled indices are used for every model and seed, so differences between methods are paired.
  - Each resample gives the seed-averaged per-client balanced accuracy. It also gives the headline client-wise
    summaries exactly as the main tables define them: mean over seeds of the client mean, of the client SD
    (ddof = 0) and of the worst client.
  - Percentile 95% CIs are reported.
- Scope: the CIs describe uncertainty from the finite test sets only, conditional on these trained models. Seed
  variance is reported separately in the main tables.
- Granularity: a class with very few test cases contributes almost no bootstrap variance. With one case it
  contributes none, although its recall can only be 0 or 1. Each client therefore also gets
  granularity = 1 / (classes present x smallest class support), the jump in balanced accuracy when one case of
  its smallest class flips. When the granularity exceeds the CI width, the CI understates the real uncertainty.

Run: .\\.venv\\Scripts\\python.exe -m src.evaluation.client_uncertainty   (writes results/client_uncertainty/)
"""
import datetime as dt
import json
import time

import numpy as np
import pandas as pd
import torch

from src.common.config import CHECKPOINTS, RESULTS, load_config, results_dir, write_json
from src.common.reproducibility import environment_info
from src.common.task import predict

from .evaluate import DATASET_NAMES, KEYS

OUT = RESULTS / "client_uncertainty"
B = 2000
BOOT_SEED = 20261220
SEEDS = range(5)


# ---------------------------------------------------------------- pure functions
def stratified_indices(y: np.ndarray, n_boot: int, rng) -> dict:
    """{class: (n_boot, n_c) array of indices into y}, resampled within each class."""
    out = {}
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        out[c] = idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))]
    return out


def boot_balanced_accuracy(correct: np.ndarray, strata: dict) -> np.ndarray:
    """correct: (n_models, n) 0/1 array. Returns (n_models, n_boot) balanced accuracy, i.e. the mean over present
    classes of the per-class recall in each resample."""
    recalls = [correct[:, idx].mean(axis=2) for idx in strata.values()]  # each (n_models, n_boot)
    return np.mean(recalls, axis=0)


def point_balanced_accuracy(correct: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.mean([correct[:, y == c].mean(axis=1) for c in np.unique(y)], axis=0)


def granularity(y: np.ndarray) -> float:
    _, counts = np.unique(y, return_counts=True)
    return 1.0 / (len(counts) * counts.min())


def ci(a, axis=-1):
    return np.percentile(a, 2.5, axis=axis), np.percentile(a, 97.5, axis=axis)


# ---------------------------------------------------------------- driver
def _build(ds):
    cfg = load_config(ds, "full")
    if ds == "heart":
        from src.heart_disease.data_loader import build_task
    else:
        from src.isic2019.data_loader import build_task
    return build_task(cfg, "test")


def analyse(log=print):
    t0, start = time.perf_counter(), dt.datetime.now().isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rng = np.random.default_rng(BOOT_SEED)
    client_rows, diff_rows, summ_rows, checked = [], [], [], 0
    preds_out = {}
    for ds in ("heart", "isic"):
        key, dname = KEYS[ds], DATASET_NAMES[ds]
        task = _build(ds)
        checked_before = checked
        mu = json.loads((results_dir(key) / "fedprox_selected_mu.json").read_text(encoding="utf-8"))["selected_mu"]
        methods = {"FedAvg": lambda s, c: f"{key}_fedavg_s{s}",
                   f"FedProx(mu={mu:g})": lambda s, c: f"{key}_fedprox_mu{mu:g}_s{s}",
                   "Pooled": lambda s, c: f"{key}_pooled_s{s}",
                   "Local (own client)": lambda s, c: f"{key}_local_{c}_s{s}"}
        # correct[method][client] -> (n_seeds, n_test) 0/1
        correct = {m: {} for m in methods}
        ys = {}
        for k, cname in enumerate(task.client_names):
            for m, name in methods.items():
                rows = []
                for s in SEEDS:
                    exp = name(s, cname)
                    model = task.model_fn()
                    model.load_state_dict(torch.load(CHECKPOINTS / key / f"{exp}.pt", map_location="cpu",
                                                     weights_only=True))
                    y, p, _ = predict(task, model, task.test[k])
                    pred = (p > 0.5).astype(int) if p.ndim == 1 else p.argmax(1)
                    y = y.astype(int)
                    rec = json.loads((results_dir(key) / "runs" / f"{exp}.json").read_text(encoding="utf-8"))
                    recorded = rec["per_client"][cname]["balanced_accuracy"]
                    mine = float(point_balanced_accuracy((pred == y)[None].astype(float), y)[0])
                    if abs(mine - recorded) > 1e-9:
                        raise RuntimeError(f"{exp} {cname}: recomputed {mine} != recorded {recorded}")
                    checked += 1
                    rows.append((pred == y).astype(float))
                    preds_out[f"{key}|{exp}|{cname}"] = pred.astype(np.int8)
                correct[m][cname] = np.stack(rows)
                ys[cname] = y
                preds_out[f"{key}|y_true|{cname}"] = y.astype(np.int8)

        # one shared set of stratified resamples per client
        strata = {c: stratified_indices(ys[c], B, rng) for c in task.client_names}
        boot = {m: {c: boot_balanced_accuracy(correct[m][c], strata[c]) for c in task.client_names}
                for m in methods}  # (n_seeds, B)
        point = {m: {c: point_balanced_accuracy(correct[m][c], ys[c]) for c in task.client_names} for m in methods}
        for m in methods:
            for c in task.client_names:
                bm = boot[m][c].mean(axis=0)  # seed-averaged, per resample
                lo, hi = ci(bm)
                _, counts = np.unique(ys[c], return_counts=True)
                g = granularity(ys[c])
                client_rows.append({"dataset": dname, "method": m, "client": c, "n_test": len(ys[c]),
                                    "n_classes_present": len(counts), "min_class_support": int(counts.min()),
                                    "granularity_one_case_flip": g,
                                    "bacc_seed_mean": float(point[m][c].mean()), "ci95_low": float(lo),
                                    "ci95_high": float(hi), "ci_width": float(hi - lo),
                                    "granularity_exceeds_ci_width": bool(g > hi - lo)})
        # paired client-level differences
        fa, fp = "FedAvg", f"FedProx(mu={mu:g})"
        for a, b_ in ((fa, fp), ("Pooled", fa), ("Local (own client)", fa)):
            for c in task.client_names:
                d_boot = boot[b_][c].mean(0) - boot[a][c].mean(0)
                lo, hi = ci(d_boot)
                d = float(point[b_][c].mean() - point[a][c].mean())
                diff_rows.append({"dataset": dname, "comparison": f"{b_} minus {a}", "client": c, "diff": d,
                                  "ci95_low": float(lo), "ci95_high": float(hi),
                                  "ci_excludes_zero": bool(lo > 0 or hi < 0)})
        # headline client-wise summaries (global models only)
        def summaries(m):
            arr = np.stack([boot[m][c] for c in task.client_names])  # (clients, seeds, B)
            pt = np.stack([point[m][c] for c in task.client_names])  # (clients, seeds)
            return ({"client_mean": arr.mean(0).mean(0), "client_sd": arr.std(0).mean(0), "worst": arr.min(0).mean(0)},
                    {"client_mean": pt.mean(0).mean(), "client_sd": pt.std(0).mean(), "worst": pt.min(0).mean()})
        S = {m: summaries(m) for m in (fa, fp, "Pooled")}
        for m, (bs, ps) in S.items():
            for stat in ("client_mean", "client_sd", "worst"):
                lo, hi = ci(bs[stat])
                summ_rows.append({"dataset": dname, "quantity": f"{m}: {stat}", "estimate": float(ps[stat]),
                                  "ci95_low": float(lo), "ci95_high": float(hi)})
        for a, b_ in ((fa, fp), ("Pooled", fa)):
            for stat in ("client_mean", "client_sd", "worst"):
                dB = S[b_][0][stat] - S[a][0][stat]
                lo, hi = ci(dB)
                summ_rows.append({"dataset": dname, "quantity": f"{b_} minus {a}: {stat}",
                                  "estimate": float(S[b_][1][stat] - S[a][1][stat]),
                                  "ci95_low": float(lo), "ci95_high": float(hi)})
        log(f"{dname}: {checked - checked_before} model x client evaluations reproduced the recorded values")

    label = ("POST-HOC test-sampling uncertainty (stratified bootstrap) from saved final checkpoints; inference "
             "only, no training")
    cl, df, sm = pd.DataFrame(client_rows), pd.DataFrame(diff_rows), pd.DataFrame(summ_rows)
    for d in (cl, df, sm):
        d.insert(0, "label", label)
    cl.to_csv(OUT / "per_client_ci.csv", index=False, encoding="utf-8")
    df.to_csv(OUT / "per_client_paired_diff_ci.csv", index=False, encoding="utf-8")
    sm.to_csv(OUT / "client_summary_ci.csv", index=False, encoding="utf-8")
    np.savez_compressed(OUT / "test_predictions.npz", **{k.replace("|", "__"): v for k, v in preds_out.items()})

    lines = [label, f"Profile: full. Stratified bootstrap, B = {B}, seed {BOOT_SEED}; estimates are means over seeds "
             "0-4; percentile 95% CIs. Definitions: module docstring.", "",
             "Caveats:",
             "- The CIs cover test-set sampling only, for these trained models. Seed variance is in the main tables.",
             "- A stratified bootstrap cannot vary a class with 1 test case. Where granularity_exceeds_ci_width is "
             "True, the CI understates the uncertainty: one changed case moves the score by more than the CI width.",
             "- Heart FedProx equals FedAvg at the selected mu, so its paired differences are 0.",
             "- Local (own client) uses a different model per client; it enters only the per-client tables.", ""]
    for dname in cl.dataset.unique():
        lines.append(f"=== {dname}: per-client balanced accuracy, seed mean [95% CI]; granularity ===")
        c = cl[cl.dataset == dname]
        t = c.assign(cell=[f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(c.bacc_seed_mean, c.ci95_low, c.ci95_high)])
        piv = t.pivot(index="client", columns="method", values="cell")
        info = c.drop_duplicates("client").set_index("client")[["n_test", "min_class_support",
                                                                 "granularity_one_case_flip"]].round(3)
        lines += [info.join(piv).loc[c.client.unique()].to_string()]
        flagged = c[c.granularity_exceeds_ci_width]
        lines += ["  CI understates the uncertainty (one-case flip > CI width): " +
                  (", ".join(f"{a} / {b}" for a, b in zip(flagged.client, flagged.method)) or "none"), ""]
        lines.append(f"=== {dname}: paired per-client differences [95% CI] ===")
        d = df[df.dataset == dname]
        t = d.assign(cell=[f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if x else ''}"
                           for v, lo, hi, x in zip(d["diff"], d.ci95_low, d.ci95_high, d.ci_excludes_zero)])
        lines += [t.pivot(index="client", columns="comparison", values="cell").loc[c.client.unique()].to_string(),
                  "  (* the CI excludes 0)", ""]
        lines.append(f"=== {dname}: client-wise summaries [95% CI] ===")
        s = sm[sm.dataset == dname]
        lines += [f"  {q}: {e:+.4f} [{lo:+.4f}, {hi:+.4f}]" for q, e, lo, hi in
                  zip(s.quantity, s.estimate, s.ci95_low, s.ci95_high)] + [""]
    (OUT / "client_uncertainty.txt").write_text("\n".join(lines), encoding="utf-8")

    write_json(OUT / "client_uncertainty_record.json", {
        "experiment_id": "client_uncertainty_posthoc_2026-12-20", "label": label, "profile": "full",
        "purpose": "per-client and client-wise-summary CIs for test-set sampling (audit step 5)",
        "config": {"bootstrap": "stratified by class within client", "B": B, "seed": BOOT_SEED,
                   "models": "primary FedAvg, FedProx(selected mu), Pooled, Local; seeds 0-4",
                   "sanity_check": "recomputed per-client balanced accuracy == run record (tol 1e-9)"},
        "n_model_client_evaluations_reproduced": checked, "training": "none (inference from final checkpoints)",
        "environment": environment_info(), "start_time": start,
        "end_time": dt.datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "outputs": sorted(p.name for p in OUT.iterdir() if p.suffix in (".csv", ".txt", ".npz")),
        "status": "completed"})
    log(f"wrote {OUT}")


if __name__ == "__main__":
    analyse()
