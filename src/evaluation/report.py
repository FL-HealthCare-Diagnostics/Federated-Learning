"""Generates docs/results_tables.md directly from result files, so that every number in
the report traces to a saved output. Interpretation lives in FINAL_PROJECT_REPORT.md.

Usage: .venv\\Scripts\\python.exe -m src.evaluation.report
"""
import json

import pandas as pd

from src.common.config import COMPARISON, RESULTS, ROOT

DS = [("heart_disease", "Fed-HeartDisease"), ("isic2019", "Fed-ISIC2019")]


def md(df, floatfmt=3):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "NaN" if pd.isna(v) else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(str).values]
    return "\n".join([head, sep] + rows)


def build():
    out = ["# Results tables (auto-generated from results/; do not edit by hand)", ""]
    integ = json.loads((RESULTS / "data_integrity_report.json").read_text())
    out += ["## Phase 3: data integrity", ""]
    for key, name in DS:
        r = integ.get(key)
        if not r:
            out += [f"- {name}: Not yet executed", ""]
            continue
        out.append(f"### {name}: passed = {r['passed']}")
        rows = []
        for c, e in r["clients"].items():
            rows.append({"client": e.get("name", c), "train": e["train"]["n"], "test": e["test"]["n"],
                         "train matches ref": e["train"]["matches_reference"],
                         "test matches ref": e["test"]["matches_reference"]})
        out += ["", md(pd.DataFrame(rows)), "", "Warnings:"] + [f"- {w}" for w in r["warnings"]] + [""]

    for key, name in DS:
        d = RESULTS / key
        out += [f"## {name}", ""]
        p = d / "heterogeneity_report.csv"
        if p.exists():
            h = pd.read_csv(p)
            cols = [c for c in ["client", "n_train", "class_distribution", "jsd_vs_pooled", "jsd_vs_rest",
                                "feature_mean_abs_smd", "feature_max_abs_smd", "feature_max_abs_smd_feature",
                                "feature_mmd2_vs_pooled", "feature_centroid_cosine_distance", "notes"] if c in h]
            meta = json.loads((d / "heterogeneity_report.json").read_text())["meta"]
            out += ["### Phase 4: heterogeneity (training data)", "", md(h[cols], 4), ""]
            if "mmd_noise_floor_random_pooled_halves" in meta:
                out += [f"MMD² noise floor (two random pooled halves): {meta['mmd_noise_floor_random_pooled_halves']:.4f}", ""]
        else:
            out += ["Phase 4: Not yet executed", ""]
        p = d / "fedprox_selected_mu.json"
        if p.exists():
            sel = json.loads(p.read_text())
            ms = pd.read_csv(d / "mu_selection.csv")
            g = ms.groupby(["strategy", "mu"], dropna=False)[["val_client_mean_balanced_accuracy",
                                                              "val_client_worst_balanced_accuracy"]].agg(["mean", "std"])
            g.columns = [f"{a} ({b})" for a, b in g.columns]
            pilot = json.loads((d / "mu_range_pilot.json").read_text())
            out += ["### FedProx μ selection (validation only)", "",
                    f"Pilot: median drift D={pilot['median_squared_drift_D']:.4g}, loss L={pilot['median_train_loss_L']:.4g}, "
                    f"μ_ref={pilot['mu_ref']:.4g}, stability cap μ ≤ {pilot['mu_stability_cap']:g}. "
                    f"Final grid {sel['grid']}. **Selected μ = {sel['selected_mu']:g}**.", "",
                    md(g.reset_index(), 4), ""]
    fc = COMPARISON / "final_comparison.csv"
    if fc.exists():
        f = pd.read_csv(fc)
        cols = ["dataset", "strategy", "n_runs", "pooled_balanced_accuracy", "pooled_macro_f1", "pooled_roc_auc",
                "pooled_ece", "client_mean_balanced_accuracy", "client_std_balanced_accuracy",
                "worst_client_balanced_accuracy", "worst_client_balanced_accuracy_most_frequent_client",
                "worst_client_roc_auc", "runtime_seconds", "estimated_communication_MB"]
        out += ["## Phase 9: final comparison (mean ± SD over seeds; test set)", "", md(f[cols], 4), ""]
    cw = COMPARISON / "client_wise_comparison.csv"
    if cw.exists():
        c = pd.read_csv(cw)
        c["balanced accuracy"] = c.balanced_accuracy_mean.map("{:.3f}".format) + " ± " + c.balanced_accuracy_std.map("{:.3f}".format)
        c["ROC-AUC"] = c.roc_auc_mean.map(lambda v: "NaN" if pd.isna(v) else f"{v:.3f}")
        out += ["## Phase 7: client-wise test performance", "",
                md(c[["dataset", "method", "client", "n_test", "balanced accuracy", "ROC-AUC"]]), ""]
    for key, name in DS:
        p = RESULTS / key / "loco_results.csv"
        if p.exists():
            lo = pd.read_csv(p)
            g = lo.groupby(["held_out_client", "method"]).balanced_accuracy.agg(["mean", "std"]).round(3)
            g = g.astype(str).apply(lambda r: f"{r['mean']} ± {r['std']}", axis=1).unstack()
            out += [f"## Phase 7: {name} unseen-client (LOCO) balanced accuracy", "", md(g.reset_index()), ""]
    cc = COMPARISON / "communication_cost.csv"
    if cc.exists():
        c = pd.read_csv(cc)
        out += ["## Phase 8: estimated communication cost (C = 2RKdb, b = 4 bytes; not measured traffic)", "",
                md(c[["dataset", "analysis", "strategy", "rounds_R", "clients_per_round_K", "transmitted_parameters_d",
                      "estimated_total_MB"]], 4), ""]
    for key, name in DS:
        p = RESULTS / key / "membership_inference_summary.csv"
        if p.exists():
            out += [f"## Phase 10: {name} membership-inference attack AUC (loss threshold; 0.5 = no signal)", "",
                    md(pd.read_csv(p), 4), ""]
        p = RESULTS / key / "mu_sensitivity_posthoc_test.csv"
        if p.exists():
            s = pd.read_csv(p).groupby("mu")[["pooled_balanced_accuracy", "client_mean_balanced_accuracy",
                                              "worst_client_balanced_accuracy", "client_std_balanced_accuracy"]].mean()
            out += [f"## POST-HOC (descriptive, test set): {name} μ sensitivity, mean over seeds", "",
                    md(s.reset_index(), 4), ""]
    st = COMPARISON / "statistical_analysis.txt"
    if st.exists():
        out += ["## Phase 9: statistical analysis (verbatim)", "", "```", st.read_text(encoding="utf-8"), "```", ""]
    (ROOT / "docs" / "results_tables.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote docs/results_tables.md")


if __name__ == "__main__":
    build()
