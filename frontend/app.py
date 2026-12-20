"""Research results dashboard: Federated Learning for Privacy-Preserving Healthcare Diagnostics.

Run from the repository root:  streamlit run frontend/app.py

Read-only. Every number is loaded from the project's validated result files (see data_loader.SOURCES); the app
never trains, evaluates or writes anything.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import charts  # noqa: E402
import data_loader as dl  # noqa: E402

TITLE = "Federated Learning for Privacy-Preserving Healthcare Diagnostics"
st.set_page_config(page_title="FL Healthcare: research results", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
h1 {font-weight: 600; font-size: 1.9rem;} h2 {font-weight: 600; font-size: 1.4rem; margin-top: 1.2rem;}
h3 {font-weight: 600; font-size: 1.1rem;}
.note {opacity: 0.78; font-size: 0.92rem;}
</style>""", unsafe_allow_html=True)

COLORS = charts.METHOD_COLORS
_USED: list[str] = []


# ------------------------------------------------------------------ data access (cached, read-only)
@st.cache_data(show_spinner=False)
def _load(name):
    r = dl.load(name)
    return r.data, r.path, r.error


@st.cache_data(show_spinner=False)
def _load_ds(name, key):
    r = dl.load_dataset(name, key)
    return r.data, r.path, r.error


@st.cache_data(show_spinner=False)
def _load_json(name, key=None):
    r = dl.load_json(name, key)
    return r.data, r.path, r.error


def get(name, key=None, json_file=False):
    """Return the table/JSON or None; show a clear note when it is missing."""
    data, path, err = _load_json(name, key) if json_file else (_load_ds(name, key) if key else _load(name))
    _USED.append(path)
    if err:
        st.info(err)
        return None
    return data


def fmt(x, digits=4):
    """Fixed decimals, but scientific notation for tiny non-zero values so they are not shown as 0."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return dl.NOT_AVAILABLE
    x = float(x)
    if x != 0 and abs(x) < 0.5 * 10 ** (-digits):
        return f"{x:.2e}"
    return f"{x:.{digits}f}"


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"


def pm(mean, sd, digits=3):
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "Not applicable"
    sd_txt = "n/a" if sd is None or (isinstance(sd, float) and np.isnan(sd)) else f"{float(sd):.{digits}f}"
    return f"{float(mean):.{digits}f} ± {sd_txt}"  # summaries: fixed decimals (float noise shows as 0.000)


def note(text):
    st.markdown(f"<div class='note'>{text}</div>", unsafe_allow_html=True)


def dataset_selector(key):
    name = st.radio("Dataset", list(dl.DATASETS), horizontal=True, key=key)
    return name, dl.DATASETS[name]


def fam_col(df, col="strategy"):
    df = df.copy()
    df["Method"] = df[col].map(dl.method_family)
    return df


def test_row(stats, dataset, comparison, metric):
    r = stats[(stats.dataset == dataset) & (stats.comparison == comparison) & (stats.metric == metric)]
    return None if r.empty else r.iloc[0]


def describe_test(r, label="difference"):
    if r is None:
        return dl.NOT_AVAILABLE
    if isinstance(r.get("note"), str) and r["note"]:
        return f"{label} {fmt(r.mean_diff_b_minus_a)} ({r['note']})"
    return (f"{label} {fmt(r.mean_diff_b_minus_a)} [95% CI {fmt(r.ci95_low)}, {fmt(r.ci95_high)}], "
            f"paired t p = {fmt_p(r.t_p)}, Wilcoxon p = {fmt_p(r.wilcoxon_p)}")


def sources_footer():
    with st.expander("Data sources for this page"):
        for p in sorted(set(_USED)):
            st.markdown(f"- `{p}`")


# ------------------------------------------------------------------ page 1
def page_overview():
    st.title(TITLE)
    note("Academic research results dashboard. It summarises a completed, simulated benchmark study. "
         "It is not a diagnostic tool and makes no clinical claims.")

    st.header("The problem")
    st.markdown(
        "Accurate diagnostic models need large and varied patient data, but each hospital holds only part of it. "
        "Pooling records in one place (centralized training) means moving sensitive data across institutions, "
        "which raises legal, ethical and security concerns. Hospitals also differ in their patients, equipment and "
        "labelling, so their data are **not identically distributed (non-IID)**.")
    st.header("Federated Learning")
    st.markdown(
        "In Federated Learning (FL) each institution trains a copy of a shared model on its own data and sends only "
        "**model updates** to a server, which aggregates them into a new shared model. Raw records stay at the "
        "institution. FL reduces data movement, but **it does not by itself guarantee privacy**: updates can leak "
        "information, and formal guarantees need additional methods such as differential privacy, which this "
        "project did not implement.")
    c1, c2 = st.columns(2)
    c1.markdown("**FedAvg** (Federated Averaging): clients train locally for a fixed number of steps; the server "
                "averages their updates, weighted by each client's number of training samples.")
    c2.markdown("**FedProx**: FedAvg plus a *proximal term* μ/2·‖w − w_global‖² in each client's loss, which keeps "
                "local models close to the global model. Larger μ means a stronger pull.")

    st.header("Research objective and question")
    st.markdown(
        "**Objective:** compare federated training (FedAvg, FedProx) with training on each client alone (Local) and "
        "with centralized training on pooled data (Pooled), on two healthcare benchmarks with real institutional "
        "splits.\n\n"
        "**Research question:** how do FedAvg and FedProx compare with local-only and pooled training when clients' "
        "data are non-IID, globally, per client and for the worst-performing client? A client-level extension asks "
        "whether client heterogeneity is associated with larger client-wise variation (H1), and whether FedProx gives "
        "more stable client-wise performance than FedAvg (H2).")

    st.header("Project at a glance")
    cw = get("client_wise")
    rows = []
    for name, key in dl.DATASETS.items():
        cfg = get("config", key, json_file=True)
        mu = get("selected_mu", key, json_file=True)
        n_clients = cw[cw.dataset == name].client.nunique() if cw is not None else None
        rows.append({
            "Dataset": name,
            "Task": "Tabular, binary (heart disease)" if key == "heart_disease" else "Dermoscopy images, 8 classes",
            "Clients": n_clients if n_clients else dl.NOT_AVAILABLE,
            "Seeds": len(cfg["seeds"]) if cfg else dl.NOT_AVAILABLE,
            "Rounds (primary / extended)": f"{cfg['federated']['nrounds']} / {cfg['extended_rounds']['nrounds']}" if cfg else dl.NOT_AVAILABLE,
            "Selected FedProx μ": mu["selected_mu"] if mu else dl.NOT_AVAILABLE})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("**Approaches:** Local · Pooled · FedAvg · FedProx.  \n"
                "**Main metrics:** balanced accuracy (pooled test set, mean over clients, worst client), macro F1, "
                "ROC-AUC, expected calibration error (ECE), client-level spread, runtime and estimated communication.")

    st.header("Workflow")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica", fontsize=11,
        color="#34557a"]; edge [color="#888888"];
        a [label="Benchmark dataset"]; b [label="Client partitioning\\n(official FLamby centres)"];
        c [label="Local training\\nat each client"]; d [label="Model updates\\nsent to server"];
        e [label="Server aggregation\\n(FedAvg / FedProx)"]; f [label="Evaluation\\n(pooled, per client, LOCO)"];
        a -> b -> c -> d -> e -> f; e -> c [label=" next round", fontsize=10, style=dashed]; }""")
    st.warning("**Simulated cross-silo benchmark.** All clients ran on one computer using the FLamby benchmark's "
               "official centre splits. There was no real network, no real hospital deployment and no clinical "
               "validation.")
    sources_footer()


# ------------------------------------------------------------------ page 2
def page_methods():
    st.title("Datasets and methodology")
    het = {k: get("heterogeneity", k) for k in dl.DATASETS.values()}
    cw = get("client_wise")

    def client_table(name, key):
        h = het[key]
        if h is None or cw is None:
            return
        n_test = cw[(cw.dataset == name)].groupby("client").n_test.first()
        t = h[["client", "n_train"]].copy()
        t["n_test"] = t.client.map(n_test)
        st.dataframe(t.rename(columns={"client": "Client", "n_train": "Training samples", "n_test": "Test samples"}),
                     hide_index=True, width="stretch")

    for name, key in dl.DATASETS.items():
        cfg = get("config", key, json_file=True)
        mu = get("selected_mu", key, json_file=True)
        st.header(name)
        left, right = st.columns([3, 2])
        with left:
            if key == "heart_disease":
                st.markdown(
                    "**Data:** UCI Heart Disease records from four hospitals, as partitioned by FLamby. "
                    "Binary task: presence of heart disease.\n\n"
                    "**Preprocessing (FLamby's):** slope, ca and thal are dropped (missing outside Cleveland); rows "
                    "still missing a value are removed; cp and restecg are one-hot encoded (13 features); each client "
                    "is standardised with **its own training statistics**.\n\n"
                    "**Model:** logistic regression, Linear(13, 1) + sigmoid, binary cross-entropy loss.")
            else:
                st.markdown(
                    "**Data:** ISIC 2019 dermoscopy images from six acquisition centres, as partitioned by FLamby. "
                    "Eight diagnostic classes (MEL, NV, BCC, AK, BKL, DF, VASC, SCC).\n\n"
                    "**Preprocessing (FLamby's):** images resized and colour-normalised (Shades of Grey); FLamby's "
                    "training augmentations; test images centre-cropped and normalised.\n\n"
                    "**Frozen feature extractor:** an ImageNet-pretrained EfficientNet-B0 is kept frozen. Each image "
                    "is encoded once (10 augmented views per training image), and only the classification head "
                    "(dropout + Linear(1280, 8), 10,248 parameters) is trained, with FLamby's weighted focal loss. "
                    "This was necessary on the available CPU, and it lowers absolute accuracy compared with full "
                    "fine-tuning.")
        with right:
            st.markdown("**Benchmark clients**")
            client_table(name, key)
        if cfg:
            f, p = cfg["federated"], cfg["pooled"]
            st.markdown("**Training configuration** (FLamby's published hyperparameters, from "
                        f"`configs/{dl.CONFIG_NAME[key]}_config.json`)")
            st.dataframe(pd.DataFrame([
                {"Setting": "FedAvg / FedProx", "Optimizer": f["optimizer"], "Learning rate": f["learning_rate"],
                 "Batch size": f["batch_size"], "Local work": f"{f['num_updates']} updates per round",
                 "Rounds": f"{f['nrounds']} (extended: {cfg['extended_rounds']['nrounds']})",
                 "Participation": f["participation"]},
                {"Setting": "Pooled and Local", "Optimizer": p["optimizer"], "Learning rate": p["learning_rate"],
                 "Batch size": p["batch_size"], "Local work": f"{p['epochs']} epochs", "Rounds": "n/a",
                 "Participation": "n/a"}]), hide_index=True, width="stretch")
        if mu:
            st.markdown(f"**Selected FedProx μ = {mu['selected_mu']:g}**, chosen on validation data only from the grid "
                        f"{', '.join(f'{g:g}' for g in mu['grid'])} (criterion: mean client validation balanced "
                        f"accuracy; ties go to the smaller μ).")

    st.header("The four approaches")
    st.dataframe(pd.DataFrame([
        {"Approach": "Local", "What it means": "Each client trains only on its own data; no collaboration.",
         "Data sharing": "None"},
        {"Approach": "Pooled", "What it means": "All clients' training data combined in one place (centralized "
         "reference).", "Data sharing": "Raw data"},
        {"Approach": "FedAvg", "What it means": "Clients train locally; the server averages their model updates.",
         "Data sharing": "Model updates only"},
        {"Approach": "FedProx", "What it means": "FedAvg with a penalty that keeps local models near the global "
         "model.", "Data sharing": "Model updates only"}]), hide_index=True, width="stretch")

    st.header("Evaluation methodology")
    st.markdown(
        "- **Five seeds (0–4)**, common to all methods; mean ± standard deviation over seeds is reported.\n"
        "- **Official FLamby train/test splits**; the test data were never used to choose μ or any setting.\n"
        "- **FedProx μ selection:** 20% of each client's *training* data held out as validation; three selection "
        "seeds; the grid is set by a training-data pilot.\n"
        "- **Metrics** on the pooled test set (all clients' test data together), on each client's test set, and for "
        "the worst client. Balanced accuracy is the primary metric because classes are imbalanced.\n"
        "- **Leave-one-client-out (LOCO):** each client is excluded from training (and from μ selection) and the "
        "model is tested on it, to measure generalisation to an unseen institution.\n"
        "- **Primary analysis** uses FLamby's round budget; **extended rounds** are a pre-specified secondary "
        "analysis.\n"
        "- **Statistics:** paired t-test and exact Wilcoxon test over the five seeds; bootstrap confidence intervals "
        "for test-set sampling uncertainty (post-hoc).")
    note("A Phase 3 audit (`results/final_validation_additions/`) re-verified seeds, splits, μ selection, LOCO "
         "exclusion, checkpoints and metrics against the run records.")
    sources_footer()


# ------------------------------------------------------------------ page 3
METRICS = [
    ("pooled_balanced_accuracy", "Balanced accuracy (pooled test set)", True),
    ("pooled_macro_f1", "Macro F1 (pooled test set)", True),
    ("pooled_roc_auc", "ROC-AUC (pooled test set)", True),
    ("pooled_ece", "Expected calibration error (pooled test set)", False),
    ("client_mean_balanced_accuracy", "Mean client balanced accuracy", True),
    ("client_std_balanced_accuracy", "Client-level SD of balanced accuracy", False),
    ("worst_client_balanced_accuracy", "Worst-client balanced accuracy", True),
    ("runtime_seconds", "Training runtime (seconds)", False),
]


def page_results():
    st.title("Experimental results")
    name, key = dataset_selector("res_ds")
    fc, stats = get("final_comparison"), get("statistical_tests")
    if fc is None:
        sources_footer(); return
    d = fam_col(fc[fc.dataset == name])
    d["_o"] = d.Method.map(dl.METHOD_ORDER.index)
    d = d.sort_values("_o")
    mu = get("selected_mu", key, json_file=True)
    st.markdown(f"Profile: **full**, {int(d.n_runs.iloc[0])} seeds per method. "
                f"FedProx uses the validation-selected μ = {mu['selected_mu']:g}." if mu else "")

    st.subheader("Summary table (mean ± SD over five seeds)")
    tbl = pd.DataFrame({"Method": d.Method})
    for col, label, _ in METRICS:
        digits = 1 if col == "runtime_seconds" else 3
        tbl[label] = [pm(m, s, digits) for m, s in zip(d[f"{col}_mean"], d[f"{col}_std"])]
    tbl["Most frequent worst client"] = d["worst_client_balanced_accuracy_most_frequent_client"].values
    st.dataframe(tbl, hide_index=True, width="stretch")
    note("± is the standard deviation across the five training seeds (training randomness), not a confidence "
         "interval. Local models have no single global model, so pooled-test metrics are not applicable to Local; "
         "Local client metrics use each client's own model on its own test set. Lower is better for ECE, client SD "
         "and runtime.")

    st.subheader("Compare one metric")
    labels = {label: (col, higher) for col, label, higher in METRICS}
    choice = st.selectbox("Metric", list(labels), key="res_metric")
    col, higher = labels[choice]
    m = d[["Method", f"{col}_mean", f"{col}_std"]].dropna(subset=[f"{col}_mean"])
    if m.empty:
        st.info(dl.NOT_AVAILABLE)
    else:
        bounded = col != "runtime_seconds" and col != "pooled_ece" and col != "client_std_balanced_accuracy"
        st.altair_chart(charts.bar_with_sd(
            m, "Method", f"{col}_mean", f"{col}_std",
            choice, choice.split(" (")[0],
            colors={k: COLORS[k] for k in m.Method}, domain=(0, 1) if bounded else None,
            x_sort=[x for x in dl.METHOD_ORDER if x in set(m.Method)],
            subtitle=("Higher is better" if higher else "Lower is better")
            + ". Bars = mean over 5 seeds; error bars = ±1 SD over seeds."), width="stretch", theme=None)
        if col == "pooled_ece":
            note("ECE was re-validated in Phase 3 (independent recomputation from checkpoints matched exactly).")

    st.subheader("Paired statistical comparisons (five seeds)")
    if stats is not None:
        s = stats[(stats.dataset == name) & stats.comparison.isin(
            ["Pooled vs FedAvg"] + [c for c in stats.comparison.unique() if c.startswith("FedAvg vs FedProx")])]
        show = pd.DataFrame({
            "Comparison (b − a)": s.comparison, "Metric": s.metric,
            "Mean a": s.mean_a.map(fmt), "Mean b": s.mean_b.map(fmt), "Difference b − a": s.mean_diff_b_minus_a.map(fmt),
            "95% CI of difference": [f"[{fmt(l)}, {fmt(h)}]" if not np.isnan(l) else "n/a" for l, h in zip(s.ci95_low, s.ci95_high)],
            "Paired t p": s.t_p.map(fmt_p), "Wilcoxon p": s.wilcoxon_p.map(fmt_p),
            "Note": s.note.fillna("")})
        st.dataframe(show, hide_index=True, width="stretch", height=360)
        note("In 'Pooled vs FedAvg', a = Pooled and b = FedAvg; in 'FedAvg vs FedProx', a = FedAvg and b = FedProx. "
             "With five pairs the exact two-sided Wilcoxon test cannot go below p = 0.0625. Very small differences "
             "are shown in scientific notation so they are not mistaken for zero. p-values are not corrected for "
             "multiple comparisons.")

    st.subheader("Notes for this dataset")
    if key == "heart_disease":
        r = test_row(stats, name, "FedAvg vs FedProx (primary)", "pooled_ece") if stats is not None else None
        st.markdown(
            "- **FedAvg and FedProx are identical on every label-based metric.** The validation-selected μ is so "
            "small that the proximal term is about a millionth of the training loss. FLamby's own benchmark shows "
            "the same identity for Heart.\n"
            f"- The only difference is in ECE: {describe_test(r)}. It is detectable because it is perfectly consistent "
            "across seeds, but it is practically negligible.")
        supp = get("supp_pooled")
        if supp is not None:
            row = supp[supp.test_set == "Pooled Test"].iloc[0]
            st.markdown(
                "- **Pooled baseline and normalisation.** This project standardises each hospital with its own "
                "statistics for all methods, including Pooled. A supplementary run with FLamby's pooled "
                f"standardisation reached pooled-test accuracy {fmt(row.supp_A_pooled_norm_acc_mean, 3)} ± "
                f"{fmt(row.supp_A_pooled_norm_acc_std, 3)} (FLamby's benchmark: "
                f"{fmt(row.flamby_pooled_training_acc_mean, 3)}), versus {fmt(row.original_pooled_acc_mean, 3)} for "
                "the main baseline. The pooled-test comparison with FL therefore depends on this preprocessing "
                "choice; client-level results change little.")
    else:
        st.markdown(
            "- **Frozen backbone:** only a linear head is trained, so absolute ISIC scores are below published "
            "fine-tuned results.\n"
            "- **FedProx (μ = 1) vs FedAvg:** no significant difference in balanced accuracy; FedProx has a slightly "
            "lower ROC-AUC (see table). FedProx's larger client spread in these runs is smaller than the shift caused "
            "by dropout randomness alone in re-runs, so it is not treated as robust.\n"
            "- **Pooled vs FedAvg:** see the paired table; Pooled is higher on pooled-test balanced accuracy and "
            "ROC-AUC.")
    with st.expander("Communication cost (theoretical estimate)"):
        cc = get("communication")
        if cc is not None:
            c = cc[cc.dataset == name]
            st.dataframe(pd.DataFrame({
                "Analysis": c.analysis, "Strategy": c.strategy, "Rounds R": c.rounds_R, "Clients K": c.clients_per_round_K,
                "Parameters sent d": c.transmitted_parameters_d,
                "Bytes per client per round (upload)": c.per_client_per_round_upload_bytes,
                "Total per run, up + down (bytes)": c.estimated_total_bytes}), hide_index=True, width="stretch")
            note("Estimated as 2 × R × K × d × 4 bytes (float32). Not measured network traffic. FedProx sends exactly "
                 "what FedAvg sends.")
    sources_footer()


# ------------------------------------------------------------------ page 4
def page_clients():
    st.title("Client-wise analysis")
    name, key = dataset_selector("cl_ds")
    cw = get("client_wise")
    if cw is None:
        sources_footer(); return
    c = fam_col(cw[cw.dataset == name], "method")
    clients = list(dict.fromkeys(c.client))
    st.altair_chart(charts.grouped_bar_with_sd(
        c, "client", "Method", "balanced_accuracy_mean", "balanced_accuracy_std",
        "Balanced accuracy on each client's test set", "Balanced accuracy", COLORS, group_sort=clients,
        member_sort=dl.METHOD_ORDER, subtitle="Bars = mean over 5 seeds; error bars = ±1 SD over seeds (training randomness). Higher is better."), width="stretch", theme=None)
    note("Local = a model trained only on that client and tested on that client's own test set. Pooled, FedAvg and "
         "FedProx = one shared model tested on each client.")

    wide = c.pivot_table(index="client", columns="Method", values="balanced_accuracy_mean").reindex(clients)
    wide_sd = c.pivot_table(index="client", columns="Method", values="balanced_accuracy_std").reindex(clients)
    tbl = pd.DataFrame({"Client": clients, "Test samples": c.groupby("client").n_test.first().reindex(clients).values})
    for m in [x for x in dl.METHOD_ORDER if x in wide.columns]:
        tbl[m] = [pm(a, b) for a, b in zip(wide[m], wide_sd[m])]
    st.subheader("Per-client balanced accuracy (mean ± SD over seeds)")
    st.dataframe(tbl, hide_index=True, width="stretch")

    st.subheader("Worst client and client variability")
    rows = []
    for m in [x for x in dl.METHOD_ORDER if x in wide.columns]:
        col = wide[m]
        rows.append({"Method": m, "Worst client (by mean)": col.idxmin(), "Its balanced accuracy": fmt(col.min(), 3),
                     "Best client": col.idxmax(), "Best − worst": fmt(col.max() - col.min(), 3),
                     "SD across clients (of seed means)": fmt(col.std(ddof=0), 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    note("SD across clients here is computed from the per-client seed means shown above (population SD over "
         "clients). It is a client-level spread, distinct from the seed-level SD.")

    if "FedAvg" in wide.columns and "Local" in wide.columns:
        diff = (wide["FedAvg"] - wide["Local"]).sort_values()
        helped = ", ".join(f"{k} ({fmt(v, 3)})" for k, v in diff[diff > 0].sort_values(ascending=False).items())
        hurt = ", ".join(f"{k} ({fmt(v, 3)})" for k, v in diff[diff < 0].items())
        st.markdown(f"**FedAvg minus Local, per client:** higher for {helped or 'none'}; lower for {hurt or 'none'}.")
    if key == "heart_disease":
        note("Switzerland's training data contain only positive cases, so a local model there cannot learn a "
             "decision boundary; federation helps it most. Its test set has 16 cases (1 negative), so its scores are "
             "coarse.")
    else:
        note("HAM_vienna_dias (small, skewed) gains most from federation. MSK4, which has only 3 of the 8 classes, "
             "is better served by its local model. These are observations, not proof that heterogeneity alone "
             "causes the differences.")

    st.subheader("Test-set sampling uncertainty (bootstrap 95% CI, post-hoc)")
    ci = get("client_ci")
    if ci is not None:
        x = fam_col(ci[ci.dataset == name], "method")
        st.altair_chart(charts.interval_chart(
            x, "client", "bacc_seed_mean", "ci95_low", "ci95_high", "Method",
            "Per-client balanced accuracy with bootstrap 95% CI", "Balanced accuracy",
            {k: COLORS[k] for k in dl.METHOD_ORDER if k in set(x.Method)},
            subtitle="Point = mean over seeds; line = stratified-bootstrap 95% CI (test-set resampling, not seed SD)."),
            width="stretch", theme=None)
        small = x.groupby("client").min_class_support.min()
        flagged = ", ".join(f"{k} (smallest class: {int(v)} case{'s' if v != 1 else ''})" for k, v in small.items() if v <= 2)
        note("These intervals describe uncertainty from the limited test samples, conditional on the trained models. "
             "They are different from the seed SD above. "
             + (f"Clients with a test class of 1–2 cases, where one changed prediction moves the score a lot: {flagged}."
                if flagged else ""))

    st.subheader("Unseen client: leave-one-client-out (LOCO)")
    loco = get("loco", key)
    if loco is not None:
        l = fam_col(loco, "method").groupby(["held_out_client", "Method"]).balanced_accuracy.agg(["mean", "std"]).reset_index()
        st.altair_chart(charts.grouped_bar_with_sd(
            l, "held_out_client", "Method", "mean", "std",
            "Balanced accuracy on the held-out (unseen) client", "Balanced accuracy", COLORS, group_sort=clients,
            member_sort=[m for m in dl.METHOD_ORDER if m in set(l.Method)],
            subtitle="The held-out client was not used in training. Bars = mean over 5 seeds; error bars = ±1 SD over seeds (training randomness). Higher is better."), width="stretch", theme=None)
        note("In LOCO, FedProx's μ was re-selected for each held-out client using only the other clients' validation "
             "data.")
    sources_footer()


# ------------------------------------------------------------------ page 5
def page_heterogeneity():
    st.title("Heterogeneity and stability")
    name, key = dataset_selector("het_ds")
    tab_a, tab_b = st.tabs(["A. Data heterogeneity", "B. Stability across training rounds"])

    with tab_a:
        st.markdown(
            "**Jensen–Shannon divergence (JSD)** measures how different two clients' label distributions are "
            "(0 = identical, 1 = completely different, base 2). **MMD²** (maximum mean discrepancy) measures how "
            "different a client's feature distribution is from the pooled training data (larger = more different).")
        pj = get("pairwise_jsd", key)
        if pj is not None:
            pj = pj.set_index(pj.columns[0]); pj.index.name = "client"
            st.altair_chart(charts.heatmap(pj, "Pairwise label JSD between clients (training data)", "JSD"), width="stretch", theme=None)
        hp = get("het_perf")
        if hp is not None:
            h = hp[hp.dataset == name]
            st.subheader("Per-client heterogeneity and FedAvg performance")
            st.dataframe(pd.DataFrame({
                "Client": h.client, "Training samples": h.n_train, "Test samples": h.n_test,
                "Label JSD vs other clients": h.jsd_vs_rest.map(lambda v: fmt(v, 3)),
                "Mean pairwise label JSD": h.mean_pairwise_jsd.map(lambda v: fmt(v, 3)),
                "Feature MMD² vs pooled": h.feature_mmd2.map(lambda v: fmt(v, 3)),
                "FedAvg balanced accuracy": h.fedavg_bacc.map(lambda v: fmt(v, 3))}), hide_index=True, width="stretch")
            st.altair_chart(charts.labelled_scatter(
                h, "mean_pairwise_jsd", "fedavg_bacc", "client",
                "Mean pairwise label JSD vs FedAvg balanced accuracy (one point per client)",
                "Mean pairwise label JSD (training data)", "FedAvg balanced accuracy (mean over seeds)"), width="stretch", theme=None)
        a = get("associations")
        if a is not None:
            x = a[a.dataset == name]
            st.subheader("Exploratory associations (Spearman, exact permutation p)")
            st.dataframe(pd.DataFrame({
                "Heterogeneity measure": x.measure, "Outcome": x.outcome, "Clients": x.n_clients,
                "Spearman ρ": x.spearman_rho.map(lambda v: fmt(v, 2)),
                "p (two-sided)": x.exact_perm_p_two_sided.map(fmt_p),
                "Smallest attainable p": x.min_attainable_p.map(fmt_p), "Note": x.note.fillna("")}),
                hide_index=True, width="stretch", height=300)
        st.warning("Exploratory only: with 4 (Heart) or 6 (ISIC) clients, only very strong associations could be "
                   "detected, many measures were compared without correction, and associations do not show causation. "
                   "The project's conclusion was that H1 (heterogeneity associated with larger client-wise variation) "
                   "is not supported by these data.")

    with tab_b:
        cv = get("convergence")
        if cv is not None:
            c1, c2 = st.columns(2)
            analysis = c1.radio("Training profile", ["primary", "extended"], horizontal=True, key="st_an",
                                format_func=lambda s: "Primary (FLamby budget)" if s == "primary" else "Extended (secondary)")
            metric_map = {"Pooled-test balanced accuracy": "test_pooled_balanced_accuracy",
                          "Mean client balanced accuracy": "test_client_mean_balanced_accuracy",
                          "Worst-client balanced accuracy": "test_client_worst_balanced_accuracy"}
            mlabel = c2.selectbox("Metric", list(metric_map), key="st_metric")
            mcol = metric_map[mlabel]
            v = fam_col(cv[(cv.dataset == name) & (cv.analysis == analysis)])
            g = v.groupby(["Method", "round"])[mcol].agg(["mean", "std"]).reset_index()
            st.altair_chart(charts.round_curves(
                g, "round", "mean", "std", "Method",
                f"{mlabel} per communication round", mlabel, {k: COLORS[k] for k in ("FedAvg", "FedProx")},
                subtitle="Line = mean over 5 seeds at each logged round; band = ±1 SD over seeds. FedProx is dashed."),
                width="stretch", theme=None)
            if key == "heart_disease":
                note("The FedAvg and FedProx curves coincide (FedProx is drawn dashed on top) because the selected μ is negligible.")
        ss, sd = get("seed_stability"), get("seed_stability_detail")
        if ss is not None:
            s = fam_col(ss[ss.dataset == name])
            tw = {}
            if sd is not None:
                tw = sd[sd.dataset == name].groupby("analysis").agg(R=("rounds_R", "first"), w=("tail_window", "first"))
            st.subheader("Stability summary (mean ± SD over seeds)")
            st.dataframe(pd.DataFrame({
                "Profile": s.analysis, "Method": s.Method,
                "Tail window (rounds)": s.analysis.map(lambda a: tw.loc[a, "w"] if len(tw) and a in tw.index else "n/a"),
                "Per-client tail SD (mean over clients)": [pm(a, b, 4) for a, b in zip(s.client_mean_tail_sd_mean, s.client_mean_tail_sd_std)],
                "Mean round-to-round change": [pm(a, b, 4) for a, b in zip(s.client_mean_tail_abs_change_mean, s.client_mean_tail_abs_change_std)],
                "Cross-client SD (tail mean)": [pm(a, b, 3) for a, b in zip(s.xclient_sd_tail_mean_mean, s.xclient_sd_tail_mean_std)],
                "Worst-client switches": [pm(a, b, 1) for a, b in zip(s.worst_client_switches_mean, s.worst_client_switches_std)]}),
                hide_index=True, width="stretch")
            note("Tail SD = standard deviation of a client's balanced accuracy over the last rounds (tail window); "
                 "lower means less fluctuation. **Lower fluctuation does not imply higher accuracy**: in the μ "
                 "sensitivity analysis, reductions in spread at large μ came from every client doing worse.")
        stt = get("stability_tests")
        if stt is not None:
            t = stt[stt.dataset == name]
            with st.expander("Paired stability tests, FedAvg vs FedProx (Holm-adjusted p where available)"):
                st.dataframe(pd.DataFrame({
                    "Profile": t.analysis, "Metric": t.metric, "Difference (FedProx − FedAvg)": t.mean_diff_b_minus_a.map(fmt),
                    "Paired t p": t.t_p.map(fmt_p), "Holm-adjusted p": t.t_p_holm.map(fmt_p), "Note": t.note.fillna("")}),
                    hide_index=True, width="stretch")
        cs = get("client_stability")
        if cs is not None:
            with st.expander("Per-client stability (tail SD, mean over seeds)"):
                x = fam_col(cs[cs.dataset == name])
                st.dataframe(pd.DataFrame({
                    "Profile": x.analysis, "Method": x.Method, "Client": x.client, "Test samples": x.n_test,
                    "Smallest class in test set": x.min_class_support, "Tail SD": x.tail_sd_mean.map(lambda v: fmt(v, 4)),
                    "Small-class caution": x.small_class_flag.map({True: "yes", False: ""})}),
                    hide_index=True, width="stretch", height=300)
        st.markdown("**Caveats (from the post-hoc stability audit):**")
        st.markdown(
            "- Stability was analysed after the results were known (post hoc), with 5 seeds.\n"
            "- On ISIC, dropout randomness alone shifts client-level spread by an amount comparable to the "
            "FedAvg–FedProx differences, and the direction of the per-client fluctuation difference changes between "
            "the primary and extended windows.\n"
            "- Clients with a test class of only one case have very coarse per-client scores, so their fluctuation "
            "values are fragile.\n"
            "- The project's conclusion was that H2 (FedProx more stable than FedAvg) is not supported.")
    sources_footer()


# ------------------------------------------------------------------ page 6
def page_literature():
    st.title("Comparison with previous research")
    lit = get("literature")
    st.markdown(
        "The table below is the verified literature comparison from the Phase 3 audit. Paper details were checked "
        "against the papers themselves (or, for FLamby, its repository at the pinned commit). Quoted results are "
        "verbatim. **Our corresponding result is given only where a valid comparison exists.**")
    if lit is not None:
        order = {"directly comparable": 0, "partially comparable": 1, "contextual only": 2}
        l = lit.assign(_o=lit.comparability.map(order)).sort_values(["_o", "id"])
        first = l.authors.str.split(",").str[0].str.replace(r"\s+[A-Z]{1,3}(-[A-Z])?$", "", regex=True)
        st.dataframe(pd.DataFrame({
            "Comparability": l.comparability, "Paper": first + " et al. (" + l.year.astype(str) + ")",
            "Dataset / task": l.task_and_data, "FL algorithm(s) / model": l.methods,
            "Reported result (paper)": l.reported_result,
            "Our corresponding result": l.this_project_comparable_result}),
            hide_index=True, width="stretch", height=420,
            column_config={"Comparability": st.column_config.TextColumn(width="small"),
                           "Paper": st.column_config.TextColumn(width="small")})
        with st.expander("Full details for each paper (title, venue, link, metric, reason for classification)"):
            for r in l.itertuples():
                st.markdown(f"**{r.authors} ({r.year}).** *{r.title}.* {r.venue}. {r.doi_or_url}  \n"
                            f"Data: {r.task_and_data} · Partition: {r.partition} · Clients: {r.n_clients}  \n"
                            f"Methods: {r.methods} · Metric: {r.metric}  \n"
                            f"Reported: {r.reported_result}  \nOurs: {r.this_project_comparable_result}  \n"
                            f"**{r.comparability.capitalize()}:** {r.reason}  \n"
                            f"<span class='note'>Verified from: {r.verified_from}</span>", unsafe_allow_html=True)
        note("Comparability: *directly comparable* = same data, split, model and protocol; *partially comparable* = "
             "same benchmark but a documented difference (μ, preprocessing or frozen backbone); *contextual only* = "
             "different data, task or client simulation, so numbers must not be compared.")

    st.subheader("This project vs FLamby's own published benchmark (pooled test set)")
    fb = get("flamby_benchmark")
    if fb is not None:
        p = fb[fb.test_set == "Pooled Test"].copy()
        p["Method"] = p.flamby_method.map(lambda m: dl.method_family(m.replace("100", "").replace("Pooled Training", "Pooled")))
        long = pd.concat([
            p.assign(Source="This project", mean=p.this_project_mean, sd=p.this_project_std_ddof1),
            p.assign(Source="FLamby benchmark", mean=p.flamby_mean, sd=p.flamby_std_ddof1)])
        long["Dataset"] = long.dataset.map({v: k for k, v in dl.DATASETS.items()})
        for ds_name in dl.DATASETS:
            x = long[long.Dataset == ds_name]
            metric = x.metric_flamby_definition.iloc[0]
            st.altair_chart(charts.grouped_bar_with_sd(
                x, "Method", "Source", "mean", "sd",
                f"{ds_name}: {metric} on the pooled test set", metric.capitalize(), charts.FLAMBY_COLORS,
                group_sort=["Pooled", "FedAvg", "FedProx"], member_sort=list(charts.FLAMBY_COLORS), member_title="Source",
                subtitle="Bars = mean over 5 seeds; error bars = ±1 SD over seeds. Similar bars do not imply comparable setups."),
                width="stretch", theme=None)
        note("Same metric definition on both sides (FLamby's). Heart FedAvg is the only directly comparable entry. "
             "Heart Pooled differs in feature standardisation (a supplementary run with FLamby's standardisation "
             "reproduced FLamby's value). ISIC differs because this project freezes the image backbone. FedProx μ "
             "differs from FLamby's in both datasets. Per-client rows: "
             "`results/final_validation_additions/flamby_benchmark_comparison.csv`.")

    st.subheader("Discussion")
    st.markdown(
        "**What earlier studies investigated (as reported by those papers).** The team's reference papers apply "
        "FedAvg and/or FedProx to brain-tumour MRI, OCT, chest X-ray and 3D medical images, mostly with clients "
        "simulated by splitting one dataset. They report that FL can approach centralized performance and that "
        "proximal or transfer-learning variants can help under heterogeneity. FLamby provides benchmarks with real "
        "institutional splits.\n\n"
        "**What our experiments investigate.** FedAvg vs FedProx vs Local vs Pooled on two FLamby benchmarks with "
        "natural centre splits, five seeds, validation-only μ selection, plus client-level analysis: per-client and "
        "worst-client accuracy, cross-client spread, round-to-round stability, heterogeneity associations, "
        "leave-one-client-out generalisation and bootstrap uncertainty.\n\n"
        "**Relationship (our interpretation).** Our Heart FedAvg result is consistent with FLamby's benchmark "
        "(difference about one FLamby seed SD). Our finding that validation-selected FedProx did not improve on "
        "FedAvg agrees with FLamby's own benchmark, where FedProx equals FedAvg on Heart; it does not reproduce "
        "the gains reported by several simulated-split papers, but those studies differ in data, models and "
        "partitions, so this is not a contradiction. The client-level analyses extend the usual global-accuracy "
        "comparison.\n\n"
        "**What our experiments do not establish.** They do not show that our models outperform previous work (no "
        "numerically higher score is claimed as superiority), do not generalise beyond these two benchmarks, and do "
        "not test FedProx at settings other than the validation-selected μ (except a descriptive post-hoc "
        "sensitivity).")
    sources_footer()


# ------------------------------------------------------------------ page 7
def page_findings():
    st.title("Key findings and limitations")
    stats, fc = get("statistical_tests"), get("final_comparison")
    if stats is None or fc is None:
        sources_footer(); return

    def val(ds, strat_prefix, col):
        r = fc[(fc.dataset == ds) & fc.strategy.str.startswith(strat_prefix)]
        return None if r.empty else r.iloc[0][col]

    H, I = "Fed-HeartDisease", "Fed-ISIC2019"
    st.header("Findings from our experiments")
    st.markdown("**1. Pooled vs FedAvg vs FedProx**")
    st.markdown(
        f"- *Heart:* FedAvg and FedProx are identical on all label-based metrics (pooled balanced accuracy "
        f"{fmt(val(H, 'FedAvg', 'pooled_balanced_accuracy_mean'), 3)}). Pooled training: "
        f"{fmt(val(H, 'Pooled', 'pooled_balanced_accuracy_mean'), 3)}. Pooled vs FedAvg, pooled balanced accuracy: "
        f"{describe_test(test_row(stats, H, 'Pooled vs FedAvg', 'pooled_balanced_accuracy'))}; mean client balanced "
        f"accuracy: {describe_test(test_row(stats, H, 'Pooled vs FedAvg', 'client_mean_balanced_accuracy'))}. "
        "Pooled is better calibrated (lower ECE).\n"
        f"- *ISIC:* Pooled {fmt(val(I, 'Pooled', 'pooled_balanced_accuracy_mean'), 3)}, FedAvg "
        f"{fmt(val(I, 'FedAvg', 'pooled_balanced_accuracy_mean'), 3)}, FedProx "
        f"{fmt(val(I, 'FedProx', 'pooled_balanced_accuracy_mean'), 3)} pooled balanced accuracy. **Pooled performs "
        "better** on this metric. FedProx vs FedAvg, pooled balanced accuracy: "
        f"{describe_test(test_row(stats, I, 'FedAvg vs FedProx (primary)', 'pooled_balanced_accuracy'))}.\n"
        "- **FedProx was not better than FedAvg on either dataset** at the validation-selected μ. This is evidence "
        "from one hyperparameter setting and five seeds, not proof of equivalence.")
    st.markdown("**2. Differences between the datasets.** FL comes close to pooled training on the small tabular Heart "
                "task, but stays clearly below it on ISIC (8 classes, frozen backbone). ISIC's extended 50-round runs "
                "narrow the gap, so part of it reflects the limited round budget.")
    st.markdown(
        f"**3. Client-wise observations.** The worst client is consistent across methods "
        f"(Heart: {val(H, 'FedAvg', 'worst_client_balanced_accuracy_most_frequent_client')}; ISIC: "
        f"{val(I, 'FedAvg', 'worst_client_balanced_accuracy_most_frequent_client')}). Federation helps clients whose "
        "own data cannot support a model (Heart Switzerland, ISIC HAM_vienna_dias) and can hurt a client with a "
        "narrow label distribution (ISIC MSK4). Neither FL method closes the worst-client gap to pooled training.")
    st.markdown("**4. Heterogeneity (H1).** Not supported: the most label-heterogeneous clients are not the "
                "worst-performing ones, and no association survives correction with 4 and 6 clients (exploratory).")
    st.markdown("**5. Stability (H2).** Not supported: on Heart FedAvg and FedProx are identical; on ISIC the "
                "differences in per-client fluctuation are small, change sign between training profiles and are within "
                "dropout-induced noise.")
    loco_rows = []
    for name, key in dl.DATASETS.items():
        lo = get("loco", key)
        if lo is not None:
            g = fam_col(lo, "method").groupby("Method").balanced_accuracy.mean()
            loco_rows.append(f"{name}: " + ", ".join(f"{m} {fmt(g[m], 3)}" for m in dl.METHOD_ORDER if m in g.index))
    st.markdown("**6. Unseen clients (LOCO).** Mean balanced accuracy on held-out clients (averaged over held-out "
                "clients and seeds): " + "; ".join(loco_rows) + ". Generalising to an unseen institution is harder "
                "than in-distribution performance, most strongly when the largest ISIC centre (BCN) is held out.")
    cc = get("comm_detailed")
    if cc is not None:
        prim = cc[cc.analysis == "primary comparison"].groupby("dataset").total_bytes_per_run.first()
        st.markdown("**7. Communication (theoretical).** Per primary run, upload + download: "
                    + ", ".join(f"{k.replace('_', ' ')} {v:,.0f} bytes" for k, v in prim.items())
                    + ". FedProx costs exactly the same as FedAvg; freezing the ISIC backbone means only 10,248 "
                    "parameters are exchanged instead of about 4 million.")
    sci = get("summary_ci")
    if sci is not None:
        st.markdown("**8. Statistical uncertainty.** Seed SD reflects training randomness; bootstrap CIs reflect "
                    "test-set sampling. Example (bootstrap 95% CI, FedAvg minus Pooled, mean client balanced accuracy): "
                    + "; ".join(f"{r.dataset} {fmt(r.estimate, 3)} [{fmt(r.ci95_low, 3)}, {fmt(r.ci95_high, 3)}]"
                                for r in sci[sci.quantity == "FedAvg minus Pooled: client_mean"].itertuples()) + ".")
    mi = {k: get("membership", k) for k in dl.DATASETS.values()}
    mi_txt = "; ".join(f"{n}: FedAvg attack AUC {fmt(m[m.method == 'FedAvg']['mean'].iloc[0], 3)}"
                       for n, k in dl.DATASETS.items() if (m := mi[k]) is not None and (m.method == "FedAvg").any())
    if mi_txt:
        st.markdown(f"**9. Privacy check (optional experiment).** A simple loss-based membership-inference attack: "
                    f"{mi_txt} (0.5 = chance). An AUC near 0.5 against one weak attack does **not** prove privacy.")

    st.header("Limitations")
    st.markdown(
        "- **Simulated institutional setting:** one computer, benchmark splits; no network, stragglers or dropout; "
        "no real hospital deployment.\n"
        "- **Few clients:** 4 and 6, so client-level associations have very low power.\n"
        "- **Five seeds** per method (three for μ selection).\n"
        "- **Dataset-specific characteristics:** Heart Switzerland has single-class training data; ISIC has lesion "
        "overlap between train and test in the official split and some duplicate images; results may not transfer.\n"
        "- **Small client test sets:** some clients have test classes with a single case, so their per-client scores "
        "are coarse.\n"
        "- **Frozen ISIC backbone** and **FLamby's fixed hyperparameters** (only μ tuned).\n"
        "- **No formal privacy guarantee:** no differential privacy or secure aggregation was implemented.\n"
        "- **No clinical validation:** benchmark performance is not clinical effectiveness.")
    st.header("Possible future work (not done)")
    st.markdown(
        "- Fine-tune the full image backbone with adequate hardware.\n"
        "- Tune local steps, learning rates and round budgets, and test other algorithms (e.g. SCAFFOLD, "
        "personalised FL).\n"
        "- Add differential privacy or secure aggregation and measure the accuracy cost.\n"
        "- Evaluate with more institutions and in a real multi-site setting.")
    sources_footer()


# ------------------------------------------------------------------ navigation
PAGES = {
    "1. Project overview": page_overview,
    "2. Datasets and methodology": page_methods,
    "3. Experimental results": page_results,
    "4. Client-wise analysis": page_clients,
    "5. Heterogeneity and stability": page_heterogeneity,
    "6. Comparison with previous research": page_literature,
    "7. Key findings and limitations": page_findings,
}
with st.sidebar:
    st.markdown("### FL for Healthcare Diagnostics")
    st.caption("Research results dashboard")
    page = st.radio("Navigate", list(PAGES), key="page", label_visibility="collapsed")
    st.divider()
    st.caption("All values are read from the project's validated result files (profile: full). "
               "Read-only: nothing is trained or written.")
PAGES[page]()
