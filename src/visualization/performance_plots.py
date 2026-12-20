"""Phase 7/11 figures: client-wise comparison, confusion matrices, cross-client heatmaps,
leave-one-client-out and per-class recall. Every value is read from saved results."""
import json

import numpy as np
import pandas as pd

from src.common.config import COMPARISON, FIGURES, results_dir, results_root
from src.evaluation.evaluate import DATASET_NAMES, KEYS, load_runs, primary_runs

from . import style
from .style import CATEGORICAL, METHOD_COLORS, SEQUENTIAL, TEXT2, bar_style, plt

ORDER = ["Local (own client)", "Pooled", "FedAvg", "FedProx"]
COLORS = {"Local (own client)": METHOD_COLORS["Local"], "Pooled": METHOD_COLORS["Pooled"],
          "FedAvg": METHOD_COLORS["FedAvg"], "FedProx": METHOD_COLORS["FedProx"]}


def _dir(profile):
    d = FIGURES if profile == "full" else results_root(profile) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _base(m):
    return "FedProx" if m.startswith("FedProx") else m


def grouped_bars(ax, df, groups, value, err, title, ylabel):
    methods = [m for m in ORDER if m in set(df.method_base)]
    w = 0.8 / len(methods)
    x = np.arange(len(groups))
    for i, m in enumerate(methods):
        sub = df[df.method_base == m].set_index("group").reindex(groups)
        lab = sub["method"].dropna().iloc[0] if sub["method"].notna().any() else m
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, sub[value], w * 0.92, yerr=sub[err],
               color=COLORS[m], label=lab, error_kw={"ecolor": TEXT2, "elinewidth": 0.8, "capsize": 2},
               **bar_style())
    ax.set_xticks(x, groups)
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.05)


def client_wise_figure(profile):
    comp = COMPARISON if profile == "full" else results_root(profile) / "comparison"
    p = comp / "client_wise_comparison.csv"
    if not p.exists():
        return
    cw = pd.read_csv(p)
    cw["method_base"] = cw.method.map(_base)
    cw["group"] = cw.client
    dsets = [d for d in ("Fed-HeartDisease", "Fed-ISIC2019") if d in set(cw.dataset)]
    fig, axes = plt.subplots(len(dsets), 1, figsize=(12, 3.6 * len(dsets)), squeeze=False)
    for ax, d in zip(axes[:, 0], dsets):
        sub = cw[cw.dataset == d]
        grouped_bars(ax, sub, list(dict.fromkeys(sub.client)), "balanced_accuracy_mean", "balanced_accuracy_std",
                     f"{d}: balanced accuracy on each client's test set (mean ± SD over seeds)",
                     "balanced accuracy")
        ax.legend(ncol=4, loc="upper left", fontsize=8, bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(_dir(profile) / "client_wise_comparison.png")
    plt.close(fig)


def confusion_figure(ds, cfg, profile):
    prim, _, mu = primary_runs(ds, profile, cfg)
    if ds == "heart":
        classes = ["no disease", "disease"]
    else:
        from src.isic2019.preprocessing import CLASS_NAMES as classes
    fig, axes = plt.subplots(1, 3, figsize=(13 if ds == "isic" else 10, 4.2 if ds == "isic" else 3.2))
    for ax, (method, by_seed) in zip(axes, prim.items()):
        cm = sum(np.array(r["pooled"]["confusion_matrix"]) for r in by_seed.values())
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap=SEQUENTIAL, vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(len(classes)), classes, rotation=45 if ds == "isic" else 0, ha="right" if ds == "isic" else "center")
        ax.set_yticks(range(len(classes)), classes)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.55 else "#191919")
        lab = method if method != "FedProx" else f"FedProx (μ={mu:g})"
        ax.set_title(f"{lab}", loc="left")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.suptitle(f"{DATASET_NAMES[ds]}: pooled-test confusion matrices, row-normalised, summed over "
                 f"{len(next(iter(prim.values())))} seeds", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(_dir(profile) / f"{'heart' if ds == 'heart' else 'isic'}_confusion_matrices.png")
    plt.close(fig)


def cross_client_figure(ds, profile):
    ext = pd.read_csv(results_dir(KEYS[ds], profile) / "extended_metrics.csv")
    loc = ext[ext.method.str.startswith("Local(") & (ext.client != "ALL")]
    piv = loc.groupby(["method", "client"]).balanced_accuracy.mean().unstack()
    names = list(dict.fromkeys(ext[ext.client != "ALL"].client))
    piv = piv.reindex([f"Local({n})" for n in names])[names]
    fig, ax = plt.subplots(figsize=(1.3 * len(names) + 2.5, 0.6 * len(names) + 1.6))
    im = ax.imshow(piv.values, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), [f"trained on {n}" for n in names])
    for i in range(len(names)):
        for j in range(len(names)):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else "#191919", fontweight="bold" if i == j else "normal")
    ax.set_xlabel("evaluated on client test set")
    fig.colorbar(im, ax=ax, label="balanced accuracy (mean over seeds)")
    ax.set_title(f"{DATASET_NAMES[ds]}: local models, cross-client evaluation", loc="left")
    fig.savefig(_dir(profile) / f"{'heart' if ds == 'heart' else 'isic'}_cross_client_heatmap.png")
    plt.close(fig)


def loco_figure(ds, profile):
    p = results_dir(KEYS[ds], profile) / "loco_results.csv"
    if not p.exists():
        return
    lo = pd.read_csv(p)
    g = lo.groupby(["held_out_client", "method"]).balanced_accuracy.agg(["mean", "std"]).reset_index()
    g["method"] = g.method.map({"pooled": "Pooled", "fedavg": "FedAvg", "fedprox": "FedProx"})
    g["method_base"] = g.method
    g["group"] = g.held_out_client
    fig, ax = plt.subplots(figsize=(9, 3.4))
    grouped_bars(ax, g, list(dict.fromkeys(lo.held_out_client)), "mean", "std",
                 f"{DATASET_NAMES[ds]}: unseen-client balanced accuracy (leave-one-client-out, mean ± SD)",
                 "balanced accuracy on held-out client")
    ax.legend(ncol=3, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(_dir(profile) / f"{'heart' if ds == 'heart' else 'isic'}_loco.png")
    plt.close(fig)


def per_class_figure(profile):
    p = results_dir("isic2019", profile) / "per_class_metrics.csv"
    if not p.exists():
        return
    pc = pd.read_csv(p)
    g = pc.groupby(["method", "class"], sort=False).recall.agg(["mean", "std"]).reset_index()
    g["method_base"] = g.method
    g["group"] = g["class"]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    grouped_bars(ax, g, list(dict.fromkeys(pc["class"])), "mean", "std",
                 "Fed-ISIC2019: per-class recall on the pooled test set (mean ± SD over seeds)", "recall")
    ax.legend(ncol=3, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(_dir(profile) / "isic_per_class_recall.png")
    plt.close(fig)


def make_figures(ds, cfg, profile, log=print):
    style.apply()
    confusion_figure(ds, cfg, profile)
    cross_client_figure(ds, profile)
    loco_figure(ds, profile)
    if ds == "isic":
        per_class_figure(profile)
    client_wise_figure(profile)
    log(f"{DATASET_NAMES[ds]}: figures written")
