"""Phase 8 figures: round-wise convergence of FedAvg and FedProx, plus the post-hoc
mu-sensitivity figure.

Lines show the mean over seeds and bands show +/- one standard deviation. Test curves
are monitoring only. The number of rounds is fixed in advance and never chosen from them.
"""
import json

import numpy as np

from src.common.config import FIGURES, results_dir, results_root

from . import style
from .style import METHOD_COLORS, TEXT2, plt

PANELS = [("train_loss", "global training loss\n(weighted over clients)"),
          ("test_pooled_balanced_accuracy", "pooled test\nbalanced accuracy"),
          ("test_client_worst_balanced_accuracy", "worst-client test\nbalanced accuracy")]


def _dir(profile):
    d = FIGURES if profile == "full" else results_root(profile) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _label(strategy, mu):
    return "FedAvg" if strategy == "fedavg" else f"FedProx (μ={float(mu):g})"


def plot_convergence(ds, conv, profile="full"):
    style.apply()
    prefix = "heart" if ds == "heart" else "isic"
    title = "Fed-HeartDisease" if ds == "heart" else "Fed-ISIC2019"
    analyses = [a for a in ("primary", "extended") if (conv.analysis == a).any()]
    fig, axes = plt.subplots(len(analyses), 3, figsize=(13, 3.3 * len(analyses)), squeeze=False)
    for i, a in enumerate(analyses):
        sub = conv[conv.analysis == a]
        for strategy in ("fedavg", "fedprox"):
            s = sub[sub.strategy == strategy]
            if s.empty:
                continue
            lab = _label(strategy, s.mu.iloc[0])
            col = METHOD_COLORS["FedAvg" if strategy == "fedavg" else "FedProx"]
            ls = "-" if strategy == "fedavg" else "--"
            for j, (m, ylab) in enumerate(PANELS):
                g = s.groupby("round")[m]
                mean, sd = g.mean(), g.std().fillna(0)
                axes[i, j].plot(mean.index, mean.values, color=col, ls=ls, label=lab)
                axes[i, j].fill_between(mean.index, mean - sd, mean + sd, color=col, alpha=0.15, lw=0)
                axes[i, j].set_ylabel(ylab)
                axes[i, j].set_xlabel("communication round")
        axes[i, 0].set_title(f"{'FLamby budget (primary)' if a == 'primary' else 'Extended rounds (secondary)'}"
                             f" · {sub.seed.nunique()} seeds", loc="left")
        axes[i, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{title}: FedAvg vs FedProx convergence (mean ± 1 SD over seeds; test curves are "
                 "monitoring only)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(_dir(profile) / f"{prefix}_convergence.png")
    plt.close(fig)

    # one figure per strategy, each seed drawn separately (primary analysis)
    prim = conv[conv.analysis == "primary"]
    for strategy in ("fedavg", "fedprox"):
        s = prim[prim.strategy == strategy]
        if s.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
        col = METHOD_COLORS["FedAvg" if strategy == "fedavg" else "FedProx"]
        for _, g in s.groupby("seed"):
            for j, (m, ylab) in enumerate(PANELS):
                axes[j].plot(g["round"], g[m], color=col, alpha=0.75, lw=1.4)
                axes[j].set_ylabel(ylab)
                axes[j].set_xlabel("communication round")
        axes[0].text(0.98, 0.95, f"{s.seed.nunique()} seeds (one line each)", transform=axes[0].transAxes,
                     ha="right", va="top", fontsize=8, color=TEXT2)
        fig.suptitle(f"{title}: {_label(strategy, s.mu.iloc[0])} convergence, FLamby budget",
                     x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        fig.savefig(_dir(profile) / f"{prefix}_{strategy}_convergence.png")
        plt.close(fig)


def plot_mu_sensitivity(ds, df, profile="full"):
    """Post-hoc, descriptive: test metrics against FedProx mu (mu=0 is FedAvg)."""
    style.apply()
    key = "heart_disease" if ds == "heart" else "isic2019"
    mu_star = json.loads((results_dir(key, profile) / "fedprox_selected_mu.json").read_text())["selected_mu"]
    g = df.groupby("mu")[["pooled_balanced_accuracy", "client_mean_balanced_accuracy",
                          "worst_client_balanced_accuracy", "client_std_balanced_accuracy"]].agg(["mean", "std"])
    mus = g.index.values
    x = np.where(mus == 0, mus[mus > 0].min() / 10, mus)  # mu=0 (FedAvg) drawn one decade left
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    series = [("pooled_balanced_accuracy", "pooled test", METHOD_COLORS["FedAvg"]),
              ("client_mean_balanced_accuracy", "mean over clients", METHOD_COLORS["Pooled"]),
              ("worst_client_balanced_accuracy", "worst client", METHOD_COLORS["FedProx"])]
    for m, lab, col in series:
        axes[0].errorbar(x, g[(m, "mean")], yerr=g[(m, "std")], color=col, marker="o", ms=5, capsize=2, label=lab)
    axes[1].errorbar(x, g[("client_std_balanced_accuracy", "mean")],
                     yerr=g[("client_std_balanced_accuracy", "std")], color=METHOD_COLORS["FedAvg"],
                     marker="o", ms=5, capsize=2)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(x, ["0\n(FedAvg)"] + [f"{m:g}" for m in mus[1:]])
        ax.minorticks_off()
        ax.axvline(mu_star, color=TEXT2, lw=1, ls=":")
        ax.set_xlabel("FedProx μ (dotted line: μ selected on validation)")
    axes[0].set_ylabel("test balanced accuracy")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].set_ylabel("std of client balanced accuracy")
    title = "Fed-HeartDisease" if ds == "heart" else "Fed-ISIC2019"
    fig.suptitle(f"{title}: POST-HOC μ sensitivity on the test set (descriptive only; mean ± SD over "
                 f"{df.seed.nunique()} seeds)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(_dir(profile) / f"{'heart' if ds == 'heart' else 'isic'}_mu_sensitivity_posthoc.png")
    plt.close(fig)
