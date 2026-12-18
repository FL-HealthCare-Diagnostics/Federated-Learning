"""Phase 4 figures: client class distributions, label JSD and feature heterogeneity."""
import numpy as np

from src.common.config import FIGURES, results_root

from . import style
from .style import CATEGORICAL, DIVERGING, TEXT2, bar_style, plt


def _out(name, profile):
    d = FIGURES if profile == "full" else results_root(profile) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _hbar(ax, labels, values, title, xlabel, fmt="{:.3f}", color=CATEGORICAL[0]):
    y = np.arange(len(labels))
    ax.barh(y, values, height=0.55, color=color, **bar_style())
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8, color=TEXT2)
    ax.set_xlim(0, max(values) * 1.3 if max(values) > 0 else 1)


def _stacked(ax, labels, dist, class_names, title):
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for j, cname in enumerate(class_names):
        ax.barh(y, dist[:, j], left=left, height=0.55, color=CATEGORICAL[j], label=cname, **bar_style())
        left += dist[:, j]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of client training samples")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=min(len(class_names), 8), loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8,
              handlelength=1, columnspacing=1)


def plot_heterogeneity(ds, df, meta, profile="full"):
    style.apply()
    labels = [f"{c} (n={n})" for c, n in zip(df.client, df.n_train)]
    if ds == "heart":
        dist = np.c_[df.n_negative, df.n_positive] / df.n_train.values[:, None]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1.2, 1, 1]})
        _stacked(axes[0], labels, dist, ["no disease", "disease"], "Training label distribution")
        _hbar(axes[1], list(df.client), df.jsd_vs_pooled.values, "Label JSD vs pooled (log2)", "JSD")
        _hbar(axes[2], list(df.client), df.feature_mean_abs_smd.values, "Feature shift: mean |SMD|",
              "mean |standardised mean difference| (13 features)", fmt="{:.2f}")
        fig.suptitle("Fed-HeartDisease client heterogeneity (training data)", x=0.01, ha="left",
                     fontweight="bold")
        fig.tight_layout()
        fig.savefig(_out("heart_heterogeneity.png", profile))
        plt.close(fig)
        # per-feature SMD heatmap
        import pandas as pd
        from src.common.config import results_dir
        smd = pd.read_csv(results_dir("heart_disease", profile) / "feature_smd_by_client.csv").set_index("client")
        fig, ax = plt.subplots(figsize=(9, 2.8))
        lim = float(np.nanmax(np.abs(smd.values)))
        im = ax.imshow(smd.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(smd.shape[1]), smd.columns, rotation=45, ha="right")
        ax.set_yticks(range(smd.shape[0]), smd.index)
        ax.grid(False)
        for i in range(smd.shape[0]):
            for j in range(smd.shape[1]):
                v = smd.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * lim else "#191919")
        fig.colorbar(im, ax=ax, label="SMD vs pooled training data")
        ax.set_title("Fed-HeartDisease: per-feature standardised mean difference (client vs pooled train)",
                     loc="left")
        fig.savefig(_out("heart_feature_smd_heatmap.png", profile))
        plt.close(fig)
    else:
        from src.isic2019.preprocessing import CLASS_NAMES
        dist = df[[f"n_{c}" for c in CLASS_NAMES]].values / df.n_train.values[:, None]
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.4, 1, 1]})
        _stacked(axes[0], labels, dist, CLASS_NAMES, "Training label distribution (8 classes)")
        _hbar(axes[1], list(df.client), df.jsd_vs_pooled.values, "Label JSD vs pooled (log2)", "JSD")
        _hbar(axes[2], list(df.client), df.feature_mmd2_vs_pooled.values,
              "Feature shift: MMD² vs pooled", "MMD² (EfficientNet-B0 embeddings)", fmt="{:.4f}")
        axes[2].axvline(meta["mmd_noise_floor_random_pooled_halves"], color=TEXT2, lw=1, ls="--")
        axes[2].text(meta["mmd_noise_floor_random_pooled_halves"], len(df) - 0.4, " noise floor",
                     fontsize=7, color=TEXT2)
        fig.suptitle("Fed-ISIC2019 client heterogeneity (training data)", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        fig.savefig(_out("isic_heterogeneity.png", profile))
        plt.close(fig)
