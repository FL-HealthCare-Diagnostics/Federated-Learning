"""Phase 4: Fed-HeartDisease heterogeneity, computed on training data only.

Label: JSD between each client's binary label distribution and the pooled training
distribution. Also reported against the other clients' pooled data ("vs rest").
Feature: unnormalised FLamby features are standardised with the pooled training
mean and std, which gives every client the same scale. Per client we report the
standardised mean difference (SMD) of each feature against the pooled training data,
summarised as mean |SMD| and max |SMD|. A multivariate secondary measure, MMD^2 with a
Gaussian kernel, is also reported, with its bandwidth set by the median heuristic.
"""
import numpy as np
import pandas as pd

from src.common.divergence import jsd, median_bandwidth, mmd2_unbiased, standardized_mean_difference

from .data_loader import CLIENT_NAMES, FEATURE_NAMES, load_raw


def analyse():
    Xs, ys = [], []
    for c in range(4):
        X, y = load_raw(c, True)
        Xs.append(X.numpy().astype(float))
        ys.append(y.numpy().ravel().astype(int))
    Xp, yp = np.concatenate(Xs), np.concatenate(ys)
    mu, sd = Xp.mean(0), Xp.std(0, ddof=1)
    Z = [(X - mu) / sd for X in Xs]
    Zp = (Xp - mu) / sd
    rng = np.random.default_rng(0)
    sigma = median_bandwidth(Zp, rng)
    pooled_dist = np.bincount(yp, minlength=2) / len(yp)
    rows, smd_rows = [], []
    for c, name in enumerate(CLIENT_NAMES):
        counts = np.bincount(ys[c], minlength=2)
        rest = np.concatenate([ys[k] for k in range(4) if k != c])
        smd = standardized_mean_difference(Z[c], Zp)
        smd_rows.append({"client": name, **{f: float(v) for f, v in zip(FEATURE_NAMES, smd)}})
        i_max = int(np.nanargmax(np.abs(smd)))
        rows.append({
            "client_id": c, "client": name, "n_train": int(len(ys[c])),
            "n_negative": int(counts[0]), "n_positive": int(counts[1]),
            "class_distribution": f"neg={counts[0] / counts.sum():.3f}; pos={counts[1] / counts.sum():.3f}",
            "jsd_vs_pooled": jsd(counts, np.bincount(yp, minlength=2)),
            "jsd_vs_rest": jsd(counts, np.bincount(rest, minlength=2)),
            "feature_mean_abs_smd": float(np.nanmean(np.abs(smd))),
            "feature_max_abs_smd": float(np.abs(smd)[i_max]),
            "feature_max_abs_smd_feature": FEATURE_NAMES[i_max],
            "feature_mmd2_vs_pooled": mmd2_unbiased(Z[c], Zp, sigma),
            "notes": ("single-class training data (all positive)" if counts.min() == 0 else "")
                     + ("; chol recorded as 0 for every patient (missing-value code)" if (Xs[c][:, 3] == 0).all() else ""),
        })
    df = pd.DataFrame(rows)
    meta = {"pooled_train_class_distribution": pooled_dist.tolist(), "jsd_log_base": 2,
            "feature_measure": "SMD on pooled-train-standardised features. Secondary: unbiased MMD^2, "
                               f"Gaussian kernel, median-heuristic bandwidth sigma={sigma:.4f}",
            "data": "training splits only"}
    return df, pd.DataFrame(smd_rows), meta
