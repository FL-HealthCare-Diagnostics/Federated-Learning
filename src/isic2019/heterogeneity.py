"""Phase 4: Fed-ISIC2019 heterogeneity, computed on training data only.

Label: JSD (base 2) between each client's 8-class training label distribution and
the pooled training distribution, plus JSD against the other clients ("vs rest").
Feature: 1280-d embeddings from the frozen ImageNet EfficientNet-B0 (the same
extractor for every client), computed on unaugmented training images
(CenterCrop 200 + Normalize). Raw pixel distances are not used. Per client:
  - unbiased MMD^2 against the pooled training embeddings, using a Gaussian kernel whose
    bandwidth comes from the median heuristic on the pooled sample (shared by all clients)
  - cosine distance between the client centroid and the pooled centroid
Sub-sampling (seeded) keeps the kernel matrices tractable: up to 1,500 images per client
and 3,000 pooled. A noise floor is also given: the MMD^2 between two disjoint random
pooled subsamples of 1,500 images.
"""
import numpy as np
import pandas as pd

from src.common.divergence import jsd, median_bandwidth, mmd2_unbiased

from .feature_extraction import FEAT_DIR
from .preprocessing import CLASS_NAMES


def analyse(client_names, seed=0, n_client=1500, n_pooled=3000):
    idx = pd.read_csv(FEAT_DIR / "train_index.csv")
    E = np.load(FEAT_DIR / "train_clean.npy").astype(np.float64)
    rng = np.random.default_rng(seed)
    y, centers = idx.target.values, idx.center.values
    pooled_counts = np.bincount(y, minlength=8)
    P = E[rng.choice(len(E), n_pooled, replace=False)]
    sigma = median_bandwidth(P, rng)
    perm = rng.permutation(len(E))
    floor = mmd2_unbiased(E[perm[:n_client]], E[perm[n_client:2 * n_client]], sigma)
    pc = E.mean(0)
    rows = []
    for c, name in enumerate(client_names):
        m = centers == c
        counts = np.bincount(y[m], minlength=8)
        rest = np.bincount(y[~m], minlength=8)
        Ec = E[m]
        sub = Ec[rng.choice(len(Ec), min(n_client, len(Ec)), replace=False)]
        cc = Ec.mean(0)
        rows.append({
            "client_id": c, "client": name, "n_train": int(m.sum()),
            **{f"n_{k}": int(v) for k, v in zip(CLASS_NAMES, counts)},
            "class_distribution": "; ".join(f"{k}={v / counts.sum():.3f}" for k, v in zip(CLASS_NAMES, counts)),
            "n_classes_absent": int((counts == 0).sum()),
            "jsd_vs_pooled": jsd(counts, pooled_counts),
            "jsd_vs_rest": jsd(counts, rest),
            "feature_mmd2_vs_pooled": mmd2_unbiased(sub, P, sigma),
            "feature_centroid_cosine_distance": float(1 - cc @ pc / (np.linalg.norm(cc) * np.linalg.norm(pc))),
            "notes": "",
        })
    meta = {"pooled_train_class_distribution": dict(zip(CLASS_NAMES, (pooled_counts / pooled_counts.sum()).tolist())),
            "jsd_log_base": 2, "embedding": "frozen ImageNet EfficientNet-B0, global-average-pooled 1280-d, "
            "unaugmented training images", "mmd_bandwidth_sigma": sigma,
            "mmd_noise_floor_random_pooled_halves": floor, "subsample": {"client": n_client, "pooled": n_pooled,
                                                                       "seed": seed},
            "data": "training splits only"}
    return pd.DataFrame(rows), meta
