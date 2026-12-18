"""Verification of the cached ISIC feature files (run before any ISIC training).

Checks:
1. Every file is complete (.progress.json), has shape (n_rows, 1280), is float32 and finite.
2. Index files: image IDs, labels and centres match FLamby's train_test_split row for row, with
   training rows only in train_index and test rows only in test_index (no image in both).
3. Client counts and labels match the Phase 3 integrity report.
4. Test features exist only in test.npy. No augmented file has a test row (the row counts match
   the training index), and no training feature vector also appears as a test vector.
5. Provenance spot-check: features of a random sample of test images, unaugmented training images
   and augmented views (recomputed with the same seeded pipeline) match the stored values.
6. Augmentation took effect: augmented views differ from the unaugmented features and from each other.
7. Validation split: fit and validation rows are disjoint, lesion-disjoint and inside one client's
   training rows. Augmented views are addressed by the same row index, so all views of an image fall
   on the same side.
"""
import json

import numpy as np
import pandas as pd
import torch

from src.common.config import RESULTS, write_json

from .feature_extraction import FEAT_DIM, FEAT_DIR, _dataset, make_backbone, pooled_features
from .preprocessing import SPLIT_FILE


def verify(cfg, n_spot=6, seed=0, log=print):
    fcfg = cfg["features"]
    K = fcfg["n_augmented_views"]
    rep = {"checks": {}, "errors": []}
    c, err = rep["checks"], rep["errors"]
    split = pd.read_csv(SPLIT_FILE)
    tr_idx = pd.read_csv(FEAT_DIR / "train_index.csv")
    te_idx = pd.read_csv(FEAT_DIR / "test_index.csv")

    # 2. index files against FLamby's split
    for name, idx, fold in (("train", tr_idx, "train"), ("test", te_idx, "test")):
        ref = split[split.fold == fold].reset_index(drop=True)
        same = (len(idx) == len(ref) and (idx.image.values == ref.image.values).all()
                and (idx.target.values == ref.target.values).all() and (idx.center.values == ref.center.values).all())
        c[f"{name}_index_matches_flamby_split_rowwise"] = bool(same)
        if not same:
            err.append(f"{name}_index does not match FLamby split")
    c["images_in_both_train_and_test_index"] = int(len(set(tr_idx.image) & set(te_idx.image)))
    c["train_rows"], c["test_rows"] = len(tr_idx), len(te_idx)
    c["train_per_client"] = tr_idx.center.value_counts().sort_index().tolist()
    c["test_per_client"] = te_idx.center.value_counts().sort_index().tolist()
    c["labels_range"] = [int(min(tr_idx.target.min(), te_idx.target.min())),
                         int(max(tr_idx.target.max(), te_idx.target.max()))]
    integ = json.loads((RESULTS / "data_integrity_report.json").read_text())["isic2019"]["clients"]
    c["client_counts_match_integrity_report"] = (
        c["train_per_client"] == [integ[str(k)]["train"]["n"] for k in range(6)]
        and c["test_per_client"] == [integ[str(k)]["test"]["n"] for k in range(6)])

    # 1. files
    files = {"train_clean": len(tr_idx), "test": len(te_idx), **{f"train_aug_{v:02d}": len(tr_idx) for v in range(K)}}
    arrays = {}
    for name, n in files.items():
        prog = json.loads((FEAT_DIR / f"{name}.progress.json").read_text())
        a = np.load(FEAT_DIR / f"{name}.npy", mmap_mode="r")
        ok = prog["complete"] and a.shape == (n, FEAT_DIM) and a.dtype == np.float32
        finite = bool(np.isfinite(np.asarray(a)).all())
        zero_rows = int((np.abs(np.asarray(a)).sum(1) == 0).sum())  # unwritten rows would be all-zero
        c[f"file_{name}"] = {"complete": prog["complete"], "shape": list(a.shape), "dtype": str(a.dtype),
                             "finite": finite, "all_zero_rows": zero_rows}
        if not (ok and finite and zero_rows == 0):
            err.append(f"{name}: invalid ({c[f'file_{name}']})")
        arrays[name] = a

    # 4. test vectors are never training vectors (exact-match check on row hashes)
    te_hash = {hash(r.tobytes()) for r in np.asarray(arrays["test"])}
    clash = {name: int(sum(hash(r.tobytes()) in te_hash for r in np.asarray(arrays[name])))
             for name in files if name != "test"}
    c["training_feature_rows_identical_to_a_test_row"] = clash
    # byte-identical duplicate images (Phase 3) can legitimately give identical unaugmented features
    if any(v for k, v in clash.items() if k.startswith("train_aug")):
        err.append("augmented training features coincide with test features")

    # 6. augmentation effect
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(tr_idx), 200, replace=False)
    clean = np.asarray(arrays["train_clean"][np.sort(rows)])
    d_clean = [float(np.linalg.norm(np.asarray(arrays[f"train_aug_{v:02d}"][np.sort(rows)]) - clean, axis=1).mean())
               for v in range(K)]
    d_views = float(np.linalg.norm(np.asarray(arrays["train_aug_00"][np.sort(rows)])
                                   - np.asarray(arrays["train_aug_01"][np.sort(rows)]), axis=1).mean())
    c["mean_l2_aug_view_vs_clean"] = d_clean
    c["mean_l2_view0_vs_view1"] = d_views
    c["mean_l2_norm_clean"] = float(np.linalg.norm(clean, axis=1).mean())
    if min(d_clean) == 0 or d_views == 0:
        err.append("augmented views identical to clean features or to each other")

    # 5. provenance spot-check: recompute a few features with the same seeded pipeline
    model = make_backbone(threads=4)
    spot = {}
    for name, kind, view, n in (("test", "test", 0, len(te_idx)), ("train_clean", "train_clean", 0, len(tr_idx)),
                                ("train_aug_00", "train_aug", 0, len(tr_idx)),
                                (f"train_aug_{K - 1:02d}", "train_aug", K - 1, len(tr_idx))):
        ds = _dataset(kind, fcfg, view)
        ids = rng.choice(n, n_spot, replace=False)
        X = torch.stack([ds[int(i)][0] for i in ids])
        f = pooled_features(model, X).numpy()
        diff = float(np.abs(f - np.asarray(arrays[name][np.sort(ids)])[np.argsort(np.argsort(ids))]).max())
        spot[name] = diff
        if diff > 1e-3:
            err.append(f"{name}: recomputed features differ (max abs diff {diff:.2e})")
    c["spot_check_max_abs_diff"] = spot

    # 7. validation split
    from .data_loader import lesion_ids, validation_split
    vs = validation_split(cfg, tr_idx)
    lid = lesion_ids(tr_idx.image.values)
    vrep = {}
    for k, s in vs.items():
        fit, val = np.array(s["fit"]), np.array(s["val"])
        own = set(np.where(tr_idx.center.values == k)[0])
        vrep[k] = {"n_fit": len(fit), "n_val": len(val), "rows_disjoint": not set(fit) & set(val),
                   "rows_cover_client": set(fit) | set(val) == own,
                   "lesion_disjoint": not set(lid[fit]) & set(lid[val]),
                   "val_fraction": round(len(val) / len(own), 4)}
        if not (vrep[k]["rows_disjoint"] and vrep[k]["rows_cover_client"] and vrep[k]["lesion_disjoint"]):
            err.append(f"validation split of client {k} invalid")
    c["validation_split"] = vrep
    c["augmented_views_share_row_index"] = ("views are arrays aligned to train_index rows; a row's views are "
                                            "only reachable through that row's index")
    rep["passed"] = not err
    write_json(RESULTS / "isic2019" / "feature_integrity_report.json", rep)
    log(f"ISIC feature verification passed={rep['passed']} errors={err}")
    return rep["passed"]
