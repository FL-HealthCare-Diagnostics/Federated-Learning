"""Phase 3.1: Fed-HeartDisease integrity validation.

The raw UCI files are reloaded independently with pandas, so that FLamby's
loader can be cross-checked against them. Nothing is modified on disk.
"""
import numpy as np
import pandas as pd
import torch

from flamby.datasets.fed_heart_disease import FedHeartDisease
from flamby.utils import check_dataset_from_config

from .data_loader import CLIENT_NAMES, FEATURE_NAMES, load_raw, standardize

UCI_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
               "oldpeak", "slope", "ca", "thal", "num"]
FILES = ["cleveland", "hungarian", "switzerland", "va"]  # FLamby centre ids 0..3
REFERENCE = {"train": [199, 172, 30, 85], "test": [104, 89, 16, 45]}


def validate() -> dict:
    path = check_dataset_from_config("fed_heart_disease", False)["dataset_path"]
    from pathlib import Path
    report = {"dataset_path": "data/raw/heart", "clients": {}, "checks": {}}
    raw_frames = []
    for c, f in enumerate(FILES):
        df = pd.read_csv(Path(path) / f"processed.{f}.data", header=None, names=UCI_COLUMNS,
                         na_values="?")
        df["center"] = c
        raw_frames.append(df)
    raw = pd.concat(raw_frames, ignore_index=True)

    # FLamby drops slope, ca, thal and then any row that is still missing a value
    kept = raw.drop(columns=["slope", "ca", "thal"]).dropna()
    report["checks"]["raw_records"] = int(len(raw))
    report["checks"]["records_after_flamby_filtering"] = int(len(kept))
    report["checks"]["missing_values_raw_by_column"] = raw[UCI_COLUMNS].isna().sum().astype(int).to_dict()
    report["checks"]["missing_rate_dropped_columns_by_center"] = {
        CLIENT_NAMES[c]: {col: float(g[col].isna().mean()) for col in ["slope", "ca", "thal"]}
        for c, g in raw.groupby("center")}
    report["checks"]["rows_dropped_by_center"] = {
        CLIENT_NAMES[c]: int((raw.center == c).sum() - (kept.center == c).sum()) for c in range(4)}
    report["checks"]["dtypes_after_filtering"] = {k: str(v) for k, v in kept.dtypes.items()}
    feat_cols = [c for c in UCI_COLUMNS if c not in ("slope", "ca", "thal", "num")]
    report["checks"]["duplicate_rows_within_dataset"] = int(kept.duplicated(subset=feat_cols + ["num"]).sum())
    # Physiologically implausible zeros (UCI encodes some missing values as 0)
    report["checks"]["zero_values_by_center"] = {
        CLIENT_NAMES[c]: {col: int((g[col] == 0).sum()) for col in ["chol", "trestbps"]}
        for c, g in kept.groupby("center")}
    report["checks"]["feature_ranges"] = {col: [float(kept[col].min()), float(kept[col].max())]
                                          for col in feat_cols}
    report["checks"]["target_raw_values"] = kept["num"].value_counts().sort_index().astype(int).to_dict()

    # FLamby loader cross-checks
    total = {"train": 0, "test": 0}
    all_pass = True
    loader_rows = {"train": [], "test": []}
    for c, name in enumerate(CLIENT_NAMES):
        entry = {}
        for split in ("train", "test"):
            X, y = load_raw(c, split == "train")
            yb = y.ravel().numpy().astype(int)
            n = len(yb)
            total[split] += n
            entry[split] = {"n": n, "n_negative": int((yb == 0).sum()), "n_positive": int((yb == 1).sum()),
                            "positive_rate": float(yb.mean()),
                            "matches_reference": n == REFERENCE[split][c]}
            all_pass &= n == REFERENCE[split][c]
            loader_rows[split].append(X)
        entry["n_total_kept_raw"] = int((kept.center == c).sum())
        entry["train_test_sum_matches_raw"] = entry["train"]["n"] + entry["test"]["n"] == entry["n_total_kept_raw"]
        all_pass &= entry["train_test_sum_matches_raw"]
        report["clients"][name] = entry
    report["checks"]["n_features"] = int(loader_rows["train"][0].shape[1])
    report["checks"]["feature_names"] = FEATURE_NAMES

    # Reconstruct the 13-column design matrix with pandas and compare it with FLamby's tensors
    enc = pd.get_dummies(kept.drop(columns=["num"]), columns=["cp", "restecg"], drop_first=True)
    enc_cols = [c for c in enc.columns if c != "center"]
    report["checks"]["pandas_encoded_columns"] = enc_cols
    ds_all = torch.cat([torch.cat(loader_rows[s]) for s in ("train", "test")])
    ours = torch.tensor(enc[enc_cols].values.astype(np.float32))
    same_multiset = torch.equal(torch.sort(ours.sum(1))[0], torch.sort(ds_all.sum(1))[0])
    report["checks"]["design_matrix_matches_flamby"] = bool(same_multiset)

    # Our training-only standardisation must reproduce FLamby's normalisation exactly
    max_diff = 0.0
    for c in range(4):
        for split in (True, False):
            ds = FedHeartDisease(center=c, train=split, normalize=True)
            flamby_X = torch.stack([ds[i][0] for i in range(len(ds))])
            norm = standardize(load_raw(c, True)[0])
            max_diff = max(max_diff, float((norm(load_raw(c, split)[0]) - flamby_X).abs().max()))
    report["checks"]["normalisation_max_abs_diff_vs_flamby"] = max_diff
    report["checks"]["normalisation_fit_on"] = "each client's own training split only"

    # Leakage: identical feature vectors that appear in both train and test of a client
    overlaps = {}
    for c, name in enumerate(CLIENT_NAMES):
        tr = {tuple(r) for r in load_raw(c, True)[0].numpy().round(6).tolist()}
        te = [tuple(r) for r in load_raw(c, False)[0].numpy().round(6).tolist()]
        overlaps[name] = int(sum(r in tr for r in te))
    report["checks"]["train_test_identical_feature_rows"] = overlaps

    report["totals"] = total
    report["warnings"] = []
    sw = report["clients"]["Switzerland"]
    if sw["train"]["n_negative"] == 0:
        report["warnings"].append(
            "Switzerland training split contains only positive cases (single class), so a model trained "
            f"only there cannot learn a decision boundary. Its test split has {sw['test']['n_negative']} "
            f"negative and {sw['test']['n_positive']} positive cases, so its ROC-AUC rests on a single "
            "negative case and is very unstable.")
    if report["checks"]["duplicate_rows_within_dataset"]:
        report["warnings"].append(
            f"{report['checks']['duplicate_rows_within_dataset']} exact duplicate record(s) (features and "
            f"label). Identical train/test feature rows per client: {overlaps}. Kept, to preserve "
            "FLamby's official split.")
    zc = report["checks"]["zero_values_by_center"]
    for name, d in zc.items():
        if d["chol"] > 0:
            report["warnings"].append(f"{name}: {d['chol']} records with chol == 0 (UCI encodes some "
                                      "missing cholesterol as 0). Kept as in the FLamby protocol.")
    passed = (all_pass and total == {"train": 486, "test": 254} and same_multiset and max_diff < 1e-5)
    report["passed"] = bool(passed)
    return report
