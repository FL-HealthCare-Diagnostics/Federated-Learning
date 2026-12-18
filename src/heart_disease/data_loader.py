"""Fed-HeartDisease data loading on top of FLamby's official FedHeartDisease.

Partitions: the four source centres and FLamby's fixed train/test split
(random_state=43, 66 % train, stratified where possible) are used unchanged.

Preprocessing, identical to FLamby: rows with missing values in the retained
columns are dropped, the categorical features cp and restecg are one-hot
encoded (drop_first), labels are binarised (num > 0 means disease), and features
are standardised per client with that client's own training statistics
(mean, unbiased std, +1e-9). Fitting per client keeps the preprocessing local,
which is what a federated deployment allows, and never uses test data.

In "validation" mode (FedProx mu selection), a stratified 20 % of each client's
training set is held out as validation data. The standardisation is then refit
on the remaining 80 %, so that validation data does not leak into preprocessing.
"""
import json

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from flamby.datasets.fed_heart_disease import Baseline, BaselineLoss, FedHeartDisease

from src.common.config import DATA, write_json
from src.common.metrics import binary_metrics
from src.common.task import Task

CLIENT_NAMES = ["Cleveland", "Hungary", "Switzerland", "LongBeachVA"]  # FLamby centre ids 0..3
FEATURE_NAMES = ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak",
                 "cp_2", "cp_3", "cp_4", "restecg_1", "restecg_2"]
VAL_SPLIT_FILE = DATA / "partitions" / "heart_validation_split.json"


def load_raw(center: int, train: bool):
    """Unnormalised FLamby features and labels for one client split."""
    ds = FedHeartDisease(center=center, train=train, normalize=False)
    X = torch.stack([ds[i][0] for i in range(len(ds))])
    y = torch.stack([ds[i][1] for i in range(len(ds))]).reshape(-1, 1)
    return X, y


def standardize(X_fit: torch.Tensor):
    mean, std = X_fit.mean(0), X_fit.std(0)
    return lambda X: (X - mean) / (std + 1e-9)


def validation_split(cfg: dict) -> dict:
    """Fixed, documented validation indices (positions within each client's training set)."""
    if VAL_SPLIT_FILE.exists():
        return {int(k): v for k, v in json.loads(VAL_SPLIT_FILE.read_text())["clients"].items()}
    vcfg = cfg["validation"]
    split = {}
    for c in range(len(CLIENT_NAMES)):
        _, y = load_raw(c, True)
        y = y.ravel().numpy().astype(int)
        strat = y if (len(np.unique(y)) > 1 and np.bincount(y).min() >= 2) else None
        idx = np.arange(len(y))
        fit, val = train_test_split(idx, test_size=vcfg["fraction"], random_state=vcfg["seed"],
                                    shuffle=True, stratify=strat)
        split[c] = {"fit": sorted(fit.tolist()), "val": sorted(val.tolist()),
                    "stratified": strat is not None}
    write_json(VAL_SPLIT_FILE, {"description": "Validation split of FLamby Fed-HeartDisease training "
                                "sets used only for FedProx mu selection.",
                                "fraction": vcfg["fraction"], "seed": vcfg["seed"],
                                "clients": split})
    return split


def build_task(cfg: dict, mode: str = "test") -> Task:
    assert mode in ("test", "validation")
    train, test = [], []
    split = validation_split(cfg) if mode == "validation" else None
    for c in range(len(CLIENT_NAMES)):
        Xtr, ytr = load_raw(c, True)
        if mode == "validation":
            fit, val = split[c]["fit"], split[c]["val"]
            Xev, yev = Xtr[val], ytr[val]
            Xtr, ytr = Xtr[fit], ytr[fit]
        else:
            Xev, yev = load_raw(c, False)
        norm = standardize(Xtr)  # training (fit) data of this client only
        train.append(TensorDataset(norm(Xtr), ytr))
        test.append(TensorDataset(norm(Xev), yev))

    def to_proba(out):
        return out.detach().numpy().ravel()

    return Task(name="Fed-HeartDisease", key="heart_disease", client_names=CLIENT_NAMES,
                train=train, train_eval=train, test=test,
                model_fn=lambda: Baseline(), loss_fn=lambda: BaselineLoss(),
                to_proba=to_proba, metric_fn=binary_metrics, hp=cfg,
                eval_split="test" if mode == "test" else "val",
                meta={"model": "FLamby Baseline: logistic regression, Linear(13,1)+sigmoid",
                      "loss": "BCELoss", "n_features": 13})
