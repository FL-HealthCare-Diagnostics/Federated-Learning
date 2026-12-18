"""Fed-ISIC2019 Task built from cached frozen-backbone features.

Partitions: FLamby's shipped train_test_split (6 acquisition centres, fixed
train/test membership), unchanged. Client k's data is the subset of rows with center == k.
In "validation" mode (FedProx mu selection only), a stratified 20 % of each
client's training images is held out. Validation uses the unaugmented features, and
those images are removed from the training pool.
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset

from flamby.datasets.fed_isic2019 import BaselineLoss

from src.common.config import DATA, write_json
from src.common.metrics import multiclass_metrics
from src.common.task import Task

from .feature_extraction import FEAT_DIM, FEAT_DIR
from .preprocessing import CLASS_NAMES

VAL_SPLIT_FILE = DATA / "partitions" / "isic_validation_split.json"


class FeatureDataset(Dataset):
    """Fixed (unaugmented) features."""

    def __init__(self, arr, rows, labels):
        self.arr, self.rows, self.labels = arr, np.asarray(rows), np.asarray(labels)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.arr[self.rows[i]])), torch.tensor(self.labels[i], dtype=torch.int64)


class AugmentedFeatureDataset(FeatureDataset):
    """Each access returns one of the K pre-computed augmented views, chosen at random."""

    def __init__(self, views, rows, labels, seed):
        super().__init__(None, rows, labels)
        self.views = views
        self.base_seed = seed
        self.reseed(0)

    def reseed(self, run_seed: int):
        """Called at the start of every run, so matched runs (same seed) see identical views."""
        self.rng = np.random.default_rng([self.base_seed, run_seed])

    def __getitem__(self, i):
        v = self.views[self.rng.integers(len(self.views))]
        return torch.from_numpy(np.array(v[self.rows[i]])), torch.tensor(self.labels[i], dtype=torch.int64)


class Head(nn.Module):
    """Trainable part of FLamby's Baseline with a frozen backbone: EfficientNet's own
    dropout (rate 0.2 for B0) followed by _fc = Linear(1280, 8)."""

    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(FEAT_DIM, 8)

    def forward(self, x):
        return self.fc(self.dropout(x))


def load_features(n_views: int):
    tr_idx = pd.read_csv(FEAT_DIR / "train_index.csv")
    te_idx = pd.read_csv(FEAT_DIR / "test_index.csv")
    clean = np.load(FEAT_DIR / "train_clean.npy", mmap_mode="r")
    test = np.load(FEAT_DIR / "test.npy", mmap_mode="r")
    views = [np.load(FEAT_DIR / f"train_aug_{v:02d}.npy", mmap_mode="r") for v in range(n_views)]
    assert clean.shape == (len(tr_idx), FEAT_DIM) and test.shape == (len(te_idx), FEAT_DIM)
    return tr_idx, te_idx, clean, test, views


def validation_split(cfg, tr_idx):
    if VAL_SPLIT_FILE.exists():
        d = json.loads(VAL_SPLIT_FILE.read_text())["clients"]
        return {int(k): v for k, v in d.items()}
    vcfg, split = cfg["validation"], {}
    for c in range(6):
        rows = np.where(tr_idx.center.values == c)[0]
        y = tr_idx.target.values[rows]
        counts = np.bincount(y, minlength=8)
        # stratify on the label; classes with < 2 images in this client are pooled into one
        # stratum so that stratification stays possible
        strat = np.where(counts[y] >= 2, y, -1)
        if (strat == -1).sum() == 1:
            strat[strat == -1] = np.bincount(y).argmax()
        fit, val = train_test_split(rows, test_size=vcfg["fraction"], random_state=vcfg["seed"],
                                    shuffle=True, stratify=strat)
        split[c] = {"fit": sorted(fit.tolist()), "val": sorted(val.tolist())}
    write_json(VAL_SPLIT_FILE, {"description": "Validation split (row positions in train_index.csv) of "
                                "FLamby Fed-ISIC2019 training sets, used only for FedProx mu selection.",
                                "fraction": vcfg["fraction"], "seed": vcfg["seed"], "clients": split})
    return split


def build_task(cfg: dict, mode: str = "test", aug_seed: int = 0) -> Task:
    """aug_seed controls the random choice of augmented view (set per experiment seed)."""
    assert mode in ("test", "validation")
    tr_idx, te_idx, clean, test, views = load_features(cfg["features"]["n_augmented_views"])
    ytr, yte = tr_idx.target.values, te_idx.target.values
    split = validation_split(cfg, tr_idx) if mode == "validation" else None
    train, train_eval, ev = [], [], []
    for c in range(6):
        if mode == "validation":
            rows, erows = np.array(split[c]["fit"]), np.array(split[c]["val"])
            ev.append(FeatureDataset(clean, erows, ytr[erows]))
        else:
            rows = np.where(tr_idx.center.values == c)[0]
            erows = np.where(te_idx.center.values == c)[0]
            ev.append(FeatureDataset(test, erows, yte[erows]))
        train.append(AugmentedFeatureDataset(views, rows, ytr[rows], seed=aug_seed * 100 + c))
        train_eval.append(FeatureDataset(clean, rows, ytr[rows]))

    def to_proba(out):
        return torch.softmax(out.detach(), 1).numpy()

    names = json.loads((DATA / "partitions" / "isic_centre_names.json").read_text())
    return Task(name="Fed-ISIC2019", key="isic2019", client_names=[names[str(c)] for c in range(6)],
                train=train, train_eval=train_eval, test=ev, model_fn=lambda: Head(),
                loss_fn=lambda: BaselineLoss(), to_proba=to_proba,
                metric_fn=lambda y, p: multiclass_metrics(y, p, 8, CLASS_NAMES), hp=cfg,
                eval_split="test" if mode == "test" else "val",
                meta={"model": "FLamby Baseline (EfficientNet-B0, ImageNet) with frozen backbone; trained "
                               "head = Dropout(0.2) + Linear(1280, 8)",
                      "loss": "FLamby BaselineLoss (class-weighted focal loss, gamma=2)",
                      "n_augmented_views": len(views)})
