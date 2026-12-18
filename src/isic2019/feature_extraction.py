"""Frozen EfficientNet-B0 feature extraction for Fed-ISIC2019.

Why: on this CPU (i5-1335U), one full fine-tuning step of EfficientNet-B0 with batch
size 64 at 200x200 takes about 29 s (results/isic2019/compute_pilot.json). One FedAvg
run at FLamby's budget (6 clients x 100 updates x 9 rounds = 5,400 steps) would then
take about 43 h. The spec (section 5.2) recommends freezing the pretrained feature
extractor and training the classification head. With a frozen extractor in eval mode,
the head's input for an image is a fixed function of that image. It is computed once
and reused by every experiment, which makes the full-dataset, full-round, multi-seed
protocol feasible.

The model is FLamby's Baseline: EfficientNet-B0 (ImageNet weights, efficientnet_pytorch)
with `_fc = Linear(1280, 8)`. In eval mode, its forward pass is
extract_features -> global average pool -> flatten -> dropout -> _fc.
We store the 1280-d pooled features. The trainable head is Dropout(0.2) + Linear(1280, 8),
so the trained network equals FLamby's architecture with a frozen backbone
(BatchNorm in eval mode). tests/test_isic_head_equivalence.py checks this.

Augmentation: training images use FLamby's own train augmentations (FedIsic2019,
albumentations 1.3.1). Augmentation is random, so we pre-compute
`n_augmented_views` independently augmented copies of every training image. During
training, each time a sample is drawn, one of its views is picked at random. This is an
augmentation pool of fixed size rather than fresh augmentation at every draw, and it is
documented as such. Each view is seeded per (view, image), so extraction is
reproducible and can resume mid-file.
Evaluation features (test set, and unaugmented training images for validation, loss
monitoring, heterogeneity and membership inference) use FLamby's test transform:
CenterCrop(200) + Normalize.
"""
import json
import random
import time

import albumentations
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from flamby.datasets.fed_isic2019 import FedIsic2019
from src.common.config import write_json

from .preprocessing import PROCESSED

FEAT_DIR = PROCESSED / "features"
FEAT_DIM = 1280
EVAL_TRANSFORM = albumentations.Compose([albumentations.CenterCrop(200, 200),
                                         albumentations.Normalize(always_apply=True)])


class SeededItems(Dataset):
    """Seeds python/numpy RNGs per item, so augmentations are deterministic and
    independent of worker count, batch order and resumption."""

    def __init__(self, ds, base_seed, view):
        self.ds, self.base, self.view = ds, base_seed, view

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = (self.base * 1_000_003 + self.view * 100_003 + i) % (2 ** 32)
        random.seed(s)
        np.random.seed(s)
        return self.ds[i]


def make_backbone(threads: int):
    from efficientnet_pytorch import EfficientNet
    torch.set_num_threads(threads)
    m = EfficientNet.from_pretrained("efficientnet-b0")
    m.set_swish(memory_efficient=False)  # same function x*sigmoid(x), faster in inference
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(memory_format=torch.channels_last)


@torch.inference_mode()
def pooled_features(m, x):
    f = m.extract_features(x.to(memory_format=torch.channels_last))
    return m._avg_pooling(f).flatten(1)


def _dataset(kind: str, cfg: dict, view: int):
    """kind: 'train_clean', 'test' or 'train_aug'."""
    if kind == "train_aug":
        random.seed(cfg["base_seed"] + view)  # FLamby draws CoarseDropout max_holes at construction
        ds = FedIsic2019(train=True, pooled=True, data_path=str(PROCESSED))
    else:
        ds = FedIsic2019(train=(kind == "train_clean"), pooled=True, data_path=str(PROCESSED))
        ds.augmentations = EVAL_TRANSFORM
    return SeededItems(ds, cfg["base_seed"], view)


def write_index():
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    for kind, train in (("train", True), ("test", False)):
        ds = FedIsic2019(train=train, pooled=True, data_path=str(PROCESSED))
        pd.DataFrame({"image": [p.split("\\")[-1].split("/")[-1][:-4] for p in ds.image_paths],
                      "target": ds.targets.values, "center": ds.centers.values}
                     ).to_csv(FEAT_DIR / f"{kind}_index.csv", index=False)


def extract(name: str, kind: str, view: int, cfg: dict, model, log=print):
    out = FEAT_DIR / f"{name}.npy"
    prog_file = FEAT_DIR / f"{name}.progress.json"
    ds = _dataset(kind, cfg, view)
    n = len(ds)
    prog = json.loads(prog_file.read_text()) if prog_file.exists() else {"rows_done": 0, "complete": False}
    if prog["complete"]:
        log(f"{name}: complete, skipping")
        return
    mode = "r+" if out.exists() and prog["rows_done"] > 0 else "w+"
    arr = np.lib.format.open_memmap(out, mode=mode, dtype=np.float32, shape=(n, FEAT_DIM))
    start = prog["rows_done"]
    sub = torch.utils.data.Subset(ds, range(start, n))
    dl = DataLoader(sub, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"],
                    persistent_workers=False)
    t0, done = time.time(), start
    for b, (X, _) in enumerate(dl):
        f = pooled_features(model, X).numpy()
        arr[done:done + len(f)] = f
        done += len(f)
        if b % 25 == 0 or done == n:
            arr.flush()
            write_json(prog_file, {"rows_done": done, "complete": done == n, "n": n})
            rate = (done - start) / max(time.time() - t0, 1e-6)
            log(f"{name}: {done}/{n} ({rate:.1f} img/s, ETA {(n - done) / max(rate, 1e-6) / 60:.1f} min)")
    arr.flush()
    del arr
    assert np.isfinite(np.load(out, mmap_mode="r")).all(), f"non-finite features in {name}"
    write_json(prog_file, {"rows_done": n, "complete": True, "n": n})


def run_all(cfg: dict, threads: int = 6, log=print):
    fcfg = cfg["features"]
    write_index()
    model = make_backbone(threads)
    jobs = [("train_clean", "train_clean", 0), ("test", "test", 0)]
    jobs += [(f"train_aug_{v:02d}", "train_aug", v) for v in range(fcfg["n_augmented_views"])]
    for name, kind, view in jobs:
        extract(name, kind, view, fcfg, model, log)
    write_json(FEAT_DIR / "features_manifest.json", {
        "backbone": fcfg["backbone"], "feature": "global-average-pooled extract_features, 1280-d",
        "train_transform": fcfg["train_transform"], "eval_transform": fcfg["eval_transform"],
        "n_augmented_views": fcfg["n_augmented_views"], "base_seed": fcfg["base_seed"],
        "files": [j[0] + ".npy" for j in jobs]})
