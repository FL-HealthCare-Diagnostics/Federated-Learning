"""Data-pipeline tests on the real datasets (ISIC tests skip until features exist)."""
import numpy as np
import pytest
import torch

from src.common.config import load_config


def test_heart_partitions_and_training_only_normalisation():
    from src.heart_disease.data_loader import build_task, load_raw
    task = build_task(load_config("heart"))
    assert [len(d) for d in task.train] == [199, 172, 30, 85]
    assert [len(d) for d in task.test] == [104, 89, 16, 45]
    for k in range(4):
        X = task.train[k].tensors[0]
        # standardised with this client's own training statistics
        raw = load_raw(k, True)[0]
        nonconst = raw.std(0) > 0
        assert torch.allclose(X.mean(0)[nonconst], torch.zeros(int(nonconst.sum())), atol=1e-5)
    assert task.train[0].tensors[0].shape[1] == 13
    labels = torch.cat([d.tensors[1] for d in task.train]).unique().tolist()
    assert labels == [0.0, 1.0]


def test_heart_validation_split_is_disjoint_subset_of_train():
    from src.heart_disease.data_loader import build_task, validation_split
    cfg = load_config("heart")
    split = validation_split(cfg)
    for k, s in split.items():
        assert not set(s["fit"]) & set(s["val"])
        assert sorted(s["fit"] + s["val"]) == list(range([199, 172, 30, 85][k]))
    vt = build_task(cfg, "validation")
    assert [len(d) for d in vt.train] == [len(split[k]["fit"]) for k in range(4)]


features = pytest.importorskip("src.isic2019.feature_extraction")


def _features_ready():
    import json
    p = features.FEAT_DIR / "features_manifest.json"
    return p.exists()


@pytest.mark.skipif(not _features_ready(), reason="ISIC features not extracted yet")
def test_isic_task_partitions():
    from src.isic2019.data_loader import build_task
    task = build_task(load_config("isic"))
    assert [len(d) for d in task.train] == [9930, 3163, 2691, 1807, 655, 351]
    assert [len(d) for d in task.test] == [2483, 791, 672, 452, 164, 88]
    x, y = task.train[0][0]
    assert x.shape == (1280,) and 0 <= int(y) < 8 and torch.isfinite(x).all()
    # augmented-view sampling is reproducible per run seed
    d = task.train[5]
    d.reseed(3); a = torch.stack([d[i][0] for i in range(20)])
    d.reseed(3); b = torch.stack([d[i][0] for i in range(20)])
    assert torch.equal(a, b)


def test_isic_head_matches_flamby_baseline_with_frozen_backbone():
    """Head(features(x)) equals FLamby's Baseline(x) in eval mode with the same fc weights."""
    from flamby.datasets.fed_isic2019 import Baseline
    from src.isic2019.data_loader import Head
    from src.isic2019.feature_extraction import make_backbone, pooled_features
    torch.manual_seed(0)
    base = Baseline(pretrained=True).eval()
    head = Head().eval()
    head.fc.load_state_dict(base.base_model._fc.state_dict())
    bb = make_backbone(threads=4)
    x = torch.randn(2, 3, 200, 200)
    with torch.no_grad():
        ref = base(x)
    with torch.no_grad():
        out = head(pooled_features(bb, x))
    assert torch.allclose(ref, out, atol=1e-4), (ref - out).abs().max()
