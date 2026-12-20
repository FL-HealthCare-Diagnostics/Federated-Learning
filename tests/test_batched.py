"""Batched feature fetching must return exactly the samples the per-item path returns."""
import numpy as np
import torch

from src.common.task import BatchedConcat
from src.isic2019.data_loader import AugmentedFeatureDataset, FeatureDataset


def _arrays(n=50, d=1280, k=3, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((n, d)).astype(np.float32) for _ in range(k)]


def test_feature_dataset_batched_equals_items():
    arr = _arrays(k=1)[0]
    rows, labels = np.array([4, 9, 1, 30]), np.array([0, 3, 7, 2])
    ds = FeatureDataset(arr, rows, labels)
    got = ds.__getitems__([2, 0, 3])
    for (x, y), i in zip(got, [2, 0, 3]):
        xi, yi = ds[i]
        assert torch.equal(x, xi) and int(y) == int(yi)


def test_augmented_rows_come_from_their_own_row():
    views = _arrays()
    rows, labels = np.array([5, 17, 3, 40, 22]), np.arange(5)
    ds = AugmentedFeatureDataset(views, rows, labels, seed=1)
    ds.reseed(7)
    got = ds.__getitems__([4, 1, 0, 3, 2])
    for (x, y), i in zip(got, [4, 1, 0, 3, 2]):
        # the returned vector is one of the K views of exactly this row, never another row's
        assert any(np.array_equal(x.numpy(), v[rows[i]]) for v in views)
        assert int(y) == labels[i]
    # matched seeds give identical draws
    ds.reseed(7)
    again = ds.__getitems__([4, 1, 0, 3, 2])
    assert all(torch.equal(a[0], b[0]) for a, b in zip(got, again))


def test_batched_concat_preserves_order():
    a = FeatureDataset(_arrays(k=1, seed=1)[0], np.arange(10), np.zeros(10, int))
    b = FeatureDataset(_arrays(k=1, seed=2)[0], np.arange(7), np.ones(7, int))
    cat = BatchedConcat([a, b])
    idx = [12, 0, 16, 9, 10, 3]
    got = cat.__getitems__(idx)
    for (x, y), i in zip(got, idx):
        xi, yi = cat[i]
        assert torch.equal(x, xi) and int(y) == int(yi)
