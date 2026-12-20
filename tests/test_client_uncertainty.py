import math

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from src.evaluation.client_uncertainty import (boot_balanced_accuracy, granularity, point_balanced_accuracy,
                                               stratified_indices)


def test_point_balanced_accuracy_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 60)
    pred = np.where(rng.random(60) < 0.6, y, rng.integers(0, 4, 60))
    mine = point_balanced_accuracy((pred == y)[None].astype(float), y)[0]
    assert math.isclose(mine, balanced_accuracy_score(y, pred))


def test_stratified_bootstrap_keeps_class_counts_and_single_case_class_is_fixed():
    y = np.array([0] * 9 + [1])
    strata = stratified_indices(y, 50, np.random.default_rng(1))
    assert strata[0].shape == (50, 9) and np.all(y[strata[0]] == 0)
    assert np.all(strata[1] == 9)  # the single positive is always drawn
    correct = np.array([[1] * 9 + [0]], float)
    b = boot_balanced_accuracy(correct, strata)
    assert b.shape == (1, 50) and np.allclose(b, 0.5)  # no variance although the score can jump by 0.5


def test_granularity():
    assert granularity(np.array([0] * 15 + [1])) == 0.5
    assert math.isclose(granularity(np.array([0] * 10 + [1] * 20 + [2] * 4)), 1 / 12)
