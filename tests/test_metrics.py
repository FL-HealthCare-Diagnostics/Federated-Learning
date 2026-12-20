import math

import numpy as np

from src.common.divergence import jsd, mmd2_unbiased, standardized_mean_difference
from src.common.metrics import binary_metrics, client_summary, expected_calibration_error, multiclass_metrics


def test_jsd_bounds_and_zero_probabilities():
    assert jsd([5, 5], [1, 1]) == 0.0
    assert math.isclose(jsd([1, 0], [0, 1]), 1.0)  # disjoint supports, log base 2
    v = jsd([10, 0, 3], [2, 5, 7])  # zero probability handled
    assert 0 < v < 1 and np.isfinite(v)
    assert math.isclose(jsd([1, 2, 3], [3, 2, 1]), jsd([3, 2, 1], [1, 2, 3]))  # symmetric


def test_ece_perfect_and_worst():
    assert expected_calibration_error(np.ones(10), np.ones(10)) == 0.0
    assert math.isclose(expected_calibration_error(np.ones(10), np.zeros(10)), 1.0)


def test_binary_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = binary_metrics(y, p)
    assert m["accuracy"] == 0.5 and m["roc_auc"] == 0.75
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]


def test_binary_auc_undefined_single_class():
    m = binary_metrics(np.ones(5), np.full(5, 0.7))
    assert np.isnan(m["roc_auc"]) and m["n_classes_present"] == 1
    assert m["balanced_accuracy"] == 1.0  # reduces to recall of the present class


def test_multiclass_auc_over_present_classes():
    y = np.array([0, 0, 1, 1])
    prob = np.array([[.8, .1, .1], [.6, .3, .1], [.2, .7, .1], [.3, .6, .1]])
    m = multiclass_metrics(y, prob, 3)
    assert m["auc_n_classes"] == 2 and m["roc_auc"] == 1.0
    assert m["accuracy"] == 1.0 and m["per_class"]["2"]["support"] == 0


def test_client_summary_identifies_worst():
    s = client_summary({"a": {"balanced_accuracy": 0.9, "roc_auc": float("nan")},
                        "b": {"balanced_accuracy": 0.6, "roc_auc": 0.7}}, keys=("balanced_accuracy", "roc_auc"))
    assert s["balanced_accuracy"]["worst_client"] == "b" and s["roc_auc"]["n_clients"] == 1


def test_smd_and_mmd():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    assert np.allclose(standardized_mean_difference(X, X), 0)
    same = mmd2_unbiased(X[:250], X[250:], 1.0)
    shifted = mmd2_unbiased(X[:250], X[250:] + 2, 1.0)
    assert abs(same) < 0.02 < shifted
