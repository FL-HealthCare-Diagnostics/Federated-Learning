import math

import numpy as np
import pandas as pd

from src.evaluation.heterogeneity_association import pairwise_jsd, spearman_exact


def test_pairwise_jsd_symmetric_zero_diagonal_and_known_value():
    counts = pd.DataFrame({"a": [10, 0, 5], "b": [0, 10, 5]}, index=["x", "y", "z"])
    M = pairwise_jsd(counts)
    assert np.allclose(M.values, M.values.T) and np.allclose(np.diag(M.values), 0)
    assert math.isclose(M.loc["x", "y"], 1.0)  # disjoint label supports
    assert 0 < M.loc["x", "z"] < 1


def test_spearman_exact_perfect_and_min_p():
    rho, p, n = spearman_exact([1, 2, 3, 4], [10, 20, 30, 40])
    assert rho == 1.0 and n == 4 and math.isclose(p, 2 / 24)
    rho, p, _ = spearman_exact([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1])
    assert rho == -1.0 and math.isclose(p, 2 / 720)


def test_spearman_exact_constant_outcome_is_undefined():
    rho, p, n = spearman_exact([1, 2, 3, 4], [0.5, 0.5, 0.5, 0.5])
    assert np.isnan(rho) and np.isnan(p) and n == 4
