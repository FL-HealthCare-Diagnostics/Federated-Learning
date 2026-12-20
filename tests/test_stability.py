import math

import numpy as np
import pandas as pd

from src.evaluation.stability import client_trajectory_metrics, holm, seed_metrics, tail_rounds


def test_tail_window_is_second_half():
    assert tail_rounds(15).tolist() == list(range(8, 16))
    assert tail_rounds(9).tolist() == [5, 6, 7, 8, 9]
    assert tail_rounds(100)[0] == 51 and tail_rounds(100)[-1] == 100


def test_constant_trajectory_is_perfectly_stable():
    m = client_trajectory_metrics([0.5] + [0.7] * 10)
    assert m["tail_sd"] == 0 and m["tail_mean_abs_change"] == 0 and m["tail_range"] == 0
    assert m["frac_rounds_decreasing"] == 0 and m["peak_minus_final"] == 0


def test_known_values():
    b = [0.0, 0.2, 0.6, 0.4, 0.8, 0.6]  # R = 5, tail rounds 3..5 -> [0.4, 0.8, 0.6]
    m = client_trajectory_metrics(b)
    assert math.isclose(m["tail_sd"], np.std([0.4, 0.8, 0.6], ddof=1))
    assert math.isclose(m["tail_mean_abs_change"], (0.4 + 0.2) / 2)
    assert math.isclose(m["tail_range"], 0.4)
    assert math.isclose(m["frac_rounds_decreasing"], 2 / 5)
    assert math.isclose(m["peak_minus_final"], 0.2)


def test_seed_metrics_worst_client_switches_and_cross_client_sd():
    B = pd.DataFrame({"a": [0.5, 0.2, 0.6, 0.3, 0.7], "b": [0.5, 0.4, 0.4, 0.5, 0.5]})  # R = 4
    _, s = seed_metrics(B)
    # worst per round 1..4: a, b, a, b -> 3 switches
    assert s["worst_client_switches"] == 3 and s["final_worst_client"] == "b"
    tail = [3, 4]
    assert math.isclose(s["xclient_sd_tail_mean"], np.mean([B.loc[r].std(ddof=0) for r in tail]))
    assert math.isclose(s["worst_client_tail_mean"], np.mean([0.3, 0.5]))


def test_holm():
    adj = holm([0.01, 0.04, np.nan, 0.03])
    assert math.isclose(adj[0], 0.03) and math.isclose(adj[3], 0.06) and math.isclose(adj[1], 0.06)
    assert np.isnan(adj[2])
