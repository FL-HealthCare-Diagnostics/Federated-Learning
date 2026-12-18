"""FedAvg aggregation, FedProx proximal term, matched-seed and determinism checks."""
import copy

import torch
from torch.utils.data import DataLoader

from flamby.strategies.utils import compute_model_diff_squared_norm
from src.common.federated import build_strategy, run_federated
from tests.conftest import make_toy_task


def _params(m):
    return [p.detach().clone() for p in m.parameters()]


def test_fedavg_is_sample_weighted_average_of_local_models():
    task = make_toy_task(sizes=(40, 10), num_updates=3, nrounds=1)
    strat = build_strategy(task, "fedavg", seed=0, clients=[0, 1])
    w0 = _params(strat.models_list[0].model)
    # Reproduce each client's local training independently: same init, same data order, same optimizer
    local = []
    for k in (0, 1):
        m = copy.deepcopy(strat.models_list[k].model)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        dl = DataLoader(task.train[k], batch_size=5, shuffle=True,
                        generator=torch.Generator().manual_seed(0 * 1000 + k))
        it = iter(dl)
        for _ in range(3):
            try:
                X, y = next(it)
            except StopIteration:  # FLamby's DataLoaderWithMemory restarts the iterator
                it = iter(dl)
                X, y = next(it)
            loss = torch.nn.BCELoss()(m(X), y)
            loss.backward()
            opt.step()
            opt.zero_grad()
        local.append(_params(m))
    strat.perform_round()
    got = _params(strat.models_list[0].model)
    for i in range(len(w0)):
        expected = (40 * local[0][i] + 10 * local[1][i]) / 50
        assert torch.allclose(got[i], expected, atol=1e-6)
    # all clients hold the aggregated model
    for a, b in zip(got, _params(strat.models_list[1].model)):
        assert torch.equal(a, b)


def test_fedprox_mu_zero_equals_fedavg_exactly():
    task = make_toy_task()
    m1, r1 = run_federated(task, "fedavg", seed=3)
    m2, r2 = run_federated(task, "fedprox", seed=3, mu=0.0)
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(a, b)
    assert [r["train_loss"] for r in r1] == [r["train_loss"] for r in r2]


def test_fedprox_positive_mu_changes_training_and_limits_drift():
    task = make_toy_task(num_updates=10, nrounds=1, lr=0.5)
    m_avg, _ = run_federated(task, "fedavg", seed=1)
    m_prox, _ = run_federated(task, "fedprox", seed=1, mu=1.0)
    strat = build_strategy(task, "fedavg", seed=1, clients=[0, 1])
    w0 = _params(strat.models_list[0].model)
    d_avg = sum(((a - b) ** 2).sum() for a, b in zip(_params(m_avg), w0))
    d_prox = sum(((a - b) ** 2).sum() for a, b in zip(_params(m_prox), w0))
    assert not all(torch.equal(a, b) for a, b in zip(m_avg.parameters(), m_prox.parameters()))
    assert d_prox < d_avg  # the proximal term pulls local models towards the global model


def test_flamby_proximal_norm_matches_definition():
    a, b = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    manual = sum(((p - q) ** 2).sum() for p, q in zip(a.parameters(), b.parameters()))
    assert torch.allclose(compute_model_diff_squared_norm(a, b), manual)


def test_matched_seed_gives_identical_initial_weights_and_is_deterministic():
    task = make_toy_task()
    s1 = build_strategy(task, "fedavg", seed=7, clients=[0, 1])
    s2 = build_strategy(task, "fedprox", seed=7, clients=[0, 1], mu=0.1)
    for a, b in zip(s1.models_list[0].model.parameters(), s2.models_list[0].model.parameters()):
        assert torch.equal(a, b)
    m1, _ = run_federated(task, "fedprox", seed=5, mu=0.1)
    m2, _ = run_federated(task, "fedprox", seed=5, mu=0.1)
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(a, b)


def test_round_log_contains_initial_and_all_rounds():
    task = make_toy_task(nrounds=3)
    _, rows = run_federated(task, "fedavg", seed=0)
    assert [r["round"] for r in rows] == [0, 1, 2, 3]
    assert all(torch.isfinite(torch.tensor(r["train_loss"])) for r in rows)
