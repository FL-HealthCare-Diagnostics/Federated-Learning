import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.common.metrics import binary_metrics  # noqa: E402
from src.common.task import Task  # noqa: E402


class LogReg(torch.nn.Module):
    def __init__(self, d=3):
        super().__init__()
        self.linear = torch.nn.Linear(d, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))


def make_toy_task(sizes=(40, 10), lr=0.1, num_updates=3, nrounds=2, batch_size=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    train, test = [], []
    for k, n in enumerate(sizes):
        X = torch.randn(n, 3, generator=g) + k
        y = (X.sum(1, keepdim=True) > k * 3).float()
        train.append(TensorDataset(X, y))
        test.append(TensorDataset(X[: max(2, n // 4)], y[: max(2, n // 4)]))
    hp = {"profile": "test", "_config_path": "tests",
          "federated": {"optimizer": "SGD", "learning_rate": lr, "batch_size": batch_size,
                        "num_updates": num_updates, "nrounds": nrounds},
          "pooled": {"optimizer": "SGD", "learning_rate": lr, "batch_size": batch_size, "epochs": 2}}
    return Task(name="toy", key="toy", client_names=[f"c{k}" for k in range(len(sizes))], train=train,
                train_eval=train, test=test, model_fn=lambda: LogReg(), loss_fn=lambda: torch.nn.BCELoss(),
                to_proba=lambda o: o.detach().numpy().ravel(), metric_fn=binary_metrics, hp=hp,
                meta={"model": "toy", "loss": "bce"})


@pytest.fixture
def toy_task():
    return make_toy_task()
