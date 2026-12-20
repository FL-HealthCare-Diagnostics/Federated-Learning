"""A `Task` bundles everything that differs between the two datasets, so that
baselines and federated training share one implementation (no duplicated
training loops between heart disease and ISIC2019).
"""
from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset


@dataclass
class Task:
    name: str                       # "Fed-HeartDisease" / "Fed-ISIC2019"
    key: str                        # "heart_disease" / "isic2019"
    client_names: List[str]
    train: List[Dataset]            # per-client training data (augmented for ISIC)
    train_eval: List[Dataset]       # same samples, no augmentation (loss / MIA)
    test: List[Dataset]             # per-client evaluation data (test, or validation)
    model_fn: Callable[[], torch.nn.Module]
    loss_fn: Callable[[], torch.nn.Module]
    to_proba: Callable[[torch.Tensor], np.ndarray]
    metric_fn: Callable[[np.ndarray, np.ndarray], dict]
    hp: dict                        # hyperparameters from the config file
    eval_split: str = "test"        # "test" or "validation"
    meta: dict = field(default_factory=dict)

    @property
    def n_clients(self):
        return len(self.client_names)

    def n_train(self, k):
        return len(self.train[k])


def reseed_train(task: "Task", seed: int):
    """Reset per-dataset randomness (ISIC augmented-view sampling) for a new run."""
    for d in task.train:
        if hasattr(d, "reseed"):
            d.reseed(seed)


@torch.no_grad()
def predict(task: Task, model: torch.nn.Module, ds: Dataset, batch_size: int = 1024):
    """Returns (labels, probabilities, mean loss) for a dataset."""
    model.eval()
    loss_fn = task.loss_fn()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    for X, y in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
        out = model(X)
        loss_sum += float(loss_fn(out, y)) * len(y)
        n += len(y)
        ys.append(y.numpy())
        ps.append(task.to_proba(out))
    model.train()
    return np.concatenate(ys).ravel(), np.concatenate(ps), loss_sum / max(n, 1)


def evaluate(task: Task, model, datasets=None, clients=None):
    """Per-client metrics plus metrics on the pooled (concatenated) data."""
    datasets = task.test if datasets is None else datasets
    clients = range(task.n_clients) if clients is None else clients
    per_client, ys, ps = {}, [], []
    for k in clients:
        y, p, loss = predict(task, model, datasets[k])
        m = task.metric_fn(y, p)
        m["loss"] = loss
        per_client[task.client_names[k]] = m
        ys.append(y)
        ps.append(p)
    pooled = task.metric_fn(np.concatenate(ys), np.concatenate(ps))
    return per_client, pooled


def weighted_train_loss(task: Task, model, clients=None):
    """Global-model training loss: client losses on unaugmented training data,
    averaged with sample-count weights (the FedAvg objective)."""
    clients = range(task.n_clients) if clients is None else clients
    tot, n = 0.0, 0
    per = {}
    for k in clients:
        _, _, loss = predict(task, model, task.train_eval[k])
        per[task.client_names[k]] = loss
        tot += loss * len(task.train_eval[k])
        n += len(task.train_eval[k])
    return tot / n, per


class BatchedConcat(ConcatDataset):
    """ConcatDataset that keeps the members' batched __getitems__ (same samples, same order)."""

    def __getitems__(self, idx):
        import bisect
        out = [None] * len(idx)
        groups = {}
        for pos, i in enumerate(idx):
            d = bisect.bisect_right(self.cumulative_sizes, i)
            local = i - (self.cumulative_sizes[d - 1] if d else 0)
            groups.setdefault(d, []).append((pos, local))
        for d, items in groups.items():
            ds = self.datasets[d]
            locs = [l for _, l in items]
            got = ds.__getitems__(locs) if hasattr(ds, "__getitems__") else [ds[l] for l in locs]
            for (pos, _), sample in zip(items, got):
                out[pos] = sample
        return out


def pooled_train(task: Task, clients=None) -> Dataset:
    clients = range(task.n_clients) if clients is None else clients
    return BatchedConcat([task.train[k] for k in clients])
