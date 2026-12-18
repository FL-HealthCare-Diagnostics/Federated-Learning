"""Centralized (pooled) and local single-client training.

Mirrors FLamby's `train_single_centric` (flamby/benchmarks/benchmark_utils.py):
the optimizer class and learning rate are the dataset's pooled defaults (Adam),
it trains for NUM_EPOCHS_POOLED epochs over a shuffled DataLoader, and local
models use the same number of epochs on their own client data.
"""
import copy

import numpy as np
import torch
from torch.utils.data import DataLoader

from .reproducibility import seeded_generator, set_seed
from .task import Task, pooled_train, reseed_train


def train_centralized(task: Task, seed: int, clients=None, epochs=None, init_model=None):
    """Train one model on the union of `clients` training sets.

    clients=None trains on all clients (the pooled baseline). A single-element
    list trains a local model.
    """
    hp = task.hp["pooled"]
    set_seed(seed)
    reseed_train(task, seed)
    model = copy.deepcopy(init_model) if init_model is not None else task.model_fn()
    ds = pooled_train(task, clients)
    dl = DataLoader(ds, batch_size=hp["batch_size"], shuffle=True,
                    generator=seeded_generator(seed), num_workers=0)
    opt = getattr(torch.optim, hp["optimizer"])(model.parameters(), lr=hp["learning_rate"])
    loss_fn = task.loss_fn()
    epochs = hp["epochs"] if epochs is None else epochs
    history = []
    model.train()
    for ep in range(epochs):
        losses = []
        for X, y in dl:
            opt.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append({"epoch": ep + 1, "train_batch_loss_mean": float(np.mean(losses))})
        if not np.isfinite(history[-1]["train_batch_loss_mean"]):
            raise FloatingPointError(f"non-finite training loss at epoch {ep + 1}")
    return model, history, len(ds)
