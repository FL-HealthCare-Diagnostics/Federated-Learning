"""FedAvg and FedProx on top of FLamby's tested strategy implementations.

We use `flamby.strategies.FedAvg` and `flamby.strategies.FedProx` unchanged and
drive them round by round, calling `perform_round()` ourselves, so that the
global model can be evaluated and logged after every communication round.
FLamby's `run()` only returns the final model.

What FLamby does in each round (see third_party/FLamby/flamby/strategies):
  1. Every client k starts from the current global weights w_t.
  2. Client k performs `num_updates` mini-batch steps of its own optimizer on
     its own DataLoader. The DataLoader iterator and optimizer state persist
     across rounds and stay on that client.
     FedAvg minimises L_k(w). FedProx minimises L_k(w) + mu/2 * ||w - w_t||^2.
  3. The server receives each client's update (w_k - w_t) and aggregates it with
     sample-count weights n_k / sum_j n_j. This is equivalent to
     w_{t+1} = sum_k n_k/n * w_k.
  4. Every client's model is set to w_{t+1}.
Raw data never leaves its client's DataLoader. Only parameter updates are
aggregated. This is a single-machine simulation of the protocol.
"""
import copy

import torch
from torch.utils.data import DataLoader

from flamby.strategies import FedAvg, FedProx

from .reproducibility import seeded_generator, set_seed
from .task import Task, evaluate, reseed_train, weighted_train_loss


def build_strategy(task: Task, strategy: str, seed: int, clients, mu: float = 0.0,
                   nrounds: int = None, init_model=None):
    hp = task.hp["federated"]
    set_seed(seed)
    reseed_train(task, seed)
    model = copy.deepcopy(init_model) if init_model is not None else task.model_fn()
    loaders = [DataLoader(task.train[k], batch_size=hp["batch_size"], shuffle=True,
                          generator=seeded_generator(seed * 1000 + k), num_workers=0)
               for k in clients]
    common = dict(training_dataloaders=loaders, model=model, loss=task.loss_fn(),
                  optimizer_class=getattr(torch.optim, hp["optimizer"]),
                  learning_rate=hp["learning_rate"], num_updates=hp["num_updates"],
                  nrounds=nrounds or hp["nrounds"], seed=seed)
    if strategy == "fedavg":
        return FedAvg(**common)
    if strategy == "fedprox":
        return FedProx(**common, mu=mu)
    raise ValueError(strategy)


def run_federated(task: Task, strategy: str, seed: int, mu: float = 0.0, clients=None,
                  eval_clients=None, nrounds: int = None, log_every: int = 1, init_model=None):
    """Run FedAvg/FedProx and return (global model, round-wise log rows).

    `clients` are the participating training clients (all of them by default; leave-one-client-out
    passes a subset). `eval_clients` are the clients whose evaluation sets are scored each round.
    """
    clients = list(range(task.n_clients)) if clients is None else list(clients)
    eval_clients = clients if eval_clients is None else list(eval_clients)
    nrounds = nrounds or task.hp["federated"]["nrounds"]
    strat = build_strategy(task, strategy, seed, clients, mu, nrounds, init_model)
    rows = []

    def log(r):
        g = strat.models_list[0].model
        train_loss, _ = weighted_train_loss(task, g, clients)
        per, pooled = evaluate(task, g, clients=eval_clients)
        bal = [m["balanced_accuracy"] for m in per.values()]
        rows.append({"round": r, "train_loss": train_loss,
                     f"{task.eval_split}_pooled_balanced_accuracy": pooled["balanced_accuracy"],
                     f"{task.eval_split}_pooled_roc_auc": pooled["roc_auc"],
                     f"{task.eval_split}_pooled_loss_mean_clients": sum(m["loss"] for m in per.values()) / len(per),
                     f"{task.eval_split}_client_mean_balanced_accuracy": sum(bal) / len(bal),
                     f"{task.eval_split}_client_worst_balanced_accuracy": min(bal),
                     **{f"{task.eval_split}_bacc_{c}": m["balanced_accuracy"] for c, m in per.items()}})
        if not torch.isfinite(torch.tensor(train_loss)):
            raise FloatingPointError(f"non-finite training loss at round {r}")

    log(0)  # the common initial model, before any communication
    for r in range(1, nrounds + 1):
        strat.perform_round()
        if r % log_every == 0 or r == nrounds:
            log(r)
    global_model = strat.models_list[0].model
    # Sanity check: after aggregation every client holds the same global model.
    ref = [p.detach() for p in global_model.parameters()]
    for m in strat.models_list[1:]:
        for a, b in zip(ref, m.model.parameters()):
            assert torch.equal(a, b.detach()), "client models diverged after aggregation"
    return global_model, rows
