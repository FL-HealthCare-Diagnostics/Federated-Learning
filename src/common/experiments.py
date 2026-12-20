"""Experiment protocols shared by both datasets (Phases 5-7).

Every run writes results/<dataset>/runs/<experiment_id>.json with its full
configuration, environment, timings, metrics and status. A run whose record is
'completed' is skipped, which makes all stages idempotent and resumable.

Protocol summary (details in docs/methodology.md):
- Baselines: pooled (centralized) training on all clients' training data, and
  local training on each client alone. Both use FLamby's pooled hyperparameters, and
  every model is evaluated on every client's test set (cross-client evaluation).
- mu range pilot (training data only): FedAvg is run on the validation-mode fit
  split. The squared drift ||w_k - w_t||^2 of each client's local model and the
  training loss L set the scale mu_ref = 2L / median drift, at which the proximal
  term equals the data loss. The grid spans powers of ten around that scale.
- mu selection: FedProx is run for every grid value on the fit split and scored on the
  held-out validation split. The selection metric is the mean client-wise validation
  balanced accuracy at the final round, averaged over selection seeds. Ties go to the
  smaller mu. Test data is never used.
- Final comparison: FedAvg and FedProx(mu*) with matched seeds, the same
  initial weights, the same data order and the same budget. Every client participates
  in every round.
- Leave-one-client-out (LOCO): for each held-out client h, FedAvg, FedProx and pooled
  training use only the other clients. mu is re-selected on the other clients'
  validation data, and the model is evaluated on h's test set. h's training data is
  used for neither training nor model selection.
"""
import copy
import json
import math
import traceback

import numpy as np
import pandas as pd
import torch

from flamby.strategies import FedAvg

from .config import CHECKPOINTS, write_json
from .federated import build_strategy, run_federated
from .reproducibility import ExperimentRecord
from .task import Task, evaluate, weighted_train_loss
from .training import train_centralized


def _runs_dir(out_dir):
    d = out_dir / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ckpt(task, exp_id, model, profile):
    d = CHECKPOINTS / ("" if profile == "full" else f"_{profile}") / task.key
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{exp_id}.pt"
    torch.save(model.state_dict(), p)
    return str(p.relative_to(CHECKPOINTS.parent))


def _hp_summary(task, kind, mu=None):
    hp = task.hp["pooled" if kind == "centralized" else "federated"]
    out = {k: hp[k] for k in ("optimizer", "learning_rate", "batch_size") if k in hp}
    if kind == "centralized":
        out["epochs"] = hp["epochs"]
    else:
        out.update(num_updates=hp["num_updates"], nrounds=hp["nrounds"],
                   participation=hp.get("participation"))
        if mu is not None:
            out["mu"] = mu
    return out


def _run(task, out_dir, exp_id, info, fn, log):
    runs = _runs_dir(out_dir)
    done = ExperimentRecord.completed(runs, exp_id)
    if done:
        return done
    rec = ExperimentRecord(runs, exp_id, {"dataset": task.name, "model": task.meta["model"],
                                          "loss": task.meta["loss"], "profile": task.hp["profile"],
                                          "config_file": task.hp["_config_path"],
                                          "eval_split": task.eval_split, **info}).start()
    import psutil
    vm = psutil.virtual_memory()
    log(f"[run] {exp_id} [RAM available {vm.available / 2**20:.0f} MB; process "
        f"{psutil.Process().memory_info().rss / 2**20:.0f} MB]")
    try:
        return rec.finish(**fn())
    except Exception as exc:
        rec.fail(f"{exc}\n{traceback.format_exc()}")
        raise


# ---------------------------------------------------------------- baselines
def run_baselines(task: Task, out_dir, seeds, log=print):
    rows = []
    profile = task.hp["profile"]
    settings = [("pooled", None)] + [(f"local_{n}", [k]) for k, n in enumerate(task.client_names)]
    for seed in seeds:
        for name, clients in settings:
            exp_id = f"{task.key}_{name}_s{seed}"

            def fn(clients=clients, exp_id=exp_id, seed=seed):
                model, hist, n_train = train_centralized(task, seed, clients)
                per, pooled = evaluate(task, model)
                return {"n_train_samples": n_train, "epoch_history": hist, "per_client": per,
                        "pooled": pooled, "checkpoint": _ckpt(task, exp_id, model, profile)}
            info = {"method": "pooled" if clients is None else "local", "seed": seed,
                    "train_clients": task.client_names if clients is None else [task.client_names[clients[0]]],
                    "hyperparameters": _hp_summary(task, "centralized")}
            r = _run(task, out_dir, exp_id, info, fn, log)
            for c, m in r["per_client"].items():
                rows.append({"setting": name, "method": r["method"], "train_clients": "+".join(r["train_clients"]),
                             "seed": seed, "eval_client": c,
                             "evaluation_type": ("pooled-model client-wise" if r["method"] == "pooled" else
                                                 "local (own client)" if c in r["train_clients"] else "cross-client"),
                             **{k: m.get(k) for k in ("n", "accuracy", "balanced_accuracy", "roc_auc", "f1", "macro_f1", "ece", "loss")},
                             "n_train_samples": r["n_train_samples"], "duration_seconds": r["duration_seconds"],
                             **{f"hp_{k}": v for k, v in r["hyperparameters"].items()}})
            p = r["pooled"]
            rows.append({"setting": name, "method": r["method"], "train_clients": "+".join(r["train_clients"]),
                         "seed": seed, "eval_client": "ALL (pooled test)", "evaluation_type": "pooled test set",
                         **{k: p.get(k) for k in ("n", "accuracy", "balanced_accuracy", "roc_auc", "f1", "macro_f1", "ece")},
                         "n_train_samples": r["n_train_samples"], "duration_seconds": r["duration_seconds"],
                         **{f"hp_{k}": v for k, v in r["hyperparameters"].items()}})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "baseline_results.csv", index=False)
    return df


# ---------------------------------------------------------------- mu range pilot
class _DriftFedAvg(FedAvg):
    """FLamby FedAvg that also records each client's squared local drift ||w_k - w_t||^2."""

    def _local_optimization(self, _model, dataloader_with_memory):
        before = [p.detach().clone() for p in _model.model.parameters()]
        super()._local_optimization(_model, dataloader_with_memory)
        d = sum(float(((p.detach() - b) ** 2).sum()) for p, b in zip(_model.model.parameters(), before))
        self.drifts.append(d)


def mu_range_pilot(val_task: Task, out_dir, seed=0, log=print):
    path = out_dir / "mu_range_pilot.json"
    if path.exists():
        return json.loads(path.read_text())
    hp = val_task.hp["federated"]
    strat = build_strategy(val_task, "fedavg", seed, list(range(val_task.n_clients)))
    strat.__class__ = _DriftFedAvg
    strat.drifts = []
    losses = []
    for _ in range(hp["nrounds"]):
        strat.perform_round()
        losses.append(weighted_train_loss(val_task, strat.models_list[0].model)[0])
    D = float(np.median(strat.drifts))
    L = float(np.median(losses))
    mu_ref = 2 * L / D
    lr = hp["learning_rate"]
    # stability cap: with SGD the proximal gradient step is lr*mu*(w - w_t); lr*mu > 1 overshoots w_t
    # (and diverges for lr*mu >= 2), so only mu <= 1/lr is searched
    cap = math.floor(math.log10(1.0 / lr) + 1e-9)
    hi = min(math.ceil(math.log10(mu_ref)) + 1, cap)
    lo = min(math.floor(math.log10(mu_ref)) - 2, hi - 3)  # at least four values
    grid = [float(f"{10.0 ** e:.0e}") for e in range(lo, hi + 1)]
    res = {"description": "Training-data-only pilot that sets the FedProx mu search range. FedAvg was run on the "
                          "fit split (validation held out). mu_ref = 2*L/D is the mu at which the proximal "
                          "term mu/2*||w-w_t||^2 equals the training loss for a typical end-of-round drift. "
                          "The grid spans powers of ten from 10^(floor(log10 mu_ref)-2) to 10^(ceil(log10 mu_ref)+1), "
                          "so the proximal term ranges from negligible (about 1%) to dominant (about 10x), capped at mu <= 1/lr "
                          "for SGD stability (lr*mu > 1 makes the proximal step overshoot the global model).",
           "seed": seed, "median_squared_drift_D": D, "median_train_loss_L": L,
           "drift_per_client_round": strat.drifts, "train_loss_per_round": losses,
           "mu_ref": mu_ref, "learning_rate": lr, "mu_stability_cap": 10.0 ** cap, "mu_grid": grid}
    write_json(path, res)
    log(f"mu pilot: D={D:.4g} L={L:.4g} mu_ref={mu_ref:.4g} grid={grid}")
    return res


# ---------------------------------------------------------------- mu selection
def select_mu(val_task: Task, out_dir, grid, seeds, train_clients=None, tag="", log=print):
    """Validation-based selection. Returns (best_mu, table)."""
    clients = list(range(val_task.n_clients)) if train_clients is None else list(train_clients)
    metric = f"val_client_mean_balanced_accuracy"
    rows = []
    for strategy, mus in (("fedavg", [None]), ("fedprox", grid)):
        for mu in mus:
            for seed in seeds:
                name = "fedavg" if mu is None else f"fedprox_mu{mu:g}"
                exp_id = f"{val_task.key}_val{tag}_{name}_s{seed}"

                def fn(strategy=strategy, mu=mu, seed=seed):
                    model, log_rows = run_federated(val_task, strategy, seed, mu or 0.0, clients=clients)
                    per, pooled = evaluate(val_task, model, clients=clients)
                    return {"round_log": log_rows, "per_client": per, "pooled": pooled}
                info = {"method": strategy, "mu": mu, "seed": seed, "purpose": "mu selection (validation only)",
                        "train_clients": [val_task.client_names[k] for k in clients],
                        "hyperparameters": _hp_summary(val_task, "federated", mu)}
                r = _run(val_task, out_dir, exp_id, info, fn, log)
                last = r["round_log"][-1]
                rows.append({"strategy": strategy, "mu": mu, "seed": seed, "selection_tag": tag or "all_clients",
                             metric: last[metric],
                             "val_client_worst_balanced_accuracy": last["val_client_worst_balanced_accuracy"],
                             "val_pooled_balanced_accuracy": last["val_pooled_balanced_accuracy"],
                             "val_pooled_roc_auc": last["val_pooled_roc_auc"]})
    df = pd.DataFrame(rows)
    prox = df[df.strategy == "fedprox"].groupby("mu")[metric].mean()
    best = float(prox[prox == prox.max()].index.min())  # ties: smaller mu
    return best, df


# ---------------------------------------------------------------- final FL comparison
def run_fl_comparison(task: Task, out_dir, mu_star, seeds, log=print, nrounds=None, tag=""):
    """tag='' is the primary comparison; tag='_extended' is the secondary longer-training analysis."""
    profile = task.hp["profile"]
    for strategy, mu in (("fedavg", None), ("fedprox", mu_star)):
        all_rows = []
        for seed in seeds:
            exp_id = (f"{task.key}_{strategy}" + (f"_mu{mu:g}" if mu is not None else "")
                      + (f"_R{nrounds}" if nrounds else "") + f"_s{seed}")

            def fn(strategy=strategy, mu=mu, seed=seed, exp_id=exp_id):
                model, rows = run_federated(task, strategy, seed, mu or 0.0, nrounds=nrounds)
                per, pooled = evaluate(task, model)
                return {"round_log": rows, "per_client": per, "pooled": pooled,
                        "n_parameters": int(sum(p.numel() for p in model.parameters())),
                        "checkpoint": _ckpt(task, exp_id, model, profile)}
            hps = _hp_summary(task, "federated", mu)
            if nrounds:
                hps["nrounds"] = nrounds
            info = {"method": strategy, "mu": mu, "seed": seed, "train_clients": task.client_names,
                    "analysis": "secondary: extended rounds" if tag else "primary comparison",
                    "n_train_per_client": {n: task.n_train(k) for k, n in enumerate(task.client_names)},
                    "hyperparameters": hps}
            r = _run(task, out_dir, exp_id, info, fn, log)
            for row in r["round_log"]:
                all_rows.append({"dataset": task.name, "strategy": strategy, "seed": seed,
                                 "mu": mu if mu is not None else "", **row})
        pd.DataFrame(all_rows).to_csv(out_dir / f"{strategy}{tag}_log.csv", index=False)


# ---------------------------------------------------------------- leave-one-client-out
def run_loco(task: Task, val_task: Task, out_dir, grid, sel_seeds, seeds, log=print):
    rows, sel_rows = [], []
    for h, hname in enumerate(task.client_names):
        others = [k for k in range(task.n_clients) if k != h]
        mu_h, sel = select_mu(val_task, out_dir, grid, sel_seeds, train_clients=others,
                              tag=f"-loco-{hname}", log=log)
        sel["held_out"] = hname
        sel_rows.append(sel)
        for seed in seeds:
            for method, mu in (("fedavg", None), ("fedprox", mu_h), ("pooled", None)):
                exp_id = f"{task.key}_loco-{method}_hold-{hname}_s{seed}"

                def fn(method=method, mu=mu, seed=seed):
                    if method == "pooled":
                        model, _, _ = train_centralized(task, seed, clients=others)
                    else:
                        model, _ = run_federated(task, method, seed, mu or 0.0, clients=others,
                                                 eval_clients=others)
                    per, _ = evaluate(task, model, clients=[h])
                    return {"held_out_metrics": per[hname]}
                info = {"method": method, "mu": mu, "seed": seed, "held_out_client": hname,
                        "train_clients": [task.client_names[k] for k in others],
                        "purpose": "unseen-client generalisation (leave-one-client-out)",
                        "hyperparameters": _hp_summary(task, "centralized" if method == "pooled" else "federated", mu)}
                r = _run(task, out_dir, exp_id, info, fn, log)
                m = r["held_out_metrics"]
                rows.append({"held_out_client": hname, "method": method, "mu": mu, "seed": seed,
                             **{k: m.get(k) for k in ("n", "n_classes_present", "accuracy", "balanced_accuracy",
                                                      "roc_auc", "macro_f1", "ece")}})
    pd.concat(sel_rows).to_csv(out_dir / "loco_mu_selection.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "loco_results.csv", index=False)
    return df


# ---------------------------------------------------------------- post-hoc mu sensitivity
def run_mu_sensitivity(task: Task, out_dir, grid, seeds, log=print):
    """POST-HOC, DESCRIPTIVE ONLY: FedProx at every grid mu, evaluated on the test set.

    Added after the validation-selected mu turned out to be negligible, to describe how the
    proximal strength affects client-wise performance. It is never used to choose mu, and it is
    labelled post hoc in every output.
    """
    from .metrics import client_summary
    rows = []
    for mu in [0.0] + list(grid):
        strategy = "fedavg" if mu == 0.0 else "fedprox"
        for seed in seeds:
            exp_id = f"{task.key}_sens_{strategy}" + (f"_mu{mu:g}" if mu else "") + f"_s{seed}"

            def fn(strategy=strategy, mu=mu, seed=seed):
                model, _ = run_federated(task, strategy, seed, mu, log_every=10 ** 6)
                per, pooled = evaluate(task, model)
                return {"per_client": per, "pooled": pooled}
            info = {"method": strategy, "mu": mu, "seed": seed,
                    "purpose": "post-hoc descriptive mu sensitivity on test (not used for selection)",
                    "hyperparameters": _hp_summary(task, "federated", mu)}
            r = _run(task, out_dir, exp_id, info, fn, log)
            cs = client_summary(r["per_client"], ("balanced_accuracy", "roc_auc"))
            rows.append({"mu": mu, "seed": seed, "pooled_balanced_accuracy": r["pooled"]["balanced_accuracy"],
                         "pooled_roc_auc": r["pooled"]["roc_auc"], "pooled_macro_f1": r["pooled"]["macro_f1"],
                         "client_mean_balanced_accuracy": cs["balanced_accuracy"]["mean"],
                         "client_std_balanced_accuracy": cs["balanced_accuracy"]["std"],
                         "worst_client_balanced_accuracy": cs["balanced_accuracy"]["worst"],
                         "worst_client": cs["balanced_accuracy"]["worst_client"],
                         **{f"bacc_{c}": m["balanced_accuracy"] for c, m in r["per_client"].items()}})
    df = pd.DataFrame(rows)
    df.insert(0, "label", "POST-HOC descriptive test-set sensitivity; mu was selected on validation only")
    df.to_csv(out_dir / "mu_sensitivity_posthoc_test.csv", index=False)
    return df
