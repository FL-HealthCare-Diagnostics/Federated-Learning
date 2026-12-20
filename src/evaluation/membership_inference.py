"""Phase 10 (optional): loss-threshold membership-inference evaluation (Yeom et al., 2018).

What it tests: whether an attacker who can query a final model and compute per-sample
loss can tell training samples (members) from samples the model never trained on
(non-members), because models tend to fit their training samples more closely.
Members are each client's training samples. Non-members are the same client's test
samples, drawn from the same centre. The attack score is the negative per-sample
cross-entropy loss (BCE for heart). Attack AUC = 0.5 means the score does not
separate members from non-members, and AUC > 0.5 means some membership signal leaks.
For ISIC, members are scored on unaugmented images, while training used augmented
views of them.

What it does NOT show: an AUC near 0.5 does not prove privacy. Stronger attacks
(shadow models, attacks on per-round client updates, gradient inversion) are not
evaluated, and no differential-privacy guarantee is claimed for any method.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.common.config import ROOT, results_dir

from .evaluate import DATASET_NAMES, KEYS, primary_runs


@torch.no_grad()
def per_sample_loss(task, model, ds):
    model.eval()
    out = []
    for X, y in DataLoader(ds, batch_size=2048, shuffle=False):
        o = model(X)
        if o.shape[1] == 1:  # heart: sigmoid probability
            p = o.clamp(1e-7, 1 - 1e-7).ravel()
            yy = y.ravel()
            out.append(-(yy * torch.log(p) + (1 - yy) * torch.log(1 - p)))
        else:
            out.append(torch.nn.functional.cross_entropy(o, y.long(), reduction="none"))
    return torch.cat(out).numpy()


def run_mia(ds, cfg, profile, build, log=print):
    task = build(ds, cfg)
    prim, local, mu = primary_runs(ds, profile, cfg)
    rows = []
    for method, by_seed in prim.items():
        label = method if method != "FedProx" else f"FedProx(mu={mu:g})"
        for s, r in by_seed.items():
            model = task.model_fn()
            model.load_state_dict(torch.load(ROOT / r["checkpoint"]))
            all_l, all_m = [], []
            for k, c in enumerate(task.client_names):
                lm = per_sample_loss(task, model, task.train_eval[k])
                ln = per_sample_loss(task, model, task.test[k])
                lab = np.r_[np.ones(len(lm)), np.zeros(len(ln))]
                sc = -np.r_[lm, ln]
                rows.append({"dataset": DATASET_NAMES[ds], "method": label, "seed": s, "scope": c,
                             "n_members": len(lm), "n_non_members": len(ln),
                             "attack_auc": roc_auc_score(lab, sc),
                             "mean_loss_members": float(lm.mean()), "mean_loss_non_members": float(ln.mean())})
                all_l.append(sc)
                all_m.append(lab)
            sc, lab = np.concatenate(all_l), np.concatenate(all_m)
            rows.append({"dataset": DATASET_NAMES[ds], "method": label, "seed": s, "scope": "ALL clients",
                         "n_members": int(lab.sum()), "n_non_members": int((1 - lab).sum()),
                         "attack_auc": roc_auc_score(lab, sc),
                         "mean_loss_members": float(-sc[lab == 1].mean()),
                         "mean_loss_non_members": float(-sc[lab == 0].mean())})
    df = pd.DataFrame(rows)
    out = results_dir(KEYS[ds], profile)
    df.to_csv(out / "membership_inference.csv", index=False)
    summ = df[df.scope == "ALL clients"].groupby("method").attack_auc.agg(["mean", "std", "count"])
    summ.to_csv(out / "membership_inference_summary.csv")
    log(f"{DATASET_NAMES[ds]} membership-inference attack AUC:\n{summ.to_string()}")
