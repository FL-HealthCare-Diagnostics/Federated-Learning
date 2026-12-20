"""ISIC lesion-disjoint sensitivity analysis (evaluation only).

The official FLamby split puts 3,066 test images in the same lesion as at least one training
image (2,302 shared lesion IDs). That is possible evaluation leakage: images of the same lesion
look alike. The official-split results stay the primary results. Here, as a sensitivity analysis,
the same trained models (same checkpoints, no retraining) are re-scored on the lesion-disjoint
test subset: test images whose lesion_id appears in no training image. A large drop would point
to leakage inflating the official scores.

Caveats: the subset changes the test population, including class mix and centres. The model is
also unchanged, so the analysis measures leakage in evaluation, not what a lesion-disjoint
training split would achieve. Retraining on a lesion-disjoint split was not done, because it
would no longer be the official benchmark partition.
"""
import json

import numpy as np
import pandas as pd
import torch

from src.common.config import ROOT, results_dir, write_json
from src.common.metrics import client_summary

from .evaluate import local_own_client, primary_runs


def run_lesion_sensitivity(ds, cfg, profile, build, log=print):
    if ds != "isic":
        log("lesion sensitivity applies to ISIC only (heart has no lesion IDs)")
        return
    from src.isic2019.data_loader import FeatureDataset, lesion_ids
    from src.isic2019.feature_extraction import FEAT_DIR
    task = build(ds, cfg)
    tr = pd.read_csv(FEAT_DIR / "train_index.csv")
    te = pd.read_csv(FEAT_DIR / "test_index.csv")
    tr_l, te_l = lesion_ids(tr.image.values), lesion_ids(te.image.values)
    disjoint = ~np.isin(te_l, list(set(tr_l)))
    test_arr = np.load(FEAT_DIR / "test.npy", mmap_mode="r")
    subsets = []
    for k in range(6):
        rows = np.where((te.center.values == k) & disjoint)[0]
        subsets.append(FeatureDataset(test_arr, rows, te.target.values[rows]))
    info = {"n_test_full": int(len(te)), "n_test_lesion_disjoint": int(disjoint.sum()),
            "n_excluded": int((~disjoint).sum()),
            "per_client_full": te.center.value_counts().sort_index().tolist(),
            "per_client_lesion_disjoint": [len(s) for s in subsets],
            "class_counts_full": np.bincount(te.target, minlength=8).tolist(),
            "class_counts_lesion_disjoint": np.bincount(te.target.values[disjoint], minlength=8).tolist()}
    prim, local, mu = primary_runs(ds, profile, cfg)
    rows = []
    for method, by_seed in prim.items():
        label = method if method != "FedProx" else f"FedProx(mu={mu:g})"
        for s, r in by_seed.items():
            model = task.model_fn()
            model.load_state_dict(torch.load(ROOT / r["checkpoint"]))
            from src.common.task import evaluate
            per, pooled = evaluate(task, model, datasets=subsets)
            cs = client_summary(per, ("balanced_accuracy",))
            fcs = client_summary(r["per_client"], ("balanced_accuracy",))
            rows.append({"method": label, "seed": s,
                         "full_pooled_balanced_accuracy": r["pooled"]["balanced_accuracy"],
                         "disjoint_pooled_balanced_accuracy": pooled["balanced_accuracy"],
                         "full_pooled_macro_f1": r["pooled"]["macro_f1"], "disjoint_pooled_macro_f1": pooled["macro_f1"],
                         "full_pooled_roc_auc": r["pooled"]["roc_auc"], "disjoint_pooled_roc_auc": pooled["roc_auc"],
                         "full_worst_client_balanced_accuracy": fcs["balanced_accuracy"]["worst"],
                         "disjoint_worst_client_balanced_accuracy": cs["balanced_accuracy"]["worst"],
                         "disjoint_worst_client": cs["balanced_accuracy"]["worst_client"],
                         **{f"disjoint_bacc_{c}": m["balanced_accuracy"] for c, m in per.items()}})
    df = pd.DataFrame(rows)
    out = results_dir("isic2019", profile)
    df.to_csv(out / "lesion_disjoint_sensitivity.csv", index=False)
    summ = df.drop(columns=["seed", "disjoint_worst_client"]).groupby("method").agg(["mean", "std"])
    write_json(out / "lesion_disjoint_sensitivity.json", {"subset": info, "description": __doc__,
               "summary_mean": {m: {k: float(v) for k, v in row.items()} for m, row in
                                df.drop(columns=["seed", "disjoint_worst_client"]).groupby("method").mean().iterrows()}})
    log(f"lesion-disjoint subset: {info['n_test_lesion_disjoint']}/{info['n_test_full']} test images\n"
        + df.groupby("method")[["full_pooled_balanced_accuracy", "disjoint_pooled_balanced_accuracy"]].mean().to_string())
