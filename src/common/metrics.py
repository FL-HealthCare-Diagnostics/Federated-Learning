"""Evaluation metrics for binary (heart) and multiclass (ISIC) classification.

Conventions (documented in docs/methodology.md):
- Undefined metrics are NaN, never 0. ROC-AUC is undefined when a test set has
  a single class. Balanced accuracy for a single-class test set reduces to the
  recall of that class (sklearn behaviour) and is flagged by `n_classes_present`.
- Precision with no predicted positives uses zero_division=0 (sklearn), and the
  affected classes are counted in `n_zero_division_classes`.
- Multiclass ROC-AUC: one-vs-rest, macro average over the classes that have
  both positive and negative samples in the evaluated set. The number of classes
  averaged is reported as `auc_n_classes`.
- ECE: expected calibration error with 15 equal-width bins over the confidence
  of the predicted class (binary: max(p, 1-p)).
"""
import warnings

import numpy as np
from sklearn import metrics as skm

ECE_BINS = 15


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray,
                               n_bins: int = ECE_BINS) -> float:
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if confidence.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin i holds (edges[i], edges[i+1]]; confidence 0 falls into the first bin
    idx = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - confidence[m].mean())
    return float(ece)


def binary_metrics(y_true, p_pos, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(p_pos, dtype=float).ravel()
    pred = (p > threshold).astype(int)  # same rule as FLamby's heart metric
    n_cls = len(np.unique(y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {
            "n": int(y.size),
            "n_classes_present": n_cls,
            "accuracy": skm.accuracy_score(y, pred),
            "balanced_accuracy": skm.balanced_accuracy_score(y, pred),
            "precision": skm.precision_score(y, pred, zero_division=0),
            "recall": skm.recall_score(y, pred, zero_division=0),
            "f1": skm.f1_score(y, pred, zero_division=0),
            "macro_f1": skm.f1_score(y, pred, average="macro", zero_division=0),
            "roc_auc": skm.roc_auc_score(y, p) if n_cls == 2 else float("nan"),
            "ece": expected_calibration_error(np.maximum(p, 1 - p), pred == y),
        }
    tn, fp, fn, tp = skm.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]})
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def multiclass_auc_ovr(y: np.ndarray, prob: np.ndarray):
    aucs = {}
    for c in range(prob.shape[1]):
        pos = y == c
        if 0 < pos.sum() < y.size:
            aucs[c] = skm.roc_auc_score(pos.astype(int), prob[:, c])
    return (float(np.mean(list(aucs.values()))) if aucs else float("nan")), aucs


def multiclass_metrics(y_true, prob, n_classes: int, class_names=None) -> dict:
    y = np.asarray(y_true).astype(int).ravel()
    prob = np.asarray(prob, dtype=float)
    pred = prob.argmax(1)
    labels = list(range(n_classes))
    present = np.unique(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auc, per_class_auc = multiclass_auc_ovr(y, prob)
        p, r, f, s = skm.precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
        predicted = np.bincount(pred, minlength=n_classes)
        # macro metrics are averaged over classes present in y_true (support > 0)
        mask = s > 0
        out = {
            "n": int(y.size),
            "n_classes_present": int(len(present)),
            "accuracy": skm.accuracy_score(y, pred),
            "balanced_accuracy": skm.balanced_accuracy_score(y, pred),
            "macro_precision": float(p[mask].mean()),
            "macro_recall": float(r[mask].mean()),
            "macro_f1": float(f[mask].mean()),
            "n_zero_division_classes": int(((predicted == 0) & mask).sum()),
            "roc_auc": auc,
            "auc_n_classes": len(per_class_auc),
            "ece": expected_calibration_error(prob.max(1), pred == y),
        }
    names = class_names or [str(c) for c in labels]
    out["per_class"] = {names[c]: {"precision": float(p[c]), "recall": float(r[c]),
                                   "f1": float(f[c]), "support": int(s[c]),
                                   "auc": float(per_class_auc.get(c, float("nan")))}
                        for c in labels}
    out["confusion_matrix"] = skm.confusion_matrix(y, pred, labels=labels).tolist()
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


SCALAR_KEYS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "macro_precision",
               "macro_recall", "macro_f1", "roc_auc", "ece"]


def client_summary(per_client: dict, keys=("balanced_accuracy", "roc_auc", "macro_f1", "accuracy")) -> dict:
    """Mean, std (ddof=0, across clients), worst and best client for each metric.

    NaN client values (e.g. AUC for a single-class client) are excluded, and the
    number of clients used is reported per metric.
    """
    out = {}
    for k in keys:
        vals = {c: m[k] for c, m in per_client.items() if k in m and not np.isnan(m[k])}
        if not vals:
            continue
        arr = np.array(list(vals.values()))
        worst = min(vals, key=vals.get)
        best = max(vals, key=vals.get)
        out[k] = {"mean": float(arr.mean()), "std": float(arr.std()),
                  "worst": float(vals[worst]), "worst_client": worst,
                  "best": float(vals[best]), "best_client": best,
                  "n_clients": len(vals)}
    return out
