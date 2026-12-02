"""Classification metrics from a confusion matrix."""
from __future__ import annotations

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def summarize(cm: np.ndarray, classes: list[str]) -> dict:
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    pred = cm.sum(0).astype(float)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    present = support > 0
    out = {
        "acc": float(tp.sum() / max(1, cm.sum())),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "balanced_acc": float(recall[present].mean()) if present.any() else 0.0,
        "n": int(cm.sum()),
    }
    for i, c in enumerate(classes):
        if present[i]:
            out[f"recall_{c}"] = float(recall[i])
            out[f"precision_{c}"] = float(precision[i])
            out[f"f1_{c}"] = float(f1[i])
    return out
