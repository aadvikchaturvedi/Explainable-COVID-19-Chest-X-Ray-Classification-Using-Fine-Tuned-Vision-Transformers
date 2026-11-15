"""
Metrics derived from a confusion matrix (rows = true class, columns = predicted).

Used by evaluation_scores.py after inference. Run on its own to recompute the
derived metrics for the committed test-set confusion matrix:

    python cm_metrics.py        # writes derived_metrics.json
"""

import json
import math
from typing import Sequence

import numpy as np

CLASS_NAMES = ["COVID", "Normal", "Viral Pneumonia"]

# Transcribed from confusion_matrix_eval.png (committed run, 435 test images).
# It reproduces every precision/recall/F1 value in evaluation_metrics.json.
COMMITTED_CONFUSION_MATRIX = [
    [144, 1, 0],
    [8, 134, 3],
    [0, 2, 143],
]


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def derived_metrics(cm: Sequence[Sequence[int]], class_names: Sequence[str] = CLASS_NAMES) -> dict:
    cm = np.asarray(cm, dtype=np.int64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("confusion matrix must be square")
    n = int(cm.sum())
    correct = int(np.trace(cm))
    true_tot = cm.sum(1).astype(float)   # per true class
    pred_tot = cm.sum(0).astype(float)   # per predicted class

    accuracy = correct / n
    expected = float((true_tot * pred_tot).sum()) / (n * n)
    kappa = (accuracy - expected) / (1 - expected) if expected < 1 else 0.0

    # Multiclass MCC (Gorodkin's R_K), as in sklearn.metrics.matthews_corrcoef
    cov_ytyp = correct * n - float((true_tot * pred_tot).sum())
    cov_ypyp = n * n - float((pred_tot ** 2).sum())
    cov_ytyt = n * n - float((true_tot ** 2).sum())
    mcc = cov_ytyp / math.sqrt(cov_ytyt * cov_ypyp) if cov_ytyt and cov_ypyp else 0.0

    per_class = {}
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(true_tot[i] - tp)
        fp = int(pred_tot[i] - tp)
        tn = n - tp - fn - fp
        per_class[name] = {
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
        }

    lo, hi = wilson_interval(correct, n)
    return {
        "n": n,
        "accuracy": accuracy,
        "accuracy_95ci_wilson": [lo, hi],
        "balanced_accuracy": float(np.mean([v["sensitivity"] for v in per_class.values()])),
        "cohen_kappa": kappa,
        "mcc": mcc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _rounded(obj, digits=4):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rounded(v, digits) for v in obj]
    return obj


if __name__ == "__main__":
    out = _rounded(derived_metrics(COMMITTED_CONFUSION_MATRIX))
    out["source"] = "confusion_matrix_eval.png (committed run), transcribed into cm_metrics.py"
    with open("derived_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
