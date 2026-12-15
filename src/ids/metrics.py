"""Metrics, validation-calibrated threshold selection and latency profiling."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

# Operating-point policy (identical for every model):
#   maximise Recall subject to validation FPR <= MAX_FPR; ties -> higher precision.
#   0.1 % = at most one false alarm per 1,000 benign flows (flow-level IDS alert budget).
MAX_FPR = 0.001


def threshold_sweep(y, s, n_grid: int = 2001) -> pd.DataFrame:
    """Precision / Recall / FPR / F1 for a dense grid of thresholds over the scores."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    qs = np.unique(np.quantile(s, np.linspace(0, 1, n_grid)))
    order = np.argsort(s)
    s_sorted, y_sorted = s[order], y[order]
    P, N = y.sum(), len(y) - y.sum()
    # number of positives / negatives with score >= t, via cumulative sums from the top
    pos_ge = np.concatenate([np.cumsum(y_sorted[::-1])[::-1], [0]])
    neg_ge = np.concatenate([np.cumsum(1 - y_sorted[::-1])[::-1], [0]])
    idx = np.searchsorted(s_sorted, qs, side="left")
    tp, fp = pos_ge[idx], neg_ge[idx]
    prec = np.divide(tp, tp + fp, out=np.ones_like(tp, dtype=float), where=(tp + fp) > 0)
    rec = tp / max(P, 1)
    fpr = fp / max(N, 1)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    return pd.DataFrame({"threshold": qs, "precision": prec, "recall": rec, "fpr": fpr, "f1": f1})


def select_threshold(y_val, s_val, max_fpr: float = MAX_FPR) -> float:
    """Validation-calibrated operating point (locked afterwards for test / shift)."""
    sw = threshold_sweep(y_val, s_val)
    ok = sw[sw.fpr <= max_fpr]
    if len(ok) == 0:  # constraint infeasible -> fall back to best F1
        return float(sw.loc[sw.f1.idxmax(), "threshold"])
    best = ok.sort_values(["recall", "precision", "threshold"], ascending=[False, False, True]).iloc[0]
    return float(best.threshold)


def compute_metrics(y, s, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    yhat = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "pr_auc": average_precision_score(y, s) if both else np.nan,
        "roc_auc": roc_auc_score(y, s) if both else np.nan,
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1_macro": f1_score(y, yhat, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, yhat, average="weighted", zero_division=0),
        "fpr": fp / max(fp + tn, 1),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "threshold": thr,
    }


def precision_at_prevalence(recall: float, fpr: float, prevalence: float) -> float:
    """Expected precision if attacks made up `prevalence` of traffic (Bayes rule)."""
    num = recall * prevalence
    den = num + fpr * (1 - prevalence)
    return num / den if den > 0 else 0.0


def time_inference(predict_fn, X, n_repeat: int = 5) -> float:
    """Median wall-clock latency in ms per 1,000 samples (batch inference)."""
    predict_fn(X[:1000])  # warm-up
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) / len(X) * 1000 * 1000)


def pr_curve(y, s):
    p, r, _ = precision_recall_curve(y, s)
    return r, p
