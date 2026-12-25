"""Calibration utilities for SmartEars screening (fit on validation only)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(float(temp), 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, temp: float = 1.0) -> float:
    p = np.clip(softmax(logits, temp), 1e-8, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray, lo: float = 0.5, hi: float = 4.0, steps: int = 71) -> float:
    grid = np.linspace(lo, hi, steps)
    return float(min(grid, key=lambda t: nll(logits_val, y_val, t)))


def ece(prob: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = prob.max(axis=1)
    pred = prob.argmax(axis=1)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            out += (m.sum() / len(y)) * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def choose_threshold(prob_sick_val: np.ndarray, y_val: np.ndarray, target_fpr: float) -> float:
    """Highest sick recall on val subject to non-sick false-positive rate <= target_fpr."""
    non_sick = y_val != 1
    grid = np.linspace(0.01, 0.99, 197)
    best_tau, best_rec = 0.5, -1.0
    for tau in grid:
        pred = prob_sick_val >= tau
        fpr = float(np.mean(pred[non_sick])) if non_sick.any() else 1.0
        if fpr <= target_fpr:
            rec = float(np.mean(pred[y_val == 1]))
            if rec >= best_rec:
                best_rec, best_tau = rec, float(tau)
    return best_tau


def threshold_metrics(prob_sick_test: np.ndarray, y_test: np.ndarray, tau: float, clips_per_hour: float = 720.0) -> dict:
    pred = prob_sick_test >= tau
    y_sick = y_test == 1
    non_sick = y_test != 1
    fpr = float(np.mean(pred[non_sick]))
    rec = float(np.mean(pred[y_sick]))
    prec = float(np.sum(pred & y_sick) / max(np.sum(pred), 1))
    return {
        "sick_recall": rec,
        "sick_precision": prec,
        "false_alarm_rate_non_sick": fpr,
        "false_alarms_per_hour": fpr * clips_per_hour,
        "alarm_rate_per_hour": float(np.mean(pred) * clips_per_hour),
    }


def selective_curve(prob: np.ndarray, y: np.ndarray, coverages: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9)) -> list[dict]:
    conf = prob.max(axis=1)
    pred = prob.argmax(axis=1)
    correct = (pred == y).astype(float)
    order = np.argsort(-conf)
    rows = []
    for cov in coverages:
        k = int(round(cov * len(y)))
        idx = order[:k]
        rows.append({"coverage": cov, "accuracy_covered": float(correct[idx].mean()), "sick_recall_covered": float((pred[idx][y[idx] == 1] == 1).mean()) if (y[idx] == 1).any() else 0.0})
    return rows
