"""Metrics for both stages (proposal 3.5 and 3.6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             mean_absolute_error, r2_score)

from . import config


def regression_metrics(y_log: np.ndarray, pred_log: np.ndarray) -> dict:
    """Errors in dollars and on the log scale.

    MAPE is reported because the literature uses it, next to the median APE and RMSE
    in dollars, since MAPE is unstable when actual values are small (Hyndman & Koehler, 2006).
    """
    y_log, pred_log = np.asarray(y_log, float), np.asarray(pred_log, float)
    y, p = np.exp(y_log), np.exp(pred_log)
    ape = np.abs(p - y) / y
    return {
        "n": int(len(y)),
        "MAPE_%": float(100 * ape.mean()),
        "MdAPE_%": float(100 * np.median(ape)),
        "RMSE_$M": float(np.sqrt(np.mean((p - y) ** 2)) / 1e6),
        "R2_$": float(r2_score(y, p)),
        "RMSE_log": float(np.sqrt(np.mean((pred_log - y_log) ** 2))),
        "MAE_log": float(mean_absolute_error(y_log, pred_log)),
        "R2_log": float(r2_score(y_log, pred_log)),
        "within_2x_%": float(100 * np.mean(np.abs(pred_log - y_log) <= np.log(2))),
    }


def interval_metrics(y_log: np.ndarray, lo_log: np.ndarray, hi_log: np.ndarray) -> dict:
    y_log, lo_log, hi_log = (np.asarray(a, float) for a in (y_log, lo_log, hi_log))
    covered = (y_log >= lo_log) & (y_log <= hi_log)
    return {
        "coverage_%": float(100 * covered.mean()),
        "nominal_%": float(100 * config.INTERVAL_COVERAGE),
        # hi/lo in dollars: 3.0 means the high end is three times the low end
        "median_width_ratio": float(np.median(np.exp(hi_log - lo_log))),
        "mean_interval_score_log": float(interval_score(y_log, lo_log, hi_log, 1 - config.INTERVAL_COVERAGE).mean()),
    }


def interval_score(y, lo, hi, alpha):
    """Winkler/interval score: width plus a penalty for misses (lower is better)."""
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def expected_calibration_error(proba: np.ndarray, y_true: np.ndarray, classes: list[str], bins: int = 10) -> float:
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y_true, proba: np.ndarray, classes: list[str]) -> dict:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, float)
    proba = proba / proba.sum(axis=1, keepdims=True)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    onehot = (y_true[:, None] == np.asarray(classes)[None, :]).astype(float)
    per_class = f1_score(y_true, pred, labels=classes, average=None, zero_division=0)
    # "one-away": right tier or the adjacent one (comparable to Sharda & Delen's within-one-band)
    idx = {c: i for i, c in enumerate(classes)}
    one_away = np.mean([abs(idx[a] - idx[b]) <= 1 for a, b in zip(y_true, pred)])
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_F1": float(f1_score(y_true, pred, labels=classes, average="macro", zero_division=0)),
        **{f"F1_{c}": float(v) for c, v in zip(classes, per_class)},
        "one_away_accuracy": float(one_away),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-6, 1), labels=classes)),
        "brier": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "ECE": expected_calibration_error(proba, y_true, classes),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=classes).tolist(),
    }


def reliability_table(proba: np.ndarray, y_true, classes: list[str], bins: int = 10) -> pd.DataFrame:
    """Top-label reliability: stated confidence vs how often the recommendation was right."""
    conf = proba.max(axis=1)
    correct = (np.asarray(classes)[proba.argmax(axis=1)] == np.asarray(y_true)).astype(float)
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    df = pd.DataFrame({"bin": b, "conf": conf, "correct": correct})
    return df.groupby("bin").agg(confidence=("conf", "mean"), accuracy=("correct", "mean"),
                                 n=("conf", "size")).reset_index()


def grouped(df: pd.DataFrame, by: str, fn) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        if len(g) >= 5:
            rows.append({by: key, **fn(g)})
    return pd.DataFrame(rows)


def brier_binary(y, p):
    return float(brier_score_loss(y, p))
