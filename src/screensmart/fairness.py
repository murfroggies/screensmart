"""Fairness view (proposal 3.6): are smaller distributors systematically disadvantaged?

On the held-out 2024 films, forecast error, bias, interval coverage and tier accuracy are
broken down by distributor tier. A negative mean signed error means the system tends to
under-forecast that group; "under-recommended" counts films recommended a narrower tier
than they actually got.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .evaluate import classification_metrics, interval_metrics, regression_metrics

ORDER = {t: i for i, t in enumerate(config.TIERS)}


def run(test: pd.DataFrame, pred_log: np.ndarray, lo: np.ndarray, hi: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    d = test.assign(pred=pred_log, lo=lo, hi=hi)
    rec = np.asarray(config.TIERS)[proba.argmax(axis=1)]
    d = d.assign(rec=rec)
    rows = []
    for group, g in [("all", d), *d.groupby("distributor_tier")]:
        idx = g.index.to_numpy()
        reg = regression_metrics(g["log_opening"], g["pred"])
        iv = interval_metrics(g["log_opening"], g["lo"], g["hi"])
        cl = classification_metrics(g["tier"].to_numpy(), proba[idx], config.TIERS)
        actual_rank = g["tier"].map(ORDER).to_numpy()
        rec_rank = g["rec"].map(ORDER).to_numpy()
        rows.append({
            "distributor_tier": group, "n": len(g),
            "MdAPE_%": reg["MdAPE_%"], "RMSE_log": reg["RMSE_log"],
            "mean_signed_error_log": float(np.mean(g["pred"] - g["log_opening"])),
            "mean_signed_error_pct": float(100 * (np.exp(np.mean(g["pred"] - g["log_opening"])) - 1)),
            "interval_coverage_%": iv["coverage_%"],
            "tier_accuracy": cl["accuracy"], "tier_macro_F1": cl["macro_F1"],
            "under_recommended_%": float(100 * np.mean(rec_rank < actual_rank)),
            "over_recommended_%": float(100 * np.mean(rec_rank > actual_rank)),
            "actual_wide_%": float(100 * np.mean(g["tier"] == "wide")),
            "recommended_wide_%": float(100 * np.mean(g["rec"] == "wide")),
        })
    return pd.DataFrame(rows)


def by_genre(test: pd.DataFrame, pred_log: np.ndarray, lo: np.ndarray, hi: np.ndarray, proba: np.ndarray,
             min_films: int = 10) -> pd.DataFrame:
    """Forecast and tier results by genre (proposal 3.5.1). A film counts once for each of its
    genres, so the groups overlap. Genres with fewer than `min_films` test films are left out,
    because their figures would be mostly noise."""
    genres = test["genres"].fillna("").astype(str).str.split("|")
    rec = np.asarray(config.TIERS)[proba.argmax(axis=1)]
    y = test["log_opening"].to_numpy()
    tier = test["tier"].to_numpy()
    rows = []
    for g in sorted({x for gs in genres for x in gs if x}):
        m = genres.map(lambda gs, g=g: g in gs).to_numpy()
        if m.sum() < min_films:
            continue
        reg = regression_metrics(y[m], pred_log[m])
        iv = interval_metrics(y[m], lo[m], hi[m])
        rows.append({"genre": g, "n": int(m.sum()), "MdAPE_%": reg["MdAPE_%"], "RMSE_log": reg["RMSE_log"],
                     "within_2x_%": reg["within_2x_%"],
                     "mean_signed_error_pct": float(100 * (np.exp(np.mean(pred_log[m] - y[m])) - 1)),
                     "interval_coverage_%": iv["coverage_%"], "tier_accuracy": float(np.mean(rec[m] == tier[m]))})
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
