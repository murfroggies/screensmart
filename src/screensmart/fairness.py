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
