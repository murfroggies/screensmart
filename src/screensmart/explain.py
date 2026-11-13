"""Per-prediction feature contributions (SHAP for trees, exact for linear models)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def contributions(name: str, model, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray] | None:
    """Return (contributions in model output units, base values) or None if unsupported.

    Contributions plus the base value add up to the prediction (log opening gross).
    """
    if name == "lightgbm":
        c = model.predict(X, pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=X.columns, index=X.index), c[:, -1]
    if name == "xgboost":
        import xgboost as xgb
        c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return pd.DataFrame(c[:, :-1], columns=X.columns, index=X.index), c[:, -1]
    if name == "catboost":
        from catboost import Pool
        c = model.get_feature_importance(Pool(X), type="ShapValues")
        return pd.DataFrame(c[:, :-1], columns=X.columns, index=X.index), c[:, -1]
    if name in ("ridge", "lasso"):
        scaler, lin = model[0], model[-1]
        z = (X - scaler.mean_) / scaler.scale_
        c = z * lin.coef_
        return pd.DataFrame(c, columns=X.columns, index=X.index), np.full(len(X), lin.intercept_)
    if name == "random_forest":
        import shap
        ex = shap.TreeExplainer(model)
        c = ex.shap_values(X, check_additivity=False)
        return pd.DataFrame(c, columns=X.columns, index=X.index), np.full(len(X), ex.expected_value)
    return None


def global_importance(name: str, model, X: pd.DataFrame) -> pd.Series | None:
    res = contributions(name, model, X)
    if res is None:
        return None
    return res[0].abs().mean().sort_values(ascending=False)


FRIENDLY = {
    "log_budget": "Budget", "star_power": "Star power (cast & director track record)",
    "star_known": "Cast/director with a track record", "is_franchise": "Franchise entry",
    "franchise_prev_log_open": "Previous franchise film's opening", "franchise_n_prior": "Earlier franchise films",
    "runtime": "Runtime", "is_english": "English language", "n_genres": "Number of genres",
    "days_to_holiday": "Days to nearest holiday", "holiday_window": "Holiday weekend",
    "summer": "Summer release", "year_end": "Year-end release", "month_sin": "Release month (seasonal)",
    "month_cos": "Release month (seasonal)", "midweek_open": "Midweek opening", "pandemic": "Pandemic period",
    "post_pandemic": "Post-pandemic period", "n_openings_same_weekend": "Films opening the same weekend",
    "n_major_openings_same_weekend": "Major-studio films opening the same weekend",
    "n_same_genre_same_weekend": "Same-genre films opening the same weekend",
    "trends_peak": "Google search interest (peak)", "trends_mean": "Google search interest (average)",
    "trends_slope": "Google search interest (trend)", "log_yt_views": "Trailer views",
    "log_yt_likes": "Trailer likes", "log_yt_comments": "Trailer comments", "yt_like_ratio": "Trailer like ratio",
    "yt_days_before": "Days from trailer to release", "log_reddit_posts": "Reddit posts",
    "log_reddit_comments": "Reddit comments", "reddit_sentiment": "Reddit sentiment",
    "log_wiki_views_28d": "Wikipedia views (4 weeks)", "log_wiki_views_7d": "Wikipedia views (last week)",
    "wiki_growth": "Wikipedia attention growth",
    "log_wiki_early_28d": "Wikipedia views (weeks 8–5 before)", "log_wiki_early_7d": "Wikipedia views (week 5 before)",
    "wiki_early_growth": "Wikipedia attention growth (weeks 8–5)",
    "trends_early_peak": "Google search interest, weeks 8–5 (peak)",
    "trends_early_mean": "Google search interest, weeks 8–5 (average)",
    "trends_early_slope": "Google search interest, weeks 8–5 (trend)", "rt_score": "Rotten Tomatoes score", "metacritic": "Metacritic score",
    "pred_log_open": "Stage One forecast",
}


def friendly(col: str) -> str:
    if col in FRIENDLY:
        return FRIENDLY[col]
    for prefix, label in (("genre_", "Genre: "), ("rating_", "Rating: "), ("distname_", "Distributor is "),
                          ("dist_", "Distributor: "), ("missing_", "Missing data: "), ("band_", "Forecast band: ")):
        if col.startswith(prefix):
            return label + col[len(prefix):].replace("_", " ").title()
    return col


NEGATED = {
    "is_franchise": "Not a franchise entry", "is_english": "Not in English", "star_known": "No cast/director track record",
    "holiday_window": "Not a holiday weekend", "summer": "Not a summer release", "year_end": "Not a year-end release",
    "midweek_open": "Weekend (not midweek) opening", "pandemic": "Outside the pandemic period",
    "post_pandemic": "Before the post-pandemic period",
}


def film_label(col: str, value) -> str:
    """friendly() for one film's driver, worded for the value it has: a yes/no feature that is
    0 for this film pushes the forecast by *not* applying, so say that ("Not horror")."""
    off = value is not None and not pd.isna(value) and float(value) == 0
    if off and col in NEGATED:
        return NEGATED[col]
    for prefix, label in (("genre_", "Not {}"), ("rating_", "Not rated {}"), ("distname_", "Distributor isn't {}"),
                          ("dist_", "Distributor isn't {}")):
        if off and col.startswith(prefix):
            name = col[len(prefix):].replace("_", " ")
            return label.format(name.upper() if prefix == "rating_" else name if prefix == "dist_" else name.title())
    return friendly(col)
