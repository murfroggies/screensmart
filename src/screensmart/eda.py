"""Exploratory analysis (proposal 4.1, weeks 1-4).

Uses the train and validation years only (2018-2023). 2024 is the held-out year, so its
films are counted but never used in a chart that could shape feature or threshold choices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, figures
from .config import Paths
from .features import CRITIC_FEATURES, SIGNAL_FAMILIES
from .utils import write_json


def run(paths: Paths) -> dict:
    t = pd.read_parquet(paths.processed / "model_table.parquet")
    seen = t[t["split"] != "test"].copy()
    fig, demo = paths.figures, paths.is_demo

    films_by_year = t.groupby(["year", "tier"]).size().unstack(fill_value=0).reindex(columns=config.TIERS, fill_value=0)
    figures.eda_films_by_year(films_by_year, fig / "eda_films_by_year.png", demo)
    figures.eda_opening_distribution(seen, fig / "eda_opening_distribution.png", demo)
    figures.eda_theaters(seen, fig / "eda_opening_vs_peak_theaters.png", demo)

    month = seen.assign(month=pd.to_datetime(seen["release_date"]).dt.month, usual=lambda d: ~d["pandemic"].astype(bool))
    monthly = month[month["usual"]].groupby("month")["opening_gross"].agg(["median", "size"])
    figures.eda_seasonality(monthly, fig / "eda_seasonality.png", demo)

    genres = seen.assign(genre=seen["genres"].fillna("").astype(str).str.split("|")).explode("genre")
    genres = genres[genres["genre"] != ""]
    by_genre = genres.groupby("genre")["opening_gross"].agg(["median", "size"]).sort_values("median", ascending=False)
    figures.eda_genres(by_genre, fig / "eda_genres.png", demo)

    groups = {"Budget": ["log_budget"], "Runtime": ["runtime"], "Cast and director (star power)": ["star_power"],
              "Previous franchise film": ["franchise_prev_log_open"], "Google Trends": SIGNAL_FAMILIES["trends"],
              "YouTube trailer": SIGNAL_FAMILIES["youtube"], "Reddit": SIGNAL_FAMILIES["reddit"],
              "Wikipedia": SIGNAL_FAMILIES["wikipedia"], "Critic scores": CRITIC_FEATURES}
    coverage = {k: float(seen[v].notna().any(axis=1).mean()) for k, v in groups.items()}
    figures.eda_coverage(coverage, fig / "eda_coverage.png", demo)

    numeric = ["log_budget", "runtime", "star_power", "is_franchise", "days_to_holiday", "n_openings_same_weekend",
               "log_wiki_views_28d", "wiki_growth", "trends_peak", "log_yt_views", "log_reddit_posts"]
    usable = [c for c in numeric if seen[c].notna().sum() >= 30 and seen[c].nunique() > 1]
    corr = seen[usable + ["log_opening"]].corr(method="spearman")
    figures.eda_correlations(corr, fig / "eda_correlations.png", demo)
    wiki = seen.dropna(subset=["log_wiki_views_28d"])
    if len(wiki) >= 30:
        figures.eda_buzz(wiki, fig / "eda_wikipedia_vs_opening.png", demo)

    summary = {
        "note": "Charts and statistics use 2018-2023 only; 2024 films are counted but not analysed.",
        "films_total": int(len(t)), "films_analysed": int(len(seen)),
        "films_by_split": t["split"].value_counts().to_dict(),
        "tier_share": seen["tier"].value_counts(normalize=True).round(3).to_dict(),
        "opening_gross_quantiles": seen["opening_gross"].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).round(0).to_dict(),
        "skewness_opening_gross": float(seen["opening_gross"].skew()),
        "skewness_log_opening": float(seen["log_opening"].skew()),
        "feature_coverage": {k: round(v, 3) for k, v in coverage.items()},
        "spearman_with_log_opening": corr["log_opening"].drop("log_opening").round(3).sort_values(ascending=False).to_dict(),
        "films_changing_tier_after_opening": int((seen["opening_theaters"].map(_tier) != seen["tier"]).sum()),
    }
    write_json(summary, paths.reports / "eda_summary.json")
    return summary


def _tier(theaters: float) -> str:
    from .utils import tier_from_theaters
    return tier_from_theaters(theaters) if not np.isnan(theaters) else "limited"
