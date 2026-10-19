"""Phase 2: roll up, join, clean and screen the data (proposal 3.3).

Output:
  data/<ds>/processed/films.parquet   one row per film, all years, after exclusions
  artifacts/<ds>/reports/exclusions.json            every rule and how many films it removed
  artifacts/<ds>/reports/anomaly_review.csv         every flagged film, why, and what was done
  artifacts/<ds>/reports/match_review.csv           uncertain title matches across sources
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config
from .acquire.boxoffice import load_films
from .config import Paths
from .utils import distributor_tier, fuzzy_match, log, tier_from_theaters, write_json

EVENT_PATTERN = re.compile(
    r"met opera|live in hd|fathom|ghibli fest|anniversary|re-?release|national theatre live|bolshoi|"
    r"\bencore\b|marathon|double feature|\bconcert\b|tcm big screen|special event|\bremastered\b|\(\d{4} re",
    re.I,
)
RUN_DAYS_COMPLETE = 120
SOURCES = ["tmdb", "wikipedia", "trends", "youtube", "reddit", "omdb"]


# ----------------------------------------------------------------------------- signals
def summarise_wikipedia(w: pd.DataFrame) -> pd.DataFrame:
    """Daily views (day = -56..-1) -> four-week attention level and growth.

    Days -56..-29 are kept apart as `wiki_views_early`: it is never used as a feature
    and serves as the negative-control outcome in the causal placebo test.
    """
    g = w.groupby("film_id")
    last28 = w[w["day"] >= -28].groupby("film_id")["views"]
    last7 = w[w["day"] >= -7].groupby("film_id")["views"].mean()
    mid = w[(w["day"] >= -28) & (w["day"] < -7)].groupby("film_id")["views"].mean()
    return pd.DataFrame({
        "wiki_views_28d": last28.sum(),
        "wiki_views_7d": w[w["day"] >= -7].groupby("film_id")["views"].sum(),
        "wiki_growth": np.log((last7 + 1) / (mid + 1)),
        "wiki_views_early": w[w["day"] < -28].groupby("film_id")["views"].sum(),
        "wiki_days": g["day"].count(),
    })


def summarise_trends(t: pd.DataFrame) -> pd.DataFrame:
    """Weekly interest (week = -8..-1) rescaled by the anchor term -> peak, mean, 4-week slope."""
    t = t.copy()
    anchor = t.groupby("film_id")["anchor"].transform("mean").replace(0, np.nan)
    t["rel"] = t["interest"] / anchor * 50
    last4 = t[t["week"] >= -4]

    def slope(g):
        return np.polyfit(g["week"], g["rel"], 1)[0] if g["week"].nunique() >= 2 else np.nan

    return pd.DataFrame({
        "trends_peak": t.groupby("film_id")["rel"].max(),
        "trends_mean": t.groupby("film_id")["rel"].mean(),
        "trends_slope": last4.groupby("film_id")[["week", "rel"]].apply(slope),
    })


def summarise_youtube(y: pd.DataFrame) -> pd.DataFrame:
    y = y.copy()
    published = pd.to_datetime(y["published_at"], utc=True).dt.tz_localize(None)
    y["yt_days_before"] = (pd.to_datetime(y["release_date"]) - published).dt.days
    return y.set_index("film_id").rename(
        columns={"views": "yt_views", "likes": "yt_likes", "comments": "yt_comments"}
    )[["yt_views", "yt_likes", "yt_comments", "yt_days_before"]]


def summarise_reddit(r: pd.DataFrame) -> pd.DataFrame:
    return r.set_index("film_id").rename(
        columns={"posts": "reddit_posts", "comments": "reddit_comments", "sentiment": "reddit_sentiment"}
    )[["reddit_posts", "reddit_comments", "reddit_sentiment"]]


def summarise_tmdb(t: pd.DataFrame) -> pd.DataFrame:
    keep = ["genres", "runtime", "budget", "original_language", "certification", "cast", "director", "collection",
            "is_sequel"]
    out = t.set_index("film_id")[[c for c in keep if c in t.columns]].copy()
    out["budget"] = pd.to_numeric(out["budget"], errors="coerce").where(lambda b: b > 1000)
    return out


def summarise_omdb(o: pd.DataFrame) -> pd.DataFrame:
    return o.set_index("film_id")[["rt_score", "metacritic", "rated"]]


SUMMARISERS = {
    "tmdb": summarise_tmdb, "wikipedia": summarise_wikipedia, "trends": summarise_trends,
    "youtube": summarise_youtube, "reddit": summarise_reddit, "omdb": summarise_omdb,
}


def attach_sources(films: pd.DataFrame, paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    reviews, coverage = [], {}
    out = films.set_index("film_id")
    for name in SOURCES:
        f = paths.raw / f"{name}.csv"
        if not f.exists():
            coverage[name] = 0.0
            log.info("source %s: not collected", name)
            continue
        src = pd.read_csv(f, low_memory=False)
        if "film_id" not in src.columns or src["film_id"].isna().all():
            # External file without our ids: match on title + year.
            first = src.drop_duplicates("title")
            matched, review = fuzzy_match(films, first, name)
            src = src.drop(columns=["film_id"], errors="ignore").merge(matched[["title", "film_id"]], on="title")
            reviews.append(review)
        src = src[src["film_id"].isin(out.index)]
        summary = SUMMARISERS[name](src)
        summary = summary[~summary.index.duplicated()]
        out = out.join(summary, how="left")
        coverage[name] = round(len(summary) / len(out), 3)
        log.info("source %s: %.0f%% of films", name, 100 * coverage[name])
    review_df = pd.concat(reviews) if reviews else pd.DataFrame(columns=["title", "year", "film_id", "match_score", "source"])
    return out.reset_index(), review_df, coverage


# ----------------------------------------------------------------------------- screening
def screen_anomalies(df: pd.DataFrame, paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag records that should not be modelled (proposal 3.3, anomaly detection).

    Domain rules (event titles, implausible runtimes) and extreme gross-per-theater
    values are removed by default, since each is a deterministic, documented rule.
    Isolation Forest flags are only listed for manual review. A reviewer overrides any
    default in data/manual/anomaly_decisions.csv (columns film_id, decision=keep|remove).
    """
    d = df.copy()
    if "runtime" not in d:
        d["runtime"] = np.nan
    flags = pd.DataFrame(index=d.index)
    flags["event_title"] = d["title"].str.contains(EVENT_PATTERN)
    flags["runtime"] = d["runtime"].notna() & ~d["runtime"].between(40, 240)

    # Gross per theater, compared with films on a similar number of theaters (platform
    # releases naturally earn far more per screen than wide ones).
    lgpt = np.log(d["opening_gross"].clip(lower=1) / d["opening_theaters"].clip(lower=1))
    bins = pd.qcut(np.log(d["opening_theaters"].clip(lower=1)), 10, duplicates="drop")
    resid = lgpt - lgpt.groupby(bins, observed=True).transform("median")
    q1, q3 = resid.quantile([0.25, 0.75])
    iqr_out = (resid < q1 - 3 * (q3 - q1)) | (resid > q3 + 3 * (q3 - q1))
    robust_z = resid / (1.4826 * (resid - resid.median()).abs().median())
    flags["gross_per_theater"] = iqr_out & (robust_z.abs() > 4)
    flags["nonpositive_gross"] = d["opening_gross"] <= 0

    num = pd.DataFrame({
        "log_open": np.log1p(d["opening_gross"].clip(lower=0)),
        "log_gpt": lgpt,
        "log_peak": np.log1p(d["peak_theaters"]),
        "log_total": np.log1p(d["total_gross"].clip(lower=0)),
        "legs": np.log((d["total_gross"] + 1) / (d["opening_gross"] + 1)),
        "open_share": d["opening_theaters"] / d["peak_theaters"].clip(lower=1),
    }).fillna(0)
    iso = IsolationForest(contamination=0.01, random_state=config.SEED).fit(num)
    flags["isolation_forest"] = iso.predict(num) == -1

    auto_remove = flags[["event_title", "runtime", "gross_per_theater", "nonpositive_gross"]].any(axis=1)
    review = d.loc[flags.any(axis=1), ["film_id", "title", "release_date", "opening_gross", "opening_theaters",
                                       "peak_theaters", "runtime"]].copy()
    review["reasons"] = flags[flags.any(axis=1)].apply(lambda r: ",".join(r.index[r.to_numpy()]), axis=1)
    review["default_action"] = np.where(auto_remove[review.index], "remove", "keep (review)")

    decisions_file = config.ROOT / "data" / "manual" / f"anomaly_decisions_{paths.dataset}.csv"
    review["decision"] = review["default_action"].str.split(" ").str[0]
    if decisions_file.exists():
        dec = pd.read_csv(decisions_file).set_index("film_id")["decision"]
        review["decision"] = review["film_id"].map(dec).fillna(review["decision"])
    remove_ids = set(review.loc[review["decision"] == "remove", "film_id"])
    review.to_csv(paths.reports / "anomaly_review.csv", index=False)
    log.info("anomaly screen: %d flagged, %d removed, %d kept for review",
             len(review), len(remove_ids), len(review) - len(remove_ids))
    return d[~d["film_id"].isin(remove_ids)], flags


def build(paths: Paths) -> pd.DataFrame:
    films = load_films(paths.raw)
    films["distributor_tier"] = films["distributor"].map(distributor_tier)
    films["tier"] = films["peak_theaters"].map(tier_from_theaters)
    # Runs still going when the export ends have understated totals; the causal analysis
    # (outcome = total gross) uses only films with at least RUN_DAYS_COMPLETE days of data.
    last_day = (films["release_date"] + pd.to_timedelta(films["days_in_release"].fillna(1) - 1, unit="D")).max()
    films["run_complete"] = films["release_date"] + pd.Timedelta(days=RUN_DAYS_COMPLETE) <= last_day
    exclusions = [{"step": "rolled up from box office file", "films_after": len(films),
                   "data_ends": str(last_day.date())}]

    films, match_review, coverage = attach_sources(films, paths)
    match_review.to_csv(paths.reports / "match_review.csv", index=False)

    n0 = len(films)
    films = films[films["peak_theaters"] >= config.MIN_PEAK_THEATERS]
    exclusions.append({"step": f"peak theaters < {config.MIN_PEAK_THEATERS} (festival / qualifying runs)",
                       "removed": n0 - len(films), "films_after": len(films)})
    n0 = len(films)
    films = films.dropna(subset=["opening_gross", "opening_theaters"])
    exclusions.append({"step": "missing opening gross or theaters", "removed": n0 - len(films),
                       "films_after": len(films)})

    n0 = len(films)
    films, flags = screen_anomalies(films, paths)
    exclusions.append({"step": "anomaly screen (see anomaly_review.csv)", "removed": n0 - len(films),
                       "films_after": len(films),
                       "flag_counts": {k: int(v) for k, v in flags.sum().items()}})

    films = films.sort_values("release_date").reset_index(drop=True)
    in_study = films["release_date"].dt.year.between(min(config.STUDY_YEARS), max(config.STUDY_YEARS))
    exclusions.append({"step": f"study window {min(config.STUDY_YEARS)}-{max(config.STUDY_YEARS)} "
                               "(earlier films kept only as history for star power and franchise)",
                       "films_in_study": int(in_study.sum())})
    write_json({"exclusions": exclusions, "source_coverage": coverage, "synthetic": paths.is_demo},
               paths.reports / "exclusions.json")
    films.to_parquet(paths.processed / "films.parquet", index=False)
    log.info("processed: %d films (%d in study window)", len(films), in_study.sum())
    return films
