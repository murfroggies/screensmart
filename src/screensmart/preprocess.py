"""Phase 2: roll up, join, clean and screen the data (proposal 3.3).

Output:
  data/<ds>/processed/films.parquet   one row per film, all years, after exclusions
  artifacts/<ds>/reports/exclusions.json            every rule and how many films it removed
  artifacts/<ds>/reports/anomaly_review.csv         every flagged film, why, and what was done
  artifacts/<ds>/reports/match_review.csv           uncertain title matches across sources
  data/<ds>/processed/collections.parquet  every part of every TMDb collection (for the franchise flag)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config
from .acquire.boxoffice import load_films
from .config import Paths
from .features import count_earlier_parts
from .utils import distributor_tier, fuzzy_match, log, tier_from_theaters, write_json

EVENT_PATTERN = re.compile(
    r"met opera|live in hd|fathom|ghibli fest|anniversary|re-?release|national theatre live|bolshoi|"
    r"\bencore\b|marathon|double feature|\bconcert\b|tcm big screen|special event|\bremastered\b|\(\d{4} re|"
    r"\bufc \d|\bwwe\b|live viewing|live broadcast|filmed live|\bgala\b",
    re.I,
)
RUN_DAYS_COMPLETE = 120
WIDE_OPENING_THEATERS = 600  # a release this wide that first appears on a Saturday or Sunday lost its Friday
MIN_RECORD_DAYS = 3
# Rules whose flags remove a film unless a reviewer keeps it (Isolation Forest flags are only listed).
AUTO_REMOVE = ["event_title", "event_distributor", "runtime", "gross_per_theater", "nonpositive_gross",
               "opening_incomplete", "thin_record"]
# A partial pull would tie missing data to whichever films happened to be fetched first, so a
# source is used only once it covers this share of the films in every split.
MIN_SOURCE_COVERAGE = 0.5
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
    anchor = t.groupby("film_id")["anchor"].transform("mean").clip(lower=1)  # never divide by a near-zero anchor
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
    keep = ["tmdb_id", "genres", "runtime", "budget", "original_language", "certification", "cast", "director",
            "collection"]
    out = t.set_index("film_id")[[c for c in keep if c in t.columns]].copy()
    out["budget"] = pd.to_numeric(out["budget"], errors="coerce").where(lambda b: b > 1000)
    return out


def summarise_omdb(o: pd.DataFrame) -> pd.DataFrame:
    return o.set_index("film_id")[["rt_score", "metacritic", "rated"]]


SUMMARISERS = {
    "tmdb": summarise_tmdb, "wikipedia": summarise_wikipedia, "trends": summarise_trends,
    "youtube": summarise_youtube, "reddit": summarise_reddit, "omdb": summarise_omdb,
}


def split_coverage(films: pd.DataFrame, ids) -> dict[str, float]:
    """Share of films a source covers in each of the train, validation and test periods."""
    years = films["release_date"].dt.year
    groups = {"train": years.isin(config.TRAIN_YEARS), "val": years == config.VAL_YEAR, "test": years == config.TEST_YEAR}
    has = films["film_id"].isin(set(ids))
    return {k: round(float(has[m].mean()), 3) if m.any() else 0.0 for k, m in groups.items()}


def match_decisions_file(paths: Paths):
    return config.ROOT / "data" / "manual" / f"match_decisions_{paths.dataset}.csv"


def read_match_decisions(path) -> set[tuple[str, str]]:
    """(film_id, source) pairs a reviewer marked `drop` in data/manual/match_decisions_<ds>.csv
    (columns film_id, source, decision = keep|drop). Missing file: no drops."""
    if not path.exists():
        return set()
    d = pd.read_csv(path, dtype=str).fillna("")
    d["decision"] = d["decision"].str.strip().str.lower()
    bad = d[~d["decision"].isin(["keep", "drop"])]
    if len(bad):
        log.warning("match decisions: ignoring %d rows whose decision is not keep or drop", len(bad))
    d = d[d["decision"] == "drop"]
    return set(zip(d["film_id"].str.strip(), d["source"].str.strip().str.lower()))


def drop_rejected_matches(src: pd.DataFrame, name: str, drops: set[tuple[str, str]]) -> pd.DataFrame:
    """Treat a source's data as missing for films whose match to it was rejected."""
    ids = {fid for fid, s in drops if s == name}
    if not ids:
        return src
    keep = ~src["film_id"].isin(ids)
    log.info("source %s: %d films dropped by match review", name, src.loc[~keep, "film_id"].nunique())
    return src[keep]


def attach_sources(films: pd.DataFrame, paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    reviews, coverage = [], {}
    drops = read_match_decisions(match_decisions_file(paths))
    out = films.set_index("film_id")
    # Films the collectors work on: below-threshold runs and event screenings never enter the study.
    # The film-level rules of the anomaly screen apply here too, so coverage is measured on films that can stay.
    eligible = films[(films["peak_theaters"] >= config.MIN_PEAK_THEATERS) & ~films["title"].str.contains(EVENT_PATTERN)
                     & ~films["distributor"].isin(config.EVENT_DISTRIBUTORS) & ~opening_incomplete(films)
                     & ~thin_record(films)]
    for name in SOURCES:
        f = paths.raw / f"{name}.csv"
        if not f.exists():
            coverage[name] = None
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
        if name == "tmdb" and "match_score" in src:  # listed for review before any drops, so a decision stays visible
            low = src[(src["match_score"] < 90)][["title", "film_id", "match_score"]].assign(source=name)
            reviews.append(low.assign(year=pd.to_datetime(src["release_date"]).dt.year))
        src = drop_rejected_matches(src, name, drops)
        summary = SUMMARISERS[name](src)
        summary = summary[~summary.index.duplicated()]
        by_split = split_coverage(eligible, summary.index)
        coverage[name] = {"study_films": round(float(np.mean(list(by_split.values()))), 3), "by_split": by_split}
        if min(by_split.values()) < MIN_SOURCE_COVERAGE:
            coverage[name]["used"] = False
            log.warning("source %s: %s of study films, below %.0f%% in at least one split, so not used yet",
                        name, by_split, 100 * MIN_SOURCE_COVERAGE)
            continue
        coverage[name]["used"] = True
        out = out.join(summary, how="left")
        log.info("source %s: %s of study films", name, by_split)
    review_df = pd.concat(reviews) if reviews else pd.DataFrame(columns=["title", "year", "film_id", "match_score", "source"])
    return out.reset_index(), review_df, coverage


def attach_collection_parts(films: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    """Add `franchise_earlier_parts` (other parts of the film's TMDb collection released before
    it) and save the parts table for the dashboard. Without raw/tmdb_collections.csv the column
    is left out and the franchise flag falls back to the box office history."""
    raw, out = paths.raw / "tmdb_collections.csv", paths.processed / "collections.parquet"
    if not raw.exists() or "collection" not in films:
        out.unlink(missing_ok=True)  # never leave a parts table from an older build behind
        log.info("collections: %s not collected", raw.name)
        return films
    parts = pd.read_csv(raw)[["collection", "collection_id", "part_tmdb_id", "part_title", "part_release_date"]]
    parts.to_parquet(out, index=False)
    films = films.assign(franchise_earlier_parts=count_earlier_parts(films, parts))
    log.info("collections: %d parts in %d collections; %d films follow an earlier part",
             len(parts), parts["collection"].nunique(), int((films["franchise_earlier_parts"] > 0).sum()))
    return films


# ----------------------------------------------------------------------------- screening
def opening_incomplete(d: pd.DataFrame) -> pd.Series:
    """The box office file lacks part of the opening weekend: a Friday-to-Sunday day on or after
    the release date has no record, or a release in WIDE_OPENING_THEATERS or more theaters first
    appears on a Saturday or Sunday (its Friday is missing). The opening would read too low."""
    if "opening_days_missing" not in d:  # a release-level export has no daily records to check
        return pd.Series(False, index=d.index)
    weekend_start = pd.to_datetime(d["release_date"]).dt.weekday >= 5
    wide = pd.to_numeric(d["opening_theaters"], errors="coerce") >= WIDE_OPENING_THEATERS
    return (pd.to_numeric(d["opening_days_missing"], errors="coerce").fillna(0) > 0) | (weekend_start & wide)


def thin_record(d: pd.DataFrame) -> pd.Series:
    """Fewer than MIN_RECORD_DAYS days of data in the whole run, unless the run is cut off by the
    end of the file (it may still be going)."""
    if "record_days" not in d:
        return pd.Series(False, index=d.index)
    cut_off = d["cut_off_by_data_end"].fillna(False).astype(bool)
    return (pd.to_numeric(d["record_days"], errors="coerce") < MIN_RECORD_DAYS) & ~cut_off


def read_anomaly_decisions(path) -> pd.Series:
    """film_id -> keep|remove from data/manual/anomaly_decisions_<ds>.csv (empty if missing)."""
    if not path.exists():
        return pd.Series(dtype=str)
    d = pd.read_csv(path, dtype=str).fillna("")
    d["decision"] = d["decision"].str.strip().str.lower()
    bad = d[~d["decision"].isin(["keep", "remove"])]
    if len(bad):
        log.warning("anomaly decisions: ignoring %d rows whose decision is not keep or remove", len(bad))
    d = d[d["decision"].isin(["keep", "remove"])].assign(film_id=lambda x: x["film_id"].str.strip())
    return d.drop_duplicates("film_id", keep="last").set_index("film_id")["decision"]


def anomaly_review(d: pd.DataFrame, flags: pd.DataFrame, decisions: pd.Series) -> pd.DataFrame:
    """Every flagged film, plus every film with a manual decision, with its reasons, default and
    final decision. A decision applies to any film still in the data, flagged or not."""
    flagged = flags.any(axis=1)
    decided = d["film_id"].isin(decisions.index)
    unknown = sorted(set(decisions.index) - set(d["film_id"]))
    if unknown:
        log.warning("anomaly decisions: %d film_ids not in the screened films (removed earlier or renamed): %s",
                    len(unknown), ", ".join(unknown[:10]))
    rows = flagged | decided
    review = d.loc[rows, ["film_id", "title", "release_date", "opening_gross", "opening_theaters",
                          "peak_theaters", "runtime"]].copy()
    review["reasons"] = flags[rows].apply(lambda r: ",".join(r.index[r.to_numpy()]), axis=1).replace("", "manual")
    auto = flags[[c for c in AUTO_REMOVE if c in flags]].any(axis=1)[rows]
    review["default_action"] = np.where(auto, "remove", np.where(flagged[rows], "keep (review)", "keep"))
    review["decision"] = review["film_id"].map(decisions).fillna(review["default_action"].str.split(" ").str[0])
    return review


def screen_anomalies(df: pd.DataFrame, paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag records that should not be modelled (proposal 3.3, anomaly detection).

    Domain rules (event titles and event-cinema distributors, implausible runtimes, an opening
    weekend the box office file only partly records, runs with under MIN_RECORD_DAYS days of data)
    and extreme gross-per-theater values are removed by default, since each is a deterministic,
    documented rule. Isolation Forest flags are only listed for manual review. A reviewer sets
    keep or remove for any film in data/manual/anomaly_decisions_<ds>.csv (film_id, decision),
    flagged or not.
    """
    d = df.copy()
    if "runtime" not in d:
        d["runtime"] = np.nan
    flags = pd.DataFrame(index=d.index)
    flags["event_title"] = d["title"].str.contains(EVENT_PATTERN)
    flags["event_distributor"] = d["distributor"].isin(config.EVENT_DISTRIBUTORS)
    flags["runtime"] = d["runtime"].notna() & ~d["runtime"].between(40, 240)
    flags["opening_incomplete"] = opening_incomplete(d)
    flags["thin_record"] = thin_record(d)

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

    decisions = read_anomaly_decisions(config.ROOT / "data" / "manual" / f"anomaly_decisions_{paths.dataset}.csv")
    review = anomaly_review(d, flags, decisions)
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
    films = attach_collection_parts(films, paths)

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
