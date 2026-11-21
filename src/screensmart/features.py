"""Feature engineering (proposal 3.4).

`build_features(films, history)` turns per-film raw fields into model features. It is
used both for the training table and, with a one-row `films`, by the dashboard, so the
two can never drift apart. `history` is every earlier film we know (any year): star
power and franchise history only ever look at films released strictly before.

`FeatureTransformer` handles what must be learned from training rows only: group-median
imputation with missing-value flags, and the final column order.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import date

import holidays as hol
import numpy as np
import pandas as pd
from dateutil.easter import easter

from . import config

# ----------------------------------------------------------------------------- groups
GENRE_COLS = [f"genre_{g.lower().replace(' ', '_')}" for g in config.GENRES]
RATING_COLS = [f"rating_{r.lower().replace('-', '')}" for r in config.RATINGS]
DTIER_COLS = [f"dist_{t}" for t in config.DISTRIBUTOR_TIERS]

FACT_FEATURES = (
    GENRE_COLS + RATING_COLS + DTIER_COLS
    + ["n_genres", "runtime", "is_english", "log_budget", "star_power", "star_known",
       "is_franchise", "franchise_prev_log_open", "franchise_n_prior",
       "days_to_holiday", "holiday_window", "summer", "year_end", "month_sin", "month_cos",
       "midweek_open", "pandemic", "post_pandemic",
       "n_openings_same_weekend", "n_major_openings_same_weekend", "n_same_genre_same_weekend"]
)
SIGNAL_FAMILIES = {
    "trends": ["trends_peak", "trends_mean", "trends_slope"],
    "youtube": ["log_yt_views", "log_yt_likes", "log_yt_comments", "yt_like_ratio", "yt_days_before"],
    "reddit": ["log_reddit_posts", "log_reddit_comments", "reddit_sentiment"],
    "wikipedia": ["log_wiki_views_28d", "log_wiki_views_7d", "wiki_growth"],
}
SIGNAL_FEATURES = [c for cols in SIGNAL_FAMILIES.values() for c in cols]
CRITIC_FEATURES = ["rt_score", "metacritic"]

# Columns that get one missing flag per family, rather than one per column.
MISSING_GROUPS = {
    "budget": ["log_budget"], "runtime": ["runtime"], "star": ["star_power"],
    "franchise_prev": ["franchise_prev_log_open"],
    **{f: cols for f, cols in SIGNAL_FAMILIES.items()}, "critic": CRITIC_FEATURES,
}


def feature_set(name: str) -> list[str]:
    """'facts' = film facts only; 'all' = facts + public-preference signals;
    'facts+<family>' = facts plus one signal family (for the per-family ablation);
    'facts+critic' and 'all+critic' add critic scores (the early-reception comparison)."""
    critic = CRITIC_FEATURES if config.USE_CRITIC_SCORES else []
    if name == "facts+critic":  # the early-reception comparison, whatever the default
        return FACT_FEATURES + CRITIC_FEATURES
    if name == "all+critic":
        return FACT_FEATURES + SIGNAL_FEATURES + CRITIC_FEATURES
    if name == "facts":
        return FACT_FEATURES + critic
    if name == "all":
        return FACT_FEATURES + SIGNAL_FEATURES + critic
    if name.startswith("facts+"):
        return FACT_FEATURES + SIGNAL_FAMILIES[name.split("+", 1)[1]] + critic
    raise ValueError(name)


# ----------------------------------------------------------------------------- calendar
_holiday_cache: dict[int, list[date]] = {}


def major_holidays(year: int) -> list[date]:
    """Federal holidays plus Valentine's Day, Easter and Halloween (big cinema dates)."""
    if year not in _holiday_cache:
        days = list(hol.US(years=year).keys())
        days += [date(year, 2, 14), easter(year), date(year, 10, 31)]
        _holiday_cache[year] = sorted(set(days))
    return _holiday_cache[year]


def days_to_nearest_holiday(d: pd.Timestamp) -> int:
    """Distance in days to the nearest major holiday on or after the opening weekend's
    Friday, measured over the opening weekend (so a Wed-before-Thanksgiving release is 1)."""
    d0 = d.date()
    cands = major_holidays(d.year - 1) + major_holidays(d.year) + major_holidays(d.year + 1)
    return int(min(abs((h - d0).days) for h in cands))


def nearest_holiday(d, within: int = 3) -> str | None:
    """Name of the major holiday within `within` days of an opening (as days_to_nearest_holiday measures)."""
    d0 = pd.Timestamp(d).date()
    names = {}
    for y in (d0.year - 1, d0.year, d0.year + 1):
        names.update(hol.US(years=y))
        names.update({date(y, 2, 14): "Valentine's Day", easter(y): "Easter", date(y, 10, 31): "Halloween"})
    near = min(names, key=lambda h: abs((h - d0).days))
    return str(names[near]).replace(" (observed)", "") if abs((near - d0).days) <= within else None


# ----------------------------------------------------------------------------- history features
def _log_open(df: pd.DataFrame) -> pd.Series:
    return np.log(df["opening_gross"].clip(lower=1))


def _split(s) -> list[str]:
    return [x.strip() for x in str(s).split("|") if x.strip() and x.strip().lower() != "nan"] \
        if isinstance(s, str) else []


def star_power(films: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Shrunk prior-average log opening of the lead cast and director (proposal 3.4).

    For each name: mean log opening of their films released strictly before this one,
    shrunk towards the global mean with weight K, so one past hit does not dominate and
    new names are not penalised. The film's score is the best of its names.
    """
    hist = history.dropna(subset=["opening_gross"])
    names_by_film = (hist["cast"].map(_split) + hist["director"].map(_split)) if "cast" in hist else None
    credits: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    if names_by_film is not None:
        for names, rd, lo in zip(names_by_film, hist["release_date"], _log_open(hist)):
            for n in names:
                credits.setdefault(n, []).append((rd, lo))
    index = {n: (sorted(v), np.cumsum([x[1] for x in sorted(v)])) for n, v in credits.items()}
    global_mean = float(_log_open(hist).mean()) if len(hist) else 14.0
    k = config.STAR_SHRINK_K

    power, known = [], []
    for cast, director, rd in zip(films.get("cast", pd.Series(index=films.index)),
                                  films.get("director", pd.Series(index=films.index)), films["release_date"]):
        names = _split(cast) + _split(director)
        if not names:
            power.append(np.nan)
            known.append(0)
            continue
        scores, n_known = [], 0
        for n in names:
            if n not in index:
                scores.append(global_mean)
                continue
            entries, csum = index[n]
            m = bisect_left([e[0] for e in entries], rd)  # films strictly before
            if m:
                n_known += 1
                scores.append((csum[m - 1] + k * global_mean) / (m + k))
            else:
                scores.append(global_mean)
        power.append(max(scores))
        known.append(n_known)
    return pd.DataFrame({"star_power": power, "star_known": known}, index=films.index)


def franchise_history(films: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """For franchise entries: log opening of the most recent earlier entry and entry count."""
    prev, n_prior = [], []
    hist = history.dropna(subset=["opening_gross"])
    by_coll = {c: g.sort_values("release_date") for c, g in hist.groupby("collection")} if "collection" in hist else {}
    for coll, rd in zip(films.get("collection", pd.Series(index=films.index)), films["release_date"]):
        g = by_coll.get(coll) if isinstance(coll, str) and coll.strip() else None
        earlier = g[g["release_date"] < rd] if g is not None else None
        if earlier is None or earlier.empty:
            prev.append(np.nan)
            n_prior.append(0)
        else:
            prev.append(float(np.log(earlier["opening_gross"].iloc[-1])))
            n_prior.append(len(earlier))
    return pd.DataFrame({"franchise_prev_log_open": prev, "franchise_n_prior": n_prior}, index=films.index)


def competition(films: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Other films opening the same Fri-Sun weekend: all, majors, and same primary genre.
    Release schedules are public well ahead of time, so this is pre-release knowledge."""
    sched = schedule[["film_id", "release_date", "distributor_tier", "genres"]].copy()
    sched["wk"] = sched["release_date"].dt.to_period("W-SUN")
    sched["g0"] = sched["genres"].map(lambda s: (_split(s) or [""])[0])
    wk = films["release_date"].dt.to_period("W-SUN")
    g0 = films.get("genres", pd.Series("", index=films.index)).map(lambda s: (_split(s) or [""])[0])
    ids = films.get("film_id", pd.Series("", index=films.index))
    by_wk = {w: g for w, g in sched.groupby("wk")}
    out = []
    for w, g, fid in zip(wk, g0, ids):
        s = by_wk.get(w)
        s = s[s["film_id"] != fid] if s is not None else sched.iloc[:0]
        out.append((len(s), int((s["distributor_tier"] == "major").sum()), int(((s["g0"] == g) & (g != "")).sum())))
    return pd.DataFrame(out, columns=["n_openings_same_weekend", "n_major_openings_same_weekend",
                                      "n_same_genre_same_weekend"], index=films.index)


def count_earlier_parts(films: pd.DataFrame, parts: pd.DataFrame) -> pd.Series:
    """How many other films in each film's TMDb collection came out strictly before it.

    `parts` has one row per collection part (collection, part_tmdb_id, part_release_date). The
    film itself never counts (matched on tmdb_id). 0 for films with no collection, NaN for a
    collection missing from `parts`, so the caller can fall back for just those films."""
    coll = films.get("collection", pd.Series(np.nan, index=films.index))
    own = pd.to_numeric(films.get("tmdb_id", pd.Series(np.nan, index=films.index)), errors="coerce")
    rds = pd.to_datetime(films["release_date"])
    p = parts.assign(part_release_date=pd.to_datetime(parts["part_release_date"], errors="coerce"),
                     part_tmdb_id=pd.to_numeric(parts["part_tmdb_id"], errors="coerce"))
    by_coll = {c: g for c, g in p.groupby("collection")}
    out = []
    for c, rd, tid in zip(coll, rds, own):
        if not (isinstance(c, str) and c.strip()):
            out.append(0.0)
            continue
        g = by_coll.get(c)
        if g is None:
            out.append(np.nan)
            continue
        others = g if pd.isna(tid) else g[g["part_tmdb_id"] != tid]
        out.append(float((others["part_release_date"] < rd).sum()))  # unknown dates never count
    return pd.Series(out, index=films.index, name="franchise_earlier_parts")


def franchise_flag(f: pd.DataFrame, n_prior: pd.Series) -> pd.Series:
    """1 when another film in the same series was already out on release day.

    TMDb adds a film to a collection once a sequel exists, so "has a collection" would mark
    Joker (2019) or Dune (2021) as franchise entries because of sequels made years later. With
    the collection parts (`franchise_earlier_parts`), a film counts only if another part came
    out before it, which also catches sequels to films older than the box office history (Top
    Gun: Maverick). Without them, or for a collection the parts file lacks, the fallback is an
    earlier entry in the box office history (`franchise_n_prior`)."""
    from .utils import log
    fallback = n_prior.reindex(f.index).fillna(0) > 0
    if "franchise_earlier_parts" not in f:
        log.warning("features: no collection parts (franchise_earlier_parts), so is_franchise uses "
                    "earlier entries in the box office history only")
        return fallback.astype(int)
    earlier = pd.to_numeric(f["franchise_earlier_parts"], errors="coerce")
    return (earlier > 0).where(earlier.notna(), fallback).astype(int)


# ----------------------------------------------------------------------------- main
def build_features(films: pd.DataFrame, history: pd.DataFrame, schedule: pd.DataFrame | None = None) -> pd.DataFrame:
    """Raw per-film fields -> feature frame (NaN where unknown; imputation happens later)."""
    f = films.copy()
    f["release_date"] = pd.to_datetime(f["release_date"])
    for col in ["genres", "certification", "original_language", "cast", "director", "collection", "rated"]:
        if col not in f:
            f[col] = np.nan
    for col in ["runtime", "budget", *[c for c in ["wiki_views_28d", "wiki_views_7d", "wiki_growth",
                "trends_peak", "trends_mean", "trends_slope", "yt_views", "yt_likes", "yt_comments",
                "yt_days_before", "reddit_posts", "reddit_comments", "reddit_sentiment", "rt_score", "metacritic"]]]:
        if col not in f:
            f[col] = np.nan
    if "distributor_tier" not in f:
        from .utils import distributor_tier
        f["distributor_tier"] = f["distributor"].map(distributor_tier)

    X = pd.DataFrame(index=f.index)
    genres = f["genres"].map(_split)
    for g, col in zip(config.GENRES, GENRE_COLS):
        X[col] = genres.map(lambda gs, g=g: int(g in gs))
    X["n_genres"] = genres.map(len)

    rating = f["certification"].where(f["certification"].notna() & (f["certification"] != ""), f["rated"])
    rating = rating.fillna("NR").astype(str).str.upper().replace({"NOT RATED": "NR", "UNRATED": "NR", "N/A": "NR"})
    for r, col in zip(config.RATINGS, RATING_COLS):
        X[col] = (rating == r).astype(int)
    for t, col in zip(config.DISTRIBUTOR_TIERS, DTIER_COLS):
        X[col] = (f["distributor_tier"] == t).astype(int)

    X["runtime"] = pd.to_numeric(f["runtime"], errors="coerce").where(lambda r: r > 0)
    X["is_english"] = (f["original_language"].fillna("en") == "en").astype(int)
    X["log_budget"] = np.log(pd.to_numeric(f["budget"], errors="coerce").where(lambda b: b > 1000))

    X = X.join(star_power(f, history))
    fh = franchise_history(f, history)
    X["is_franchise"] = franchise_flag(f, fh["franchise_n_prior"])
    X = X.join(fh)

    rd = f["release_date"]
    X["days_to_holiday"] = rd.map(days_to_nearest_holiday)
    X["holiday_window"] = (X["days_to_holiday"] <= 3).astype(int)
    X["summer"] = rd.dt.month.between(5, 8).astype(int)
    X["year_end"] = ((rd.dt.month == 12) | ((rd.dt.month == 11) & (rd.dt.day >= 15))).astype(int)
    X["month_sin"] = np.sin(2 * np.pi * rd.dt.month / 12)
    X["month_cos"] = np.cos(2 * np.pi * rd.dt.month / 12)
    X["midweek_open"] = (rd.dt.weekday < 4).astype(int)
    X["pandemic"] = rd.between(config.PANDEMIC_START, config.PANDEMIC_END).astype(int)
    X["post_pandemic"] = (rd > config.PANDEMIC_END).astype(int)

    X = X.join(competition(f, schedule if schedule is not None else history))

    # A big film can dwarf the anchor term and give huge ratios, so the search features are log-scaled.
    X["trends_peak"] = np.log1p(pd.to_numeric(f["trends_peak"], errors="coerce"))
    X["trends_mean"] = np.log1p(pd.to_numeric(f["trends_mean"], errors="coerce"))
    slope = pd.to_numeric(f["trends_slope"], errors="coerce")
    X["trends_slope"] = np.sign(slope) * np.log1p(slope.abs())
    for c in ["yt_views", "yt_likes", "yt_comments", "reddit_posts", "reddit_comments", "wiki_views_28d", "wiki_views_7d"]:
        X[f"log_{c}"] = np.log1p(pd.to_numeric(f[c], errors="coerce"))
    X["yt_like_ratio"] = (pd.to_numeric(f["yt_likes"], errors="coerce") + 1) / (pd.to_numeric(f["yt_views"], errors="coerce") + 100)
    X["yt_days_before"] = pd.to_numeric(f["yt_days_before"], errors="coerce")
    X["reddit_sentiment"] = pd.to_numeric(f["reddit_sentiment"], errors="coerce")
    X["wiki_growth"] = pd.to_numeric(f["wiki_growth"], errors="coerce")
    X["rt_score"], X["metacritic"] = f["rt_score"], f["metacritic"]
    return X.astype(float)


def targets(films: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "log_opening": np.log(films["opening_gross"].clip(lower=1)),
        "log_total": np.log(films["total_gross"].clip(lower=1)),
        "tier": films["tier"],
    }, index=films.index)


def distributor_key(name) -> str:
    """'Sony Pictures Entertainment (SPE)' -> 'sony_pictures_entertainment'."""
    import re
    n = re.sub(r"\(.*?\)", "", str(name)).lower()
    return re.sub(r"[^a-z0-9]+", "_", n).strip("_") or "unknown"


class FeatureTransformer:
    """Fit on training rows: group-median imputation (by distributor tier, falling back to
    the global median), one missing flag per feature family (proposal 3.3), and a one-hot
    column for every distributor with at least MIN_DIST_FILMS training films (proposal 3.3,
    "genre, distributor and rating are one-hot encoded"); rarer ones share `distname_other`."""

    MIN_DIST_FILMS = 15

    def __init__(self, columns: list[str]):
        self.columns = list(columns)
        self.distributors: list[str] = []

    def fit(self, X: pd.DataFrame, group: pd.Series) -> "FeatureTransformer":
        if "distributor" in X:
            counts = X["distributor"].map(distributor_key).value_counts()
            self.distributors = sorted(counts[counts >= self.MIN_DIST_FILMS].index)
        Xc = X[self.columns]
        self.global_median = Xc.median()
        self.group_median = Xc.groupby(group.to_numpy()).median()
        self.flags = {f"missing_{name}": [c for c in cols if c in self.columns]
                      for name, cols in MISSING_GROUPS.items()}
        self.flags = {k: v for k, v in self.flags.items() if v and Xc[v].isna().any().any()}
        return self

    def transform(self, X: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
        dist = X["distributor"].map(distributor_key) if "distributor" in X else pd.Series("unknown", index=X.index)
        X = X.reindex(columns=self.columns).copy()
        out_flags = {k: X[v].isna().any(axis=1).astype(float) for k, v in self.flags.items()}
        g = group.to_numpy()
        for c in self.columns:
            if X[c].isna().any():
                fill = pd.Series(g, index=X.index).map(self.group_median[c]) if c in self.group_median else np.nan
                X[c] = X[c].fillna(fill).fillna(self.global_median.get(c, 0.0)).fillna(0.0)
        for k, v in out_flags.items():
            X[k] = v
        dists = getattr(self, "distributors", [])  # bundles trained before this feature have none
        if dists:
            for d in dists:
                X[f"distname_{d}"] = (dist == d).astype(float).to_numpy()
            X["distname_other"] = (~dist.isin(dists)).astype(float).to_numpy()
        return X

    @property
    def output_columns(self) -> list[str]:
        dists = getattr(self, "distributors", [])
        extra = [f"distname_{d}" for d in dists] + (["distname_other"] if dists else [])
        return self.columns + list(self.flags) + extra
