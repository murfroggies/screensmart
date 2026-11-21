"""Inference for one film, shared by the dashboard: forecast range, tier, confidence, drivers."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import joblib

import numpy as np
import pandas as pd

from . import config
from .acquire.common import Http, best_title_match
from .acquire.sources import (TRENDS_ANCHOR, _window, article_views, parse_trends_csv, search_trailer, tmdb_client,
                              tmdb_lookup, trends_keyword, weekly_interest)
from .config import Paths
from .early import BUNDLE as EARLY_BUNDLE, CUTOFF, early_features, early_trends, early_wiki
from .explain import contributions, film_label
from .features import SIGNAL_FEATURES, build_features, count_earlier_parts, nearest_holiday
from .preprocess import summarise_trends, summarise_wikipedia
from .stage2 import CLASSES, confidence_label, stage2_matrix
from .utils import distributor_tier

OVERRIDABLE = ["n_openings_same_weekend", "n_major_openings_same_weekend", "n_same_genre_same_weekend",
               "franchise_prev_log_open"]


@dataclass
class Forecast:
    point: float
    low: float
    high: float
    tier: str
    proba: dict
    confidence: str
    drivers: pd.DataFrame
    base_value: float
    comparables: pd.DataFrame
    features: pd.Series
    stage: str = "final"
    test: dict = field(default_factory=dict)  # 2024 results of the model that made this forecast
    imputed: frozenset = frozenset()  # model inputs that were blank and filled with a typical value


# When a forecast is made, and so which model makes it. Buzz for the early model ends 29 days
# before release; the final model reads buzz up to the day before.
STAGES = ("facts", "early", "final")


def stage_for(release_date, today=None) -> str:
    """The latest stage whose buzz has fully happened by today."""
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    days_out = (pd.Timestamp(release_date).normalize() - today).days
    return "final" if days_out <= 1 else "early" if days_out <= CUTOFF - 1 else "facts"


COMPETITION = ["n_openings_same_weekend", "n_major_openings_same_weekend", "n_same_genre_same_weekend"]


NEW_FRANCHISE = "(new franchise not in data)"


def match_collection(name, collection_id, tmdb_id, known, parts: pd.DataFrame | None) -> str | None:
    """The franchise name the data uses for a film's TMDb collection, or None if the data doesn't have it.

    TMDb sometimes renames a collection after the data was collected ("The Hunger Games – New Trilogy
    Collection" became "The Hunger Games Prequel Collection"), so a name match alone can miss it. In order:
    the name; the collection id in the collections table; the film itself listed as a part of a collection."""
    known = set(known)
    name = (name or "").strip()
    if name in known:
        return name
    if parts is None or not len(parts):
        return None
    for col, value in (("collection_id", collection_id), ("part_tmdb_id", tmdb_id)):
        v = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if col in parts and pd.notna(v):
            hits = parts.loc[pd.to_numeric(parts[col], errors="coerce") == v, "collection"]
            hits = [c for c in hits.drop_duplicates() if c in known]
            if hits:
                return hits[0]
    return None


class Forecaster:
    def __init__(self, paths: Paths):
        self.paths = paths
        b = joblib.load(paths.models / config.MODEL_BUNDLE)  # not pipeline.load_bundle: lighter imports
        self.s1, self.s2, self.cols, self.summary = b["stage1"], b["stage2"], b["feature_cols"], b["summary"]
        self.history = pd.read_parquet(paths.processed / "films.parquet")
        self.table = pd.read_parquet(paths.processed / "model_table.parquet")
        parts = paths.processed / "collections.parquet"
        self.parts = pd.read_parquet(parts) if parts.exists() else None
        # The release calendar ends with the data; competition after this date is unknown, not zero.
        self.calendar_end = pd.to_datetime(self.history["release_date"]).max()
        early = paths.models / EARLY_BUNDLE
        e = joblib.load(early) if early.exists() else {}
        self.horizons = {k: e[k] for k in ("facts", "early") if k in e}
        self.early_signals = e.get("signals", pd.DataFrame())
        s1t = self.summary["stage1"]
        self.horizons_test = {"final": {**s1t["test"], "coverage_%": s1t["interval"]["coverage_%"],
                                        **{k: self.summary["stage2"]["test"][k] for k in ("accuracy", "macro_F1")}},
                              **{k: h.test for k, h in self.horizons.items()}}
        self._prep_comparables()

    def _prep_comparables(self):
        tf = self.s1.transformer
        X = tf.transform(self.table, self.table["distributor_tier"])
        imp = self.s1.importance
        top = [c for c in (imp.index[:15] if imp is not None else X.columns[:15]) if c in X.columns]
        self._cmp_cols = top
        self._cmp_mu, self._cmp_sd = X[top].mean(), X[top].std().replace(0, 1)
        self._cmp_Z = ((X[top] - self._cmp_mu) / self._cmp_sd).to_numpy()
        w = imp.reindex(top).to_numpy() if imp is not None else np.ones(len(top))
        self._cmp_w = w / w.sum()

    def known_distributors(self) -> list[str]:
        return self.history["distributor"].dropna().value_counts().index.tolist()

    def known_collections(self) -> list[str]:
        if "collection" not in self.history:
            return []
        c = self.history["collection"].dropna()
        return sorted(c[c.astype(str).str.strip() != ""].unique().tolist())

    def franchise_choice(self, name, collection_id=None, tmdb_id=None) -> str:
        """The dashboard's Franchise value for a TMDb collection: the data's name for it, "(none)" when the
        film has no collection, or "(new franchise not in data)"."""
        if not (name or collection_id):
            return "(none)"
        return match_collection(name, collection_id, tmdb_id, self.known_collections(), self.parts) or NEW_FRANCHISE

    def earlier_parts(self, rows: pd.DataFrame, film: dict) -> pd.Series:
        """Choosing a series in the form means "this film follows earlier films in it": it counts
        as a franchise entry when a part of that collection came out before the release date.
        "(new franchise not in data)" (`__new__`) always counts. A series the parts table lacks
        gets NaN, so the flag falls back to earlier entries in the box office history."""
        coll = film.get("collection") or ""
        if not isinstance(coll, str) or not coll.strip():
            return pd.Series(0.0, index=rows.index)
        if coll == "__new__":
            return pd.Series(1.0, index=rows.index)
        if self.parts is None:
            return pd.Series(np.nan, index=rows.index)
        tid = film.get("tmdb_id")
        if (tid is None or pd.isna(tid)) and "tmdb_id" in self.history:  # a replay: the film's own TMDb id
            own = self.history.loc[self.history["film_id"] == film.get("film_id"), "tmdb_id"]
            tid = own.iloc[0] if len(own) else np.nan
        return count_earlier_parts(rows.assign(collection=coll, tmdb_id=tid), self.parts)

    def stages(self) -> list[str]:
        return [k for k in STAGES if k == "final" or k in self.horizons]

    def _design(self, film: dict, overrides: dict | None, stage: str, dates=None):
        """Model inputs for one film, or for the same film on each of `dates`."""
        f = dict(film)
        f.setdefault("film_id", "__new__")
        if isinstance(f.get("genres"), (list, tuple)):
            f["genres"] = "|".join(f["genres"])
        for k in ("cast", "director"):
            if isinstance(f.get(k), (list, tuple)):
                f[k] = "|".join(f[k])
        if not f.get("distributor_tier"):
            f["distributor_tier"] = distributor_tier(f.get("distributor"))
        rows = pd.DataFrame([{**f, "release_date": d} for d in dates] if dates is not None else [f])
        rows["release_date"] = pd.to_datetime(rows["release_date"])
        rows["franchise_earlier_parts"] = self.earlier_parts(rows, f)
        history = self.history[self.history["film_id"] != f["film_id"]]
        X = build_features(rows, history=history, schedule=history)
        # The release calendar ends with the data: competition after it is unknown (imputed like any blank).
        X.loc[(rows["release_date"] > self.calendar_end).to_numpy(), COMPETITION] = np.nan
        for k, v in (overrides or {}).items():
            if k in X and v is not None and not (isinstance(v, float) and np.isnan(v)):
                X[k] = float(v)
        if stage != "final":  # this far out the later buzz doesn't exist yet
            X[SIGNAL_FEATURES] = np.nan
            X = X.join(early_features(rows.set_index(X.index)))
        model = self.horizons.get(stage, self.s1)
        used = model.cols if stage != "final" else list(X.columns)
        imputed = {c for c in X.columns[X.iloc[0].isna().to_numpy()] if c in used}
        X["distributor"] = rows["distributor"].to_numpy() if "distributor" in rows else ""
        X1 = model.transformer.transform(X, rows["distributor_tier"])
        return f, rows, X, X1, model, imputed

    def _score(self, X1: pd.DataFrame, model, stage: str):
        point = model.predict_point(X1)
        lo, hi = model.predict_interval(X1)
        proba = (model if stage != "final" else self.s2).predict_proba(stage2_matrix(X1, point))
        return point, lo, hi, proba / proba.sum(axis=1, keepdims=True)

    def predict(self, film: dict, overrides: dict | None = None, stage: str = "final") -> Forecast:
        stage = stage if stage in self.horizons else "final"
        f, row, X, X1, model, imputed = self._design(film, overrides, stage)
        p, l, h, pr = self._score(X1, model, stage)
        point, lo, hi, proba = float(p[0]), float(l[0]), float(h[0]), pr[0]
        tier = CLASSES[int(np.argmax(proba))]

        res = contributions(model.best, model.models[model.best], X1)
        if res is None and "lightgbm" in model.models:
            res = contributions("lightgbm", model.models["lightgbm"], X1)
        if res is not None:
            c, base = res
            drivers = (pd.DataFrame({"feature": c.columns, "contribution_log": c.iloc[0].to_numpy(),
                                     "value": X1.iloc[0].to_numpy()})
                       .assign(label=lambda d: [film_label(c, v) + (" (blank, filled with median)" if c in imputed else "")
                                                for c, v in zip(d["feature"], d["value"])],
                               pct=lambda d: 100 * (np.exp(d["contribution_log"]) - 1))
                       .sort_values("contribution_log", key=np.abs, ascending=False))
            base_value = float(base[0])
        else:
            drivers, base_value = pd.DataFrame(columns=["feature", "label", "contribution_log", "pct", "value"]), np.nan

        Xc = X1 if stage == "final" else self.s1.transformer.transform(X, row["distributor_tier"])
        return Forecast(np.exp(point), np.exp(lo), np.exp(hi), tier, dict(zip(CLASSES, proba.round(4))),
                        confidence_label(float(proba.max())), drivers, base_value,
                        self.comparables(Xc, exclude=f["film_id"]), X1.iloc[0], stage, self.horizons_test[stage],
                        frozenset(imputed))

    def weekends(self, film: dict, overrides: dict | None = None, stage: str = "final", weeks: int = 4) -> pd.DataFrame:
        """The same film opening on each weekday-matched date up to `weeks` weeks either side.
        Competition comes from the release calendar for every date, so typed-in counts (which
        describe one weekend) are left out; the rest of the film stays as entered."""
        stage = stage if stage in self.horizons else "final"
        rd = pd.Timestamp(film["release_date"]).normalize()
        dates = [rd + pd.Timedelta(weeks=w) for w in range(-weeks, weeks + 1)]
        kept = {k: v for k, v in (overrides or {}).items() if k not in COMPETITION}
        _, rows, X, X1, model, _ = self._design(film, kept, stage, dates)
        point, lo, hi, proba = self._score(X1, model, stage)
        out = pd.DataFrame({"release_date": dates, "shift_weeks": range(-weeks, weeks + 1),
                            "point": np.exp(point), "low": np.exp(lo), "high": np.exp(hi),
                            "tier": np.asarray(CLASSES)[proba.argmax(axis=1)], "p_tier": proba.max(axis=1),
                            "days_to_holiday": X["days_to_holiday"].to_numpy(),
                            **{c: X[c].to_numpy() for c in COMPETITION}})
        out["holiday"] = pd.Series([nearest_holiday(d) for d in dates], dtype=object).fillna("")
        return out

    def comparables(self, X1: pd.DataFrame, k: int = 6, exclude: str | None = None) -> pd.DataFrame:
        z = ((X1[self._cmp_cols] - self._cmp_mu) / self._cmp_sd).to_numpy()[0]
        d = np.sqrt((((self._cmp_Z - z) ** 2) * self._cmp_w).sum(axis=1))
        d[(self.table["film_id"] == exclude).to_numpy()] = np.inf
        idx = np.argsort(d)[:k]
        t = self.table.iloc[idx]
        return pd.DataFrame({"film_id": t["film_id"].to_numpy(), "title": t["title"].to_numpy(), "year": t["year"].to_numpy(),
                             "distributor": t["distributor"].to_numpy(),
                             "opening_$M": (t["opening_gross"] / 1e6).round(2).to_numpy(),
                             "peak_theaters": t["peak_theaters"].astype(int).to_numpy(),
                             "tier": t["tier"].to_numpy()})


def trends_from_csv(text: str, release_date) -> dict:
    """A Google Trends download -> the Trends model inputs, computed exactly as in training: daily values to
    weeks before release (acquire.sources.weekly_interest), then preprocess.summarise_trends for the final
    model and early.early_trends for weeks 8 to 5. A window that isn't over yet gives None for that model."""
    daily, film_col, anchor_col = parse_trends_csv(text)
    return trends_from_daily(daily, film_col, anchor_col, release_date)


class TrendsUnavailable(RuntimeError):
    """Google Trends couldn't be read live (blocked, or pytrends missing)."""


def fetch_trends(title: str, release_date, today=None, client=None) -> dict:
    """Google Trends read live with the collector's query: "<title> movie" against "movie tickets", United
    States, 56 days to 1 day before release (ending today if that is earlier). One attempt, no waiting: Google
    often blocks requests from cloud servers, and then the link-and-upload option is the way."""
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    start, end = _window(release_date)
    end = min(end, today - pd.Timedelta(days=1))
    if end < start:
        raise TrendsUnavailable(f"the 8 weeks before release start on {start:%d %b %Y}")
    kw = trends_keyword(title)
    try:
        if client is None:
            from pytrends.request import TrendReq
            client = TrendReq(hl="en-US", tz=300)  # as the collector
        client.build_payload([kw, TRENDS_ANCHOR], timeframe=f"{start:%Y-%m-%d} {end:%Y-%m-%d}", geo="US")
        daily = client.interest_over_time()
    except ImportError as err:
        raise TrendsUnavailable("Google Trends isn't installed on this copy") from err
    except Exception as err:  # TooManyRequestsError and friends: Google refused this server
        raise TrendsUnavailable("Google blocked the request from this server") from err
    if daily is None or daily.empty:
        raise TrendsUnavailable("Google Trends returned no data for this title")
    return trends_from_daily(daily[[kw, TRENDS_ANCHOR]], kw, TRENDS_ANCHOR, release_date)


def trends_from_daily(daily: pd.DataFrame, film_col: str, anchor_col: str, release_date) -> dict:
    """Daily Trends values -> the model inputs, as in training (see trends_from_csv)."""
    weeks = {w: v for w, v in weekly_interest(daily, film_col, anchor_col, release_date).items() if -8 <= w <= -1}
    if not weeks:
        raise ValueError("None of the file's dates fall in the 8 weeks before this film's release date.")
    final = None
    if -1 in weeks:
        rows = pd.DataFrame([{"film_id": "upload", "week": w, "interest": v[0], "anchor": v[1]} for w, v in weeks.items()])
        final = {k: float(v) for k, v in summarise_trends(rows).iloc[0].items()}
    early = early_trends(weeks) if -5 in weeks else None
    return {"final": final, "early": early or None, "weeks": sorted(weeks), "film_term": film_col}


def fetch_wikipedia(title: str, release_date, today=None) -> dict | None:
    """Live Wikipedia attention for a film (no key): the early window (days -56..-29) for the
    4-weeks-out forecast and the last four weeks (days -28..-1) for the final one. A window that
    hasn't happened yet is left out, with the date it completes: a partial count would read as
    low interest. The final window counts as complete with only its last day missing."""
    rd = pd.Timestamp(release_date).normalize()
    yesterday = pd.Timestamp(today or pd.Timestamp.today()).normalize() - pd.Timedelta(days=1)
    http = Http(min_interval=0.05)
    r = http.get("https://en.wikipedia.org/w/api.php", {"action": "query", "list": "search",
                 "srsearch": f"{title} {rd.year} film", "srlimit": 5, "format": "json"})
    hits = r.json().get("query", {}).get("search", []) if r.ok else []
    best, score = best_title_match(title, rd.year, [{**h, "clean": h["title"].split(" (")[0], "year": None}
                                                    for h in hits], "clean", "year")
    if not best or score < 80:
        return None
    day = pd.Timedelta(days=1)
    out = {"article": best["title"], "early_on": (rd - (CUTOFF - 1) * day).date(), "final_on": (rd - day).date()}
    start, end = rd - 56 * day, min(rd - day, yesterday)
    if end < start:
        return out
    found = article_views(best["title"], start, end, http)  # plus redirects: views under a title used before a rename
    out["article"] = found["article"]
    if not found["views"]:
        return out
    views = {pd.Timestamp(d): v for d, v in found["views"].items()}
    if yesterday >= rd - CUTOFF * day:
        out["early"] = early_wiki(views, rd)
    if yesterday >= rd - 2 * day:
        w = pd.DataFrame({"film_id": "x", "day": [(d - rd).days for d in views], "views": list(views.values())})
        s = summarise_wikipedia(w).iloc[0]
        out["final"] = {"days": int(s["wiki_days"]), "wiki_views_28d": float(s["wiki_views_28d"]),
                        "wiki_views_7d": float(s["wiki_views_7d"]), "wiki_growth": float(s["wiki_growth"])}
    return out


def fetch_tmdb(title: str, release_date) -> dict | None:
    """Film metadata for the dashboard. Returns None when no TMDB_API_KEY is set, {} on no match."""
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        return None
    http, auth = tmdb_client(key)
    return tmdb_lookup(title, pd.Timestamp(release_date).year, http, auth)


def redact(text) -> str:
    """A message with any API key value taken out, safe to show or log."""
    s = str(text)
    for k in ("TMDB_API_KEY", "YOUTUBE_API_KEY", "OMDB_API_KEY"):
        v = os.environ.get(k)
        if v:
            s = s.replace(v, "<key>")
    return s


def find_trailer(title: str, release_date) -> dict | None:
    """The official trailer by the collector's rule, with its counts. None without a key or a trailer.
    Raises acquire.sources.YouTubeQuotaError when the daily quota is used up."""
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        return None
    best = search_trailer(title, release_date, Http(min_interval=0.1), key)
    if not best:
        return {}
    url = f"https://www.youtube.com/watch?v={best['id']}"
    return {"url": url, "title": best["title"], "channel": best.get("channel", ""), **(fetch_youtube(url, release_date) or {})}


def fetch_youtube(url_or_id: str, release_date=None) -> dict | None:
    import re
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        return None
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([\w-]{11})", url_or_id)
    vid = m.group(1) if m else url_or_id.strip()
    r = Http().get("https://www.googleapis.com/youtube/v3/videos",
                   {"key": key, "part": "statistics,snippet", "id": vid}).json()
    items = r.get("items") or []
    if not items:
        return None
    st, sn = items[0]["statistics"], items[0]["snippet"]
    out = {"yt_views": float(st.get("viewCount", 0)), "yt_likes": float(st.get("likeCount", 0)),
           "yt_comments": float(st.get("commentCount", 0))}
    if release_date is not None:
        pub = pd.Timestamp(sn["publishedAt"]).tz_convert(None)
        out["yt_days_before"] = float((pd.Timestamp(release_date) - pub).days)
    return out
