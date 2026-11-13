"""Inference for one film, shared by the dashboard: forecast range, tier, confidence, drivers."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .acquire.common import Http, best_title_match
from .acquire.sources import tmdb_client, tmdb_lookup
from .config import Paths
from .explain import contributions, film_label
from .features import build_features
from .pipeline import load_bundle
from .preprocess import summarise_wikipedia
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


COMPETITION = ["n_openings_same_weekend", "n_major_openings_same_weekend", "n_same_genre_same_weekend"]


class Forecaster:
    def __init__(self, paths: Paths):
        self.paths = paths
        b = load_bundle(paths)
        self.s1, self.s2, self.cols, self.summary = b["stage1"], b["stage2"], b["feature_cols"], b["summary"]
        self.history = pd.read_parquet(paths.processed / "films.parquet")
        self.table = pd.read_parquet(paths.processed / "model_table.parquet")
        # The release calendar ends with the data; competition after this date is unknown, not zero.
        self.calendar_end = pd.to_datetime(self.history["release_date"]).max()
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

    def predict(self, film: dict, overrides: dict | None = None) -> Forecast:
        f = dict(film)
        f.setdefault("film_id", "__new__")
        if isinstance(f.get("genres"), (list, tuple)):
            f["genres"] = "|".join(f["genres"])
        for k in ("cast", "director"):
            if isinstance(f.get(k), (list, tuple)):
                f[k] = "|".join(f[k])
        if not f.get("distributor_tier"):
            f["distributor_tier"] = distributor_tier(f.get("distributor"))
        row = pd.DataFrame([f])
        row["release_date"] = pd.to_datetime(row["release_date"])
        history = self.history[self.history["film_id"] != f["film_id"]]
        X = build_features(row, history=history, schedule=history)
        if row["release_date"].iloc[0] > self.calendar_end:  # imputed like any blank, unless overridden below
            X[COMPETITION] = np.nan
        for k, v in (overrides or {}).items():
            if k in X and v is not None and not (isinstance(v, float) and np.isnan(v)):
                X[k] = float(v)

        imputed = set(X.columns[X.iloc[0].isna().to_numpy()])
        X["distributor"] = row["distributor"].to_numpy() if "distributor" in row else ""
        X1 = self.s1.transformer.transform(X, row["distributor_tier"])
        point = float(self.s1.predict_point(X1)[0])
        lo, hi = (float(a[0]) for a in self.s1.predict_interval(X1))
        proba = self.s2.predict_proba(stage2_matrix(X1, np.array([point])))[0]
        proba = proba / proba.sum()
        tier = CLASSES[int(np.argmax(proba))]

        res = contributions(self.s1.best, self.s1.models[self.s1.best], X1)
        if res is None and "lightgbm" in self.s1.models:
            res = contributions("lightgbm", self.s1.models["lightgbm"], X1)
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

        return Forecast(np.exp(point), np.exp(lo), np.exp(hi), tier, dict(zip(CLASSES, proba.round(4))),
                        confidence_label(float(proba.max())), drivers, base_value,
                        self.comparables(X1, exclude=f["film_id"]), X1.iloc[0])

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


def fetch_wikipedia(title: str, release_date) -> dict | None:
    """Live four-week Wikipedia attention for a film (no key). For a release whose four weeks
    aren't over yet, returns only the article and the date the window completes: a partial
    count would read as low interest."""
    rd = pd.Timestamp(release_date)
    http = Http(min_interval=0.05)
    r = http.get("https://en.wikipedia.org/w/api.php", {"action": "query", "list": "search",
                 "srsearch": f"{title} {rd.year} film", "srlimit": 5, "format": "json"})
    hits = r.json().get("query", {}).get("search", []) if r.ok else []
    best, score = best_title_match(title, rd.year, [{**h, "clean": h["title"].split(" (")[0], "year": None}
                                                    for h in hits], "clean", "year")
    if not best or score < 80:
        return None
    end = min(rd - pd.Timedelta(days=1), pd.Timestamp.today().normalize() - pd.Timedelta(days=1))
    start = rd - pd.Timedelta(days=56)
    if end < rd - pd.Timedelta(days=1):  # the 4 weeks the model was trained on haven't all happened yet
        return {"article": best["title"], "complete": False, "complete_on": (rd - pd.Timedelta(days=1)).date()}
    if end <= start:
        return None
    art = best["title"].replace(" ", "_").replace("/", "%2F")
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
           f"{art}/daily/{start:%Y%m%d}00/{end:%Y%m%d}00")
    items = http.get(url).json().get("items", [])
    if not items:
        return None
    w = pd.DataFrame({"film_id": "x", "day": [(pd.Timestamp(i["timestamp"][:8]) - rd).days for i in items],
                      "views": [i["views"] for i in items]})
    s = summarise_wikipedia(w).iloc[0]
    return {"article": best["title"], "days": int(s["wiki_days"]), "wiki_views_28d": float(s["wiki_views_28d"]),
            "wiki_views_7d": float(s["wiki_views_7d"]), "wiki_growth": float(s["wiki_growth"])}


def fetch_tmdb(title: str, release_date) -> dict | None:
    """Film metadata for the dashboard. Returns None when no TMDB_API_KEY is set, {} on no match."""
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        return None
    http, auth = tmdb_client(key)
    return tmdb_lookup(title, pd.Timestamp(release_date).year, http, auth)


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
