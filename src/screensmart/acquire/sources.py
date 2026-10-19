"""Pre-release signal and metadata collectors (proposal Table 3.1).

Each collector takes the film list, caches one JSON per film under data/<ds>/cache/<source>/,
and writes a flat CSV to data/<ds>/raw/<source>.csv. Collectors whose API key is missing
are skipped with a message. All signal windows end the day before release, so nothing
measured after opening leaks into the forecast.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..config import Paths
from ..utils import log
from .common import Cache, Http, best_title_match, run_collector

PRE_DAYS = 56  # eight weeks before release


def _window(release_date) -> tuple[pd.Timestamp, pd.Timestamp]:
    rd = pd.Timestamp(release_date)
    return rd - pd.Timedelta(days=PRE_DAYS), rd - pd.Timedelta(days=1)


# --------------------------------------------------------------------------- Wikipedia
def collect_wikipedia(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame:
    """Daily page views for the film's English Wikipedia article (no key needed).
    Wikimedia throttles clients that give no contact, so set WIKI_CONTACT in .env; without
    it requests are paced at one per 0.6 s, with it at one per 0.3 s."""
    http = Http(min_interval=0.3 if os.environ.get("WIKI_CONTACT") else 0.6)
    api = "https://en.wikipedia.org/w/api.php"

    def find_article(title: str, year: int) -> str | None:
        r = http.get(api, {"action": "query", "list": "search", "srsearch": f"{title} {year} film",
                           "srlimit": 5, "format": "json"})
        if not r.ok:  # rate limit or outage: raise so the film is retried, not cached as "no article"
            raise RuntimeError(f"search HTTP {r.status_code}")
        hits = r.json().get("query", {}).get("search", [])
        for h in hits:  # Wikipedia film articles carry the year in a disambiguator or snippet
            h["year"] = year if (str(year) in h["title"] or str(year) in h.get("snippet", "")) else None
        best, score = best_title_match(title, year, [{**h, "clean": h["title"].split(" (")[0]} for h in hits],
                                       "clean", "year")
        return best["title"] if best and score >= 80 else None

    def fetch(row):
        rd = pd.Timestamp(row.release_date)
        article = find_article(row.title, rd.year)
        if not article:
            return {}
        start, end = _window(rd)
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
               f"{article.replace(' ', '_').replace('/', '%2F')}/daily/{start:%Y%m%d}00/{end:%Y%m%d}00")
        r = http.get(url)
        if not r.ok and r.status_code != 404:  # 404 = article exists but has no views in the window
            raise RuntimeError(f"pageviews HTTP {r.status_code}")
        items = r.json().get("items", []) if r.ok else []
        return {"article": article, "views": {i["timestamp"][:8]: i["views"] for i in items}}

    def to_rows(row, v):
        rd = pd.Timestamp(row.release_date)
        out = []
        for day, views in v.get("views", {}).items():
            out.append({"article": v["article"], "day": (pd.Timestamp(day) - rd).days, "views": views})
        return out

    return run_collector(films, Cache(paths.cache, "wikipedia"), fetch, to_rows,
                         paths.raw / "wikipedia.csv", "wikipedia", limit)


# --------------------------------------------------------------------------- TMDb
def collect_tmdb(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        log.warning("tmdb: TMDB_API_KEY not set, skipping (metadata will be imputed)")
        return None
    http = Http(min_interval=0.05)
    base = "https://api.themoviedb.org/3"

    def fetch(row):
        year = pd.Timestamp(row.release_date).year
        r = http.get(f"{base}/search/movie", {"api_key": key, "query": row.title, "year": year, "region": "US"})
        results = r.json().get("results", []) if r.ok else []
        if not results:
            r = http.get(f"{base}/search/movie", {"api_key": key, "query": row.title})
            results = r.json().get("results", []) if r.ok else []
        best, score = best_title_match(row.title, year, results, "title", "release_date")
        if not best or score < 80:
            return {}
        d = http.get(f"{base}/movie/{best['id']}",
                     {"api_key": key, "append_to_response": "credits,release_dates"}).json()
        cert = ""
        for c in d.get("release_dates", {}).get("results", []):
            if c.get("iso_3166_1") == "US":
                certs = [x.get("certification") for x in c.get("release_dates", []) if x.get("certification")]
                cert = certs[0] if certs else ""
        crew = d.get("credits", {}).get("crew", [])
        return {
            "tmdb_id": d.get("id"),
            "match_score": score,
            "genres": "|".join(g["name"] for g in d.get("genres", [])),
            "runtime": d.get("runtime"),
            "budget": d.get("budget") or None,
            "original_language": d.get("original_language"),
            "certification": cert,
            "cast": "|".join(c["name"] for c in d.get("credits", {}).get("cast", [])[:3]),
            "director": "|".join(c["name"] for c in crew if c.get("job") == "Director"),
            "collection": (d.get("belongs_to_collection") or {}).get("name", ""),
        }

    return run_collector(films, Cache(paths.cache, "tmdb"), fetch, lambda row, v: [v],
                         paths.raw / "tmdb.csv", "tmdb", limit)


# --------------------------------------------------------------------------- YouTube
def collect_youtube(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    """Official trailer stats. Note: search costs 100 quota units, so the free 10,000/day
    quota covers about 95 films per day; the cache lets the run resume tomorrow.
    View counts are as of collection time, not release day (a documented limitation)."""
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        log.warning("youtube: YOUTUBE_API_KEY not set, skipping")
        return None
    http = Http(min_interval=0.1)
    base = "https://www.googleapis.com/youtube/v3"

    def fetch(row):
        start, end = _window(row.release_date)
        start = start - pd.Timedelta(days=300)  # trailers often drop months ahead
        r = http.get(f"{base}/search", {
            "key": key, "part": "snippet", "type": "video", "maxResults": 5,
            "q": f"{row.title} official trailer",
            "publishedAfter": f"{start:%Y-%m-%dT00:00:00Z}", "publishedBefore": f"{end:%Y-%m-%dT23:59:59Z}",
        })
        if r.status_code == 403:
            raise RuntimeError("quota exhausted; rerun tomorrow")
        items = r.json().get("items", []) if r.ok else []
        cands = [{"title": i["snippet"]["title"].lower().replace("official trailer", ""), "year": None,
                  "id": i["id"]["videoId"], "published": i["snippet"]["publishedAt"]} for i in items]
        best, score = best_title_match(row.title, pd.Timestamp(row.release_date).year, cands, "title", "year")
        if not best or score < 50:
            return {}
        s = http.get(f"{base}/videos", {"key": key, "part": "statistics", "id": best["id"]}).json()
        st = (s.get("items") or [{}])[0].get("statistics", {})
        return {"video_id": best["id"], "published_at": best["published"],
                "views": st.get("viewCount"), "likes": st.get("likeCount"), "comments": st.get("commentCount")}

    return run_collector(films, Cache(paths.cache, "youtube"), fetch, lambda row, v: [v],
                         paths.raw / "youtube.csv", "youtube", limit)


# --------------------------------------------------------------------------- Reddit
def collect_reddit(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    cid, secret = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
    if not (cid and secret):
        log.warning("reddit: REDDIT_CLIENT_ID/SECRET not set, skipping")
        return None
    import praw
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    reddit = praw.Reddit(client_id=cid, client_secret=secret,
                         user_agent=os.environ.get("REDDIT_USER_AGENT", "screensmart-capstone/0.1"))
    sia = SentimentIntensityAnalyzer()

    def fetch(row):
        start, end = _window(row.release_date)
        lo, hi = start.timestamp() + 28 * 86400, end.timestamp() + 86400  # last four weeks
        posts, comments, sentiments = 0, 0, []
        for sub in ("movies", "boxoffice", "trailers"):
            for p in reddit.subreddit(sub).search(f'title:"{row.title}"', sort="new", time_filter="all", limit=100):
                if lo <= p.created_utc < hi:
                    posts += 1
                    comments += p.num_comments
                    sentiments.append(sia.polarity_scores(p.title)["compound"])
        return {"posts": posts, "comments": comments,
                "sentiment": float(np.mean(sentiments)) if sentiments else None, "_ok": True}

    return run_collector(films, Cache(paths.cache, "reddit"), fetch,
                         lambda row, v: [{k: v[k] for k in ("posts", "comments", "sentiment")}],
                         paths.raw / "reddit.csv", "reddit", limit)


# --------------------------------------------------------------------------- Google Trends
def collect_trends(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    """Weekly US search interest over the eight weeks before release.

    Each film is queried together with a fixed anchor term so that values are on a
    comparable scale across films (Google rescales every request to 0-100).
    pytrends is unofficial and rate-limited: expect pauses, and rerun to resume.
    """
    try:
        from pytrends.request import TrendReq
    except ImportError:
        log.warning("trends: pytrends not installed, skipping")
        return None
    anchor = "movie tickets"
    py = TrendReq(hl="en-US", tz=300)

    def fetch(row):
        start, end = _window(row.release_date)
        kw = f"{row.title} movie"[:100]
        py.build_payload([kw, anchor], timeframe=f"{start:%Y-%m-%d} {end:%Y-%m-%d}", geo="US")
        df = py.interest_over_time()
        time.sleep(3)
        if df.empty:
            return {"weeks": {}}
        weekly = df[[kw, anchor]].resample("W").mean()
        rd = pd.Timestamp(row.release_date)
        return {"weeks": {int((ts - rd).days // 7): [float(a), float(b)] for ts, (a, b) in weekly.iterrows()}}

    def to_rows(row, v):
        return [{"week": int(w), "interest": vals[0], "anchor": vals[1]} for w, vals in v.get("weeks", {}).items()]

    return run_collector(films, Cache(paths.cache, "trends"), fetch, to_rows,
                         paths.raw / "trends.csv", "trends", limit)


# --------------------------------------------------------------------------- OMDb
def collect_omdb(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    key = os.environ.get("OMDB_API_KEY")
    if not key:
        log.warning("omdb: OMDB_API_KEY not set, skipping")
        return None
    http = Http(min_interval=0.1)

    def fetch(row):
        d = http.get("https://www.omdbapi.com/", {"apikey": key, "t": row.title,
                                                  "y": pd.Timestamp(row.release_date).year}).json()
        if d.get("Response") != "True":
            return {}
        rt = next((r["Value"] for r in d.get("Ratings", []) if r["Source"] == "Rotten Tomatoes"), None)
        meta = d.get("Metascore")
        return {"rt_score": float(rt.rstrip("%")) if rt else None,
                "metacritic": float(meta) if meta and meta != "N/A" else None,
                "imdb_rating": float(d["imdbRating"]) if d.get("imdbRating", "N/A") != "N/A" else None,
                "rated": d.get("Rated")}

    return run_collector(films, Cache(paths.cache, "omdb"), fetch, lambda row, v: [v],
                         paths.raw / "omdb.csv", "omdb", limit)


COLLECTORS = {
    "wikipedia": collect_wikipedia,
    "tmdb": collect_tmdb,
    "youtube": collect_youtube,
    "reddit": collect_reddit,
    "trends": collect_trends,
    "omdb": collect_omdb,
}


def collected_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
