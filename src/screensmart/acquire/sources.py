"""Pre-release signal and metadata collectors (proposal Table 3.1).

Each collector takes the film list, caches one JSON per film under data/<ds>/cache/<source>/,
and writes a flat CSV to data/<ds>/raw/<source>.csv. Collectors whose API key is missing
are skipped with a message. All signal windows end the day before release, so nothing
measured after opening leaks into the forecast.
"""
from __future__ import annotations

import hashlib
import html
import os
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..config import ROOT, Paths
from ..utils import log, normalize_title
from .common import Cache, Http, best_title_match, run_collector

PRE_DAYS = 56  # eight weeks before release


def _window(release_date) -> tuple[pd.Timestamp, pd.Timestamp]:
    rd = pd.Timestamp(release_date)
    return rd - pd.Timedelta(days=PRE_DAYS), rd - pd.Timedelta(days=1)


# --------------------------------------------------------------------------- Wikipedia
WIKI_API = "https://en.wikipedia.org/w/api.php"
PAGEVIEWS = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"


def article_and_redirects(title: str, http: Http) -> tuple[str, list[str]]:
    """The article a title leads to now, and every title that redirects to it.

    A renamed article leaves its old title behind as a redirect. Wikimedia counts a visit under the
    title the reader requested: redirects "aren't counted as views of the actual page"
    (https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/concepts/page-views.html,
    details at https://wikitech.wikimedia.org/wiki/Analytics/Data_Lake/Traffic/Pageviews/Redirects).
    So a film read under its old title before release has those views only on the redirect, and
    adding the redirects' views to the article's never counts a visit twice."""
    params = {"action": "query", "titles": title, "redirects": 1, "prop": "redirects", "rdlimit": "max",
              "rdnamespace": 0, "format": "json"}
    target, redirects = title, []
    while True:
        r = http.get(WIKI_API, params)
        if not r.ok:
            raise RuntimeError(f"redirects HTTP {r.status_code}")
        body = r.json()
        for page in body.get("query", {}).get("pages", {}).values():
            if "missing" not in page:
                target = page.get("title", target)
                redirects += [x["title"] for x in page.get("redirects", [])]
        if "continue" not in body:
            break
        params = {**params, **body["continue"]}
    return target, sorted(set(redirects) - {target})


def daily_views(title: str, start: pd.Timestamp, end: pd.Timestamp, http: Http) -> dict[str, int]:
    """{YYYYMMDD: views} for one title. Days without data are absent (404 = no views in the window)."""
    url = f"{PAGEVIEWS}{title.replace(' ', '_').replace('/', '%2F')}/daily/{start:%Y%m%d}00/{end:%Y%m%d}00"
    r = http.get(url)
    if not r.ok and r.status_code != 404:  # rate limit or outage: raise so the film is retried
        raise RuntimeError(f"pageviews HTTP {r.status_code}")
    return {i["timestamp"][:8]: int(i["views"]) for i in (r.json().get("items", []) if r.ok else [])}


def add_daily_views(series: list[dict]) -> dict[str, int]:
    """Day-by-day sum over titles. A day with no data on any title stays missing, not zero."""
    out: dict[str, int] = {}
    for views in series:
        for day, v in views.items():
            out[day] = out.get(day, 0) + v
    return dict(sorted(out.items()))


def drop_excluded(by_title: dict[str, dict], exclude) -> list[dict]:
    """Each title's views minus the excluded ones. exclude holds (title, until): until None drops the
    title, a YYYY-MM-DD date drops its days up to and including that date (while it was another page)."""
    cut = {t: (u.replace("-", "") if u else None) for t, u in exclude}
    out = []
    for t, v in by_title.items():
        if t in cut:
            v = {} if cut[t] is None else {d: x for d, x in v.items() if d > cut[t]}
        out.append(v)
    return out


def article_views(title: str, start: pd.Timestamp, end: pd.Timestamp, http: Http,
                  extra=(), exclude=()) -> dict:
    """Daily views of a film's article plus every title redirecting to it (old names after a rename).

    extra: more titles to add, for a release-time title that later became a disambiguation page (it is then
    no longer a redirect). exclude: (title, until) pairs for a title that was a different page at the time."""
    article, redirects = article_and_redirects(title, http)
    titles = [article, *redirects, *[t for t in extra if t != article and t not in redirects]]
    by_title = {t: daily_views(t, start, end, http) for t in titles}
    unknown = sorted({t for t, _ in exclude} - set(by_title))
    if unknown:
        log.warning("wikipedia: excluded titles not found for %s: %s", article, unknown)
    # Each title's own views are kept too, so a redirect that was a different page at the time (a
    # disambiguation page that later pointed at the film) can be spotted.
    return {"article": article, "redirects": redirects, "extra": [t for t in titles if t in extra],
            "exclude": [[t, u] for t, u in exclude],
            "views": add_daily_views(drop_excluded(by_title, exclude)),
            "by_title": {t: v for t, v in by_title.items() if v}}


def collect_wikipedia(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame:
    """Daily page views for the film's English Wikipedia article plus every title that redirects to it
    (no key needed).
    Wikimedia throttles clients that give no contact, so set WIKI_CONTACT in .env; without
    it requests are paced at one per 0.6 s, with it at one per 0.3 s."""
    http = Http(min_interval=0.3 if os.environ.get("WIKI_CONTACT") else 0.6)
    manual = wikipedia_manual(paths)
    api = WIKI_API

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
        m = manual.get(row.film_id, {})
        article = m.get("article") or find_article(row.title, rd.year)
        if not article:
            return {}
        start, end = _window(rd)
        # the article plus its redirects (renamed titles), plus or minus the reviewer's titles
        return article_views(article, start, end, http, m.get("extra", []), m.get("exclude", []))

    def to_rows(row, v):
        rd = pd.Timestamp(row.release_date)
        out = []
        for day, views in v.get("views", {}).items():
            out.append({"article": v["article"], "day": (pd.Timestamp(day) - rd).days, "views": views})
        return out

    return run_collector(films, Cache(paths.cache, "wikipedia"), fetch, to_rows,
                         paths.raw / "wikipedia.csv", "wikipedia", limit)


# --------------------------------------------------------------------------- TMDb
TMDB_BASE = "https://api.themoviedb.org/3"


def tmdb_client(key: str) -> tuple[Http, dict]:
    """TMDb hands out a short v3 key and a long v4 read token; accept either."""
    if key.startswith("eyJ"):
        return Http(min_interval=0.05, headers={"Authorization": f"Bearer {key}"}), {}
    return Http(min_interval=0.05), {"api_key": key}


def tmdb_lookup(title: str, year: int, http: Http, auth: dict) -> dict:
    """Best TMDb match for a film, flattened to the raw columns. {} if there is no good match."""
    r = http.get(f"{TMDB_BASE}/search/movie", {**auth, "query": title, "year": year, "region": "US"})
    if r.status_code in (401, 403):
        raise RuntimeError(f"TMDb rejected the key (HTTP {r.status_code})")
    if not r.ok:  # raise so the film is retried, not cached as "no match"
        raise RuntimeError(f"TMDb search HTTP {r.status_code}")
    results = r.json().get("results", [])
    if not results:
        r = http.get(f"{TMDB_BASE}/search/movie", {**auth, "query": title})
        if not r.ok:
            raise RuntimeError(f"TMDb search HTTP {r.status_code}")
        results = r.json().get("results", [])
    best, score = best_title_match(title, year, results, "title", "release_date")
    if not best or score < 80:
        return {}
    return tmdb_details(best["id"], score, http, auth)


def tmdb_details(tmdb_id: int, score: float, http: Http, auth: dict) -> dict:
    """One TMDb film's details, flattened to the raw columns."""
    r = http.get(f"{TMDB_BASE}/movie/{int(tmdb_id)}", {**auth, "append_to_response": "credits,release_dates"})
    if not r.ok:
        raise RuntimeError(f"TMDb details HTTP {r.status_code}")
    d = r.json()
    cert = ""
    for c in d.get("release_dates", {}).get("results", []):
        if c.get("iso_3166_1") == "US":
            certs = [x.get("certification") for x in c.get("release_dates", []) if x.get("certification")]
            cert = certs[0] if certs else ""
    crew = d.get("credits", {}).get("crew", [])
    us_date, _ = us_theatrical_date(d.get("release_dates", {}).get("results", []))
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
        "collection_id": (d.get("belongs_to_collection") or {}).get("id"),  # stays the same when TMDb renames it
        "poster_path": d.get("poster_path") or "",
        "title": d.get("title") or "",
        "release_date": d.get("release_date") or "",  # TMDb's primary date, often not the US one
        "us_release_date": f"{us_date:%Y-%m-%d}" if us_date is not None else "",
        "companies": "|".join(c.get("name", "") for c in d.get("production_companies", []) if c.get("name")),
    }


THEATRICAL, THEATRICAL_LIMITED = 3, 2  # TMDb release_dates types


def us_theatrical_date(results: list) -> tuple[pd.Timestamp | None, str]:
    """The US cinema release date from TMDb's release_dates: the earliest wide theatrical date (type 3), else
    the earliest limited one (type 2). Premieres, digital and TV dates are ignored. (None, "") if neither."""
    for kind, how in ((THEATRICAL, "US theatrical"), (THEATRICAL_LIMITED, "US limited theatrical")):
        dates = [pd.Timestamp(x["release_date"][:10]) for c in results or [] if c.get("iso_3166_1") == "US"
                 for x in c.get("release_dates", []) if x.get("type") == kind and x.get("release_date")]
        if dates:
            return min(dates), how
    return None, ""


def manual_overrides(paths: Paths, source: str, column: str) -> dict:
    """film_id -> value from data/manual/<source>_overrides_<ds>.csv (film_id,<column>): a reviewer
    names the right record, used instead of searching. Move a film's cache file aside to re-fetch it."""
    f = ROOT / "data" / "manual" / f"{source}_overrides_{paths.dataset}.csv"
    if not f.exists():
        return {}
    o = pd.read_csv(f, dtype=str).dropna(subset=["film_id", column])  # other columns may be blank
    return {fid.strip(): v.strip() for fid, v in zip(o["film_id"], o[column]) if v.strip()}


def tmdb_overrides(paths: Paths) -> dict:
    """film_id -> TMDb id from data/manual/tmdb_overrides_<ds>.csv (film_id,tmdb_id)."""
    return {k: int(v) for k, v in manual_overrides(paths, "tmdb", "tmdb_id").items()}


def wikipedia_overrides(paths: Paths) -> dict:
    """film_id -> article from data/manual/wikipedia_overrides_<ds>.csv (film_id,article). Page views stay
    with the title an article had at the time, so a film whose article was renamed after release needs
    the title it had in the eight weeks before."""
    return manual_overrides(paths, "wikipedia", "article")


def _split_titles(cell) -> list[str]:
    return [t.strip() for t in str(cell).split(";") if t.strip()] if isinstance(cell, str) else []


def wikipedia_manual(paths: Paths) -> dict:
    """film_id -> {"article", "extra", "exclude"} from data/manual/wikipedia_overrides_<ds>.csv.

    Columns: film_id, article (blank: search as usual), extra_titles and exclude, both separated by ";".
    extra_titles: release-time titles that later became disambiguation pages, so they are no longer
    redirects but their views in the eight weeks before release were about the film.
    exclude: titles whose views were about something else at the time, each "Title" (all days) or
    "Title until YYYY-MM-DD" (days up to and including that date, before the film took over the title)."""
    f = ROOT / "data" / "manual" / f"wikipedia_overrides_{paths.dataset}.csv"
    if not f.exists():
        return {}
    o = pd.read_csv(f, dtype=str)
    out = {}
    for r in o.to_dict("records"):
        fid = str(r.get("film_id") or "").strip()
        if not fid or fid == "nan":
            continue
        exclude = []
        for e in _split_titles(r.get("exclude")):
            m = re.fullmatch(r"(.+?)\s+until\s+(\d{4}-\d{2}-\d{2})", e)
            exclude.append((m.group(1).strip(), m.group(2)) if m else (e, None))
        article = r.get("article")
        out[fid] = {"article": article.strip() if isinstance(article, str) and article.strip() else None,
                    "extra": _split_titles(r.get("extra_titles")), "exclude": exclude}
    return out


def collect_tmdb(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        log.warning("tmdb: TMDB_API_KEY not set, skipping (metadata will be imputed)")
        return None
    http, auth = tmdb_client(key)
    overrides = tmdb_overrides(paths)

    def fetch(row):
        if row.film_id in overrides:  # a reviewer named the right TMDb film: no search
            return tmdb_details(overrides[row.film_id], 100.0, http, auth)
        return tmdb_lookup(row.title, pd.Timestamp(row.release_date).year, http, auth)

    return run_collector(films, Cache(paths.cache, "tmdb"), fetch, lambda row, v: [v],
                         paths.raw / "tmdb.csv", "tmdb", limit)


def collection_key(name: str) -> str:
    """A file name for a collection: readable slug plus a short hash, so similar names never clash."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60]
    return f"{slug}-{hashlib.md5(name.encode()).hexdigest()[:6]}"


def collection_parts(tmdb_ids, http: Http, auth: dict) -> dict:
    """Every part of the collection one of these films belongs to. TMDb lists the collection on
    each film's own page, so the first film that names it gives the id. {} if none does."""
    for tmdb_id in tmdb_ids:
        r = http.get(f"{TMDB_BASE}/movie/{int(tmdb_id)}", auth)
        if r.status_code in (401, 403):
            raise RuntimeError(f"TMDb rejected the key (HTTP {r.status_code})")
        if r.status_code == 404:
            continue
        if not r.ok:
            raise RuntimeError(f"TMDb details HTTP {r.status_code}")
        coll = r.json().get("belongs_to_collection") or {}
        if not coll.get("id"):
            continue
        c = http.get(f"{TMDB_BASE}/collection/{coll['id']}", auth)
        if not c.ok:
            raise RuntimeError(f"TMDb collection HTTP {c.status_code}")
        return {"collection_id": coll["id"], "tmdb_name": c.json().get("name", coll.get("name", "")),
                "parts": [{"tmdb_id": p.get("id"), "title": p.get("title", ""), "release_date": p.get("release_date") or ""}
                          for p in c.json().get("parts", [])]}
    return {}


def collect_tmdb_collections(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    """All parts (TMDb id, title, release date) of every collection named in raw/tmdb.csv.

    A film's own TMDb page names its collection as soon as any sequel exists, even one made
    years later. The parts list lets the franchise flag ask the question a forecaster could
    have answered on release day: was another film in this series already out?
    `films` is unused: the collections come from the TMDb file. One JSON per collection."""
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        log.warning("tmdb_collections: TMDB_API_KEY not set, skipping")
        return None
    src = paths.raw / "tmdb.csv"
    if not src.exists():
        log.warning("tmdb_collections: %s missing, collect tmdb first", src.name)
        return None
    t = pd.read_csv(src, usecols=["tmdb_id", "collection"]).dropna()
    t = t[t["collection"].astype(str).str.strip() != ""]
    colls = (t.groupby("collection")["tmdb_id"].apply(lambda s: [int(x) for x in s.drop_duplicates()])
             .rename("tmdb_ids").reset_index())
    colls["key"] = colls["collection"].map(collection_key)
    http, auth = tmdb_client(key)

    def to_rows(row, v):
        return [{"collection_id": v["collection_id"], "part_tmdb_id": p["tmdb_id"], "part_title": p["title"],
                 "part_release_date": p["release_date"]} for p in v.get("parts", [])]

    return run_collector(colls, Cache(paths.cache, "tmdb_collections"),
                         lambda row: collection_parts(row.tmdb_ids, http, auth), to_rows,
                         paths.raw / "tmdb_collections.csv", "tmdb_collections", limit,
                         key="key", id_cols=("collection",))


# --------------------------------------------------------------------------- YouTube
NOT_A_TRAILER = re.compile(r"\b(reaction|review|explained|breakdown|fan made|fanmade|concept|parody|recap|ending|honest)\b")


def pick_trailer(title: str, items: list[dict]) -> dict | None:
    """The film's trailer among search results: every word of the film's title must appear in the video title,
    which also has to say 'trailer'. YouTube titles carry extra words ('21 Bridges (2019 Movie) Official
    Trailer'), so whole-string similarity rejects good matches, while 'every word present' still rejects
    unrelated videos. Videos saying 'official trailer' win; among several, the earliest published (the film's
    first official trailer), because YouTube's search order changes from one call to the next."""
    def clean(text: str) -> str:  # straight and curly apostrophes must compare equal
        return normalize_title(html.unescape(text).replace("\u2019", "").replace("'", ""))

    wanted = set(clean(title).split())
    official, other = [], []
    for i, item in enumerate(items):
        video = clean(item["title"])
        words = set(video.split())
        if not wanted or not wanted <= words or "trailer" not in words or NOT_A_TRAILER.search(video):
            continue
        (official if "official trailer" in video else other).append((i, item))

    def earliest(group):  # undated videos keep their search order, after dated ones
        return min(group, key=lambda p: (str(p[1].get("published") or "~"), p[0]))[1] if group else None
    return earliest(official) or earliest(other)


YOUTUBE_BASE = "https://www.googleapis.com/youtube/v3"


class YouTubeQuotaError(RuntimeError):
    """YouTube's daily API quota is used up (it resets at midnight Pacific time)."""


def search_trailer(title: str, release_date, http: Http, key: str) -> dict | None:
    """The film's official trailer by the collector's rule: a search for "<title> official trailer" among
    videos published from 300 days before the buzz window to the day before release, top 5 results, then
    pick_trailer. Each search costs 100 of the free 10,000 daily quota units."""
    start, end = _window(release_date)
    start = start - pd.Timedelta(days=300)  # trailers often drop months ahead
    r = http.get(f"{YOUTUBE_BASE}/search", {
        "key": key, "part": "snippet", "type": "video", "maxResults": 5,
        "q": f"{title} official trailer",
        "publishedAfter": f"{start:%Y-%m-%dT00:00:00Z}", "publishedBefore": f"{end:%Y-%m-%dT23:59:59Z}",
    }, retries=1)
    if not r.ok:  # usually the daily quota: raise so a collector run retries the film rather than caching "none"
        reasons = {e.get("reason") for e in (r.json().get("error", {}).get("errors") or [])} if r.content else set()
        if r.status_code == 403 and reasons & {"quotaExceeded", "dailyLimitExceeded"}:
            raise YouTubeQuotaError("YouTube's daily limit is used up; it resets at midnight Pacific time")
        raise RuntimeError(f"search HTTP {r.status_code}; quota resets at midnight Pacific time")
    items = [{"title": i["snippet"]["title"], "id": i["id"]["videoId"], "published": i["snippet"]["publishedAt"],
              "channel": i["snippet"].get("channelTitle", "")} for i in r.json().get("items", [])]
    return pick_trailer(title, items)


def collect_youtube(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    """Official trailer stats. Note: search costs 100 quota units, so the free 10,000/day
    quota covers about 95 films per day; the cache lets the run resume tomorrow.
    View counts are as of collection time, not release day (a documented limitation)."""
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        log.warning("youtube: YOUTUBE_API_KEY not set, skipping")
        return None
    http = Http(min_interval=0.1)
    base = YOUTUBE_BASE

    def fetch(row):
        best = search_trailer(row.title, row.release_date, http, key)
        if not best:
            return {}
        v = http.get(f"{base}/videos", {"key": key, "part": "statistics", "id": best["id"]})
        if not v.ok:
            raise RuntimeError(f"videos HTTP {v.status_code}")
        st = (v.json().get("items") or [{}])[0].get("statistics", {})
        return {"video_id": best["id"], "video_title": html.unescape(best["title"]), "published_at": best["published"],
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
TRENDS_ANCHOR = "movie tickets"
TRENDS_PAUSE_SECONDS = 6
TRENDS_BLOCK_WAITS = (60, 180)  # seconds to wait after Google blocks a request, before giving up on it


def weekly_interest(df: pd.DataFrame, keyword: str, anchor: str, release_date) -> dict:
    """Daily Trends rows -> {week: [film interest, anchor interest]}, where week -1 is the
    seven days just before release, -2 the seven before that, and so on down to -8."""
    rd = pd.Timestamp(release_date)
    d = df[df.index < rd]  # nothing from release day onwards may reach the forecast
    weeks = ((d.index - rd).days // 7).astype(int)
    means = d[[keyword, anchor]].astype(float).groupby(weeks).mean()
    return {int(w): [float(row[keyword]), float(row[anchor])] for w, row in means.iterrows()}


def trends_keyword(title: str) -> str:
    """The search term the collector asks Google Trends about for a film."""
    return f"{title} movie"[:100]


def trends_explore_url(title: str, release_date) -> str:
    """A trends.google.com link with the same query the collector makes: the film's term and the anchor,
    United States, from 56 days to 1 day before release. Google scales each download to 0-100 over that
    window, so the window must match for the numbers to mean the same as in training."""
    from urllib.parse import quote
    start, end = _window(release_date)
    q = ",".join(quote(t) for t in (trends_keyword(title), TRENDS_ANCHOR))
    return f"https://trends.google.com/trends/explore?date={start:%Y-%m-%d}%20{end:%Y-%m-%d}&geo=US&q={q}&hl=en-US"


def parse_trends_csv(text: str) -> tuple[pd.DataFrame, str, str]:
    """The CSV that trends.google.com downloads -> (daily values indexed by date, film column, anchor column).

    The file starts with lines such as "Category: All categories" and a blank line before the header row.
    "<1" means interest above zero but below 1; it is read as 0, which is how the collector's data
    (pytrends) records it."""
    import csv
    import io
    rows = [r for r in csv.reader(io.StringIO(text.lstrip("﻿"))) if any(c.strip() for c in r)]
    start = next((i for i, r in enumerate(rows)
                  if len(r) >= 2 and i + 1 < len(rows) and pd.notna(pd.to_datetime(rows[i + 1][0], errors="coerce"))
                  and pd.isna(pd.to_datetime(r[0], errors="coerce"))), None)
    if start is None:
        raise ValueError("This doesn't look like a Google Trends download: no date column found.")
    header = [h.strip() for h in rows[start]]
    anchor_col = next((h for h in header[1:] if h.lower().startswith(TRENDS_ANCHOR)), None)
    if anchor_col is None:
        raise ValueError(f'The file has no "{TRENDS_ANCHOR}" column. Compare the film with "{TRENDS_ANCHOR}".')
    film_col = next((h for h in header[1:] if h != anchor_col), None)
    if film_col is None:
        raise ValueError("The file has no column for the film.")
    body = [r for r in rows[start + 1:] if len(r) >= len(header)]
    df = pd.DataFrame([r[:len(header)] for r in body], columns=header)
    df.index = pd.to_datetime(df.pop(header[0]))
    for c in df.columns:
        df[c] = pd.to_numeric(df[c].str.strip().replace("<1", "0"), errors="coerce")
    return df[[film_col, anchor_col]], film_col, anchor_col


def collect_trends(films: pd.DataFrame, paths: Paths, limit: int | None = None) -> pd.DataFrame | None:
    """Weekly US search interest over the eight weeks before release.

    Each film is queried together with a fixed anchor term so that values are on a
    comparable scale across films (Google rescales every request to 0-100).
    pytrends is unofficial and rate-limited: expect pauses, and rerun to resume.
    Common-word titles ('Together') also pick up unrelated searches, a known limitation.
    """
    try:
        from pytrends.exceptions import TooManyRequestsError
        from pytrends.request import TrendReq
    except ImportError:
        log.warning("trends: pytrends not installed, skipping")
        return None
    py = TrendReq(hl="en-US", tz=300)

    def fetch(row):
        start, end = _window(row.release_date)
        kw = trends_keyword(row.title)
        for wait in (*TRENDS_BLOCK_WAITS, None):
            try:
                py.build_payload([kw, TRENDS_ANCHOR], timeframe=f"{start:%Y-%m-%d} {end:%Y-%m-%d}", geo="US")
                df = py.interest_over_time()
                break
            except TooManyRequestsError:
                if wait is None:
                    raise
                log.info("trends: blocked by Google, waiting %ds", wait)
                time.sleep(wait)
        time.sleep(TRENDS_PAUSE_SECONDS)
        return {"weeks": weekly_interest(df, kw, TRENDS_ANCHOR, row.release_date) if not df.empty else {}}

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
        r = http.get("https://www.omdbapi.com/", {"apikey": key, "t": row.title, "y": pd.Timestamp(row.release_date).year})
        d = r.json()
        if d.get("Response") != "True":
            if "not found" in str(d.get("Error", "")).lower():
                return {}
            raise RuntimeError(f"OMDb HTTP {r.status_code}: {d.get('Error')}")  # bad key or daily limit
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
    "tmdb_collections": collect_tmdb_collections,
    "youtube": collect_youtube,
    "reddit": collect_reddit,
    "trends": collect_trends,
    "omdb": collect_omdb,
}


def collected_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
