"""Fill a new film's form in one go: TMDb details, the franchise and its previous film from our data, a
distributor guess, Wikipedia views, the official trailer's counts and Google Trends.

Nothing here changes a model. The lookups are passed in as functions, so the dashboard can cache them and the
tests can replace them. Every value lands in an ordinary form box the user can still edit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from . import config
from .acquire.sources import TMDB_BASE, YouTubeQuotaError
from .features import distributor_key
from .predict import NEW_FRANCHISE, TrendsUnavailable, redact

UPCOMING_WEEKS = 8

# Production company (as distributor_key normalises it) -> the US distributor as Box Office Mojo names it now.
# Studios release their labels' films; the first company TMDb lists that appears here wins.
STUDIO_DISTRIBUTORS = {
    **dict.fromkeys(["lionsgate", "lions_gate_films", "lionsgate_films", "summit_entertainment"], "Lionsgate"),
    **dict.fromkeys(["universal_pictures", "illumination", "illumination_entertainment", "dreamworks_animation"],
                    "Universal Pictures"),
    **dict.fromkeys(["warner_bros_pictures", "warner_bros", "new_line_cinema", "dc_studios", "dc_films",
                     "warner_bros_pictures_animation", "warner_bros_animation"], "Warner Bros."),
    **dict.fromkeys(["walt_disney_pictures", "walt_disney_animation_studios", "pixar", "marvel_studios",
                     "lucasfilm", "lucasfilm_ltd"], "Walt Disney Studios Motion Pictures"),
    **dict.fromkeys(["20th_century_studios", "twentieth_century_fox", "20th_century_fox"], "20th Century Studios"),
    **dict.fromkeys(["searchlight_pictures", "fox_searchlight_pictures"], "Searchlight Pictures"),
    **dict.fromkeys(["columbia_pictures", "sony_pictures", "sony_pictures_animation", "screen_gems",
                     "tristar_pictures", "sony_pictures_releasing", "stage_6_films"], "Sony Pictures Releasing"),
    "sony_pictures_classics": "Sony Pictures Classics",
    **dict.fromkeys(["paramount_pictures", "paramount_animation", "nickelodeon_movies"], "Paramount Pictures"),
    **dict.fromkeys(["amazon_mgm_studios", "amazon_studios", "metro_goldwyn_mayer", "mgm"], "Amazon MGM Studios"),
    "focus_features": "Focus Features",
    "angel_studios": "Angel Studios",
    "bleecker_street": "Bleecker Street Media",
}


def guess_distributor(companies, known) -> tuple[str | None, str | None]:
    """(US distributor, the production company it came from), or (None, None). A guess: production companies
    are not always the distributor, so the dashboard asks the user to check it."""
    by_key = {}
    for name in known:  # the first spelling listed wins (known is ordered most used first)
        by_key.setdefault(distributor_key(name), name)
    for company in [c for c in companies if c]:
        key = distributor_key(company)
        if key in STUDIO_DISTRIBUTORS:
            return STUDIO_DISTRIBUTORS[key], company
        if key in by_key and key not in ("unknown", ""):
            return by_key[key], company
    return None, None


def previous_opening(history: pd.DataFrame, collection: str, release_date) -> dict | None:
    """The most recent earlier film of the collection in our data and its opening weekend: the same rule the
    model uses for "previous franchise film's opening" (features.franchise_history)."""
    if not collection or "collection" not in history:
        return None
    h = history.dropna(subset=["opening_gross"])
    g = h[(h["collection"] == collection) & (pd.to_datetime(h["release_date"]) < pd.Timestamp(release_date))]
    if g.empty:
        return None
    last = g.sort_values("release_date").iloc[-1]
    return {"title": last["title"], "opening": float(last["opening_gross"]),
            "release_date": pd.Timestamp(last["release_date"])}


def order_results(results: list[dict], today) -> list[dict]:
    """Search results with upcoming releases first (soonest first), then the rest (most popular first)."""
    today = pd.Timestamp(today).normalize()

    def when(r):
        d = pd.to_datetime(r.get("release_date") or None, errors="coerce")
        return d
    upcoming = sorted([r for r in results if pd.notna(when(r)) and when(r) >= today], key=when)
    rest = sorted([r for r in results if r not in upcoming], key=lambda r: -float(r.get("popularity") or 0))
    return upcoming + rest


def _film(r: dict) -> dict:
    d = pd.to_datetime(r.get("release_date") or None, errors="coerce")
    return {"tmdb_id": r["id"], "title": r.get("title", ""), "release_date": r.get("release_date") or "",
            "year": int(d.year) if pd.notna(d) else None, "poster_path": r.get("poster_path") or "",
            "popularity": r.get("popularity") or 0}


def search_films(query: str, http, auth: dict, today, limit: int = 8) -> list[dict]:
    """TMDb title search, US dates, upcoming releases first."""
    r = http.get(f"{TMDB_BASE}/search/movie", {**auth, "query": query, "region": "US", "include_adult": "false"})
    if not r.ok:
        raise RuntimeError(f"TMDb search HTTP {r.status_code}")
    return order_results([_film(x) for x in r.json().get("results", [])], today)[:limit]


def upcoming_films(http, auth: dict, today, weeks: int = UPCOMING_WEEKS, max_pages: int = 5) -> list[dict]:
    """US releases in the next `weeks` weeks from TMDb's /movie/upcoming (region=US), soonest first."""
    today = pd.Timestamp(today).normalize()
    last = today + pd.Timedelta(weeks=weeks)
    out, seen = [], set()
    for page in range(1, max_pages + 1):
        r = http.get(f"{TMDB_BASE}/movie/upcoming", {**auth, "region": "US", "page": page})
        if not r.ok:
            raise RuntimeError(f"TMDb upcoming HTTP {r.status_code}")
        body = r.json()
        for x in body.get("results", []):
            d = pd.to_datetime(x.get("release_date") or None, errors="coerce")
            if pd.notna(d) and today <= d <= last and x["id"] not in seen:
                seen.add(x["id"])
                out.append(_film(x))
        if page >= body.get("total_pages", 1):
            break
    return sorted(out, key=lambda f: (f["release_date"], -float(f["popularity"])))


@dataclass
class Autofill:
    fields: dict  # form field name (without the f_ prefix) -> value
    extra: dict = field(default_factory=dict)  # other session values, e.g. the trailer link
    filled: list = field(default_factory=list)  # "what: where it came from"
    check: list = field(default_factory=list)  # guessed or missing, for the user to check


def _m(x: float) -> str:
    return f"${x / 1e6:,.1f}M" if x >= 1e6 else f"${x / 1e3:,.0f}K"


def autofill_film(details: dict, *, known_distributors, franchise_choice, history: pd.DataFrame, stages,
                  wikipedia, trailer, trends, today, stage_for) -> Autofill:
    """Every form value for one TMDb film. `details` is acquire.sources.tmdb_details output. The lookups are
    functions of (title, release date); each failure becomes a "please check" line instead of an error."""
    a = Autofill(fields={})
    f, filled, check = a.fields, a.filled, a.check
    title = details.get("title") or ""
    f["title"] = title
    f["tmdb_id"] = details.get("tmdb_id")
    f["poster"] = details.get("poster_path") or None

    # Release date: the US cinema date, else TMDb's main date.
    us = pd.to_datetime(details.get("us_release_date") or None, errors="coerce")
    main = pd.to_datetime(details.get("release_date") or None, errors="coerce")
    rd = us if pd.notna(us) else main
    if pd.notna(us):
        filled.append(f"Release date {us:%d %b %Y}: TMDb, US theatrical release")
    elif pd.notna(main):
        check.append(f"Release date: TMDb has no US cinema date, so its main date ({main:%d %b %Y}) was used. "
                     "Check the US date.")
    else:
        check.append("Release date: not on TMDb. Type it in.")
    if pd.notna(rd):
        f["release_date"] = rd.date()
        stage = stage_for(rd)
        f["stage"] = stage if stage in stages else "final"

    # Film facts from TMDb.
    genres = [g for g in (details.get("genres") or "").split("|") if g in config.GENRES]
    f["genres"] = genres
    cert = details.get("certification") or ""
    f["rating"] = cert if cert in config.RATINGS else "NR"
    runtime = details.get("runtime")
    if runtime and 40 <= runtime <= 240:
        f["runtime"] = int(runtime)
    f["english"] = details.get("original_language") == "en"
    f["budget_m"] = float(details["budget"]) / 1e6 if details.get("budget") else None
    f["cast"] = ", ".join(x for x in (details.get("cast") or "").split("|") if x)
    f["director"] = (details.get("director") or "").split("|")[0]
    got = [name for name, ok in (("genres", genres), ("rating", cert in config.RATINGS),
                                 ("runtime", f.get("runtime")), ("budget", f["budget_m"]), ("cast", f["cast"]),
                                 ("director", f["director"]), ("poster", f["poster"])) if ok]
    if got:
        filled.append(f"{', '.join(got).capitalize()}: TMDb")
    for name, ok, why in (("Genre", genres, "Pick at least one."), ("Rating", cert in config.RATINGS, "Set to NR."),
                          ("Runtime", f.get("runtime"), "Left at 110 minutes."),
                          ("Budget", f["budget_m"], "Add it if you know it: without it the forecast is lower."),
                          ("Cast", f["cast"], "Add the lead cast if you know them."),
                          ("Director", f["director"], "Add the director if you know them.")):
        if not ok:
            check.append(f"{name}: not on TMDb. {why}")

    # Distributor: a guess from the production companies.
    companies = [c for c in (details.get("companies") or "").split("|") if c]
    dist, company = guess_distributor(companies, known_distributors)
    if dist:
        f["distributor"] = dist
        check.append(f"Distributor: {dist} is a guess from TMDb's production company ({company}). "
                     "Check who releases the film in US cinemas.")
    else:
        check.append("Distributor: couldn't tell from TMDb's production companies"
                     + (f" ({', '.join(companies[:3])})" if companies else "") + ". Choose it from the list.")

    # Franchise: matched by TMDb collection id, then its previous film's opening from our data.
    coll = franchise_choice(details.get("collection"), details.get("collection_id"), details.get("tmdb_id"))
    f["collection"] = coll
    if coll == NEW_FRANCHISE:
        check.append(f"Franchise: TMDb lists \"{details.get('collection')}\", which isn't in our data. Add the "
                     "previous film's opening under Cast, director and franchise if you know it.")
    elif coll != "(none)":
        prev = previous_opening(history, coll, rd) if pd.notna(rd) else None
        if prev:
            f["prev_open_m"] = prev["opening"] / 1e6
            filled.append(f"Franchise: {coll} (TMDb collection id {details.get('collection_id')}); previous film "
                          f"{prev['title']} opened {_m(prev['opening'])} (our data)")
        else:
            filled.append(f"Franchise: {coll} (TMDb collection id {details.get('collection_id')})")

    if pd.isna(rd):
        return a  # the buzz windows depend on the release date

    # Wikipedia, as "Fetch live".
    try:
        w = wikipedia(title, rd)
        if not w:
            check.append("Wikipedia: no matching article found. Type the views in the Buzz tab if you have them.")
        else:
            if w.get("early"):
                f.update({k: w["early"][k] for k in ("early_wiki_views_28d", "early_wiki_views_7d", "early_wiki_growth")})
            if w.get("final"):
                f.update({k: w["final"][k] for k in ("wiki_views_28d", "wiki_views_7d", "wiki_growth")})
            parts = (["weeks 8 to 5"] if w.get("early") else []) + (["the last 4 weeks"] if w.get("final") else [])
            if parts:
                filled.append(f"Wikipedia views ({' and '.join(parts)}): article \"{w['article']}\"")
            if not w.get("early"):
                check.append(f"Wikipedia: weeks 8 to 5 are over on {w['early_on']:%d %b %Y}. Fetch again then.")
            elif not w.get("final"):
                check.append(f"Wikipedia: the last 4 weeks are over on {w['final_on']:%d %b %Y}. Fetch again then.")
    except Exception as err:
        check.append(f"Wikipedia couldn't be reached ({redact(err)[:80]}). Use Fetch live in the Buzz tab later.")

    # YouTube: the official trailer by the collector's rule.
    try:
        y = trailer(title, rd)
        if y is None:
            check.append("YouTube: no API key on this copy. Type the trailer counts in the Buzz tab.")
        elif not y:
            check.append("YouTube: no official trailer found. Paste its link in the Buzz tab.")
        else:
            f.update({k: y[k] for k in ("yt_views", "yt_likes", "yt_comments", "yt_days_before") if k in y})
            a.extra["yt_url"] = y["url"]
            filled.append(f"Trailer counts: YouTube, \"{y['title']}\""
                          + (f" ({y['channel']})" if y.get("channel") else "")
                          + f", {y.get('yt_views', 0):,.0f} views")
    except YouTubeQuotaError:
        check.append("YouTube's daily limit is used up; it resets at midnight Pacific time. Paste the trailer link "
                     "in the Buzz tab then, or type the counts.")
    except Exception as err:
        check.append(f"YouTube couldn't be reached ({redact(err)[:80]}). Paste the trailer link in the Buzz tab.")

    # Google Trends, live with the collector's query.
    try:
        t = trends(title, rd)
        if t.get("early"):
            f.update(t["early"])
        if t.get("final"):
            f.update(t["final"])
        filled.append("Google Trends: read live (\"" + title + " movie\" against \"movie tickets\")")
    except TrendsUnavailable as err:
        check.append(f"Google Trends: {err}. Use Open Google Trends in the Buzz tab and upload the CSV it "
                     "downloads.")
    except Exception as err:
        check.append(f"Google Trends failed ({redact(err)[:80]}). Use Open Google Trends in the Buzz tab and upload "
                     "the CSV it downloads.")

    check.append("Same weekend: counted as a typical weekend. If you know how many films open that weekend, type "
                 "the numbers in the Same weekend tab.")
    return a
