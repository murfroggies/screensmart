"""Synthetic demo data in exactly the raw formats the real collectors write.

This lets the whole pipeline, the reports and the dashboard run before the real
Box Office Mojo export and API pulls are in place. Nothing produced from it is a
finding: every report and dashboard page built on it is stamped DEMO DATA.

The generator encodes the mechanisms the proposal argues for, so each analysis has
something real to find and, for the causal part, a known ground truth:

* latent appeal = observed film facts + an unobserved part u;
* the pre-release buzz signals are noisy readings of appeal (including u), so they
  should add accuracy over facts alone (the buzz experiment);
* the release tier is chosen from appeal (selection bias), so a naive wide-vs-standard
  comparison overstates the effect of going wide;
* the true effect of a wide release is heterogeneous: films with low appeal saturate
  and gain little from extra screens. Per-film truth is written to _truth.csv.
* revenue noise is heavy-tailed (Student-t), as De Vany and Walls (1999) describe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .utils import log, make_film_id, normalize_title

ADJ = ["Silent", "Last", "Broken", "Hidden", "Midnight", "Golden", "Wild", "Lost", "Crimson", "Electric",
       "Northern", "Burning", "Frozen", "Hollow", "Savage", "Gentle", "Final", "Secret", "Iron", "Paper",
       "Velvet", "Distant", "Rising", "Fallen", "Little", "Bright", "Dark", "Lonely", "Restless", "Endless"]
NOUN = ["Harbor", "Kingdom", "Signal", "Garden", "Frontier", "Echo", "Empire", "River", "Witness", "Horizon",
        "Season", "Machine", "Promise", "Shadow", "Orchard", "Voyage", "Legacy", "Storm", "Circle", "Valley",
        "Summer", "Protocol", "Station", "Island", "Letters", "Ghost", "Highway", "Dynasty", "Hunter", "Planet"]
EVENT_TITLES = ["Met Opera: {} Live in HD", "Studio Ghibli Fest {}: {}", "{} 25th Anniversary",
                "Fathom Events: {} Encore", "National Theatre Live: {}"]

DISTRIBUTORS = {
    "major": ["Walt Disney Studios Motion Pictures", "Warner Bros.", "Universal Pictures",
              "Sony Pictures Releasing", "Paramount Pictures", "20th Century Studios"],
    "mini_major": ["Lionsgate", "A24", "Neon", "Focus Features", "Searchlight Pictures", "STX Entertainment",
                   "United Artists Releasing", "Bleecker Street", "Roadside Attractions", "Angel Studios"],
    "independent": ["IFC Films", "Magnolia Pictures", "Greenwich Entertainment", "Oscilloscope",
                    "Kino Lorber", "Music Box Films", "Well Go USA", "Utopia", "Cineverse", "Briarcliff"],
}
GENRE_EFFECT = {"Action": 0.35, "Adventure": 0.35, "Animation": 0.45, "Comedy": 0.05, "Crime": -0.05,
                "Documentary": -0.8, "Drama": -0.3, "Family": 0.25, "Fantasy": 0.25, "History": -0.3,
                "Horror": 0.25, "Music": -0.2, "Mystery": -0.05, "Romance": -0.15, "Science Fiction": 0.3,
                "Thriller": 0.05, "War": -0.35, "Western": -0.4}
GENRE_P = np.array([10, 7, 4, 12, 6, 6, 18, 4, 4, 3, 9, 2, 3, 5, 5, 8, 2, 1], float)
FILMS_PER_YEAR = {2015: 300, 2016: 300, 2017: 300, 2018: 310, 2019: 310, 2020: 110,
                  2021: 220, 2022: 280, 2023: 300, 2024: 300}


def _release_dates(rng, year: int, n: int) -> list[pd.Timestamp]:
    fridays = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="W-FRI")
    if year == 2020:  # cinemas largely shut from mid-March to late August
        fridays = fridays[(fridays < "2020-03-13") | (fridays > "2020-08-20")]
    w = np.ones(len(fridays))
    w[(fridays.month >= 5) & (fridays.month <= 8)] *= 1.3
    w[fridays.month >= 11] *= 1.2
    picks = rng.choice(fridays, size=n, p=w / w.sum())
    out = []
    for d in picks:
        d = pd.Timestamp(d)
        if rng.random() < 0.08:  # some Wednesday holiday openings
            d -= pd.Timedelta(days=2)
        out.append(d)
    return out


def generate(paths: Paths, seed: int = config.SEED) -> None:
    rng = np.random.default_rng(seed)
    stars = pd.DataFrame({"name": [f"Actor {i:03d}" for i in range(500)], "q": rng.normal(0, 0.35, 500)})
    directors = pd.DataFrame({"name": [f"Director {i:03d}" for i in range(350)], "q": rng.normal(0, 0.3, 350)})

    titles_used: set[str] = set()
    franchises: list[dict] = []  # {name, appeal, last_title}

    def new_title() -> str:
        while True:
            t = f"The {rng.choice(ADJ)} {rng.choice(NOUN)}" if rng.random() < 0.4 else f"{rng.choice(ADJ)} {rng.choice(NOUN)}"
            if rng.random() < 0.25:
                t += f" of {rng.choice(NOUN)}"
            if normalize_title(t) not in titles_used:
                titles_used.add(normalize_title(t))
                return t

    rows = []
    for year, n in FILMS_PER_YEAR.items():
        for rd in _release_dates(rng, year, n):
            dtier = rng.choice(config.DISTRIBUTOR_TIERS, p=[0.28, 0.32, 0.40])
            distributor = rng.choice(DISTRIBUTORS[dtier])
            n_gen = rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20])
            genres = list(rng.choice(config.GENRES, size=n_gen, replace=False, p=GENRE_P / GENRE_P.sum()))
            g_eff = np.mean([GENRE_EFFECT[g] for g in genres])

            p_seq = {"major": 0.35, "mini_major": 0.12, "independent": 0.03}[dtier]
            franchise, prev_title, f_appeal = "", None, 0.0
            if rng.random() < p_seq:
                if franchises and rng.random() < 0.7:
                    fr = franchises[rng.integers(len(franchises))]
                else:
                    fr = {"name": f"{new_title()} Collection", "appeal": rng.normal(0.5, 0.4), "n": 1}
                    franchises.append(fr)
                fr["n"] += 1
                franchise, f_appeal = fr["name"], fr["appeal"]
                base = fr["name"].replace(" Collection", "")
                title = f"{base} {fr['n']}" if rng.random() < 0.6 else f"{base}: {rng.choice(ADJ)} {rng.choice(NOUN)}"
                if normalize_title(title) in titles_used:
                    title = f"{base}: {new_title()}"
                titles_used.add(normalize_title(title))
            else:
                title = new_title()

            cast = stars.sample(3, random_state=int(rng.integers(1e9)))
            director = directors.sample(1, random_state=int(rng.integers(1e9)))
            star = max(cast["q"].max(), director["q"].iloc[0])
            log_budget = (15.6 + {"major": 1.9, "mini_major": 0.7, "independent": -0.4}[dtier]
                          + 0.9 * g_eff + 0.6 * bool(franchise) + rng.normal(0, 0.6))
            obs = (g_eff + 0.45 * (log_budget - 16.5) + 0.5 * bool(franchise) + 0.4 * f_appeal + 0.9 * star
                   + {"major": 0.3, "mini_major": 0.0, "independent": -0.3}[dtier])
            u = rng.normal(0, 0.55)  # demand the film facts do not show; buzz picks it up
            appeal = obs + u
            quality = 0.3 * u + rng.normal(0, 0.9)  # critical reception, drives legs
            rows.append(dict(title=title, release_date=rd, distributor=distributor, dtier=dtier,
                             genres=genres, franchise=franchise, cast=list(cast["name"]),
                             director=director["name"].iloc[0], log_budget=log_budget, obs=obs, u=u,
                             appeal=appeal, quality=quality, event=False))

    # Event screenings and re-releases: the anomaly detector should catch these.
    for i in range(45):
        year = int(rng.integers(2015, 2025))
        tmpl = EVENT_TITLES[i % len(EVENT_TITLES)]
        name = f"{rng.choice(ADJ)} {rng.choice(NOUN)}"
        title = tmpl.format(year, name) if tmpl.count("{}") == 2 else tmpl.format(name)
        if normalize_title(title) in titles_used:
            continue
        titles_used.add(normalize_title(title))
        rows.append(dict(title=title, release_date=pd.Timestamp(f"{year}-{rng.integers(1, 13):02d}-10"),
                         distributor="Fathom Events", dtier="independent", genres=["Music"], franchise="",
                         cast=[], director="", log_budget=np.nan, obs=0.0, u=0.0, appeal=0.6, quality=0.0,
                         event=True))

    f = pd.DataFrame(rows).sort_values("release_date").reset_index(drop=True)
    appeal_z = (f["appeal"] - f["appeal"].mean()) / f["appeal"].std()

    # ---- the allocation decision: chosen on appeal (selection bias) -----------------
    s = 1.0 * f["obs"] + 0.6 * f["u"] + f["dtier"].map({"major": 0.5, "mini_major": 0.0, "independent": -0.4}) \
        + rng.normal(0, 0.45, len(f))
    lo_cut, hi_cut = np.quantile(s, [0.50, 0.73])
    tier = np.where(s >= hi_cut, "wide", np.where(s >= lo_cut, "standard", "limited"))
    tier[f["event"].to_numpy()] = "standard"

    n = len(f)
    th_std = np.exp(rng.uniform(np.log(600), np.log(2499), n))
    th_wide = np.minimum(2500 + np.exp(rng.normal(6.6, 0.6, n)) + 700 * np.clip(appeal_z, 0, None), 4700)
    th_lim = np.exp(rng.uniform(np.log(1), np.log(599), n) ** 1.0)
    peak = np.select([tier == "wide", tier == "standard"], [th_wide, th_std], th_lim)
    peak[f["event"].to_numpy()] = rng.uniform(600, 1200, f["event"].sum())
    open_share = np.where(tier == "limited", rng.uniform(0.05, 1.0, n), rng.uniform(0.85, 1.0, n))

    # ---- demand ------------------------------------------------------------------------
    rd = pd.to_datetime(f["release_date"])
    season = (np.where(rd.dt.month.isin([5, 6, 7, 8]), 0.15, 0) + np.where(rd.dt.month >= 11, 0.15, 0)
              - np.where(rd.dt.month.isin([1, 2, 9]), 0.1, 0))
    pandemic = np.where((rd >= config.PANDEMIC_START) & (rd < "2021-01-01"), -1.3,
                        np.where((rd >= "2021-01-01") & (rd <= config.PANDEMIC_END), -0.6,
                                 np.where(rd.dt.year >= 2022, -0.15, 0)))
    weekend = rd.dt.to_period("W-SUN")
    wide_mask = pd.Series(tier == "wide")
    n_wide_same = wide_mask.groupby(weekend).transform("sum") - wide_mask.astype(int)
    competition = -0.07 * n_wide_same.to_numpy()
    sat = np.clip(0.55 - 0.3 * appeal_z, 0.1, 0.9)  # screen saturation: weak films fill fewer seats
    noise = np.clip(0.4 * rng.standard_t(4, n), -1.4, 1.4)

    def log_opening(theaters):
        lt = np.log(theaters)
        return lt + 8.3 + 1.8 * np.tanh((f["appeal"] - f["appeal"].mean()) / 2.2) - sat * (lt - 7) + season + pandemic \
            + competition + noise

    legs = np.clip(np.exp(1.0 + 0.25 * f["quality"] + np.where(tier == "limited", 0.2, 0)
                          + rng.normal(0, 0.2, n)), 1.6, 8)
    log_open = log_opening(peak * open_share)
    event = f["event"].to_numpy()
    log_open[event] = np.log(peak[event] * rng.uniform(1500, 5000, event.sum()))
    legs[event] = 1.5

    # Potential outcomes for the causal ground truth (standard vs wide, same film, same noise).
    y_std = log_opening(th_std * 0.92) + np.log(legs)
    y_wide = log_opening(th_wide * 0.95) + np.log(legs)
    f["true_effect_wide_log"] = y_wide - y_std

    f["tier"] = tier
    f["peak_theaters"] = np.round(peak).astype(int)
    f["opening_theaters"] = np.maximum(1, np.round(peak * open_share)).astype(int)
    f["opening_gross"] = np.exp(log_open)
    f["legs"] = legs
    f["film_id"] = [make_film_id(t, d) for t, d in zip(f["title"], f["release_date"])]
    # A handful of unit errors (gross recorded x40) for the gross-per-theater check to catch.
    f["corrupted"] = False
    f.loc[rng.choice(np.flatnonzero((tier == "standard") & ~event), 8, replace=False), "corrupted"] = True

    _write_daily(paths, f, rng)
    _write_signals(paths, f, rng)
    f[["film_id", "title", "release_date", "tier", "appeal", "obs", "u", "quality", "event",
       "corrupted", "true_effect_wide_log"]].to_csv(paths.raw / "_truth.csv", index=False)
    (paths.raw / "_SYNTHETIC").write_text("Generated by screensmart.synthetic. Not real data.\n")
    log.info("Demo data: %d films (%d event screenings) written to %s", len(f), event.sum(), paths.raw)


def _write_daily(paths: Paths, f: pd.DataFrame, rng) -> None:
    """Daily rows (date, title, gross, theaters, distributor) like the Box Office Mojo export."""
    out = []
    day_share = {4: 0.40, 5: 0.36, 6: 0.24}  # Fri, Sat, Sun share of a weekend
    for r in f.itertuples():
        rd = pd.Timestamp(r.release_date)
        fri = rd + pd.Timedelta(days=(4 - rd.weekday()) % 7)
        weekend_gross = r.opening_gross
        decay = max(0.15, 1 - 1.36 / r.legs)
        weeks = {"wide": 12, "standard": 9, "limited": 6}[r.tier] if not r.event else 1
        weeks = max(1, int(weeks * rng.uniform(0.7, 1.3)))
        th = float(r.opening_theaters)
        scale = 40.0 if r.corrupted else 1.0
        # days before the first Friday (Wednesday/Thursday openings)
        for d in pd.date_range(rd, fri - pd.Timedelta(days=1)):
            out.append((d, r.title, weekend_gross * 0.12 * scale, int(th), r.distributor))
        for w in range(weeks):
            wk_gross = weekend_gross * decay ** w
            if r.tier == "limited" and w < 3:  # platform release widening to its peak
                th = r.opening_theaters + (r.peak_theaters - r.opening_theaters) * (w + 1) / 3
            elif w >= 3:
                th *= 0.85
            for k in range(7):
                d = fri + pd.Timedelta(days=7 * w + k)
                share = day_share.get(d.weekday(), 0.09)
                out.append((d, r.title, wk_gross * share * scale, max(1, int(round(th))), r.distributor))
    daily = pd.DataFrame(out, columns=["date", "title", "gross", "theaters", "distributor"])
    daily["gross"] = daily["gross"].round(0)
    daily.to_csv(paths.raw / "boxoffice_daily.csv.gz", index=False)


def _write_signals(paths: Paths, f: pd.DataFrame, rng) -> None:
    a = (f["appeal"] - f["appeal"].mean()).to_numpy()
    n = len(f)
    indie = (f["dtier"] == "independent").to_numpy()
    franchise = (f["franchise"] != "").to_numpy()
    base = f[["film_id", "title", "release_date"]]

    def covered(p_major, p_indie):
        return rng.random(n) < np.where(indie, p_indie, p_major)

    # TMDb metadata
    cov = covered(0.97, 0.85)
    runtime = np.where(f["genres"].map(lambda g: "Animation" in g), rng.normal(95, 8, n), rng.normal(108, 16, n))
    budget = np.where(covered(0.8, 0.35), np.exp(f["log_budget"]), np.nan)
    cert = np.where(f["genres"].map(lambda g: "Family" in g or "Animation" in g),
                    rng.choice(["G", "PG"], n, p=[0.2, 0.8]),
                    rng.choice(["PG-13", "R", "NR"], n, p=[0.45, 0.45, 0.10]))
    tmdb = base.assign(
        tmdb_id=np.arange(n) + 10000, match_score=100.0, genres=f["genres"].map("|".join),
        runtime=np.round(runtime), budget=budget,
        original_language=np.where(rng.random(n) < 0.9, "en", rng.choice(["es", "fr", "ko", "ja", "hi"], n)),
        certification=cert, cast=f["cast"].map("|".join), director=f["director"], collection=f["franchise"],
    )
    tmdb.loc[f["event"].to_numpy(), "runtime"] = rng.choice([25, 300], f["event"].sum())
    tmdb[cov].to_csv(paths.raw / "tmdb.csv", index=False)

    # Wikipedia daily views, days -56..-1
    cov = covered(0.95, 0.7)
    level = np.exp(5.0 + 1.1 * a + 0.5 * franchise + rng.normal(0, 0.5, n))
    growth = 1.0 + 0.5 * f["u"].to_numpy() + rng.normal(0, 0.3, n)
    days = np.arange(-56, 0)
    rows = []
    for i in np.flatnonzero(cov):
        v = level[i] * np.exp(growth[i] * (days + 56) / 56) * np.exp(rng.normal(0, 0.25, len(days)))
        rows.append(pd.DataFrame({"film_id": base["film_id"].iat[i], "title": base["title"].iat[i],
                                  "release_date": base["release_date"].iat[i], "article": base["title"].iat[i],
                                  "day": days, "views": np.round(v).astype(int)}))
    pd.concat(rows).to_csv(paths.raw / "wikipedia.csv", index=False)

    # Google Trends, weekly, relative to a fixed anchor term
    cov = covered(0.9, 0.6)
    rows = []
    for i in np.flatnonzero(cov):
        weeks = np.arange(-8, 0)
        interest = np.clip(np.exp(1.2 + 0.9 * a[i] + 0.25 * growth[i] * (weeks + 8) / 2
                                  + rng.normal(0, 0.3, 8)), 0, 100)
        rows.append(pd.DataFrame({"film_id": base["film_id"].iat[i], "title": base["title"].iat[i],
                                  "release_date": base["release_date"].iat[i], "week": weeks,
                                  "interest": interest.round(1), "anchor": 50.0}))
    pd.concat(rows).to_csv(paths.raw / "trends.csv", index=False)

    # YouTube trailer
    cov = covered(0.9, 0.55)
    views = np.exp(12.0 + 1.3 * a + rng.normal(0, 0.7, n))
    likes = views * np.exp(rng.normal(-4.0, 0.3, n))
    comments = likes * np.exp(rng.normal(-2.5, 0.4, n))
    published = pd.to_datetime(f["release_date"]) - pd.to_timedelta(rng.integers(30, 250, n), unit="D")
    base.assign(video_id=[f"vid{i}" for i in range(n)], published_at=published.dt.strftime("%Y-%m-%dT16:00:00Z"),
                views=views.round(), likes=likes.round(), comments=comments.round())[cov] \
        .to_csv(paths.raw / "youtube.csv", index=False)

    # Reddit
    cov = covered(0.85, 0.5)
    posts = rng.poisson(np.exp(0.8 + 1.0 * a))
    base.assign(posts=posts, comments=np.round(posts * np.exp(rng.normal(3.5, 0.8, n))),
                sentiment=np.clip(rng.normal(0.1 + 0.15 * f["u"], 0.2), -1, 1).round(3))[cov] \
        .to_csv(paths.raw / "reddit.csv", index=False)

    # OMDb critic scores
    cov = covered(0.95, 0.75)
    q = f["quality"].to_numpy()
    base.assign(rt_score=np.clip(62 + 18 * q + rng.normal(0, 8, n), 0, 100).round(),
                metacritic=np.clip(58 + 12 * q + rng.normal(0, 6, n), 0, 100).round(),
                imdb_rating=np.clip(6.4 + 0.7 * q, 1, 10).round(1), rated=tmdb["certification"])[cov] \
        .to_csv(paths.raw / "omdb.csv", index=False)
