"""Load the Box Office Mojo export and roll it up to one row per film.

Box Office Mojo's terms forbid automated scraping, so ScreenSmart never fetches it.
Drop the public export you already have into data/real/raw/ as `boxoffice*.csv`
(or .csv.gz / .parquet). Two layouts are accepted:

* daily:   one row per film per day with date, title, daily gross, theaters, distributor
* release: one row per film with release date, opening gross/theaters, widest theaters

Column names are matched loosely (see CANDIDATES); pass `columns=` to override.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..utils import log, make_film_id, parse_money, repair_title

CANDIDATES = {
    "date": ["date", "day", "report_date"],
    "title": ["title", "release", "movie", "film", "name", "movie_title"],
    "gross": ["daily", "daily_gross", "gross", "revenue", "daily_revenue"],
    "theaters": ["theaters", "theater_count", "theatres", "num_theaters", "locations"],
    "distributor": ["distributor", "studio", "distributor_name"],
    "release_date": ["release_date", "released", "open_date", "opening_date"],
    "opening_gross": ["opening", "opening_gross", "opening_weekend", "opening_weekend_gross"],
    "opening_theaters": ["opening_theaters", "open_theaters", "opening_theater_count"],
    "peak_theaters": ["widest_release", "max_theaters", "peak_theaters", "widest"],
    "total_gross": ["total_gross", "domestic_gross", "domestic", "lifetime_gross"],
}


def _resolve(df: pd.DataFrame, overrides: dict | None) -> dict[str, str]:
    lower = {c.lower().strip().replace(" ", "_"): c for c in df.columns}
    out = {}
    for key, names in CANDIDATES.items():
        if overrides and key in overrides:
            out[key] = overrides[key]
            continue
        for n in names:
            if n in lower:
                out[key] = lower[n]
                break
    return out


def find_raw_file(raw_dir: Path) -> Path:
    files = sorted(p for p in raw_dir.glob("boxoffice*") if p.suffix in {".csv", ".gz", ".parquet"})
    if not files:
        raise FileNotFoundError(
            f"No box office file in {raw_dir}. Put your Box Office Mojo export there as boxoffice.csv(.gz)."
        )
    return files[0]


def read_raw(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def opening_weekend_window(release_date: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Fri-Sun weekend that counts as the opening (Box Office Mojo convention).

    A Friday/Saturday/Sunday release opens that weekend. A Monday-Thursday release
    (Thursday previews, Wednesday holiday openings) opens the following Fri-Sun.
    """
    wd = release_date.weekday()  # Mon=0 .. Sun=6
    friday = release_date + pd.Timedelta(days=4 - wd) if wd < 4 else release_date - pd.Timedelta(days=wd - 4)
    return friday, friday + pd.Timedelta(days=2)


RUN_GAP_DAYS = 180       # a title back after this long is a new run (re-release, remake)
MERGE_WITHIN_DAYS = 7    # two spellings of one film: runs overlap or sit within this many days
PREVIEW_GAP_DAYS = 3     # days with no record that separate preview screenings from the release
PREVIEW_THEATER_SHARE = 0.5
PREVIEW_MAX_DAYS = 2     # previews are an evening or two; a longer block is a platform release
CUT_OFF_DAYS = 7         # a run whose last record is this close to the end of the file may still be going


def title_key(title: str) -> str:
    """Case and punctuation removed: 'Jurassic World: Dominion' -> 'jurassic world dominion'."""
    t = re.sub(r"['\u2019]", "", str(title).lower())
    return " ".join(re.sub(r"[^0-9a-z]+", " ", t).split())


SEQUEL_OR_RERELEASE = re.compile(r"\b(\d+|ii|iii|iv|v|vi|part|chapter|re ?release)\b")


def same_film_title(a: str, b: str) -> bool:
    """Equal keys, or the shorter title at the start or end of the longer one ('the covenant' in
    'guy ritchies the covenant'). The extra words may not hold a number, a Roman numeral, "part",
    "chapter" or "re-release": "Shrek" and "Shrek 2", or "The Grinch" and a re-release of "How the
    Grinch Stole Christmas", are different films even when they play side by side."""
    a, b = title_key(a), title_key(b)
    if not (a and b):
        return False
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    if long.startswith(short + " "):
        extra = long[len(short):]
    elif long.endswith(" " + short):
        extra = long[:-len(short)]
    else:
        return False
    return not SEQUEL_OR_RERELEASE.search(extra)


def _runs(d: pd.DataFrame) -> pd.Series:
    gap = d.groupby("title")["date"].diff().dt.days.fillna(0)
    return (gap > RUN_GAP_DAYS).groupby(d["title"]).cumsum()


def merge_split_titles(d: pd.DataFrame) -> pd.DataFrame:
    """One film filed under two spellings becomes one run.

    Two runs belong together when they have the same distributor, the same title once case and
    punctuation are removed (or one title inside the other), and dates that overlap or lie within
    MERGE_WITHIN_DAYS of each other. The merged run takes the title of the run that starts first.
    Where both spellings have a figure for the same date the larger one is kept; they are never
    added together. Adds `group` (one per merged run) and `merged_titles`."""
    d = d.sort_values(["title", "date"]).copy()
    d["run"] = _runs(d)
    runs = (d.groupby(["title", "run"], sort=False)
            .agg(start=("date", "min"), end=("date", "max"), days=("date", "size"),
                 distributor=("distributor", lambda x: x.dropna().iloc[0] if x.notna().any() else None))
            .reset_index())
    parent = list(range(len(runs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, g in runs[runs["distributor"].notna()].groupby("distributor"):
        g = g.sort_values("start")
        idx, starts, ends, titles = g.index.to_list(), g["start"].to_list(), g["end"].to_list(), g["title"].to_list()
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if (starts[b] - ends[a]).days > MERGE_WITHIN_DAYS:
                    break  # sorted by start: no later run can be close enough
                if titles[a] != titles[b] and same_film_title(titles[a], titles[b]):
                    parent[find(idx[b])] = find(idx[a])
    runs["group"] = [find(i) for i in range(len(runs))]
    first = runs.sort_values(["start", "days"], ascending=[True, False]).drop_duplicates("group")
    runs["canonical"] = runs["group"].map(first.set_index("group")["title"])
    others = runs[runs["title"] != runs["canonical"]].groupby("group")["title"].agg(lambda x: "|".join(sorted(set(x))))
    d = d.merge(runs[["title", "run", "group", "canonical"]], on=["title", "run"])
    # Same date under both spellings: keep the larger figure, never the sum.
    d = (d.groupby(["group", "date"], as_index=False)
         .agg(title=("canonical", "first"), gross=("gross", "max"), theaters=("theaters", "max"),
              distributor=("distributor", "first")))
    d["merged_titles"] = d["group"].map(others).fillna("")
    return d


def split_previews(dates: pd.Series, theaters: pd.Series) -> int:
    """Number of leading records that are preview screenings, not the release.

    A run that starts with days followed by PREVIEW_GAP_DAYS or more days with no record, where
    those days had fewer than half the theaters of the busiest day in the week after the gap, is
    previews (Aquaman's fan screenings on 15 Dec 2018). A block of more than PREVIEW_MAX_DAYS
    records is a platform release (a week in a few cinemas before going wider) and stays the
    release. Checked again after each block, so several preview blocks are all skipped."""
    dates, theaters = dates.reset_index(drop=True), theaters.reset_index(drop=True)
    start = 0
    while start < len(dates) - 1:
        gaps = dates.diff().dt.days.iloc[start + 1:]
        after = gaps[gaps > PREVIEW_GAP_DAYS]
        if after.empty:
            break
        nxt = after.index[0]
        if nxt - start > PREVIEW_MAX_DAYS:  # a week in a few cinemas before expanding is the release itself
            break
        lead = theaters.iloc[start:nxt].max()
        week = theaters[(dates >= dates[nxt]) & (dates < dates[nxt] + pd.Timedelta(days=7))].max()
        if not (pd.notna(lead) and pd.notna(week) and lead < PREVIEW_THEATER_SHARE * week):
            break
        start = nxt
    return start


def films_from_daily(df: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    d = pd.DataFrame(
        {
            "date": pd.to_datetime(df[cols["date"]], errors="coerce"),
            "title": df[cols["title"]].astype(str).str.strip(),
            "gross": df[cols["gross"]].map(parse_money),
            "theaters": df[cols["theaters"]].map(parse_money) if "theaters" in cols else np.nan,
            "distributor": df[cols["distributor"]] if "distributor" in cols else np.nan,
        }
    ).dropna(subset=["date", "title", "gross"])
    data_end = d["date"].max()
    d = merge_split_titles(d)

    rows = []
    for _, g in d.sort_values(["group", "date"]).groupby("group", sort=False):
        n_prev = split_previews(g["date"], g["theaters"])
        main = g.iloc[n_prev:]
        release = main["date"].min()
        fri, sun = opening_weekend_window(release)
        # Opening weekend is the 3-day Fri-Sun gross, as Box Office Mojo reports it
        # (Thursday previews are already folded into Friday; Wed/Thu openings excluded).
        window = main[(main["date"] >= fri) & (main["date"] <= sun)]
        expected = pd.date_range(max(fri, release), min(sun, data_end))  # days after the file ends aren't missing
        rows.append(
            {
                "title": g["title"].iloc[0],
                "release_date": release.normalize(),
                "distributor": g["distributor"].dropna().iloc[0] if g["distributor"].notna().any() else np.nan,
                "opening_gross": window["gross"].sum(),
                "opening_theaters": window["theaters"].max(),
                "peak_theaters": main["theaters"].max(),
                "total_gross": g["gross"].sum(),  # preview money stays in the total
                "days_in_release": int((g["date"].max() - release).days) + 1,
                # Checks for the anomaly screen (preprocess.screen_anomalies).
                "record_days": int(g["date"].nunique()),
                "opening_days_missing": int(len(expected.difference(window["date"]))),
                "cut_off_by_data_end": bool(g["date"].max() >= data_end - pd.Timedelta(days=CUT_OFF_DAYS)),
                "preview_days": int(n_prev),
                "preview_gross": float(g["gross"].iloc[:n_prev].sum()),
                "merged_titles": g["merged_titles"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def films_from_release_table(df: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "title": df[cols["title"]].astype(str).str.strip(),
            "release_date": pd.to_datetime(df[cols["release_date"]], errors="coerce"),
            "distributor": df[cols["distributor"]] if "distributor" in cols else np.nan,
            "opening_gross": df[cols["opening_gross"]].map(parse_money),
            "opening_theaters": df[cols["opening_theaters"]].map(parse_money) if "opening_theaters" in cols else np.nan,
            "peak_theaters": df[cols["peak_theaters"]].map(parse_money) if "peak_theaters" in cols else np.nan,
            "total_gross": df[cols["total_gross"]].map(parse_money) if "total_gross" in cols else np.nan,
        }
    )
    out["peak_theaters"] = out["peak_theaters"].fillna(out["opening_theaters"])
    out["days_in_release"] = np.nan
    return out.dropna(subset=["release_date", "opening_gross"])


def load_films(raw_dir: Path, columns: dict | None = None) -> pd.DataFrame:
    """Return one row per film: film_id, title, release_date, distributor, opening_gross,
    opening_theaters, peak_theaters, total_gross, days_in_release."""
    path = find_raw_file(raw_dir)
    raw = read_raw(path)
    cols = _resolve(raw, columns)
    log.info("Box office file %s: %d rows, columns mapped %s", path.name, len(raw), cols)

    if {"date", "title", "gross"} <= cols.keys() and "opening_gross" not in cols:
        films = films_from_daily(raw, cols)
    elif {"title", "release_date", "opening_gross"} <= cols.keys():
        films = films_from_release_table(raw, cols)
    else:
        raise ValueError(
            "Could not recognise the box office layout. Need either (date, title, gross[, theaters]) "
            f"or (title, release_date, opening_gross). Found columns: {list(raw.columns)}"
        )

    films["title"] = films["title"].map(repair_title)
    films["film_id"] = [make_film_id(t, d) for t, d in zip(films["title"], films["release_date"])]
    # Same normalised title in the same year: keep the bigger release.
    films = films.sort_values("total_gross", ascending=False).drop_duplicates("film_id")
    films = films.sort_values("release_date").reset_index(drop=True)
    first, last = films["release_date"].min(), films["release_date"].max()
    log.info("Rolled up to %d films released %s to %s", len(films), first.date(), last.date())
    return films


def study_films(films: pd.DataFrame) -> pd.DataFrame:
    """Films inside the study window, i.e. the ones that need pre-release signals."""
    years = films["release_date"].dt.year
    return films[years.between(min(config.STUDY_YEARS), max(config.STUDY_YEARS))]
