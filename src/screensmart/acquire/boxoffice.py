"""Load the Box Office Mojo export and roll it up to one row per film.

Box Office Mojo's terms forbid automated scraping, so ScreenSmart never fetches it.
Drop the public export you already have into data/real/raw/ as `boxoffice*.csv`
(or .csv.gz / .parquet). Two layouts are accepted:

* daily:   one row per film per day with date, title, daily gross, theaters, distributor
* release: one row per film with release date, opening gross/theaters, widest theaters

Column names are matched loosely (see CANDIDATES); pass `columns=` to override.
"""
from __future__ import annotations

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
    d = d.sort_values(["title", "date"])

    # A title can come back years later (re-release, remake): split runs on gaps > 180 days.
    gap = d.groupby("title")["date"].diff().dt.days.fillna(0)
    d["run"] = (gap > 180).groupby(d["title"]).cumsum()

    rows = []
    for (title, _run), g in d.groupby(["title", "run"], sort=False):
        release = g["date"].min()
        fri, sun = opening_weekend_window(release)
        # Opening weekend is the 3-day Fri-Sun gross, as Box Office Mojo reports it
        # (Thursday previews are already folded into Friday; Wed/Thu openings excluded).
        window = g[(g["date"] >= fri) & (g["date"] <= sun)]
        rows.append(
            {
                "title": title,
                "release_date": release.normalize(),
                "distributor": g["distributor"].dropna().iloc[0] if g["distributor"].notna().any() else np.nan,
                "opening_gross": window["gross"].sum(),
                "opening_theaters": window["theaters"].max(),
                "peak_theaters": g["theaters"].max(),
                "total_gross": g["gross"].sum(),
                "days_in_release": int((g["date"].max() - release).days) + 1,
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
