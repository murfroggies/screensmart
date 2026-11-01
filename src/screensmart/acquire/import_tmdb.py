"""Convert the earlier TMDb pull (tmdb_details.csv from the FYP folder) to the raw layout.

That pull has genre, runtime, budget, language and a sequel flag, but no release date, so
dates come from the matching cleaned film table. It has no cast, director, rating or
franchise name: `collect --sources tmdb` replaces this file with the complete version.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import Paths
from ..utils import log


def import_tmdb_details(details_csv: Path, films_csv: Path, paths: Paths) -> pd.DataFrame:
    details = pd.read_csv(details_csv)
    films = pd.read_csv(films_csv)[["title", "opening_day"]].drop_duplicates("title")
    m = details.merge(films, on="title", how="left")
    out = pd.DataFrame({
        "title": m["title"], "release_date": m["opening_day"], "tmdb_id": m["tmdb_id"],
        "genres": m["genre"].fillna("").str.replace(", ", "|"), "runtime": m["runtime"], "budget": m["budget"],
        "original_language": m["original_language"], "is_sequel": m["is_sequel"],
    })
    out = out[out["tmdb_id"].notna() & out["release_date"].notna()]
    out.to_csv(paths.raw / "tmdb.csv", index=False)
    log.info("imported %d of %d TMDb rows to %s", len(out), len(details), paths.raw / "tmdb.csv")
    return out
