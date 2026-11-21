"""Review sheets for the data checks before the final run. They list what to look at; they decide nothing.

    .venv/bin/python scripts/review_data.py [--dataset real]

Writes, under artifacts/<ds>/reports/:
  review_anomalies.csv  every film the anomaly screen removed or flagged, in plain English, kept films first
  review_matches.csv    every uncertain title match, with the title and year it was matched to

Each sheet has an empty my_decision column for notes. Decisions take effect only once copied to
data/manual/anomaly_decisions_<ds>.csv (film_id,decision) or match_decisions_<ds>.csv
(film_id,source,decision) and the tables are rebuilt.
The matched TMDb titles are looked up once (TMDB_API_KEY from .env) and cached.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from screensmart import config  # noqa: E402
from screensmart.acquire.common import Cache  # noqa: E402
from screensmart.acquire.sources import TMDB_BASE, tmdb_client  # noqa: E402
from screensmart.config import Paths  # noqa: E402

REASONS = {
    "event_title": "title looks like an event screening",
    "runtime": "runtime outside 40 to 240 minutes",
    "gross_per_theater": "earnings per theater far from similar films",
    "isolation_forest": "unusual mix of numbers",
    "nonpositive_gross": "opening gross is zero or below",
    "event_distributor": "event-cinema distributor",
    "opening_incomplete": "opening weekend incomplete in the box office file",
    "thin_record": "fewer than 3 days of box office data",
    "manual": "manual decision",
}


def review_anomalies(paths: Paths) -> pd.DataFrame:
    a = pd.read_csv(paths.reports / "anomaly_review.csv", parse_dates=["release_date"])
    out = pd.DataFrame({
        "film_id": a["film_id"], "title": a["title"], "year": a["release_date"].dt.year,
        "opening_gross": a["opening_gross"].round(0), "opening_theaters": a["opening_theaters"],
        "peak_theaters": a["peak_theaters"], "runtime": a["runtime"],
        "gross_per_theater": (a["opening_gross"] / a["opening_theaters"].where(a["opening_theaters"] > 0)).round(0),
        "reasons": a["reasons"].fillna("").map(lambda r: "; ".join(REASONS.get(x, x) for x in r.split(",") if x)),
        "default_action": a["default_action"].str.split(" ").str[0],
        "my_decision": "",
    })
    out["_removed"] = out["default_action"] != "keep"  # the 45 kept films come first
    return out.sort_values(["_removed", "year", "title"]).drop(columns="_removed")


def matched_titles(rows: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    """TMDb title and year for each uncertain TMDb match (the TMDb pull stored only the id)."""
    tmdb = pd.read_csv(paths.raw / "tmdb.csv", usecols=["film_id", "tmdb_id"]).dropna().drop_duplicates("film_id")
    ids = rows.merge(tmdb, on="film_id", how="left")
    key = os.environ.get("TMDB_API_KEY")
    cache = Cache(paths.cache, "tmdb_titles")
    http, auth = tmdb_client(key) if key else (None, None)
    titles, years = [], []
    for fid, tid in zip(ids["film_id"], ids["tmdb_id"]):
        v = cache.get(fid)
        if v is None and http is not None and pd.notna(tid):
            r = http.get(f"{TMDB_BASE}/movie/{int(tid)}", auth)
            if r.ok:
                v = {"title": r.json().get("title", ""), "release_date": r.json().get("release_date", "")}
                cache.put(fid, v)
        titles.append((v or {}).get("title", ""))
        years.append(int(v["release_date"][:4]) if v and str(v.get("release_date", ""))[:4].isdigit() else np.nan)
    return ids.assign(matched_title=titles, matched_year=years)


def review_matches(paths: Paths) -> pd.DataFrame:
    m = pd.read_csv(paths.reports / "match_review.csv")
    tm = matched_titles(m[m["source"] == "tmdb"], paths)
    m = m.merge(tm[["film_id", "source", "matched_title", "matched_year"]], on=["film_id", "source"], how="left")
    out = pd.DataFrame({
        "film_id": m["film_id"], "source": m["source"], "our_title": m["title"], "our_year": m["year"],
        "matched_title": m["matched_title"].fillna(""), "matched_year": m["matched_year"].astype("Int64"),
        "score": m["match_score"].round(1), "my_decision": "",
    })
    return out.sort_values(["score", "our_year"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real")
    args = ap.parse_args()
    config.load_env()
    paths = Paths(args.dataset)
    an = review_anomalies(paths)
    an.to_csv(paths.reports / "review_anomalies.csv", index=False)
    ma = review_matches(paths)
    ma.to_csv(paths.reports / "review_matches.csv", index=False)
    print(json.dumps({"review_anomalies.csv": an["default_action"].value_counts().to_dict(),
                      "review_matches.csv": len(ma),
                      "matches_without_tmdb_title": int((ma["matched_title"] == "").sum())}))


if __name__ == "__main__":
    main()
