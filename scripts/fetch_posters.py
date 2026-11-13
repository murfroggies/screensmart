"""Poster and backdrop paths for every film in the dashboard table, from the TMDb ids already cached.

    .venv/bin/python scripts/fetch_posters.py [--dataset real]

Writes app/posters.json ({film_id: {"poster": "/x.jpg", "backdrop": "/y.jpg"}}). The dashboard builds image
URLs from it, so the hosted app shows posters without a TMDb key. Reruns only fetch films not in the file yet.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from screensmart import config  # noqa: E402
from screensmart.acquire.sources import TMDB_BASE, tmdb_client  # noqa: E402
from screensmart.config import Paths  # noqa: E402

OUT = ROOT / "app" / "posters.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real")
    args = ap.parse_args()
    config.load_env()
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        sys.exit("TMDB_API_KEY is not set")
    paths = Paths(args.dataset)
    films = pd.read_parquet(paths.processed / "model_table.parquet")["film_id"]  # the films the dashboard shows
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    done = {k: v for k, v in done.items() if k in set(films)}
    http, auth = tmdb_client(key)

    def fetch(film_id: str):
        cache = paths.cache / "tmdb" / f"{film_id}.json"
        tmdb_id = json.loads(cache.read_text()).get("tmdb_id") if cache.exists() else None
        if not tmdb_id:
            return film_id, None
        r = http.get(f"{TMDB_BASE}/movie/{tmdb_id}", auth)
        return film_id, ({"poster": r.json().get("poster_path"), "backdrop": r.json().get("backdrop_path")}
                         if r.ok else None)

    todo = [f for f in films if f not in done]
    with ThreadPoolExecutor(8) as pool:
        for i, (film_id, found) in enumerate(pool.map(fetch, todo), 1):
            if found:
                done[film_id] = found
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    OUT.write_text(json.dumps(done, sort_keys=True, indent=0))
    print(f"{sum(bool(v['poster']) for v in done.values())} posters for {len(films)} films -> {OUT}")


if __name__ == "__main__":
    main()
