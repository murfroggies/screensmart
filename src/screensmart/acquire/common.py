"""Shared plumbing for the collectors: per-film JSON cache, polite HTTP, and the runner."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import requests
from rapidfuzz import fuzz

from ..utils import log, normalize_title

MAX_FAILURES_IN_A_ROW = 5
USER_AGENT = "ScreenSmart/0.1 (academic capstone research; {contact})"
# Wikimedia asks every client for contact details; the live app's address when WIKI_CONTACT isn't set.
DEFAULT_CONTACT = "https://screensmart-jeanette.streamlit.app"


def user_agent() -> str:
    return USER_AGENT.format(contact=os.environ.get("WIKI_CONTACT") or DEFAULT_CONTACT)


class Cache:
    """One JSON file per film per source, so a long collection can stop and resume."""

    def __init__(self, root: Path, source: str):
        self.dir = root / source
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, film_id: str) -> Path:
        return self.dir / f"{film_id}.json"

    def get(self, film_id: str):
        p = self.path(film_id)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, film_id: str, value) -> None:
        self.path(film_id).write_text(json.dumps(value))


class Http:
    def __init__(self, min_interval: float = 0.2, headers: dict | None = None):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent()
        if headers:
            self.session.headers.update(headers)
        self.min_interval = min_interval
        self._last = 0.0

    def get(self, url: str, params: dict | None = None, retries: int = 6) -> requests.Response:
        for attempt in range(retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = self.session.get(url, params=params, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else 2 ** attempt * 5
                log.info("HTTP %s from %s, waiting %.0fs", r.status_code, url.split("/")[2], wait)
                time.sleep(wait + 1)
                continue
            return r
        return r


def best_title_match(title: str, year: int, candidates: list[dict], title_key: str, year_key: str) -> tuple[dict | None, float]:
    """Pick the search result whose title and year best match the film."""
    target = normalize_title(title)
    best, best_score = None, 0.0
    for c in candidates:
        score = fuzz.token_sort_ratio(target, normalize_title(c.get(title_key, "")))
        cy = str(c.get(year_key) or "")[:4]
        if cy.isdigit() and abs(int(cy) - year) > 1:
            score -= 30
        if score > best_score:
            best, best_score = c, score
    return best, best_score


def run_collector(
    films: pd.DataFrame,
    cache: Cache,
    fetch: Callable[[pd.Series], object],
    to_rows: Callable[[pd.Series, object], list[dict]],
    out_csv: Path,
    name: str,
    limit: int | None = None,
    key: str = "film_id",
    id_cols: tuple = ("film_id", "title", "release_date"),
) -> pd.DataFrame:
    """Fetch every row not yet cached, then flatten the whole cache to `out_csv`.
    Rows are films by default; `key` names the column that picks the cache file and
    `id_cols` the columns copied into every output row."""
    # Rows with _fetch False are written from the cache but never fetched (films the screen removed:
    # their cached data stays in the CSV, so a rule that needs it, like runtime, still sees it).
    todo = [r for _, r in films.iterrows() if cache.get(r[key]) is None and r.get("_fetch", True) is not False]
    cached = sum(cache.get(r[key]) is not None for _, r in films.iterrows())
    if limit:
        todo = todo[:limit]
    log.info("%s: %d films cached, %d to fetch", name, cached, len(todo))
    failures_in_a_row = 0
    for i, row in enumerate(todo, 1):
        try:
            cache.put(row[key], fetch(row))
            failures_in_a_row = 0
        except Exception as e:  # keep going; the film just stays uncached and is retried next run
            log.warning("%s: %s failed: %s", name, row.get("title", row[key]), e)
            failures_in_a_row += 1
            if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:  # bad key or used-up quota: stop asking
                log.error("%s: stopping after %d failures in a row; rerun to resume", name, failures_in_a_row)
                break
        if i % 50 == 0:
            log.info("%s: %d / %d", name, i, len(todo))

    rows = []
    for _, row in films.iterrows():
        value = cache.get(row[key])
        if value:
            for r in to_rows(row, value):
                rows.append({**{c: row[c] for c in id_cols}, **r})
    df = pd.DataFrame(rows)
    if df.empty:  # e.g. a rejected key: leave any existing file alone
        log.warning("%s: nothing collected, %s left unchanged", name, out_csv.name)
        return df
    df.to_csv(out_csv, index=False)
    log.info("%s: wrote %d rows to %s", name, len(df), out_csv.name)
    return df
