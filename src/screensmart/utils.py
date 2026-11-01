"""Small shared helpers: title normalisation, fuzzy matching, distributor tiers, logging."""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from . import config

log = logging.getLogger("screensmart")

_ARTICLE = re.compile(r"^(the|a|an)\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_ROMAN = {" ii": " 2", " iii": " 3", " iv": " 4", " v": " 5", " vi": " 6"}


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


_BROKEN_ESCAPE = re.compile(r"u(00[89a-f][0-9a-f]|01[0-9a-f]{2}|20[0-9a-f]{2})")


def repair_title(title: str) -> str:
    """The export lost the backslash in unicode escapes: 'Poku00e9mon' -> 'Pokémon'.
    Only codes for accented letters and punctuation are touched, so ordinary words are safe."""
    return _BROKEN_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), str(title))


def normalize_title(title: str) -> str:
    """Lowercase, strip accents, punctuation, a leading article and trailing ', The'."""
    t = unicodedata.normalize("NFKD", str(title)).encode("ascii", "ignore").decode()
    t = t.lower().strip()
    t = re.sub(r",\s*(the|a|an)$", "", t)
    t = t.replace("&", " and ")
    t = _NON_ALNUM.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = _ARTICLE.sub("", t)
    for roman, digit in _ROMAN.items():
        if t.endswith(roman):
            t = t[: -len(roman)] + digit
    return t


def make_film_id(title: str, release_date) -> str:
    return f"{normalize_title(title).replace(' ', '-')}-{pd.Timestamp(release_date).year}"


def parse_money(value) -> float:
    """'$1,234,567' -> 1234567.0; blanks and dashes -> NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    s = re.sub(r"[^0-9.\-]", "", str(value))
    if s in ("", "-", "."):
        return np.nan
    return float(s)


def distributor_tier(name: str | float) -> str:
    if not isinstance(name, str) or not name.strip():
        return "independent"
    n = name.lower()
    if any(k in n for k in config.MAJOR_STUDIOS):
        return "major"
    if any(k in n for k in config.MINI_MAJORS):
        return "mini_major"
    return "independent"


def tier_from_theaters(peak: float) -> str:
    if peak >= config.TIER_WIDE_MIN:
        return "wide"
    if peak >= config.TIER_LIMITED_MAX:
        return "standard"
    return "limited"


def fuzzy_match(
    films: pd.DataFrame,
    source: pd.DataFrame,
    source_name: str,
    accept: int = 90,
    review: int = 80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach `film_id` to rows of `source` by title + release year.

    films:  film_id, title, release_date
    source: title, release_date (or year), ...

    Exact normalised-title matches within +-1 year are taken first; otherwise the
    best rapidfuzz token_sort_ratio within +-1 year. Scores >= accept are kept,
    scores in [review, accept) are kept but written to the review log, lower are dropped.
    """
    src = source.copy()
    if "year" not in src.columns:
        src["year"] = pd.to_datetime(src["release_date"]).dt.year
    src["_norm"] = src["title"].map(normalize_title)

    f = films[["film_id", "title", "release_date"]].copy()
    f["year"] = pd.to_datetime(f["release_date"]).dt.year
    f["_norm"] = f["title"].map(normalize_title)
    by_year = {y: g for y, g in f.groupby("year")}

    ids, scores = [], []
    for norm, year in zip(src["_norm"], src["year"]):
        cands = pd.concat([by_year[y] for y in (year - 1, year, year + 1) if y in by_year])
        if cands.empty:
            ids.append(None)
            scores.append(0)
            continue
        exact = cands[(cands["_norm"] == norm) & (cands["year"] == year)]
        if exact.empty:
            exact = cands[cands["_norm"] == norm]
        if not exact.empty:
            ids.append(exact["film_id"].iloc[0])
            scores.append(100)
            continue
        hit = process.extractOne(norm, cands["_norm"].tolist(), scorer=fuzz.token_sort_ratio)
        ids.append(cands["film_id"].iloc[hit[2]] if hit else None)
        scores.append(hit[1] if hit else 0)

    src["film_id"] = ids
    src["match_score"] = scores
    review_log = src[(src["match_score"] >= review) & (src["match_score"] < accept)][
        ["title", "year", "film_id", "match_score"]
    ].assign(source=source_name)
    matched = src[src["match_score"] >= review].drop(columns=["_norm"])
    # One row per film: keep the best-scoring source row.
    matched = matched.sort_values("match_score", ascending=False).drop_duplicates("film_id")
    return matched, review_log


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (np.ndarray, pd.Series)):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return o.isoformat()
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=default))


def read_json(path: Path):
    return json.loads(Path(path).read_text())
