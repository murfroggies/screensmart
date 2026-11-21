"""docs/data_review.md: every cleaning rule with its count per split, and the manual review decisions.

    .venv/bin/python scripts/data_review.py [--dataset real] [--before data/real/processed_backup_<date>]

Run after `screensmart build`. Counts come from the box office roll-up, artifacts/<ds>/reports/anomaly_review.csv
and data/<ds>/processed/. `--before` names an older processed folder to compare tier counts against.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from screensmart import config  # noqa: E402
from screensmart.acquire.boxoffice import load_films  # noqa: E402
from screensmart.config import Paths  # noqa: E402
from screensmart.preprocess import match_decisions_file, read_anomaly_decisions  # noqa: E402

SPLITS = ["train", "val", "test", "history"]
SPLIT_NAMES = {"train": "Train 2018-22", "val": "Validation 2023", "test": "Test 2024", "history": "History (before 2018, 2025)"}
RULES = [  # flag in anomaly_review.csv, plain-English rule, removed by default?
    ("event_title", "Title looks like an event screening (opera, concert, anniversary, re-release...)", True),
    ("event_distributor", "Released by an event-cinema distributor (Fathom Events, Trafalgar Releasing)", True),
    ("runtime", "Runtime outside 40 to 240 minutes", True),
    ("opening_incomplete", "Opening weekend incomplete in the box office file", True),
    ("thin_record", "Fewer than 3 days of box office data (unless cut off by the end of the file)", True),
    ("gross_per_theater", "Opening earnings per theater far from films on a similar number of theaters", True),
    ("nonpositive_gross", "Opening gross zero or below", True),
    ("isolation_forest", "Unusual mix of numbers (Isolation Forest): listed for review, kept", False),
]
MANUAL_REASONS = {
    "brittany-runs-a-marathon-2019": "A real Amazon Studios film, caught by the word \"marathon\" in the event-title rule.",
    "covenant-2023": "A real release, removed only because TMDb matched a different film with the same title "
                     "(a short film, or one with no runtime). The right TMDb film is now set by id.",
    "go-west-2023": "A real release, removed only because TMDb matched a different film with the same title "
                    "(a short film, or one with no runtime). Its wrong TMDb data is dropped.",
    "crossing-2019": "A real release, removed only because TMDb matched a different film with the same title "
                     "(a short film, or one with no runtime). Its wrong TMDb data is dropped.",
    "shine-2018": "A real release, removed only because TMDb matched a different film with the same title "
                  "(a short film, or one with no runtime). Its wrong TMDb data is dropped.",
    "godzilla-minus-one-2024": "A re-release whose title does not say so.",
    "alita-battle-angel-2020": "A re-release whose title does not say so.",
    "american-underdog-2021": "Opened on Saturday 25 Dec 2021 (Christmas Day), so a Saturday first day is real, "
                              "not a missing Friday.",
    "journal-for-jordan-2021": "Opened on Saturday 25 Dec 2021 (Christmas Day), so a Saturday first day is real, "
                               "not a missing Friday.",
    "sight-2024": "A real Angel Studios release directed by Andrew Hyatt, removed only because TMDb's title search "
                  "picked a 10-minute short (the same problem as The Covenant). The right TMDb film is now set by id.",
}
MATCH_REASONS = {
    "jesus-2024": "Wrong TMDb match (\"Jesus 2\", 2025): TMDb data dropped.",
    "high-school-2012": "Wrong TMDb match (\"High School Trap\"): TMDb data dropped.",
    "go-west-2023": "TMDb matched a different film with the same title: TMDb data dropped.",
    "crossing-2019": "TMDb matched a different film with the same title: TMDb data dropped.",
    "shine-2018": "TMDb matched a different film with the same title: TMDb data dropped.",
}


def split_of(dates) -> pd.Series:
    y = pd.to_datetime(dates).dt.year
    return pd.Series(np.select([y.isin(config.TRAIN_YEARS), y == config.VAL_YEAR, y == config.TEST_YEAR],
                               ["train", "val", "test"], "history"), index=y.index)


def by_split(mask: pd.Series, dates) -> dict:
    s = split_of(dates)[mask.to_numpy()].value_counts()
    return {k: int(s.get(k, 0)) for k in SPLITS}


def row(name, counts) -> str:
    return f"| {name} | " + " | ".join(f"{counts[k]:,}" for k in SPLITS) + f" | {sum(counts.values()):,} |"


HEADER = ["| Rule | " + " | ".join(SPLIT_NAMES[k] for k in SPLITS) + " | All |", "|---|" + "---|" * (len(SPLITS) + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real")
    ap.add_argument("--before", default=None)
    args = ap.parse_args()
    paths = Paths(args.dataset)
    rolled = load_films(paths.raw)
    films = pd.read_parquet(paths.processed / "films.parquet")
    table = pd.read_parquet(paths.processed / "model_table.parquet")
    review = pd.read_csv(paths.reports / "anomaly_review.csv", parse_dates=["release_date"])
    kept_ids = set(films["film_id"])

    out = ["# Data review: cleaning the box office file", "",
           "Every rule applied to the Box Office Mojo daily file before modelling, with how many films it touched "
           "per split. Made by `scripts/data_review.py` after `screensmart build`; counts are for the current build.",
           "", "Splits: train 2018 to 2022, validation 2023, test 2024. Films outside 2018 to 2024 are kept only as history "
           "for star power and franchise features.", ""]

    # 1. Fixes to the roll-up (the film stays, its numbers change).
    merged = rolled["merged_titles"].fillna("") != ""
    preview = rolled["preview_days"] > 0
    out += ["## 1. Fixes to how daily rows become films", "",
            "These change a film's numbers rather than remove it. Counts are films in the roll-up; in brackets, "
            "those still in the final data.", "",
            "| Fix | " + " | ".join(SPLIT_NAMES[k] for k in SPLITS) + " |", "|---|" + "---|" * len(SPLITS)]
    for name, m in (("Title merge: one film filed under two spellings is joined. Same distributor; titles equal "
                     "once case and punctuation are removed, or the shorter one at the start or end of the longer "
                     "one with no number, \"part\" or \"re-release\" in the extra words; dates overlapping or within "
                     "7 days. Same date under both: the larger figure is kept, never the sum.", merged),
                    ("Preview screenings: a run that starts with at most 2 days of records, then 3 or more days with "
                     "none, in under half the theaters of the busiest day in the week after the gap. The release date "
                     "and opening weekend come from after the gap; preview money stays in the total.", preview)):
        allc = by_split(m, rolled["release_date"])
        keep = by_split(m & rolled["film_id"].isin(kept_ids), rolled["release_date"])
        out.append(f"| {name} | " + " | ".join(f"{allc[k]} ({keep[k]})" for k in SPLITS) + " |")
    ex = rolled[merged & rolled["release_date"].dt.year.between(2018, 2024)]
    out += ["", "Merged films: " + "; ".join(f"{t} (+ \"{m}\")" for t, m in zip(ex["title"], ex["merged_titles"])) + ".",
            ""]
    pv = rolled[preview & rolled["film_id"].isin(kept_ids)]
    if len(pv):
        out += ["Previews split off, films in the final data: " + "; ".join(
            f"{t} ({d:%d %b %Y}, opening ${o / 1e6:,.1f}M)" for t, d, o in
            zip(pv["title"], pv["release_date"], pv["opening_gross"])) + ".", ""]

    # 2. Exclusions before the anomaly screen.
    eligible = rolled["peak_theaters"] >= config.MIN_PEAK_THEATERS
    out += ["## 2. Removed before the anomaly screen", "", *HEADER,
            row(f"Peak theaters under {config.MIN_PEAK_THEATERS} (festival and qualifying runs)",
                by_split(~eligible, rolled["release_date"])),
            row("No opening gross or theaters", by_split(eligible & (rolled["opening_gross"].isna()
                                                                    | rolled["opening_theaters"].isna()),
                                                         rolled["release_date"])), ""]

    # 3. Anomaly screen.
    flags = review["reasons"].fillna("").str.split(",")
    removed = review["decision"] == "remove"
    out += ["## 3. Anomaly screen", "",
            "A film can break several rules. \"Flagged\" counts every film the rule caught; \"only rule\" counts "
            "films no other rule caught, so it shows what the rule adds.", "",
            "| Rule | Default | " + " | ".join(SPLIT_NAMES[k] for k in SPLITS) + " | All | Only rule (all splits) |",
            "|---|---|" + "---|" * (len(SPLITS) + 2)]
    for flag, text, auto in RULES:
        m = flags.map(lambda r, f=flag: f in r)
        only = flags.map(lambda r, f=flag: r == [f])
        c = by_split(m, review["release_date"])
        out.append(f"| {text} | {'remove' if auto else 'keep'} | " + " | ".join(f"{c[k]:,}" for k in SPLITS)
                   + f" | {sum(c.values()):,} | {int(only.sum()):,} |")
    out += ["", *HEADER,
            row("Removed by the screen (after manual decisions)", by_split(removed, review["release_date"])),
            row("Flagged but kept", by_split(~removed, review["release_date"])), ""]

    # 4. Manual decisions.
    dec = read_anomaly_decisions(config.ROOT / "data" / "manual" / f"anomaly_decisions_{paths.dataset}.csv")
    out += ["## 4. Manual decisions", "",
            f"From `data/manual/anomaly_decisions_{paths.dataset}.csv` (keep or remove, any film):", "",
            "| Film | Decision | Reason |", "|---|---|---|"]
    titles = dict(zip(rolled["film_id"], rolled["title"] + " (" + rolled["release_date"].dt.year.astype(str) + ")"))
    for fid, d in dec.items():
        out.append(f"| {titles.get(fid, fid)} | {d} | {MANUAL_REASONS.get(fid, '')} |")
    mfile = match_decisions_file(paths)
    m = pd.read_csv(mfile) if mfile.exists() else pd.DataFrame(columns=["film_id", "source", "decision"])
    drops = m[m["decision"].str.strip().str.lower() == "drop"]
    keeps = m[m["decision"].str.strip().str.lower() == "keep"]
    out += ["", f"From `data/manual/match_decisions_{paths.dataset}.csv` (uncertain title matches):", "",
            "| Film | Source | Decision | Reason |", "|---|---|---|---|"]
    out += [f"| {titles.get(r.film_id, r.film_id)} | {r.source} | drop | {MATCH_REASONS.get(r.film_id, '')} |"
            for r in drops.itertuples()]
    out += ["", f"The other {len(keeps)} uncertain TMDb matches were checked and are correct (marked keep).", "",
            f"From `data/manual/tmdb_overrides_{paths.dataset}.csv`, used instead of a title search: The Covenant "
            "(2023) uses TMDb's \"Guy Ritchie's The Covenant\" (id 882569), and Sight (2024) uses TMDb's \"Sight\" "
            "directed by Andrew Hyatt (id 1057006).", "",
            f"From `data/manual/wikipedia_overrides_{paths.dataset}.csv`: Sight (2024) reads page views from "
            "\"Sight (2024 film)\", the article's title in the eight weeks before release. It was later renamed "
            "\"Sight (2023 film)\", and page views stay with the old title, so the search found almost none.", "",
            "Kept as the rules decide:", "",
            "- Films with \"YYYY Re-release\" in the title stay excluded. This also drops a few foreign films whose "
            "first US release Box Office Mojo labels that way (Cold War, Arctic, Mary Magdalene).",
            "- Films removed for earning under $100 per theater on opening weekend stay removed: their cinema release "
            "was a token one alongside video on demand.",
            "- The event-cinema rule also removes a few story films that Fathom Events booked as limited events, such "
            "as Winnie the Pooh: Blood and Honey and Lifemark. This is on purpose: an event booking is not the "
            "weekly allocation decision ScreenSmart models.", ""]

    # 5. Result.
    out += ["## 5. Result", "", "| | " + " | ".join(SPLIT_NAMES[k] for k in SPLITS[:3]) + " |", "|---|---|---|---|"]
    n = table["split"].value_counts()
    out.append("| Films in the model table | " + " | ".join(f"{n.get(k, 0):,}" for k in SPLITS[:3]) + " |")
    tiers = table.groupby(["tier", "split"]).size().unstack(fill_value=0)
    for t in config.TIERS:
        out.append(f"| {t} | " + " | ".join(f"{tiers.loc[t].get(k, 0):,}" for k in SPLITS[:3]) + " |")
    if args.before:
        old = pd.read_parquet(Path(args.before) / "model_table.parquet")
        on = old["split"].value_counts()
        ot = old.groupby(["tier", "split"]).size().unstack(fill_value=0)
        out += ["", "Before this cleaning:", "", "| | " + " | ".join(SPLIT_NAMES[k] for k in SPLITS[:3]) + " |",
                "|---|---|---|---|",
                "| Films in the model table | " + " | ".join(f"{on.get(k, 0):,}" for k in SPLITS[:3]) + " |"]
        out += [f"| {t} | " + " | ".join(f"{ot.loc[t].get(k, 0):,}" for k in SPLITS[:3]) + " |" for t in config.TIERS]
    out.append("")
    (ROOT / "docs" / "data_review.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
