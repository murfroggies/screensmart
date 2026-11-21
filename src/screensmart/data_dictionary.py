"""Data dictionary (proposal 3.4): every model input and target, where it comes from, how it
is built, and how complete it is in the dataset. Regenerated so it can't drift from the code."""
from __future__ import annotations

import pandas as pd

from . import config
from .config import Paths
from .features import CRITIC_FEATURES, FACT_FEATURES, GENRE_COLS, RATING_COLS, SIGNAL_FAMILIES, DTIER_COLS

BO = "Box Office Mojo export"
CAL = "Calendar (holidays package)"

# column -> (group, source, definition)
DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "log_opening": ("Target", BO, "Log of Fri-Sun opening-weekend gross in dollars. Stage One target; winsorised at 0.5%/99.5% in training only."),
    "tier": ("Target", BO, f"Stage Two target. Peak theaters: limited < {config.TIER_LIMITED_MAX:,}, standard up to {config.TIER_WIDE_MIN - 1:,}, wide {config.TIER_WIDE_MIN:,}+."),
    "log_total": ("Causal outcome", BO, "Log of total domestic gross. Used only in the causal analysis, for films with at least 120 days of data."),
    "opening_theaters": ("Causal treatment check", BO, "Most theaters during the opening weekend. Never a model input."),
    "peak_theaters": ("Tier definition", BO, "Most theaters at any point in the run. Never a model input."),
    "wiki_views_early": ("Negative control", "Wikipedia", "Page views 29-56 days before release. Never a model input; placebo outcome in the causal analysis."),
    "n_genres": ("Film attribute", "TMDb", "Number of genres listed."),
    "runtime": ("Film attribute", "TMDb", "Runtime in minutes."),
    "is_english": ("Film attribute", "TMDb", "1 if the original language is English (unknown counts as English)."),
    "log_budget": ("Film attribute", "TMDb", "Log of production budget in dollars. Budgets of $1,000 or less are treated as missing."),
    "star_power": ("Film attribute", "TMDb + " + BO, f"Best shrunk prior-average log opening among lead cast and director, using only earlier films (shrinkage K={config.STAR_SHRINK_K})."),
    "star_known": ("Film attribute", "TMDb + " + BO, "How many of the lead cast and director have an earlier film in the data."),
    "is_franchise": ("Franchise history", "TMDb collections",
                     "1 if another film in the same TMDb collection was released before this one (sequels made "
                     "later do not count). Without the collection parts: an earlier entry in the box office history."),
    "franchise_prev_log_open": ("Franchise history", "TMDb + " + BO, "Log opening of the most recent earlier film in the same collection."),
    "franchise_n_prior": ("Franchise history", "TMDb + " + BO, "Number of earlier films in the same collection."),
    "days_to_holiday": ("Holiday and timing", CAL, "Days to the nearest federal holiday, Valentine's Day, Easter or Halloween."),
    "holiday_window": ("Holiday and timing", CAL, "1 if within 3 days of such a holiday."),
    "summer": ("Holiday and timing", CAL, "1 if released May to August."),
    "year_end": ("Holiday and timing", CAL, "1 if released from 15 November to 31 December."),
    "month_sin": ("Holiday and timing", CAL, "Release month, circular encoding (sine)."),
    "month_cos": ("Holiday and timing", CAL, "Release month, circular encoding (cosine)."),
    "midweek_open": ("Holiday and timing", CAL, "1 if the first day in release is Monday to Thursday."),
    "pandemic": ("Holiday and timing", CAL, f"1 if released {config.PANDEMIC_START} to {config.PANDEMIC_END}."),
    "post_pandemic": ("Holiday and timing", CAL, f"1 if released after {config.PANDEMIC_END}."),
    "n_openings_same_weekend": ("Release context", BO, "Other films opening the same weekend."),
    "n_major_openings_same_weekend": ("Release context", BO, "Other major-studio films opening the same weekend."),
    "n_same_genre_same_weekend": ("Release context", BO + " + TMDb", "Other films with the same primary genre opening the same weekend."),
    "trends_peak": ("Public preference: search", "Google Trends", "Log of peak weekly US interest in the 8 weeks before release, as a ratio to a fixed anchor term ('movie tickets')."),
    "trends_mean": ("Public preference: search", "Google Trends", "Log of mean weekly interest over the same 8 weeks, as the same ratio."),
    "trends_slope": ("Public preference: search", "Google Trends", "Signed log of the slope of that ratio over the last 4 weeks before release."),
    "log_yt_views": ("Public preference: trailer", "YouTube", "Log trailer views. Counts are as of collection, not release day (known limitation)."),
    "log_yt_likes": ("Public preference: trailer", "YouTube", "Log trailer likes, as of collection."),
    "log_yt_comments": ("Public preference: trailer", "YouTube", "Log trailer comments, as of collection."),
    "yt_like_ratio": ("Public preference: trailer", "YouTube", "(likes + 1) / (views + 100)."),
    "yt_days_before": ("Public preference: trailer", "YouTube", "Days from trailer upload to release."),
    "log_reddit_posts": ("Public preference: social", "Reddit", "Log posts naming the film in r/movies, r/boxoffice and r/trailers in the last 4 weeks before release."),
    "log_reddit_comments": ("Public preference: social", "Reddit", "Log comments on those posts."),
    "reddit_sentiment": ("Public preference: social", "Reddit", "Mean VADER compound sentiment of those post titles."),
    "log_wiki_views_28d": ("Public preference: attention", "Wikipedia", "Log page views in the 28 days before release."),
    "log_wiki_views_7d": ("Public preference: attention", "Wikipedia", "Log page views in the 7 days before release."),
    "wiki_growth": ("Public preference: attention", "Wikipedia", "Log ratio of mean daily views in the last week to the three weeks before it."),
    "rt_score": ("Early reception", "OMDb", "Rotten Tomatoes score. Off by default: often only known at release."),
    "metacritic": ("Early reception", "OMDb", "Metacritic score. Off by default: often only known at release."),
}
for c in GENRE_COLS:
    DEFINITIONS[c] = ("Film attribute", "TMDb", f"1 if the film lists the genre {c[len('genre_'):].replace('_', ' ').title()}.")
for c in RATING_COLS:
    DEFINITIONS[c] = ("Film attribute", "TMDb / OMDb", f"1 if the US rating is {c[len('rating_'):].upper()}; unknown ratings count as NR.")
for c in DTIER_COLS:
    DEFINITIONS[c] = ("Distributor", "Config mapping", f"1 if the distributor is in the {c[len('dist_'):].replace('_', '-')} tier (see config.py).")

EXTRA_NOTES = [
    "`distname_<distributor>`: one-hot for each distributor with at least 15 training films; all others share `distname_other`. Learned from the training years.",
    "`missing_<family>`: 1 when a feature family was blank for this film. Blank values are filled with the median for the film's distributor tier, from the training years.",
    "Stage Two also receives `pred_log_open` (the Stage One forecast, out-of-fold for training years) and `band_<range>` (its dollar band).",
]


def model_columns() -> list[str]:
    return FACT_FEATURES + [c for cols in SIGNAL_FAMILIES.values() for c in cols] + CRITIC_FEATURES


def build(paths: Paths) -> pd.DataFrame:
    t = pd.read_parquet(paths.processed / "model_table.parquet")
    rows = []
    for col, (group, source, definition) in DEFINITIONS.items():
        present = col in t.columns
        rows.append({"column": col, "group": group, "source": source, "definition": definition,
                     "complete_%": round(100 * t[col].notna().mean(), 1) if present else None,
                     "distinct_values": int(t[col].nunique()) if present else None})
    df = pd.DataFrame(rows)
    df.to_csv(paths.reports / "data_dictionary.csv", index=False)

    lines = ["# ScreenSmart data dictionary", "",
             f"Generated from the `{paths.dataset}` dataset ({len(t):,} films, 2018-2024)."
             + (" SYNTHETIC DEMO DATA." if paths.is_demo else ""),
             "A column with one distinct value has no data behind it yet and cannot affect the models.", ""]
    for group, g in df.groupby("group", sort=False):
        lines += [f"## {group}", "", "| Column | Source | Definition | Complete | Distinct |", "|---|---|---|---|---|"]
        for r in g.to_dict("records"):
            pct = "n/a" if pd.isna(r["complete_%"]) else f"{r['complete_%']:.1f}%"
            n = "n/a" if pd.isna(r["distinct_values"]) else f"{int(r['distinct_values']):,}"
            lines.append(f"| `{r['column']}` | {r['source']} | {r['definition']} | {pct} | {n} |")
        lines.append("")
    lines += ["## Columns learned during training", "", *[f"- {n}" for n in EXTRA_NOTES], ""]
    text = "\n".join(lines)
    (paths.reports / "data_dictionary.md").write_text(text)
    if not paths.is_demo:
        (config.ROOT / "docs").mkdir(exist_ok=True)
        (config.ROOT / "docs" / "data_dictionary.md").write_text(text)
    return df
