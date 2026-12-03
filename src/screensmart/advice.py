"""Plain-language checks the dashboard shows next to a forecast. Nothing here changes a model's output.

- tier_opening_ranges / tier_check: does the central estimate fit the recommended tier's usual openings?
- sig_money: money rounded to two significant figures, for ranges people read at a glance.
- group_drivers: one explanation line per input field. A blank field becomes one "not given" line whose
  effect is its missing-data flag plus the typical value the model filled in; a filled field's flag is
  folded into that field's own line.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

RANGE_SPLITS = ("train", "val")  # 2018 to 2023 films; 2024 (test) is never read here
RANGE_QUANTILES = (0.10, 0.90)


def tier_opening_ranges(table: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Usual opening weekend per tier: 10th to 90th percentile of 2018 to 2023 films."""
    t = table[table["split"].isin(RANGE_SPLITS)]
    assert t["year"].max() < config.TEST_YEAR, "the tier ranges must not read 2024 films"
    lo, hi = RANGE_QUANTILES
    q = t.groupby("tier")["opening_gross"].quantile([lo, hi]).unstack()
    return {tier: (float(q.loc[tier, lo]), float(q.loc[tier, hi])) for tier in q.index}


def sig_money(x: float) -> str:
    """$ amount rounded to two significant figures: $6.7M, $56M, $180M, $430K, $1.2B."""
    if x is None or not np.isfinite(x) or x <= 0:
        return "n/a"
    r = round(x, -int(math.floor(math.log10(x))) + 1)
    for unit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if r >= unit:
            v = r / unit
            return f"${v:.0f}{suffix}" if v >= 10 else f"${v:.1f}{suffix}"
    return f"${r:.0f}"


WEEKEND_GAP = 0.5  # a best date more than 50% above the chosen one gets a caution


def weekend_gap_note(best: float, chosen: float) -> str | None:
    """A caution under the best-weekend suggestion when the gap is big: release dates are chosen for films, so
    a big gap mostly reflects which films usually open then."""
    if chosen > 0 and best / chosen - 1 > WEEKEND_GAP:
        return "Big gaps between dates mostly reflect which films usually open then, not the date itself."
    return None


def tier_check(point: float, tier: str, ranges: dict) -> str | None:
    """None when the central estimate sits in the tier's usual range, else a plain warning. Only when it points to
    another size: a wide film forecast above the usual wide openings, or a limited one below the usual limited
    openings, has no other size to point to, so it isn't flagged."""
    if tier not in ranges:
        return None
    lo, hi = ranges[tier]
    if lo <= point <= hi or (point > hi and tier == "wide") or (point < lo and tier == "limited"):
        return None
    a = "An" if tier[0] in "aeiou" else "A"
    return (f"{a} {tier} release usually opens between {sig_money(lo)} and {sig_money(hi)}. "
            f"This forecast is {sig_money(point)}")


def size_disagreement(point: float, tier: str, ranges: dict, next_tier: str, next_p: float) -> str | None:
    """When the best guess is outside the recommended size's usual opening (the same test as tier_check), say that
    the two models disagree and what to do before booking. None when they agree."""
    if tier_check(point, tier, ranges) is None:
        return None
    lo, hi = ranges[tier]
    a = "An" if tier[0] in "aeiou" else "A"
    return (f"The size model and the money forecast disagree. {a} {tier} release usually opens at {sig_money(lo)} "
            f"to {sig_money(hi)}, but this forecast is {sig_money(point)}. Before booking, add any missing details, "
            f"open Similar past films under More detail, and consider the next most likely size "
            f"({next_tier}, {next_p:.0%} likely).")


CONFIDENCE_TIP = "High: at least 75% likely. Medium: 50 to 75%. Low: under 50%."


def size_confidence_chip(p_tier: float, tier: str, point: float, ranges: dict, confidence: str) -> tuple[str, str]:
    """(text, tooltip) for the confidence chip next to "<p> chance <tier> is right". The probability itself is never
    changed. When the best guess doesn't fit the recommended size (the same test as tier_check), the chip says the
    two forecasts disagree, so it can't read as a confident 90% next to a contradicting best guess."""
    if tier_check(point, tier, ranges) is None:
        return f"{confidence} confidence in the size", CONFIDENCE_TIP
    side = "smaller" if point < ranges[tier][0] else "larger"
    return ("Low confidence: size and money forecast disagree",
            f"The size model alone gives {p_tier:.0%}, but the best guess fits a {side} release, so treat the size "
            f"as uncertain.")


def stage_availability(stage: str, release_date, today) -> str:
    """For a film still to come, when the later forecasts become available, by the same rule as
    predict.stage_for: the 1 to 4 weeks forecast from 28 days before release, the day-before one from the day
    before. "" for a film already out, or for the day-before forecast itself."""
    from .early import CUTOFF
    rd, today = pd.Timestamp(release_date).normalize(), pd.Timestamp(today).normalize()
    if rd <= today or stage not in ("facts", "early"):
        return ""
    early, final = rd - pd.Timedelta(days=CUTOFF - 1), rd - pd.Timedelta(days=1)

    def on(d):
        return "now" if d <= today else f"from {d.day} {d:%b %Y}"
    if stage == "facts":
        return (f"The 1 to 4 weeks before forecast is available {on(early)}, and the day-before forecast "
                f"{on(final)}.")
    return f"The day-before forecast is available {on(final)}."


def slate_view(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    """The weekend slate, biggest best guess first: (the rows in that order, the table people see, a one-line
    summary naming the film with the strongest case for more screens, or None with fewer than two films)."""
    df = pd.DataFrame(rows).sort_values(["Forecast", "Film"], ascending=[False, True]).reset_index(drop=True)
    show = pd.DataFrame({
        "Film": df["Film"], "Best guess": df["Forecast"].map(sig_money),
        "Likely range": [f"{sig_money(lo)} to {sig_money(hi)}" for lo, hi in zip(df["Low"], df["High"])],
        "Size": df["Tier"].str.title(), "Chance": 100 * df["Probability"],
        "Confidence": df["Confidence"], "Release date": df["Release date"],
        "Distributor": df["Distributor"], "Forecast made": df["Forecast made"]})
    summary = None
    if len(df) >= 2:
        top = df.iloc[0]
        summary = (f"Biggest expected opening: {top['Film']} (best guess {sig_money(top['Forecast'])}). "
                   "If screens are short, it has the strongest case for more.")
    return df, show, summary


@dataclass(frozen=True)
class Field:
    key: str
    flag: str | None  # the model's missing-data flag, if it has one
    cols: tuple  # the model inputs the field feeds
    label: str  # explanation line when filled in
    blank: str  # explanation line when blank
    why_down: str  # why leaving it blank lowers the forecast
    why_up: str  # why leaving it blank raises it
    ask: str  # what to do
    listed: bool = True  # shown in the Missing details box when blank


_TYPICAL_BUZZ = ("The model fills in typical buzz for this distributor's films, which may flatter a film few "
                 "people have heard of.")
_LOW_BUZZ = "Films with no buzz recorded tend to be little known."
FIELDS = (
    Field("budget", "missing_budget", ("log_budget",), "Budget", "Budget not given",
          "Films without a known budget are usually small.",
          "The model fills in a typical budget for this distributor's films.", "Add it if you know it."),
    Field("star", "missing_star", ("star_power", "star_known"), "Star power (cast & director track record)",
          "Cast and director not given",
          "Films with no known cast or director tend to open smaller.",
          "The model fills in a typical cast record for this distributor's films, which may flatter this film.",
          "Add the lead cast and director if you know them."),
    Field("wikipedia", "missing_wikipedia", ("log_wiki_views_28d", "log_wiki_views_7d", "wiki_growth"),
          "Wikipedia views", "Wikipedia views not given", _LOW_BUZZ, _TYPICAL_BUZZ,
          "Use Fetch live in the Buzz tab."),
    Field("youtube", "missing_youtube", ("log_yt_views", "log_yt_likes", "log_yt_comments", "yt_like_ratio",
                                         "yt_days_before"),
          "Trailer", "Trailer counts not given", _LOW_BUZZ, _TYPICAL_BUZZ,
          "Paste the trailer link in the Buzz tab."),
    Field("trends", None, ("trends_peak", "trends_mean", "trends_slope"), "Google search interest",
          "Google search interest not given", _LOW_BUZZ, _TYPICAL_BUZZ,
          "Upload the Google Trends file in the Buzz tab."),
    Field("early_wiki", None, ("log_wiki_early_28d", "log_wiki_early_7d", "wiki_early_growth"),
          "Wikipedia views (weeks 8 to 5)", "Wikipedia views for weeks 8 to 5 not given", _LOW_BUZZ, _TYPICAL_BUZZ,
          "Use Fetch live in the Buzz tab."),
    Field("early_trends", None, ("trends_early_peak", "trends_early_mean", "trends_early_slope"),
          "Google search interest (weeks 8 to 5)", "Google search interest for weeks 8 to 5 not given", _LOW_BUZZ,
          _TYPICAL_BUZZ, "Upload the Google Trends file in the Buzz tab."),
    Field("franchise_prev", "missing_franchise_prev", ("franchise_prev_log_open",),
          "Previous franchise film's opening", "Previous franchise film's opening not given",
          "", "", "Add it under Cast, director and franchise.", listed=False),
    Field("runtime", "missing_runtime", ("runtime",), "Runtime", "Runtime not given", "", "", "", listed=False),
    Field("reddit", "missing_reddit", ("log_reddit_posts", "log_reddit_comments", "reddit_sentiment"),
          "Reddit", "Reddit not collected", "", "", "", listed=False),
)


def _filled_label(field: Field, col: str, value: float, label: str) -> str:
    if col == "log_budget" and np.isfinite(value):
        return f"Budget: {sig_money(math.exp(value))}"
    if col == "runtime" and np.isfinite(value):
        return f"Runtime: {value:.0f} min"
    return label


def _pct(log_effect: float) -> float:
    return 100 * (math.exp(log_effect) - 1)


UNKNOWN_CAST = "Cast and director not in the box office history"


def group_drivers(drivers: pd.DataFrame, imputed=frozenset(), is_franchise: bool = False, typed=frozenset(),
                  min_pct: float = 0.5) -> tuple[pd.DataFrame, list[dict]]:
    """Explanation lines with one line per input field, and the Missing details for blank fields.

    typed: field keys the user filled in. Cast typed in but unknown to the box office history still counts
    as missing for the model, so it gets its own wording instead of "not given".

    drivers: Forecast.drivers (feature, label, contribution_log, value, pct). Contributions add up exactly,
    so merging lines never changes the total. Lines moving the forecast by under min_pct are dropped."""
    if drivers is None or not len(drivers):
        return drivers, []
    d = drivers.set_index("feature")
    used, rows, missing = set(), [], []
    for f in FIELDS:
        cols = [c for c in f.cols if c in d.index]
        flag = f.flag if f.flag and f.flag in d.index else None
        if not cols and not flag:
            continue
        blank = bool(d.loc[flag, "value"] >= 0.5) if flag else all(c in imputed for c in cols)
        members = cols + ([flag] if flag else [])
        used.update(members)
        if blank:
            effect = float(d.loc[members, "contribution_log"].sum())
            label = ("No previous franchise film" if f.key == "franchise_prev" and not is_franchise
                     else UNKNOWN_CAST if f.key == "star" and "star" in typed else f.blank)
            rows.append({"feature": f"blank:{f.key}", "label": label, "contribution_log": effect, "value": np.nan})
            if f.listed or (f.key == "franchise_prev" and is_franchise):
                pct = _pct(effect)
                missing.append({"key": f.key, "label": label, "pct": pct, "text": missing_text(f, pct, label)})
            continue
        if not cols:  # a flag with no input of its own in this model
            rows.append({"feature": flag, "label": f.label, "contribution_log": float(d.loc[flag, "contribution_log"]),
                         "value": np.nan})
            continue
        top = max(cols, key=lambda c: abs(d.loc[c, "contribution_log"]))
        for c in cols:
            extra = float(d.loc[flag, "contribution_log"]) if flag and c == top else 0.0
            rows.append({"feature": c, "label": _filled_label(f, c, float(d.loc[c, "value"]), d.loc[c, "label"]),
                         "contribution_log": float(d.loc[c, "contribution_log"]) + extra, "value": d.loc[c, "value"]})
    rest = d.drop(index=[c for c in used if c in d.index]).reset_index()
    out = pd.concat([pd.DataFrame(rows), rest[["feature", "label", "contribution_log", "value"]]], ignore_index=True)
    out["pct"] = 100 * (np.exp(out["contribution_log"]) - 1)
    out = out[out["pct"].abs() >= min_pct].sort_values("contribution_log", key=np.abs, ascending=False)
    return out.reset_index(drop=True), sorted(missing, key=lambda m: -abs(m["pct"]))


def missing_text(field: Field, pct: float, label: str | None = None) -> str:
    """One line for the Missing details box, e.g. "Budget not given: forecast lowered by about 55%. ..."."""
    label = label or field.blank
    ask = "Check the spelling, or add better-known names." if label == UNKNOWN_CAST else field.ask
    if abs(pct) < 1:
        return f"{label}: little effect on this forecast. {ask}".strip()
    way, why = ("lowered", field.why_down) if pct < 0 else ("raised", field.why_up)
    return f"{label}: forecast {way} by about {abs(pct):.0f}%. {why} {ask}".replace("  ", " ").strip()
