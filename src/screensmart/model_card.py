"""Model card (Mitchell et al., 2019), regenerated from the saved reports on every run."""
from __future__ import annotations

import pandas as pd

from . import config
from .config import Paths
from .utils import read_json


def _f(v, nd=2):
    return "n/a" if v is None else f"{v:,.{nd}f}"


STAGE_ROWS = {"Facts only (retrained)": "5+ weeks out: film facts only",
              "Month out, early model (facts + early buzz)": "1-4 weeks out: facts + buzz from weeks 8 to 5",
              "Final week (main model, full buzz)": "Day before release: facts + buzz to the day before"}


def write_model_card(paths: Paths, save: bool = True) -> str:
    rep = paths.reports
    m = read_json(rep / "metrics.json")
    ex = read_json(rep / "exclusions.json")
    s1, s2 = m["stage1"], m["stage2"]
    lines = [
        "# ScreenSmart model card",
        "",
        f"Dataset: **{paths.dataset}**" + (" (SYNTHETIC DEMO DATA - numbers below are not findings)" if paths.is_demo else ""),
        f"Trained: {m['trained_at']} · train {m['n_train']} films (2018-2022), validation {m['n_val']} (2023), "
        f"test {m['n_test']} (2024).",
        "",
        "2024 was held out from training and tuning, and the final models are scored on it once. Earlier versions "
        "of the models were checked against it during development (see Limitations).",
        "",
        "## Purpose",
        "Advisory decision support for US theatrical release width. For a film weeks or days from release it "
        "returns an opening-weekend forecast with an 80% range, a recommended tier (limited / standard / wide) with "
        "a probability, the features that moved the forecast, similar past films, and how the forecast changes "
        "across the weekends around the planned date. A person always makes the final call.",
        "",
        "## Intended users",
        "Distributor release planners and cinema-chain head-office programmers deciding how wide a film opens. "
        "The output is a tier and an opening-weekend range, not a theater count, a run length or a per-cinema "
        "screen schedule.",
        "",
        "## Not intended for",
        "- Per-cinema screen or showtime scheduling (needs proprietary attendance data).",
        "- Films outside the US domestic market, or re-releases and event screenings.",
        "- Automated decisions with no human review.",
        "",
        "## Models",
        f"- **Stage One** (opening-weekend gross, log scale): `{s1['best_model']}`, chosen on 2023 from a lineup "
        "of historical lookup, Ridge, Lasso, random forest, LightGBM, XGBoost, CatBoost and an MLP, all tuned with "
        "Optuna on forward-chaining folds.",
        f"- **Ranges**: {s1['interval']['method']}.",
        f"- **Stage Two** (tier): `{s2['best_model']}` on Stage One features plus the out-of-fold Stage One "
        f"forecast and its band. Probability calibration: {s2['test'].get('calibration', 'n/a')}.",
        "- **Forecast stages**: the dashboard picks a model from the release date. More than 4 weeks out, Stage "
        "One and Stage Two are retrained on film facts only; within the last 4 weeks, on facts plus buzz from "
        "weeks 8 to 5 before release (the window that has fully happened by then); from the day before release, "
        "the main models above. Each is tuned, conformalised and calibrated the same way.",
        "- **Best-weekend finder**: scores the same film on weekday-matched dates up to 8 weeks either side of its "
        "release, with each date's season, holidays and calendar competition.",
        "",
        "## Performance on 2024 (held out)",
        "| Stage One | Model | Baseline (historical lookup) |",
        "|---|---|---|",
        f"| Median absolute % error | {_f(s1['test']['MdAPE_%'], 1)}% | {_f(s1['baseline_test']['MdAPE_%'], 1)}% |",
        f"| MAPE | {_f(s1['test']['MAPE_%'], 1)}% | {_f(s1['baseline_test']['MAPE_%'], 1)}% |",
        f"| RMSE ($M) | {_f(s1['test']['RMSE_$M'])} | {_f(s1['baseline_test']['RMSE_$M'])} |",
        f"| R² (log scale) | {_f(s1['test']['R2_log'], 3)} | {_f(s1['baseline_test']['R2_log'], 3)} |",
        f"| Forecast within 2x of actual | {_f(s1['test']['within_2x_%'], 1)}% | {_f(s1['baseline_test']['within_2x_%'], 1)}% |",
        "",
        f"80% range: covers {_f(s1['interval']['coverage_%'], 1)}% of 2024 films; the high end is typically "
        f"{_f(s1['interval']['median_width_ratio'], 1)}x the low end.",
        "",
        "| Stage Two | 2024 |",
        "|---|---|",
        f"| Accuracy | {_f(s2['test']['accuracy'], 3)} |",
        f"| Macro F1 | {_f(s2['test']['macro_F1'], 3)} |",
        *[f"| F1 {t} | {_f(s2['test'][f'F1_{t}'], 3)} |" for t in config.TIERS],
        f"| Right tier or adjacent | {_f(s2['test']['one_away_accuracy'], 3)} |",
        f"| Expected calibration error | {_f(s2['test']['ECE'], 3)} (uncalibrated {_f(s2['test_uncalibrated_ECE'], 3)}) |",
        "",
    ]
    stages = rep / "early_forecast.csv"
    if stages.exists():
        t = pd.read_csv(stages).set_index("forecast")
        lines += ["## Performance by forecast stage (2024)",
                  "| Forecast made | Within 2x | 80% range coverage | Typical range width | Tier accuracy | Macro F1 | ECE |",
                  "|---|---|---|---|---|---|---|"]
        for key, label in STAGE_ROWS.items():
            if key in t.index:
                r = t.loc[key]
                lines.append(f"| {label} | {r['within_2x_%']:.1f}% | {r['coverage_%']:.1f}% | "
                             f"{r['median_width_ratio']:.0f}x | {r['accuracy']:.3f} | {r['macro_F1']:.3f} | "
                             + (f"{r['ECE']:.3f} |" if "ECE" in r and pd.notna(r["ECE"]) else "n/a |"))
        lines.append("")
    fair = rep / "fairness.csv"
    if fair.exists():
        f = pd.read_csv(fair)
        lines += ["## Fairness across distributor tiers (2024)",
                  "| Group | n | Median APE | Bias | Range coverage | Tier accuracy | Under-recommended |",
                  "|---|---|---|---|---|---|---|"]
        for r in f.to_dict("records"):
            lines.append(f"| {r['distributor_tier']} | {r['n']} | {r['MdAPE_%']:.1f}% | "
                         f"{r['mean_signed_error_pct']:+.1f}% | {r['interval_coverage_%']:.1f}% | "
                         f"{r['tier_accuracy']:.3f} | {r['under_recommended_%']:.1f}% |")
        lines.append("")
    genre = rep / "genre_breakdown.csv"
    if genre.exists():
        g = pd.read_csv(genre)
        if len(g):
            lines += ["## Results by genre (2024)", "A film counts once per genre; genres under 10 test films are left out.", "",
                      "| Genre | n | Median APE | Range coverage | Tier accuracy |", "|---|---|---|---|---|"]
            lines += [f"| {r['genre']} | {r['n']} | {r['MdAPE_%']:.1f}% | {r['interval_coverage_%']:.1f}% | {r['tier_accuracy']:.3f} |"
                      for r in g.to_dict("records")]
            lines.append("")
    causal_file = rep / "causal.json"
    if causal_file.exists():
        causal_report = read_json(causal_file)
        for key, title, first_col in (("treatment_definition_check", "Causal estimate under different definitions of 'wide'",
                                       "Treatment defined by"),
                                      ("confounder_check", "Causal estimate with and without late buzz as a control",
                                       "Controls")):
            chk = causal_report.get(key)
            if chk:
                lines += [f"## {title}", f"| {first_col} | Films | Causal forest ATE | AIPW ATE (overlap) |", "|---|---|---|---|"]
                lines += [f"| {r['definition']} | {r['n']} | {r['forest_ate_pct']:+.0f}% | {r['aipw_ate_pct']:+.0f}% |" for r in chk]
                lines.append("")
    rebuilt = pd.Timestamp((rep / "exclusions.json").stat().st_mtime, unit="s", tz="UTC")
    trained = pd.Timestamp(m["trained_at"])
    stale = ([f"The data tables were rebuilt on {rebuilt:%Y-%m-%d}, after these models were trained on "
              f"{trained:%Y-%m-%d}. Coverage below is for the rebuilt tables: a source switched on since then "
              "reaches the forecast only after a retrain.", ""] if rebuilt > trained else [])
    lines += [
        "## Data",
        *stale,
        f"US theatrical releases {min(config.STUDY_YEARS)}-{max(config.STUDY_YEARS)} (earlier films used only as "
        "history for star power and franchise features). Source coverage: "
        + ", ".join(f"{k} {100 * v['study_films']:.0f}%{'' if v['used'] else ' (not used yet)'}" if v else f"{k} not collected"
                    for k, v in ex["source_coverage"].items()) + ".",
        "",
        "Exclusions, in order:",
        *[f"- {e['step']}: " + (f"removed {e['removed']}, " if "removed" in e else "")
          + (f"{e.get('films_after', e.get('films_in_study'))} films left" if ('films_after' in e or 'films_in_study' in e) else "")
          for e in ex["exclusions"]],
        "",
        "## Limitations and ethical notes",
        "- Box office is heavy-tailed; the forecast is a range, not a promise. Use the range, not the point.",
        "- Stage One forecasts the opening a film would get under *historical* allocation behaviour; it is not a "
        "counterfactual for a different width. The causal analysis addresses that question separately and rests on "
        "unconfoundedness, which cannot be verified (see the Rosenbaum bounds and placebo tests).",
        "- Tier labels come from what programmers actually did, so the recommender inherits past practice, "
        "including any past under-allocation of smaller distributors; the fairness table monitors this.",
        "- 2024 was checked against earlier versions of the models during development, so choices made along the "
        "way may have been nudged by it, and the 2024 results may be a little better than a truly fresh test would "
        "show.",
        "- YouTube view, like and comment counts are totals at collection time (November 2026), not the counts on "
        "release day.",
        "- Reddit was not collected: Reddit's API now needs approval for new apps, and approval was not granted in "
        "time. TikTok is not covered (no reliable open access).",
        "- Google Trends searches for titles that are common words (for example 'Together') also pick up "
        "unrelated searches.",
        "- Google Trends in weeks 8 to 5 is scaled against the same weeks of an anchor term, but Trends rounds to "
        "whole numbers relative to a later peak, so some big films read as zero this early.",
        "- Best-weekend comparisons are associations in past releases, not causal effects: studios keep the "
        "strongest dates for their strongest films. Competition after the release calendar ends is unknown and "
        "treated as typical.",
        f"- Critic scores are {'used' if config.USE_CRITIC_SCORES else 'not used'} as features "
        "(they often appear only at release).",
        "- Tier thresholds (600 / 2,500) are provisional and should be confirmed against the peak-theater histogram.",
    ]
    text = "\n".join(lines) + "\n"
    if save:
        (rep / "model_card.md").write_text(text)
    return text
