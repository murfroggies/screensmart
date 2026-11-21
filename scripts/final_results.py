"""docs/final_results.md: the final real-data run next to the original run of 2 November.

    .venv/bin/python scripts/final_results.py --old artifacts/real_backup_2026-11-21 --tests 77

Reads artifacts/real/reports/ (the new run) and <old>/reports/. Writes tables only; it trains nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TIERS = ["limited", "standard", "wide"]
STAGES = [("Facts only (retrained)", "5+ weeks out (film facts only)"),
          ("Month out, early model (facts + early buzz)", "1 to 4 weeks out (facts + buzz from weeks 8 to 5)"),
          ("Final week (main model, full buzz)", "Day before release (facts + buzz to the day before)")]
SET_NAMES = {"facts": "Film facts only", "facts+trends": "Facts + Google Trends", "facts+wikipedia": "Facts + Wikipedia",
             "facts+youtube": "Facts + YouTube", "facts+reddit": "Facts + Reddit", "all": "Facts + all signals",
             "facts+critic": "Facts + critic scores", "all+critic": "Facts + all signals + critic scores"}
MODEL_NAMES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "ridge": "Ridge", "random_forest": "Random forest",
               "logistic": "Logistic regression", "logistic+smotenc": "Logistic regression (SMOTENC)",
               "svm": "SVM", "knn": "k-nearest neighbours", "elastic_net": "Elastic net", "catboost": "CatBoost"}
OLD, NEW = "2 Nov run", "Final run"


class Run:
    def __init__(self, folder: Path):
        r = folder / "reports"
        self.metrics = json.loads((r / "metrics.json").read_text())
        self.intervals = pd.read_csv(r / "stage1_intervals.csv")
        self.s2 = pd.read_csv(r / "stage2_models.csv")
        self.buzz = pd.read_csv(r / "buzz_experiment.csv")
        self.buzz_head = json.loads((r / "buzz_headline.json").read_text())
        self.causal = json.loads((r / "causal.json").read_text())
        self.fair = pd.read_csv(r / "fairness.csv")
        self.early = json.loads((r / "early_forecast.json").read_text())
        self.years = pd.read_csv(r / "tier_counts_by_year.csv")
        p = r / "stage2_platt_reference.json"
        self.platt_ref = json.loads(p.read_text()) if p.exists() else None


def name(m: str) -> str:
    return MODEL_NAMES.get(m, m)


def f(v, d=2, pct=False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:,.{d}f}%" if pct else f"{v:,.{d}f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(str(c) for c in r) + " |" for r in rows], ""]


def stage_one(o: Run, n: Run) -> list[str]:
    rows = []
    for label, key, d, pct in (("2024 log RMSE (lower is better)", "RMSE_log", 3, False),
                               ("R² on the log scale", "R2_log", 3, False),
                               ("Median % error", "MdAPE_%", 1, True),
                               ("Share within 2x of actual", "within_2x_%", 1, True)):
        rows.append([label, f(o.metrics["stage1"]["test"][key], d, pct), f(o.metrics["stage1"]["baseline_test"][key], d, pct),
                     f(n.metrics["stage1"]["test"][key], d, pct), f(n.metrics["stage1"]["baseline_test"][key], d, pct)])
    oi, ni = o.metrics["stage1"]["interval"], n.metrics["stage1"]["interval"]
    rows.append(["80% range: share of films inside", f(oi["coverage_%"], 1, True), "no range",
                 f(ni["coverage_%"], 1, True), "no range"])
    rows.append(["80% range: typical width (high / low, median)", f"{oi['median_width_ratio']:.1f}x", "no range",
                 f"{ni['median_width_ratio']:.1f}x", "no range"])
    out = ["## Stage One: opening-weekend forecast", "",
           f"Chosen model: {name(o.metrics['stage1']['best_model'])} in the {OLD}, "
           f"{name(n.metrics['stage1']['best_model'])} in the {NEW}. The model is chosen on 2023 validation only. "
           "The lookup baseline gives the median opening of 2018 to 2022 films with the same main genre, "
           "distributor tier and franchise status, falling back to broader groups when a group has fewer than "
           "5 films.", "",
           *table(["2024 test films", f"{OLD}: model", f"{OLD}: baseline", f"{NEW}: model", f"{NEW}: baseline"], rows),
           f"Range method: {ni['method']}. The baseline gives a single number, not a range.", ""]
    return out


def stage_two(o: Run, n: Run) -> list[str]:
    def raw(run: Run) -> pd.Series:  # the chosen model's own probabilities, before any calibration
        return run.s2.set_index("model").loc[run.metrics["stage2"]["best_model"]]
    ot, nt = o.metrics["stage2"]["test"], n.metrics["stage2"]["test"]
    orw, nrw = raw(o), raw(n)
    rows = [["Accuracy", f(ot["accuracy"] * 100, 1, True), f(nt["accuracy"] * 100, 1, True)],
            ["Macro-F1", f(ot["macro_F1"], 3), f(nt["macro_F1"], 3)],
            *[[f"F1, {t}", f(ot[f"F1_{t}"], 3), f(nt[f"F1_{t}"], 3)] for t in TIERS],
            ["Within one tier", f(ot["one_away_accuracy"] * 100, 1, True), f(nt["one_away_accuracy"] * 100, 1, True)]]
    def with_platt(run: Run, key: str, scale: float, d: int, pct: bool) -> str:
        t = run.metrics["stage2"]["test"]
        if "platt" in t["calibration"]:
            return f(t[key] * scale, d, pct)
        if run.platt_ref:  # not used by the pipeline: shown for reference only
            return f(run.platt_ref["with_platt"][key] * scale, d, pct) + " (not used)"
        return "not used"
    cal = [["Calibration used", ot["calibration"], nt["calibration"]],
           ["Calibration error (ECE), with Platt scaling", with_platt(o, "ECE", 1, 3, False),
            with_platt(n, "ECE", 1, 3, False)],
           ["Calibration error (ECE), without", f(o.metrics["stage2"]["test_uncalibrated_ECE"], 3),
            f(n.metrics["stage2"]["test_uncalibrated_ECE"], 3)],
           ["Accuracy, with Platt scaling", with_platt(o, "accuracy", 100, 1, True),
            with_platt(n, "accuracy", 100, 1, True)],
           ["Accuracy, without", f(orw["test_accuracy"] * 100, 1, True), f(nrw["test_accuracy"] * 100, 1, True)]]
    note = []
    if "platt" not in nt["calibration"] and n.platt_ref:
        note = [f"In the {NEW}, Platt scaling did not lower the calibration error on 2023, so the pipeline kept the "
                "raw probabilities. The \"(not used)\" numbers fit the same calibrator on 2023 and score it on 2024 "
                "(`scripts/platt_reference.py`). They are shown for reference only: 2024 is never used to choose, "
                "so the choice made on 2023 stands.", ""]
    out = ["## Stage Two: theater tier recommendation", "",
           f"Chosen model: {name(o.metrics['stage2']['best_model'])} in the {OLD}, "
           f"{name(n.metrics['stage2']['best_model'])} in the {NEW} (chosen on 2023 macro-F1).", "",
           *table(["2024 test films", OLD, NEW], rows),
           "Calibration. Platt scaling is fitted on 2023 and used only if it lowers the calibration error there "
           "(checked by cross-validation within 2023).", "",
           *table(["", OLD, NEW], cal), *note]
    for label, run in ((OLD, o), (NEW, n)):
        cm = run.metrics["stage2"]["test"]["confusion_matrix"]
        out += [f"Confusion matrix, {label} (rows: actual tier, columns: recommended tier):", "",
                *table(["Actual \\ recommended", *TIERS, "films"],
                       [[t, *cm[i], sum(cm[i])] for i, t in enumerate(TIERS)])]
    of, nf = (r.fair.set_index("distributor_tier").loc["all"] for r in (o, n))
    out += ["Wide recommendations:", "",
            *table(["2024 test films", OLD, NEW],
                   [["Recommended wide", f(of["recommended_wide_%"], 1, True), f(nf["recommended_wide_%"], 1, True)],
                    ["Actually wide", f(of["actual_wide_%"], 1, True), f(nf["actual_wide_%"], 1, True)]])]
    return out


def buzz(o: Run, n: Run) -> list[str]:
    sets = [s for s in SET_NAMES if s in set(o.buzz["feature_set"]) | set(n.buzz["feature_set"])]

    def cell(run: Run, s: str, model: str, col: str, d: int, pct=False) -> str:
        r = run.buzz[(run.buzz["feature_set"] == s) & (run.buzz["model"] == model)]
        return f(r[col].iloc[0], d, pct) if len(r) else "not collected"
    models = sorted(set(n.buzz["model"]))
    out = ["## Buzz experiment: what the public signals add", "",
           f"Each feature set is tuned and scored the same way. Families collected: "
           f"{', '.join(o.buzz_head['_families']['collected'])} in the {OLD}; "
           f"{', '.join(n.buzz_head['_families']['collected'])} in the {NEW}. "
           f"Not collected in the {NEW}: {', '.join(n.buzz_head['_families']['not_collected']) or 'none'}.", ""]
    for m in models:
        out += [f"{name(m)}, 2024 log RMSE (lower is better) and share within 2x:", "",
                *table(["Feature set", f"{OLD}: log RMSE", f"{NEW}: log RMSE", f"{OLD}: within 2x", f"{NEW}: within 2x"],
                       [[SET_NAMES[s], cell(o, s, m, "test_RMSE_log", 3), cell(n, s, m, "test_RMSE_log", 3),
                         cell(o, s, m, "test_within_2x_%", 1, True), cell(n, s, m, "test_within_2x_%", 1, True)]
                        for s in sets])]
    rows = []
    for m in models:
        for label, run in ((OLD, o), (NEW, n)):
            h = run.buzz_head.get(m)
            if h:
                lo, hi = h["delta_RMSE_log_95CI"]
                rows.append([name(m), label, f(h["delta_RMSE_log"], 3), f"{lo:.3f} to {hi:.3f}",
                             f(h["p_signals_not_better"], 3)])
    out += ["All signals against film facts only: change in 2024 log RMSE, with a paired bootstrap 95% interval "
            "over test films (2,000 draws). Below zero means the signals help. The pipeline computes this interval "
            "for all signals together only, not for each family alone.", "",
            *table(["Model", "Run", "Change in log RMSE", "95% interval", "Share of draws where signals do not help"],
                   rows)]
    return out


def pct_ci(lo, hi) -> str:
    return "n/a" if lo is None or (isinstance(lo, float) and np.isnan(lo)) else f"{lo:,.0f}% to {hi:,.0f}%"


def causal(o: Run, n: Run) -> list[str]:
    oc, nc = o.causal, n.causal
    out = ["## Causal estimate: what a wide release adds", "",
           f"Treatment: {nc['treatment']}. Outcome: {nc['outcome']}. Films: {oc['n']:,} in the {OLD} "
           f"({oc['n_wide']:,} wide, {oc['n_standard']:,} standard), {nc['n']:,} in the {NEW} "
           f"({nc['n_wide']:,} wide, {nc['n_standard']:,} standard). Effects are % change in total gross.", ""]
    rows = []
    for label, c in ((OLD, oc), (NEW, nc)):
        for e in c["estimates"]:
            rows.append([e["estimator"], e["estimand"], label, f"{e['pct_effect']:,.0f}%",
                         pct_ci(e.get("pct_ci_low"), e.get("pct_ci_high"))])
    out += table(["Method", "Estimand", "Run", "Effect", "95% interval"], rows)
    bo, bn = oc["balance_summary"], nc["balance_summary"]
    no, nn = oc["negative_control"], nc["negative_control"]
    po, pn = oc["permutation_placebo"], nc["permutation_placebo"]
    out += ["Checks:", "", *table(["Check", OLD, NEW], [
        ["Films trimmed for poor overlap (propensity outside 0.05 to 0.95)",
         oc["overlap"]["trimmed_outside_0.05_0.95"], nc["overlap"]["trimmed_outside_0.05_0.95"]],
        ["Largest standardised difference, before matching", f(bo["max_abs_smd_before"], 3), f(bn["max_abs_smd_before"], 3)],
        ["Largest standardised difference, after matching", f(bo["max_abs_smd_after"], 3), f(bn["max_abs_smd_after"], 3)],
        ["Share of features with difference under 0.1 after matching", f(bo["share_below_0.1_after"] * 100, 0, True),
         f(bn["share_below_0.1_after"] * 100, 0, True)],
        ["Rosenbaum sensitivity", oc["rosenbaum_note"], nc["rosenbaum_note"]],
        [f"Negative control ({nc['negative_control']['outcome']}), effect in log units",
         f"{no['ATE']:.3f} ({no['ci'][0]:.3f} to {no['ci'][1]:.3f}), {no['n']} films",
         f"{nn['ATE']:.3f} ({nn['ci'][0]:.3f} to {nn['ci'][1]:.3f}), {nn['n']} films"],
        [f"Permutation placebo ({pn['n']} shuffles of the treatment): mean, sd, p",
         f"{po['mean']:.3f}, {po['sd']:.3f}, p = {po['p_value']:.3f}",
         f"{pn['mean']:.3f}, {pn['sd']:.3f}, p = {pn['p_value']:.3f}"]])]
    for key, title in (("treatment_definition_check", "Other ways to define a wide release"),
                       ("confounder_check", "Fewer adjustment variables")):
        rows = []
        for label, c in ((OLD, oc), (NEW, nc)):
            for e in c[key]:
                rows.append([e["definition"], label, f"{e['n']:,}", f"{e['aipw_ate_pct']:,.0f}%",
                             pct_ci(*e["aipw_ci_pct"]), f"{e['forest_ate_pct']:,.0f}%", pct_ci(*e["forest_ci_pct"])])
        out += [f"{title} (AIPW and causal forest, average effect):", "",
                *table(["Definition", "Run", "Films", "AIPW", "AIPW 95% interval", "Causal forest", "Forest 95% interval"],
                       rows)]
    od = {e["distributor_tier"]: e for e in oc["cate_by_distributor_tier"]}
    nd = {e["distributor_tier"]: e for e in nc["cate_by_distributor_tier"]}
    out += ["Causal forest effect by distributor tier:", "",
            *table(["Distributor tier", f"{OLD}: films", f"{OLD}: effect", f"{NEW}: films", f"{NEW}: effect"],
                   [[t, od.get(t, {}).get("size", "n/a"), f"{od[t]['pct']:,.0f}%" if t in od else "n/a",
                     nd.get(t, {}).get("size", "n/a"), f"{nd[t]['pct']:,.0f}%" if t in nd else "n/a"]
                    for t in sorted(set(od) | set(nd))])]
    return out


def fairness(o: Run, n: Run) -> list[str]:
    cols = [("n", "Films", 0, False), ("MdAPE_%", "Median % error", 1, True),
            ("mean_signed_error_pct", "Average bias (% under or over)", 1, True),
            ("interval_coverage_%", "Inside 80% range", 1, True), ("tier_accuracy", "Tier accuracy", 1, True),
            ("under_recommended_%", "Recommended too small", 1, True), ("over_recommended_%", "Recommended too big", 1, True)]
    rows = []
    for t in ["major", "mini_major", "independent", "all"]:
        for label, run in ((OLD, o), (NEW, n)):
            r = run.fair.set_index("distributor_tier").loc[t]
            rows.append([t.replace("_", "-"), label,
                         *[f(r[c] * (100 if c == "tier_accuracy" else 1), d, p) for c, _, d, p in cols]])
    return ["## Fairness by distributor tier", "",
            "2024 test films. Bias below zero means the forecast was too low on average.", "",
            *table(["Distributor tier", "Run", *[c[1] for c in cols]], rows)]


def stages(o: Run, n: Run) -> list[str]:
    ob, nb = ({r["forecast"]: r for r in run.early["results"]} for run in (o, n))
    rows = []
    for key, label in STAGES:
        for run_label, b in ((OLD, ob), (NEW, nb)):
            r = b.get(key)
            if r:
                rows.append([label, run_label, f(r["RMSE_log"], 3), f(r["MdAPE_%"], 1, True),
                             f(r["within_2x_%"], 1, True), f(r["coverage_%"], 1, True),
                             f(r["accuracy"] * 100, 1, True), f(r["macro_F1"], 3)])
    return ["## Results by stage", "",
            "The same 2024 films forecast at three points before release. The stage forecasts were added on "
            f"13 November, so the {OLD} column comes from that day's run on the 2 November data and models "
            f"(kept in the same backup).", "",
            *table(["Stage", "Run", "Log RMSE", "Median % error", "Within 2x", "Inside 80% range", "Tier accuracy",
                    "Macro-F1"], rows)]


def tier_mix(o: Run, n: Run) -> list[str]:
    def shares(run: Run) -> pd.DataFrame:
        t = run.years.set_index("release_date")[TIERS]
        return t.assign(films=t.sum(axis=1)).pipe(lambda d: d.assign(**{c: d[c] / d["films"] * 100 for c in TIERS}))
    so, sn = shares(o), shares(n)
    rows = []
    for y in sorted(set(so.index) | set(sn.index)):
        if 2018 <= int(y) <= 2024:
            rows.append([y, *[f"{so.loc[y, 'films']:,.0f}" if y in so.index else "n/a"],
                         *[f(so.loc[y, c], 1, True) if y in so.index else "n/a" for c in TIERS],
                         f"{sn.loc[y, 'films']:,.0f}", *[f(sn.loc[y, c], 1, True) for c in TIERS]])
    return ["## Tier mix per year", "",
            "Films in the model table, by release year. Tiers use peak theaters: limited under 600, standard 600 to "
            "2,499, wide 2,500 and up.", "",
            *table(["Year", f"{OLD}: films", "limited", "standard", "wide", f"{NEW}: films", "limited", "standard",
                    "wide"], rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="artifacts/real_backup_2026-11-21")
    ap.add_argument("--new", default="artifacts/real")
    ap.add_argument("--tests", type=int, required=True, help="number of tests in the passing `make test` run")
    ap.add_argument("--out", default="docs/final_results.md")
    args = ap.parse_args()
    o, n = Run(ROOT / args.old), Run(ROOT / args.new)
    om, nm = o.metrics, n.metrics
    split_rows = [["Train (2018 to 2022)", f"{om['n_train']:,}", f"{nm['n_train']:,}"],
                  ["Validation (2023)", f"{om['n_val']:,}", f"{nm['n_val']:,}"],
                  ["Test (2024)", f"{om['n_test']:,}", f"{nm['n_test']:,}"]]
    out = ["# Final results", "",
           f"The final real-data run (trained {nm['trained_at'][:10]}, {nm['optuna_trials']} Optuna trials per model) "
           f"next to the original run of 2 November (trained {om['trained_at'][:10]}, {om['optuna_trials']} trials, "
           f"kept in `{args.old}/`). Settings, model lists and thresholds are the same in both runs. "
           "2024 was used only to score the final models, never to choose or tune anything.", "",
           "**The two runs are not scored on exactly the same films.** Between them the data cleaning changed which "
           "films are in each split: title merges, preview days, incomplete openings, thin records, event "
           "distributors and the manual review decisions (see `docs/data_review.md`). The 2024 test set went from "
           f"{om['n_test']} to {nm['n_test']} films. The data also changed: the franchise flag now counts only "
           "earlier parts, Wikipedia views now include renamed and redirected titles, and YouTube trailer data is "
           "now used. Differences between the runs mix the effect of these changes with the effect of scoring a "
           "different set of films.", "",
           *table(["Films", OLD, NEW], split_rows)]
    out += stage_one(o, n) + stage_two(o, n) + buzz(o, n) + causal(o, n) + fairness(o, n) + stages(o, n)
    out += tier_mix(o, n)
    out += ["## Tests", "", f"{args.tests} automated tests, all passing (`make test`, run before and after this run).", "",
            "Made by `scripts/final_results.py`.", ""]
    text = "\n".join(out)
    assert "—" not in text, "no em dashes in docs"
    (ROOT / args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
