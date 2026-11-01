"""Phases 2-5 end to end: build -> train -> analyze. Every output lands in artifacts/<ds>/."""
from __future__ import annotations

import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from . import causal, config, data_dictionary, dataset, eda, experiments, fairness, figures, preprocess, stage1, stage2
from .config import Paths
from .features import feature_set
from .stage2 import CLASSES, confidence_label, stage2_matrix
from .utils import log, read_json, write_json

BUNDLE = "screensmart.joblib"


def build(paths: Paths) -> None:
    films = preprocess.build(paths)
    dataset.make_table(paths)
    study = films[films["release_date"].dt.year.isin(config.STUDY_YEARS)]
    # Tier boundaries get checked against this chart, so it leaves out the held-out year.
    seen = study[study["release_date"].dt.year != config.TEST_YEAR]
    figures.peak_theaters(seen, paths.figures / "peak_theaters.png", paths.is_demo)
    tiers = study.groupby([study["release_date"].dt.year, "tier"]).size().unstack(fill_value=0)
    tiers.to_csv(paths.reports / "tier_counts_by_year.csv")
    eda.run(paths)
    data_dictionary.build(paths)


def _test_predictions(split, r1, r2) -> pd.DataFrame:
    tf = r1.transformer
    X1 = tf.transform(split.test, split.test["distributor_tier"])
    point = r1.predict_point(X1)
    lo, hi = r1.predict_interval(X1)
    proba = r2.predict_proba(stage2_matrix(X1, point))
    out = split.test[["film_id", "title", "release_date", "distributor", "distributor_tier", "tier",
                      "opening_gross", "peak_theaters"]].copy()
    out["forecast_low"], out["forecast_point"], out["forecast_high"] = np.exp(lo), np.exp(point), np.exp(hi)
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = proba[:, i]
    out["recommended_tier"] = np.asarray(CLASSES)[proba.argmax(axis=1)]
    out["p_recommended"] = proba.max(axis=1)
    out["confidence"] = out["p_recommended"].map(confidence_label)
    return out, point, lo, hi, proba


def train(paths: Paths, n_trials: int = config.OPTUNA_TRIALS) -> dict:
    split = dataset.load_split(paths)
    cols = feature_set("all")
    r1 = stage1.run(split, cols, "all", n_trials=n_trials)
    r2 = stage2.run(split, r1, cols, n_trials=n_trials)

    rep = paths.reports
    r1.table.to_csv(rep / "stage1_models.csv", index=False)
    r1.intervals.to_csv(rep / "stage1_intervals.csv", index=False)
    r1.calibration.to_csv(rep / "stage1_interval_calibration.csv", index=False)
    if r1.importance is not None:
        r1.importance.rename("mean_abs_shap_log").to_csv(rep / "stage1_importance.csv")
    r2.table.to_csv(rep / "stage2_models.csv", index=False)
    r2.reliability.to_csv(rep / "stage2_reliability.csv", index=False)
    r2.importance.rename("macro_f1_drop").to_csv(rep / "stage2_importance.csv")
    preds, *_ = _test_predictions(split, r1, r2)
    preds.to_csv(rep / "test_predictions.csv", index=False)

    best1 = r1.table.set_index("model").loc[r1.best]
    base1 = r1.table.set_index("model").loc["historical_lookup"]
    cqr = r1.intervals[r1.intervals["method"].str.startswith("CQR")].iloc[0]
    summary = {
        "dataset": paths.dataset, "synthetic": paths.is_demo,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train": len(split.train), "n_val": len(split.val), "n_test": len(split.test),
        "optuna_trials": n_trials, "python": platform.python_version(),
        "stage1": {"best_model": r1.best, "params": r1.params[r1.best],
                   "test": {k.replace("test_", ""): best1[k] for k in best1.index if k.startswith("test_")},
                   "baseline_test": {k.replace("test_", ""): base1[k] for k in base1.index if k.startswith("test_")},
                   "interval": {"method": "CQR (LightGBM quantiles, conformalised on 2023)",
                                "nominal_%": cqr["nominal_%"], "coverage_%": cqr["coverage_%"],
                                "median_width_ratio": cqr["median_width_ratio"],
                                "qhat_log": r1.cqr_qhat[config.INTERVAL_COVERAGE]}},
        "stage2": {"best_model": r2.best, "params": r2.params[r2.best],
                   "test": {k: v for k, v in r2.test_metrics.items()},
                   "test_uncalibrated_ECE": r2.test_metrics_uncalibrated["ECE"]},
    }
    write_json(summary, rep / "metrics.json")

    joblib.dump({"stage1": r1, "stage2": r2, "feature_cols": cols, "summary": summary}, paths.models / BUNDLE)
    log.info("saved model bundle to %s", paths.models / BUNDLE)

    figures.stage1_models(r1.table, paths.figures / "stage1_models.png", paths.is_demo)
    figures.pred_vs_actual(preds, paths.figures / "pred_vs_actual.png", paths.is_demo)
    figures.interval_calibration(r1.calibration, paths.figures / "interval_calibration.png", paths.is_demo)
    if r1.importance is not None:
        figures.importance(r1.importance, paths.figures / "stage1_importance.png", paths.is_demo,
                           f"What drives the forecast ({r1.best}, mean |SHAP|)", "Mean |contribution| to log opening")
    figures.importance(r2.importance, paths.figures / "stage2_importance.png", paths.is_demo,
                       f"What drives the tier ({r2.best}, permutation)", "Drop in macro-F1 when shuffled")
    figures.confusion(r2.test_metrics["confusion_matrix"], paths.figures / "confusion_matrix.png", paths.is_demo)
    figures.reliability(r2.reliability, paths.figures / "reliability.png", paths.is_demo)
    return summary


def analyze(paths: Paths, n_trials: int = config.OPTUNA_TRIALS, skip=()) -> None:
    split = dataset.load_split(paths)
    bundle = joblib.load(paths.models / BUNDLE)
    r1, r2 = bundle["stage1"], bundle["stage2"]
    rep = paths.reports
    preds, point, lo, hi, proba = _test_predictions(split, r1, r2)

    if "buzz" not in skip:
        b = experiments.run(split, r2.best, r2.params[r2.best], n_trials=n_trials)
        b["table"].to_csv(rep / "buzz_experiment.csv", index=False)
        b["stage2"].to_csv(rep / "buzz_stage2.csv", index=False)
        write_json({**b["headline"], "_families": {"collected": b["collected_families"],
                                                    "not_collected": b["skipped_families"]}},
                   rep / "buzz_headline.json")
        figures.buzz(b["table"], paths.figures / "buzz_experiment.png", paths.is_demo)

    if "causal" not in skip:
        table = pd.read_parquet(paths.processed / "model_table.parquet")
        truth_file = paths.raw / "_truth.csv"
        truth = pd.read_csv(truth_file) if paths.is_demo and truth_file.exists() else None
        rec = preds.rename(columns={"opening_gross": "actual_opening"})[
            ["film_id", "recommended_tier", "p_recommended", "forecast_low", "forecast_point", "forecast_high",
             "actual_opening"]]
        c = causal.run(table, truth=truth, recommendations=rec)
        c.pop("_films").to_csv(rep / "causal_cate.csv", index=False)
        write_json(c, rep / "causal.json")
        est = pd.DataFrame(c["estimates"])
        figures.causal_estimates(est, paths.figures / "causal_estimates.png", paths.is_demo, c.get("ground_truth"))
        figures.overlap(c["overlap"]["propensity"], c["overlap"]["treated"], paths.figures / "propensity_overlap.png",
                        paths.is_demo)
        figures.balance(pd.DataFrame(c["balance"]), paths.figures / "balance.png", paths.is_demo)
        att = next(e["log_effect"] for e in c["estimates"] if e["estimator"].startswith("Propensity"))
        figures.placebo(c["permutation_placebo"]["draws"], att, paths.figures / "placebo.png", paths.is_demo)

    if "fairness" not in skip:
        f = fairness.run(split.test, point, lo, hi, proba)
        f.to_csv(rep / "fairness.csv", index=False)
        figures.fairness(f, paths.figures / "fairness.png", paths.is_demo)
        g = fairness.by_genre(split.test, point, lo, hi, proba)
        g.to_csv(rep / "genre_breakdown.csv", index=False)
        figures.genre_breakdown(g, paths.figures / "genre_breakdown.png", paths.is_demo)

    if "shap" not in skip:
        sh = stage2.shap_importance(r2, r1, split)
        sh.to_csv(rep / "stage2_shap.csv", index=False)
        figures.importance(sh.set_index("feature")["shap_mean"], paths.figures / "stage2_shap.png", paths.is_demo,
                           f"What drives the tier ({r2.best}, SHAP on 2023 films)",
                           "Mean |change in tier probability|, averaged over tiers")

    from .model_card import write_model_card
    write_model_card(paths)
    log.info("analysis done; reports in %s", rep)


def load_bundle(paths: Paths) -> dict:
    return joblib.load(paths.models / BUNDLE)


def summary(paths: Paths) -> dict:
    return read_json(paths.reports / "metrics.json")
