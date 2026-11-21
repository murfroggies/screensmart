"""Early forecast: what Stage One can say four weeks before release.

The main forecaster reads buzz up to the day before release, so a month out the dashboard has
to leave buzz blank, and the model has learned that films without buzz data are little known.
This experiment rebuilds the buzz as it stood on day -29 from the raw caches:

  Wikipedia   daily views on days -56..-29 (4-week total, last week, growth)
  Trends      weeks -8..-5, scaled by the anchor term over those weeks only

It tunes the same model families on film facts + early buzz (Optuna on forward-chaining folds in
2018-2022, chosen on 2023) and scores 2024 once, against:

  final week  the main model with full buzz (only possible in the last days before release)
  blank buzz  the main model with buzz left blank, which is what the dashboard does a month out
  facts only  the same tuning on film facts alone

    .venv/bin/python -m screensmart.early [--dataset real] [--trials 30]

Writes reports/early_forecast.csv and early_forecast.json, and saves the facts-only and early models
(with each film's early buzz) to models/early.joblib for the dashboard.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import joblib

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .dataset import load_split
from .evaluate import classification_metrics, interval_metrics, regression_metrics
from .features import FACT_FEATURES, SIGNAL_FEATURES
from .models import classifier, quantile_lgbm
from .stage1 import conformal_qhat, oof_predictions, prepare, tune_and_fit
from .stage2 import CLASSES, _fit, _smotenc, choose_calibration, stage2_matrix
from .utils import log

CUTOFF = 29  # last day of data, counted back from release: a forecast made four weeks out
EARLY_RAW = ["early_wiki_views_28d", "early_wiki_views_7d", "early_wiki_growth",
             "early_trends_peak", "early_trends_mean", "early_trends_slope"]
EARLY_FEATURES = ["log_wiki_early_28d", "log_wiki_early_7d", "wiki_early_growth",
                  "trends_early_peak", "trends_early_mean", "trends_early_slope"]
FAMILIES = ("lightgbm", "xgboost")
BUNDLE = "early.joblib"


def early_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Model inputs from raw early buzz (views, Trends interest relative to the anchor)."""
    num = {c: pd.to_numeric(raw[c], errors="coerce") if c in raw else pd.Series(np.nan, index=raw.index)
           for c in EARLY_RAW}
    slope = num["early_trends_slope"]
    return pd.DataFrame({
        "log_wiki_early_28d": np.log1p(num["early_wiki_views_28d"]),
        "log_wiki_early_7d": np.log1p(num["early_wiki_views_7d"]), "wiki_early_growth": num["early_wiki_growth"],
        "trends_early_peak": np.log1p(num["early_trends_peak"]), "trends_early_mean": np.log1p(num["early_trends_mean"]),
        "trends_early_slope": np.sign(slope) * np.log1p(slope.abs())}, index=raw.index)


@dataclass
class HorizonModel:
    """A Stage One + Stage Two pair trained on what is known at one point before release."""
    label: str
    cols: list
    transformer: object
    best: str
    models: dict
    quantile: tuple
    qhat: float
    classifier: object
    test: dict

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.models[self.best].predict(X), dtype=float)

    def predict_interval(self, X: pd.DataFrame):
        point = self.predict_point(X)
        lo, hi = self.quantile[0].predict(X) - self.qhat, self.quantile[1].predict(X) + self.qhat
        return np.minimum(lo, point), np.maximum(hi, point)

    def predict_proba(self, X2: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(X2)


def _wiki(path, release: pd.Timestamp) -> dict:
    return early_wiki(json.loads(path.read_text()).get("views", {}), release)


def early_wiki(views: dict, release: pd.Timestamp) -> dict:
    """{date: views} -> the early window's total, last week (days -35..-29) and growth."""
    if not views:
        return {}
    s = pd.Series({(pd.Timestamp(d) - release).days: v for d, v in views.items()})
    s = s[(s.index >= -56) & (s.index <= -CUTOFF)]
    if s.empty:
        return {}
    last7, before = s[s.index >= -CUTOFF - 6], s[s.index < -CUTOFF - 6]
    return {"early_wiki_views_28d": float(s.sum()), "early_wiki_views_7d": float(last7.sum()),
            "early_wiki_growth": np.log((last7.mean() + 1) / ((before.mean() if len(before) else 0) + 1))}


def _trends(path) -> dict:
    return early_trends(json.loads(path.read_text()).get("weeks", {}))


def early_trends(weeks: dict) -> dict:
    """{week: [film interest, anchor interest]} (as acquire.sources.weekly_interest makes it) -> the
    early Trends features from weeks 8 to 5 before release. The dashboard's CSV upload uses this too."""
    t = pd.DataFrame([(int(w), *v) for w, v in weeks.items() if -8 <= int(w) <= -5],
                     columns=["week", "interest", "anchor"])
    if t.empty:
        return {}
    rel = t["interest"] / max(t["anchor"].mean(), 1) * 50  # the ratio is unchanged by Trends' 0-100 rescaling
    slope = np.polyfit(t["week"], rel, 1)[0] if t["week"].nunique() >= 2 else np.nan
    return {"early_trends_peak": float(rel.max()), "early_trends_mean": float(rel.mean()),
            "early_trends_slope": float(slope)}


def early_signals(table: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    rows = []
    for fid, rd in zip(table["film_id"], pd.to_datetime(table["release_date"])):
        row = {"film_id": fid}
        w, t = paths.cache / "wikipedia" / f"{fid}.json", paths.cache / "trends" / f"{fid}.json"
        if w.exists():
            row.update(_wiki(w, rd))
        if t.exists():
            row.update(_trends(t))
        rows.append(row)
    return pd.DataFrame(rows).set_index("film_id").reindex(columns=EARLY_RAW)


def _with_early(df: pd.DataFrame, sig: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in EARLY_RAW + EARLY_FEATURES if c in df]).join(sig, on="film_id")
    return df.join(early_features(df))


def _score(name, y, point, lo, hi, tier_true, proba) -> dict:
    row = {"forecast": name, **regression_metrics(y, point)}
    if lo is not None:
        row.update(interval_metrics(y, lo, hi))
    if proba is not None:
        met = classification_metrics(tier_true, proba, CLASSES)
        row.update({k: met[k] for k in ("accuracy", "one_away_accuracy", "macro_F1", "ECE")})
    return row


def run(paths: Paths, n_trials: int = config.OPTUNA_TRIALS) -> pd.DataFrame:
    from .pipeline import load_bundle  # training only: keeps the dashboard's imports light

    split = load_split(paths)
    b = load_bundle(paths)
    s1, s2 = b["stage1"], b["stage2"]
    sig = early_signals(pd.concat([split.train, split.val, split.test]), paths)
    split.train, split.val, split.test = (_with_early(d, sig) for d in (split.train, split.val, split.test))
    te = split.test
    y, tier = te["log_opening"].to_numpy(), te["tier"].to_numpy()
    rows = []
    log.info("early: Wikipedia for %.0f%% of films, Trends for %.0f%%",
             100 * sig["early_wiki_views_28d"].notna().mean(), 100 * sig["early_trends_peak"].notna().mean())

    # The deployed system, scored with full buzz and with buzz left blank.
    for label, frame in (("Final week (main model, full buzz)", te),
                         ("Month out, today (main model, buzz blank)", te.assign(**{c: np.nan for c in SIGNAL_FEATURES}))):
        X1 = s1.transformer.transform(frame, frame["distributor_tier"])
        point = s1.predict_point(X1)
        lo, hi = s1.predict_interval(X1)
        rows.append(_score(label, y, point, lo, hi, tier, s2.predict_proba(stage2_matrix(X1, point))))

    # Retrained on what exists a month out: facts only, and facts + early buzz.
    level, a = config.INTERVAL_COVERAGE, (1 - config.INTERVAL_COVERAGE) / 2
    saved = {}
    for label, cols in (("Facts only (retrained)", FACT_FEATURES), ("Month out, early model (facts + early buzz)",
                                                                     FACT_FEATURES + EARLY_FEATURES)):
        prep = prepare(split, cols)
        fits = {n: tune_and_fit(n, prep, split.train["year"], n_trials) for n in FAMILIES}
        val = {n: float(np.sqrt(np.mean((m.predict(prep.Xva) - prep.yva) ** 2))) for n, (m, _, _) in fits.items()}
        best = min(val, key=val.get)
        model, params, _ = fits[best]
        point = model.predict(prep.Xte)
        lgb_params = fits["lightgbm"][1]
        lo_m = quantile_lgbm(lgb_params, a).fit(prep.Xtr, prep.ytr)
        hi_m = quantile_lgbm(lgb_params, 1 - a).fit(prep.Xtr, prep.ytr)
        q = conformal_qhat(np.maximum(lo_m.predict(prep.Xva) - prep.yva, prep.yva - hi_m.predict(prep.Xva)), level)
        lo, hi = np.minimum(lo_m.predict(prep.Xte) - q, point), np.maximum(hi_m.predict(prep.Xte) + q, point)
        # Tier model trained the same way as the main one: on out-of-fold forecasts, same classifier and settings.
        enc = {c: i for i, c in enumerate(CLASSES)}
        Xtr, ytr = stage2_matrix(prep.Xtr, oof_predictions(split, cols, best, params)), \
            split.train["tier"].map(enc).to_numpy()
        base = s2.best.split("+")[0]
        if s2.best.endswith("+smotenc"):
            Xtr, ytr = _smotenc(Xtr, ytr)
        clf = _fit(base, classifier(base, s2.params[s2.best]), Xtr, ytr)
        # Platt-scaled on 2023 when that helps, as for the main tier model.
        clf, _ = choose_calibration(clf, stage2_matrix(prep.Xva, model.predict(prep.Xva)),
                                    split.val["tier"].map(enc).to_numpy())
        rows.append({**_score(label, y, point, lo, hi, tier, clf.predict_proba(stage2_matrix(prep.Xte, point))),
                     "model": best})
        saved["early" if EARLY_FEATURES[0] in cols else "facts"] = HorizonModel(
            label, cols, prep.transformer, best, {best: model}, (lo_m, hi_m), q, clf, rows[-1])
        log.info("early %-45s %s val RMSE_log %.3f", label, best, val[best])

    out = pd.DataFrame(rows)
    joblib.dump({**saved, "signals": sig, "cutoff": CUTOFF}, paths.models / BUNDLE)
    out.to_csv(paths.reports / "early_forecast.csv", index=False)
    (paths.reports / "early_forecast.json").write_text(json.dumps({
        "cutoff_days_before_release": CUTOFF, "features": EARLY_FEATURES,
        "coverage": {"wikipedia": float(sig["early_wiki_views_28d"].notna().mean()),
                     "trends": float(sig["early_trends_peak"].notna().mean())},
        "results": rows}, indent=2, default=float))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real")
    ap.add_argument("--trials", type=int, default=config.OPTUNA_TRIALS)
    args = ap.parse_args()
    config.load_env()
    from screensmart.early import run as run_  # saved models must name screensmart.early, not __main__
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(run_(Paths(args.dataset), args.trials).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
