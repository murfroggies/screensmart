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

Writes reports/early_forecast.csv and early_forecast.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .dataset import load_split
from .evaluate import classification_metrics, interval_metrics, regression_metrics
from .features import FACT_FEATURES, SIGNAL_FEATURES
from .models import classifier, quantile_lgbm
from .predict import load_bundle
from .stage1 import conformal_qhat, oof_predictions, prepare, tune_and_fit
from .stage2 import CLASSES, _fit, _smotenc, stage2_matrix
from .utils import log

CUTOFF = 29  # last day of data, counted back from release: a forecast made four weeks out
EARLY_FEATURES = ["log_wiki_early_28d", "log_wiki_early_7d", "wiki_early_growth",
                  "trends_early_peak", "trends_early_mean", "trends_early_slope"]
FAMILIES = ("lightgbm", "xgboost")


def _wiki(path, release: pd.Timestamp) -> dict:
    views = json.loads(path.read_text()).get("views", {})
    if not views:
        return {}
    s = pd.Series({(pd.Timestamp(d) - release).days: v for d, v in views.items()})
    s = s[(s.index >= -56) & (s.index <= -CUTOFF)]
    if s.empty:
        return {}
    last7, before = s[s.index >= -CUTOFF - 6], s[s.index < -CUTOFF - 6]
    return {"log_wiki_early_28d": np.log1p(s.sum()), "log_wiki_early_7d": np.log1p(last7.sum()),
            "wiki_early_growth": np.log((last7.mean() + 1) / ((before.mean() if len(before) else 0) + 1))}


def _trends(path) -> dict:
    weeks = json.loads(path.read_text()).get("weeks", {})
    t = pd.DataFrame([(int(w), *v) for w, v in weeks.items() if -8 <= int(w) <= -5],
                     columns=["week", "interest", "anchor"])
    if t.empty:
        return {}
    rel = t["interest"] / max(t["anchor"].mean(), 1) * 50  # the ratio is unchanged by Trends' 0-100 rescaling
    slope = np.polyfit(t["week"], rel, 1)[0] if t["week"].nunique() >= 2 else np.nan
    return {"trends_early_peak": np.log1p(rel.max()), "trends_early_mean": np.log1p(rel.mean()),
            "trends_early_slope": np.sign(slope) * np.log1p(abs(slope))}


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
    return pd.DataFrame(rows).set_index("film_id").reindex(columns=EARLY_FEATURES)


def _with_early(df: pd.DataFrame, sig: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in EARLY_FEATURES if c in df]).join(sig, on="film_id")


def _score(name, y, point, lo, hi, tier_true, proba) -> dict:
    row = {"forecast": name, **regression_metrics(y, point)}
    if lo is not None:
        row.update(interval_metrics(y, lo, hi))
    if proba is not None:
        met = classification_metrics(tier_true, proba, CLASSES)
        row.update({k: met[k] for k in ("accuracy", "one_away_accuracy", "macro_F1")})
    return row


def run(paths: Paths, n_trials: int = config.OPTUNA_TRIALS) -> pd.DataFrame:
    split = load_split(paths)
    b = load_bundle(paths)
    s1, s2 = b["stage1"], b["stage2"]
    sig = early_signals(pd.concat([split.train, split.val, split.test]), paths)
    split.train, split.val, split.test = (_with_early(d, sig) for d in (split.train, split.val, split.test))
    te = split.test
    y, tier = te["log_opening"].to_numpy(), te["tier"].to_numpy()
    rows = []
    log.info("early: Wikipedia for %.0f%% of films, Trends for %.0f%%",
             100 * sig["log_wiki_early_28d"].notna().mean(), 100 * sig["trends_early_peak"].notna().mean())

    # The deployed system, scored with full buzz and with buzz left blank.
    for label, frame in (("Final week (main model, full buzz)", te),
                         ("Month out, today (main model, buzz blank)", te.assign(**{c: np.nan for c in SIGNAL_FEATURES}))):
        X1 = s1.transformer.transform(frame, frame["distributor_tier"])
        point = s1.predict_point(X1)
        lo, hi = s1.predict_interval(X1)
        rows.append(_score(label, y, point, lo, hi, tier, s2.predict_proba(stage2_matrix(X1, point))))

    # Retrained on what exists a month out: facts only, and facts + early buzz.
    level, a = config.INTERVAL_COVERAGE, (1 - config.INTERVAL_COVERAGE) / 2
    preds = {}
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
        rows.append({**_score(label, y, point, lo, hi, tier, clf.predict_proba(stage2_matrix(prep.Xte, point))),
                     "model": best})
        preds[label] = point
        log.info("early %-45s %s val RMSE_log %.3f", label, best, val[best])

    out = pd.DataFrame(rows)
    out.to_csv(paths.reports / "early_forecast.csv", index=False)
    (paths.reports / "early_forecast.json").write_text(json.dumps({
        "cutoff_days_before_release": CUTOFF, "features": EARLY_FEATURES,
        "coverage": {"wikipedia": float(sig["log_wiki_early_28d"].notna().mean()),
                     "trends": float(sig["trends_early_peak"].notna().mean())},
        "results": rows}, indent=2, default=float))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real")
    ap.add_argument("--trials", type=int, default=config.OPTUNA_TRIALS)
    args = ap.parse_args()
    config.load_env()
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(run(Paths(args.dataset), args.trials).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
