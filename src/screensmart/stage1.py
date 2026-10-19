"""Stage One: opening-weekend demand forecast with a calibrated range (proposal 3.5.1).

Target: log opening-weekend gross. The model lineup runs from a historical-average lookup
(today's rule of thumb) through Ridge/Lasso, random forest and the gradient boosting family
to a small MLP. Hyperparameters are tuned with Optuna on forward-chaining folds inside
2018-2022, the best model is chosen on 2023, and 2024 is scored once at the end.

Ranges: LightGBM quantile regression (Koenker & Bassett, 1978), conformalised on the 2023
validation year (CQR; Romano et al., 2019; Angelopoulos & Bates, 2023) so that an 80% range
covers about 80% of films. A split-conformal band around the point model is reported for
comparison.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .dataset import Split, forward_chain_folds
from .evaluate import interval_metrics, regression_metrics
from .explain import global_importance
from .features import FeatureTransformer
from .models import REGRESSORS, TRIAL_SHARE, quantile_lgbm, regressor, regressor_space, tune
from .utils import log

TARGET = "log_opening"
CAL_LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9]


class HistoricalLookup:
    """Baseline standing in for "compare with similar past films": the median opening of
    training films in the same primary genre x distributor tier x franchise cell, falling
    back to coarser cells when a cell has fewer than 5 films."""

    def fit(self, meta: pd.DataFrame, y: np.ndarray) -> "HistoricalLookup":
        d = self._keys(meta).assign(y=y)
        self.levels = []
        for keys in (["g0", "dt", "fr"], ["g0", "dt"], ["dt", "fr"], ["dt"]):
            agg = d.groupby(keys)["y"].agg(["median", "size"])
            self.levels.append((keys, agg[agg["size"] >= 5]["median"]))
        self.global_ = float(np.median(y))
        return self

    @staticmethod
    def _keys(meta: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "g0": meta["genres"].fillna("").astype(str).str.split("|").str[0],
            "dt": meta["distributor_tier"].to_numpy(),
            "fr": meta["is_franchise"].to_numpy() if "is_franchise" in meta else 0,
        }, index=meta.index)

    def predict(self, meta: pd.DataFrame) -> np.ndarray:
        k = self._keys(meta)
        out = pd.Series(np.nan, index=meta.index)
        for keys, table in self.levels:
            idx = pd.MultiIndex.from_frame(k[keys]) if len(keys) > 1 else k[keys[0]]
            vals = pd.Series(table.reindex(idx).to_numpy(), index=meta.index)
            out = out.fillna(vals)
        return out.fillna(self.global_).to_numpy()


def winsorise(y: np.ndarray, q=(0.005, 0.995)) -> np.ndarray:
    lo, hi = np.quantile(y, q)
    return np.clip(y, lo, hi)


@dataclass
class Prepared:
    transformer: FeatureTransformer
    Xtr: pd.DataFrame
    Xva: pd.DataFrame
    Xte: pd.DataFrame
    ytr: np.ndarray
    yva: np.ndarray
    yte: np.ndarray


def prepare(split: Split, cols: list[str], target: str = TARGET) -> Prepared:
    tf = FeatureTransformer(cols).fit(split.train, split.train["distributor_tier"])
    return Prepared(tf, tf.transform(split.train, split.train["distributor_tier"]),
                    tf.transform(split.val, split.val["distributor_tier"]),
                    tf.transform(split.test, split.test["distributor_tier"]),
                    winsorise(split.train[target].to_numpy()), split.val[target].to_numpy(),
                    split.test[target].to_numpy())


def rmse_score(y, model, X):
    return float(np.sqrt(np.mean((model.predict(X) - y) ** 2)))


def tune_and_fit(name: str, prep: Prepared, years: pd.Series, n_trials: int):
    folds = forward_chain_folds(years)
    t0 = time.time()
    trials = max(5, int(n_trials * TRIAL_SHARE.get(name, 1.0)))
    params, cv = tune(lambda p: regressor(name, p), lambda t: regressor_space(name, t),
                      prep.Xtr, prep.ytr, folds, rmse_score, trials)
    model = regressor(name, params).fit(prep.Xtr, prep.ytr)
    log.info("stage1 %-13s cv RMSE_log %.3f  (%d trials, %.0fs)", name, cv, trials, time.time() - t0)
    return model, params, cv


def conformal_qhat(scores: np.ndarray, level: float) -> float:
    n = len(scores)
    k = min(n, int(np.ceil((n + 1) * level)))
    return float(np.sort(scores)[k - 1])


@dataclass
class Stage1Result:
    feature_set: str
    transformer: FeatureTransformer
    models: dict
    params: dict
    best: str
    table: pd.DataFrame
    pred: dict  # split -> model -> np.ndarray
    quantile_models: dict = field(default_factory=dict)  # level -> (lo_model, hi_model)
    cqr_qhat: dict = field(default_factory=dict)          # level -> qhat
    split_conformal_qhat: float = 0.0
    intervals: pd.DataFrame | None = None
    calibration: pd.DataFrame | None = None
    importance: pd.Series | None = None

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.models[self.best].predict(X), dtype=float)

    def predict_interval(self, X: pd.DataFrame, level: float = config.INTERVAL_COVERAGE):
        lo_m, hi_m = self.quantile_models[level]
        q = self.cqr_qhat[level]
        lo, hi = lo_m.predict(X) - q, hi_m.predict(X) + q
        point = self.predict_point(X)
        return np.minimum(lo, point), np.maximum(hi, point)


def run(split: Split, cols: list[str], feature_set: str = "all", model_names=None,
        n_trials: int = config.OPTUNA_TRIALS, intervals: bool = True) -> Stage1Result:
    model_names = model_names or REGRESSORS
    prep = prepare(split, cols)
    years = split.train["year"]
    models, params, cvs = {}, {}, {}
    for name in model_names:
        models[name], params[name], cvs[name] = tune_and_fit(name, prep, years, n_trials)

    baseline = HistoricalLookup().fit(split.train.assign(is_franchise=prep.Xtr["is_franchise"]), prep.ytr)
    pred = {"val": {}, "test": {}}
    pred["val"]["historical_lookup"] = baseline.predict(split.val.assign(is_franchise=prep.Xva["is_franchise"]))
    pred["test"]["historical_lookup"] = baseline.predict(split.test.assign(is_franchise=prep.Xte["is_franchise"]))
    for name, m in models.items():
        pred["val"][name] = m.predict(prep.Xva)
        pred["test"][name] = m.predict(prep.Xte)

    rows = []
    for name in ["historical_lookup", *models]:
        rows.append({"model": name, "cv_RMSE_log": cvs.get(name, np.nan),
                     **{f"val_{k}": v for k, v in regression_metrics(prep.yva, pred["val"][name]).items()},
                     **{f"test_{k}": v for k, v in regression_metrics(prep.yte, pred["test"][name]).items()}})
    table = pd.DataFrame(rows)
    best = table[table["model"] != "historical_lookup"].sort_values("val_RMSE_log")["model"].iloc[0]
    log.info("stage1 [%s] best on 2023 validation: %s", feature_set, best)

    res = Stage1Result(feature_set, prep.transformer, models, params, best, table, pred)
    res.importance = global_importance(best, models[best], prep.Xte)
    if res.importance is None and "lightgbm" in models:
        res.importance = global_importance("lightgbm", models["lightgbm"], prep.Xte)
    if intervals:
        _fit_intervals(res, prep)
    return res


def _fit_intervals(res: Stage1Result, prep: Prepared) -> None:
    lgb_params = res.params.get("lightgbm") or {}
    point_va, point_te = res.pred["val"][res.best], res.pred["test"][res.best]
    rows, cal = [], []
    for level in CAL_LEVELS:
        a = (1 - level) / 2
        lo_m = quantile_lgbm(lgb_params, a).fit(prep.Xtr, prep.ytr)
        hi_m = quantile_lgbm(lgb_params, 1 - a).fit(prep.Xtr, prep.ytr)
        lo_va, hi_va = lo_m.predict(prep.Xva), hi_m.predict(prep.Xva)
        q = conformal_qhat(np.maximum(lo_va - prep.yva, prep.yva - hi_va), level)
        res.quantile_models[level], res.cqr_qhat[level] = (lo_m, hi_m), q
        lo_te, hi_te = lo_m.predict(prep.Xte), hi_m.predict(prep.Xte)
        sc = conformal_qhat(np.abs(prep.yva - point_va), level)
        if level == config.INTERVAL_COVERAGE:
            res.split_conformal_qhat = sc
        methods = {
            "quantile regression (raw)": (lo_te, hi_te),
            "CQR (conformalised quantiles)": (np.minimum(lo_te - q, point_te), np.maximum(hi_te + q, point_te)),
            f"split conformal around {res.best}": (point_te - sc, point_te + sc),
        }
        for method, (lo, hi) in methods.items():
            m = interval_metrics(prep.yte, lo, hi)
            cal.append({"nominal_%": 100 * level, "method": method, "empirical_%": m["coverage_%"],
                        "median_width_ratio": m["median_width_ratio"]})
            if level == config.INTERVAL_COVERAGE:
                rows.append({"method": method, **m})
    res.intervals = pd.DataFrame(rows)
    res.calibration = pd.DataFrame(cal)
    log.info("stage1 intervals (test, %d%% nominal):\n%s", 100 * config.INTERVAL_COVERAGE,
             res.intervals[["method", "coverage_%", "median_width_ratio"]].to_string(index=False))


def oof_predictions(split: Split, cols: list[str], name: str, params: dict) -> np.ndarray:
    """Out-of-fold Stage One forecasts for the training years (leave one year out), so that
    Stage Two never trains on forecasts the forecaster made for films it had already seen."""
    out = np.zeros(len(split.train))
    for year in sorted(split.train["year"].unique()):
        tr = split.train[split.train["year"] != year]
        ho = split.train[split.train["year"] == year]
        tf = FeatureTransformer(cols).fit(tr, tr["distributor_tier"])
        m = regressor(name, params).fit(tf.transform(tr, tr["distributor_tier"]), winsorise(tr[TARGET].to_numpy()))
        out[(split.train["year"] == year).to_numpy()] = m.predict(tf.transform(ho, ho["distributor_tier"]))
    return out
