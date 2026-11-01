"""The buzz experiment (proposal 3.6, Objective 2, predictive part).

How much do pre-release public-preference signals improve the forecast over film facts
alone? The same model families are tuned with the same budget on each feature set:

  facts, facts+trends, facts+youtube, facts+reddit, facts+wikipedia, all

(plus facts+critic and all+critic when critic scores exist, as an upper bound on what early
reception could add) and scored on the 2024 films. The headline comparison (facts vs all) gets a
paired bootstrap confidence interval over test films, and the effect on Stage Two is
measured with the main run's classifier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .dataset import Split
from .evaluate import classification_metrics, interval_metrics, regression_metrics
from .features import CRITIC_FEATURES, SIGNAL_FAMILIES, feature_set
from .models import classifier
from .stage1 import conformal_qhat, oof_predictions, prepare, tune_and_fit
from .models import quantile_lgbm
from .stage2 import CLASSES, _fit, _smotenc, stage2_matrix
from .utils import log

SETS = ["facts", *[f"facts+{f}" for f in SIGNAL_FAMILIES], "all"]


def paired_bootstrap(y, pred_a, pred_b, n: int = 2000, seed: int = config.SEED) -> dict:
    """Bootstrap the difference in RMSE_log and MAE_log (b minus a) over test films."""
    rng = np.random.default_rng(seed)
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    ea, eb = pred_a - y, pred_b - y
    d_rmse, d_mae = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d_rmse.append(np.sqrt(np.mean(eb[i] ** 2)) - np.sqrt(np.mean(ea[i] ** 2)))
        d_mae.append(np.mean(np.abs(eb[i])) - np.mean(np.abs(ea[i])))
    d_rmse, d_mae = np.array(d_rmse), np.array(d_mae)
    return {
        "delta_RMSE_log": float(np.sqrt(np.mean(eb ** 2)) - np.sqrt(np.mean(ea ** 2))),
        "delta_RMSE_log_95CI": [float(np.quantile(d_rmse, 0.025)), float(np.quantile(d_rmse, 0.975))],
        "delta_MAE_log": float(np.mean(np.abs(eb)) - np.mean(np.abs(ea))),
        "delta_MAE_log_95CI": [float(np.quantile(d_mae, 0.025)), float(np.quantile(d_mae, 0.975))],
        "p_signals_not_better": float(np.mean(d_rmse >= 0)),
    }


def run(split: Split, s2_best: str | None = None, s2_params: dict | None = None,
        model_names=("ridge", "lightgbm"), n_trials: int = config.OPTUNA_TRIALS) -> dict:
    rows, preds, s1_models = [], {}, {}
    level = config.INTERVAL_COVERAGE
    a = (1 - level) / 2
    collected = [f for f, cols in SIGNAL_FAMILIES.items() if split.train[cols].notna().any().any()]
    skipped = [f for f in SIGNAL_FAMILIES if f not in collected]
    if skipped:
        log.info("buzz: no data for %s, those families are left out", ", ".join(skipped))
    # Early reception: critic scores often appear only at or after release, so these rows are an
    # upper bound on what reviews could add. They never feed the deployed forecaster by default.
    has_critics = bool(split.train[CRITIC_FEATURES].notna().any().any())
    if not has_critics:
        skipped.append("critic")
        log.info("buzz: no critic scores collected, early-reception comparison left out")
    critic_sets = ["facts+critic", "all+critic"] if has_critics and not config.USE_CRITIC_SCORES else []
    for fs in [*SETS, *critic_sets]:
        if fs.startswith("facts+") and fs.split("+", 1)[1] in skipped:
            continue
        cols = feature_set(fs)
        prep = prepare(split, cols)
        for name in model_names:
            model, params, cv = tune_and_fit(name, prep, split.train["year"], n_trials)
            p_te = model.predict(prep.Xte)
            preds[(fs, name)] = p_te
            s1_models[(fs, name)] = params
            row = {"feature_set": fs, "model": name, "n_features": len(cols), "cv_RMSE_log": cv,
                   **{f"test_{k}": v for k, v in regression_metrics(prep.yte, p_te).items()}}
            if name == "lightgbm":  # conformalised range at the same nominal coverage
                lo_m = quantile_lgbm(params, a).fit(prep.Xtr, prep.ytr)
                hi_m = quantile_lgbm(params, 1 - a).fit(prep.Xtr, prep.ytr)
                q = conformal_qhat(np.maximum(lo_m.predict(prep.Xva) - prep.yva, prep.yva - hi_m.predict(prep.Xva)), level)
                im = interval_metrics(prep.yte, lo_m.predict(prep.Xte) - q, hi_m.predict(prep.Xte) + q)
                row.update({f"test_{k}": v for k, v in im.items()})
            rows.append(row)
            log.info("buzz %-18s %-8s test RMSE_log %.3f", fs, name, row["test_RMSE_log"])
    table = pd.DataFrame(rows)

    y_te = split.test["log_opening"].to_numpy()
    headline = {name: paired_bootstrap(y_te, preds[("facts", name)], preds[("all", name)]) for name in model_names}

    stage2 = []
    if s2_best:
        for fs in ("facts", "all"):
            cols = feature_set(fs)
            prep = prepare(split, cols)
            # Stage One for this feature set, refit with that set's tuned LightGBM params
            name = "lightgbm" if "lightgbm" in model_names else model_names[0]
            params = s1_models[(fs, name)]
            from .models import regressor
            m1 = regressor(name, params).fit(prep.Xtr, prep.ytr)
            oof = oof_predictions(split, cols, name, params)
            Xtr = stage2_matrix(prep.Xtr, oof)
            Xte = stage2_matrix(prep.Xte, m1.predict(prep.Xte))
            enc = {c: i for i, c in enumerate(CLASSES)}
            ytr = split.train["tier"].map(enc).to_numpy()
            base = s2_best.split("+")[0]
            if s2_best.endswith("+smotenc"):
                Xtr, ytr = _smotenc(Xtr, ytr)
            clf = _fit(base, classifier(base, s2_params or {}), Xtr, ytr)
            met = classification_metrics(split.test["tier"].to_numpy(), clf.predict_proba(Xte), CLASSES)
            stage2.append({"feature_set": fs, "classifier": s2_best,
                           **{k: v for k, v in met.items() if k != "confusion_matrix"}})
    return {"table": table, "headline": headline, "stage2": pd.DataFrame(stage2),
            "collected_families": collected, "skipped_families": skipped}
