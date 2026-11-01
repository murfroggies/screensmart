"""Stage Two: release-tier recommendation (proposal 3.5.2).

Inputs are the Stage One features plus features built from the Stage One output (the
predicted log gross and its band), which is what makes the system two-stage. For the
training years the Stage One forecasts are out-of-fold, so Stage Two learns how much to
trust a forecast it could not have memorised.

Classifiers: multinomial logistic regression (interpretable reference), random forest,
LightGBM, XGBoost, SVM and kNN, all with balanced class weights; plus logistic regression
on SMOTENC-oversampled data as the imbalance alternative. The chosen model's probabilities
are calibrated on 2023 (Platt scaling) and checked with a reliability table on 2024.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

import optuna

from . import config
from .dataset import Split, forward_chain_folds
from .evaluate import classification_metrics, reliability_table
from .models import CLASSIFIERS, S, classifier, classifier_space
from .stage1 import Stage1Result, oof_predictions
from .utils import log

CLASSES = config.TIERS


def stage2_matrix(X1: pd.DataFrame, pred_log: np.ndarray) -> pd.DataFrame:
    X = X1.copy()
    X["pred_log_open"] = pred_log
    band = pd.cut(np.exp(pred_log), config.GROSS_BANDS, labels=config.GROSS_BAND_LABELS, right=False)
    for lab in config.GROSS_BAND_LABELS:
        X[f"band_{lab}"] = (band == lab).astype(float)
    return X


def _fit(name: str, model, X, y):
    if name == "xgboost":
        return model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return model.fit(X, y)


def _binary_columns(X: pd.DataFrame) -> list[int]:
    return [i for i, c in enumerate(X.columns) if set(np.unique(X[c])) <= {0.0, 1.0}]


def _smotenc(X: pd.DataFrame, y: np.ndarray):
    cats = _binary_columns(X)
    sm = SMOTENC(categorical_features=cats, random_state=S, k_neighbors=5)
    Xr, yr = sm.fit_resample(X, y)
    return pd.DataFrame(Xr, columns=X.columns), yr


@dataclass
class Stage2Result:
    models: dict
    params: dict
    best: str
    calibrated: object
    columns: list[str]
    table: pd.DataFrame
    test_metrics: dict
    test_metrics_uncalibrated: dict
    reliability: pd.DataFrame
    importance: pd.Series
    proba_test: np.ndarray

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrated.predict_proba(X[self.columns])


class _Identity:
    """No recalibration: the model's own probabilities are used."""

    def __init__(self, model):
        self.model = model

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def choose_calibration(model, Xva: pd.DataFrame, yva: np.ndarray):
    """Platt-scale on 2023 only if it helps. With ~200 validation films a calibrator can
    make things worse, so compare raw vs cross-validated calibrated ECE within 2023 first."""
    from sklearn.model_selection import StratifiedKFold

    raw = model.predict_proba(Xva)
    cv_cal = np.zeros_like(raw)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=S).split(Xva, yva):
        c = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(Xva.iloc[tr], yva[tr])
        cv_cal[te] = c.predict_proba(Xva.iloc[te])
    labels = np.asarray(CLASSES)
    from .evaluate import expected_calibration_error
    ece_raw = expected_calibration_error(raw, labels[yva], CLASSES)
    ece_cal = expected_calibration_error(cv_cal, labels[yva], CLASSES)
    log.info("stage2 calibration check on 2023: ECE raw %.3f vs Platt (5-fold) %.3f", ece_raw, ece_cal)
    if ece_cal < ece_raw:
        return CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(Xva, yva), "platt (fit on 2023)"
    return _Identity(model), "none (raw probabilities were better calibrated)"


def confidence_label(p_max: float) -> str:
    return "High" if p_max >= 0.75 else "Medium" if p_max >= 0.5 else "Low"


def run(split: Split, s1: Stage1Result, cols: list[str], n_trials: int = config.OPTUNA_TRIALS,
        model_names=None) -> Stage2Result:
    model_names = model_names or CLASSIFIERS
    tf = s1.transformer
    oof = oof_predictions(split, cols, s1.best, s1.params[s1.best])
    Xtr = stage2_matrix(tf.transform(split.train, split.train["distributor_tier"]), oof)
    Xva_1 = tf.transform(split.val, split.val["distributor_tier"])
    Xte_1 = tf.transform(split.test, split.test["distributor_tier"])
    Xva = stage2_matrix(Xva_1, s1.predict_point(Xva_1))
    Xte = stage2_matrix(Xte_1, s1.predict_point(Xte_1))
    enc = {c: i for i, c in enumerate(CLASSES)}
    ytr, yva, yte = (d["tier"].map(enc).to_numpy() for d in (split.train, split.val, split.test))
    folds = forward_chain_folds(split.train["year"])

    models, params, rows = {}, {}, []
    for name in model_names:
        t0 = time.time()

        def objective(trial, name=name):
            p = classifier_space(name, trial)
            scores = []
            for tr, va in folds:
                m = _fit(name, classifier(name, p), Xtr.iloc[tr], ytr[tr])
                scores.append(f1_score(ytr[va], m.predict(Xtr.iloc[va]), average="macro"))
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=S))
        trials = max(5, n_trials // 2) if name in ("svm", "knn", "random_forest") else n_trials
        study.optimize(objective, n_trials=trials)
        params[name] = study.best_params
        models[name] = _fit(name, classifier(name, study.best_params), Xtr, ytr)
        log.info("stage2 %-13s cv macro-F1 %.3f  (%d trials, %.0fs)", name, study.best_value, trials, time.time() - t0)
        rows.append({"model": name, "cv_macro_F1": study.best_value})

    # Imbalance alternative: logistic regression on SMOTENC-oversampled training data.
    if "logistic" in models:
        Xs, ys = _smotenc(Xtr, ytr)
        models["logistic+smotenc"] = classifier("logistic", params["logistic"]).fit(Xs, ys)
        params["logistic+smotenc"] = params["logistic"]
        rows.append({"model": "logistic+smotenc", "cv_macro_F1": np.nan})

    for r in rows:
        m = models[r["model"]]
        for split_name, X, y in (("val", Xva, yva), ("test", Xte, yte)):
            met = classification_metrics(np.asarray(CLASSES)[y], m.predict_proba(X), CLASSES)
            r.update({f"{split_name}_{k}": v for k, v in met.items() if k != "confusion_matrix"})
    table = pd.DataFrame(rows)
    best = table.sort_values("val_macro_F1", ascending=False)["model"].iloc[0]
    log.info("stage2 best on 2023 validation: %s", best)

    calibrated, calibration_choice = choose_calibration(models[best], Xva, yva)
    p_raw, p_cal = models[best].predict_proba(Xte), calibrated.predict_proba(Xte)
    y_test_lab = np.asarray(CLASSES)[yte]
    test_cal = classification_metrics(y_test_lab, p_cal, CLASSES)
    test_raw = classification_metrics(y_test_lab, p_raw, CLASSES)
    test_cal["calibration"] = calibration_choice
    log.info("stage2 test (calibration: %s): accuracy %.3f macro-F1 %.3f ECE %.3f (uncalibrated ECE %.3f)",
             calibration_choice, test_cal["accuracy"], test_cal["macro_F1"], test_cal["ECE"], test_raw["ECE"])

    imp = permutation_importance(models[best], Xte, yte, scoring="f1_macro", n_repeats=5, random_state=S)
    importance = pd.Series(imp.importances_mean, index=Xte.columns).sort_values(ascending=False)
    return Stage2Result(models, params, best, calibrated, list(Xtr.columns), table, test_cal, test_raw,
                        reliability_table(p_cal, y_test_lab, CLASSES), importance, p_cal)


def shap_importance(r2: Stage2Result, s1: Stage1Result, split: Split, n_films: int = 100,
                    n_background: int = 25) -> pd.DataFrame:
    """SHAP importance for whichever classifier won, including non-tree models (proposal 3.5.2).

    Model-agnostic permutation SHAP on the calibrated probabilities, computed on 2023 films so
    that explaining the model never touches the held-out year. Values are mean |change in the
    probability of that tier|, per tier and averaged over tiers.
    """
    import shap

    X1 = s1.transformer.transform(split.val, split.val["distributor_tier"])
    X = stage2_matrix(X1, s1.predict_point(X1))[r2.columns]
    columns = list(X.columns)

    def proba(a):
        return r2.calibrated.predict_proba(pd.DataFrame(a, columns=columns))

    background = X.sample(min(n_background, len(X)), random_state=S).to_numpy()
    sample = X.sample(min(n_films, len(X)), random_state=S + 1).to_numpy()
    explainer = shap.explainers.Permutation(proba, shap.maskers.Independent(background), seed=S)
    values = explainer(sample, max_evals=2 * len(columns) + 1, silent=True).values  # films x features x tiers
    out = pd.DataFrame(np.abs(values).mean(axis=0), index=columns, columns=[f"shap_{c}" for c in CLASSES])
    out.insert(0, "shap_mean", out.mean(axis=1))
    return out.sort_values("shap_mean", ascending=False).rename_axis("feature").reset_index()
