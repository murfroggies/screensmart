"""Model families compared in both stages, with their Optuna search spaces (proposal 3.5)."""
from __future__ import annotations

import warnings

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier, XGBRegressor

from . import config

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
S = config.SEED


# ----------------------------------------------------------------------------- Stage One
def regressor(name: str, p: dict):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=p.get("alpha", 1.0)))
    if name == "lasso":
        return make_pipeline(StandardScaler(), Lasso(alpha=p.get("alpha", 0.01), max_iter=20000))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=400, random_state=S, n_jobs=-1, **p)
    if name == "lightgbm":
        return LGBMRegressor(random_state=S, verbose=-1, subsample_freq=1, n_jobs=4, **p)
    if name == "xgboost":
        return XGBRegressor(random_state=S, n_jobs=4, tree_method="hist", **p)
    if name == "catboost":
        return CatBoostRegressor(random_seed=S, verbose=0, thread_count=4, allow_writing_files=False, **p)
    if name == "mlp":
        hidden = {"64": (64,), "128": (128,), "64-32": (64, 32)}[p.get("hidden", "64")]
        net = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=hidden, alpha=p.get("alpha", 1e-3), learning_rate_init=p.get("lr", 1e-3),
            max_iter=3000, early_stopping=True, n_iter_no_change=30, random_state=S))
        return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())
    raise ValueError(name)


def regressor_space(name: str, t: optuna.Trial) -> dict:
    if name == "ridge":
        return {"alpha": t.suggest_float("alpha", 1e-2, 1e3, log=True)}
    if name == "lasso":
        return {"alpha": t.suggest_float("alpha", 1e-4, 0.5, log=True)}
    if name == "random_forest":
        return {"max_depth": t.suggest_int("max_depth", 4, 24),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20),
                "max_features": t.suggest_float("max_features", 0.2, 1.0)}
    if name == "lightgbm":
        return {"n_estimators": t.suggest_int("n_estimators", 150, 1200),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "num_leaves": t.suggest_int("num_leaves", 7, 63),
                "min_child_samples": t.suggest_int("min_child_samples", 5, 60),
                "subsample": t.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "xgboost":
        return {"n_estimators": t.suggest_int("n_estimators", 150, 1200),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 8),
                "min_child_weight": t.suggest_float("min_child_weight", 1, 20, log=True),
                "subsample": t.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "catboost":
        return {"iterations": t.suggest_int("iterations", 300, 1200),
                "learning_rate": t.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "depth": t.suggest_int("depth", 3, 8),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 10, log=True)}
    if name == "mlp":
        return {"hidden": t.suggest_categorical("hidden", ["64", "128", "64-32"]),
                "alpha": t.suggest_float("alpha", 1e-5, 1.0, log=True),
                "lr": t.suggest_float("lr", 1e-4, 1e-2, log=True)}
    raise ValueError(name)


REGRESSORS = ["ridge", "lasso", "random_forest", "lightgbm", "xgboost", "catboost", "mlp"]
TRIAL_SHARE = {"ridge": 0.5, "lasso": 0.5, "random_forest": 0.5, "catboost": 0.5, "mlp": 0.5}


def tune(make, space, X: pd.DataFrame, y: np.ndarray, folds, score, n_trials: int, direction="minimize"):
    """Optuna search scored on forward-chaining folds inside the training years."""

    def objective(trial):
        params = space(trial)
        vals = []
        for tr, va in folds:
            m = make(params).fit(X.iloc[tr], y[tr])
            vals.append(score(y[va], m, X.iloc[va]))
        return float(np.mean(vals))

    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=S))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


def quantile_lgbm(params: dict, alpha: float) -> LGBMRegressor:
    p = {k: v for k, v in params.items()}
    return LGBMRegressor(objective="quantile", alpha=alpha, random_state=S, verbose=-1,
                         subsample_freq=1, n_jobs=4, **p)


# ----------------------------------------------------------------------------- Stage Two
def classifier(name: str, p: dict):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=p.get("C", 1.0), class_weight="balanced", max_iter=5000))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=S, n_jobs=-1, **p)
    if name == "lightgbm":
        return LGBMClassifier(class_weight="balanced", random_state=S, verbose=-1, subsample_freq=1, n_jobs=4, **p)
    if name == "xgboost":
        return XGBClassifier(random_state=S, n_jobs=4, tree_method="hist", **p)
    if name == "svm":
        svc = SVC(C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), class_weight="balanced", random_state=S)
        return make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, ensemble=False, cv=3))
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=p.get("k", 15), weights="distance"))
    raise ValueError(name)


def classifier_space(name: str, t: optuna.Trial) -> dict:
    if name == "logistic":
        return {"C": t.suggest_float("C", 1e-3, 100, log=True)}
    if name == "random_forest":
        return {"max_depth": t.suggest_int("max_depth", 3, 20),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20),
                "max_features": t.suggest_float("max_features", 0.2, 1.0)}
    if name in ("lightgbm", "xgboost"):
        p = regressor_space(name, t)
        return p
    if name == "svm":
        return {"C": t.suggest_float("C", 1e-2, 100, log=True), "gamma": t.suggest_float("gamma", 1e-4, 1, log=True)}
    if name == "knn":
        return {"k": t.suggest_int("k", 3, 60)}
    raise ValueError(name)


CLASSIFIERS = ["logistic", "random_forest", "lightgbm", "xgboost", "svm", "knn"]
