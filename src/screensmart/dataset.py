"""Modelling table and the time-based split (proposal 3.3)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .features import build_features, targets
from .utils import log

META = ["film_id", "title", "release_date", "distributor", "distributor_tier", "genres", "opening_gross",
        "opening_theaters", "peak_theaters", "total_gross", "tier", "wiki_views_early", "run_complete", "year", "split"]


def split_of(year: int) -> str:
    if year in config.TRAIN_YEARS:
        return "train"
    if year == config.VAL_YEAR:
        return "val"
    if year == config.TEST_YEAR:
        return "test"
    return "history"


def make_table(paths: Paths) -> pd.DataFrame:
    films = pd.read_parquet(paths.processed / "films.parquet")
    study = films[films["release_date"].dt.year.isin(config.STUDY_YEARS)].copy()
    X = build_features(study, history=films, schedule=films)
    y = targets(study)
    study["year"] = study["release_date"].dt.year
    study["split"] = study["year"].map(split_of)
    if "wiki_views_early" not in study:
        study["wiki_views_early"] = np.nan
    if "run_complete" not in study:
        study["run_complete"] = True
    table = pd.concat([study[META].reset_index(drop=True), y.drop(columns="tier").reset_index(drop=True),
                       X.reset_index(drop=True)], axis=1)
    table.to_parquet(paths.processed / "model_table.parquet", index=False)
    log.info("model table: %s", table["split"].value_counts().to_dict())
    return table


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @property
    def train_val(self) -> pd.DataFrame:
        return pd.concat([self.train, self.val])


def load_split(paths: Paths) -> Split:
    t = pd.read_parquet(paths.processed / "model_table.parquet")
    return Split(t[t["split"] == "train"].reset_index(drop=True),
                 t[t["split"] == "val"].reset_index(drop=True),
                 t[t["split"] == "test"].reset_index(drop=True))


def forward_chain_folds(years: pd.Series, min_train_years: int = 2) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds inside the training period: train on years < y, validate on y.
    Ordinary k-fold would let future films inform the past (Bergmeir & Benitez, 2012)."""
    ys = sorted(years.unique())
    folds = []
    for i in range(min_train_years, len(ys)):
        tr = np.flatnonzero(years < ys[i])
        va = np.flatnonzero(years == ys[i])
        if len(va):
            folds.append((tr, va))
    return folds
