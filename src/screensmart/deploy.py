"""Package the trained models and reports so a hosted dashboard can run from a fresh checkout.

Raw data, caches and artifacts stay out of the repository, apart from one archive:
`python -m screensmart bundle` writes it to deploy/, it is committed to the private repo, and
the hosted dashboard unpacks it on first start.
"""
from __future__ import annotations

import dataclasses
import hashlib
import tarfile
import tempfile
from pathlib import Path

import joblib

from . import config
from .utils import log

BUNDLE_PATH = config.ROOT / "deploy" / "screensmart_bundle.tar.gz"
MARKER = Path("artifacts") / ".bundle_sha256"  # under root: which bundle was last unpacked there
CONTENTS = ("reports",)  # under artifacts/<dataset>, packed as they are; the models are slimmed first
MODEL_FILES = (config.MODEL_BUNDLE, "early.joblib")
EXPLAINABLE = {"lightgbm", "xgboost", "catboost", "ridge", "lasso", "random_forest"}  # explain.contributions


def bundle_paths(paths: config.Paths) -> list[Path]:
    """Only what the dashboard reads: no raw exports, API caches or logs."""
    files = [paths.models.parent / c for c in CONTENTS]
    return files + [paths.processed / f for f in ("films.parquet", "model_table.parquet", "collections.parquet")]


def _keep(models: dict, best: str) -> dict:
    """The chosen model, plus LightGBM when the chosen one can't explain its forecasts (predict.py falls back)."""
    keep = {best} | ({"lightgbm"} if best not in EXPLAINABLE and "lightgbm" in models else set())
    return {k: v for k, v in models.items() if k in keep}


def slim_main(bundle: dict, level: float = config.INTERVAL_COVERAGE) -> dict:
    """The main model file with only what the dashboard uses: the chosen Stage One model, the quantile pair
    for the 80% range, and the chosen tier model with its calibration. Results tables stay (they are small)."""
    s1, s2 = bundle["stage1"], bundle["stage2"]
    s1 = dataclasses.replace(s1, models=_keep(s1.models, s1.best), quantile_models={level: s1.quantile_models[level]},
                             cqr_qhat={level: s1.cqr_qhat[level]}, pred={})
    s2 = dataclasses.replace(s2, models={s2.best: s2.models[s2.best]})
    return {**bundle, "stage1": s1, "stage2": s2}


def slim_early(bundle: dict) -> dict:
    """The early-stage file with each stage's chosen model only."""
    out = dict(bundle)
    for k in ("facts", "early"):
        if k in out:
            out[k] = dataclasses.replace(out[k], models=_keep(out[k].models, out[k].best))
    return out


def make_bundle(paths: config.Paths, out: Path = BUNDLE_PATH) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(out, "w:gz") as tar:
        for name, slim in zip(MODEL_FILES, (slim_main, slim_early)):
            src = paths.models / name
            if not src.exists():
                raise FileNotFoundError(f"{src} is missing: train the {paths.dataset} dataset first")
            joblib.dump(slim(joblib.load(src)), Path(tmp) / name)
            tar.add(Path(tmp) / name, arcname=str(src.relative_to(config.ROOT)))
        for p in bundle_paths(paths):
            if not p.exists():
                raise FileNotFoundError(f"{p} is missing: build and train the {paths.dataset} dataset first")
            tar.add(p, arcname=str(p.relative_to(config.ROOT)))
    log.info("bundle: %s, %.0f MB", out, out.stat().st_size / 1e6)
    return out


def extract_bundle(archive: Path, root: Path) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")  # refuses absolute paths and links outside root


def _sha(archive: Path) -> str:
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def unpack_bundle(archive: Path = BUNDLE_PATH, root: Path = config.ROOT) -> bool:
    """Unpack the committed bundle. False when this checkout has none."""
    if not archive.exists():
        return False
    extract_bundle(archive, root)
    (root / MARKER).parent.mkdir(parents=True, exist_ok=True)
    (root / MARKER).write_text(_sha(archive))
    return True


def bundle_is_newer(archive: Path = BUNDLE_PATH, root: Path = config.ROOT) -> bool:
    """True when a bundle was unpacked here before and the committed one has changed since (a push
    after a retrain). Local results that never came from a bundle are left alone."""
    marker = root / MARKER
    return archive.exists() and marker.exists() and marker.read_text().strip() != _sha(archive)
