"""Package the trained models and reports so a hosted dashboard can run from a fresh checkout.

Raw data, caches and artifacts stay out of the repository, apart from one archive:
`python -m screensmart bundle` writes it to deploy/, it is committed to the private repo, and
the hosted dashboard unpacks it on first start.
"""
from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

from . import config
from .utils import log

BUNDLE_PATH = config.ROOT / "deploy" / "screensmart_bundle.tar.gz"
MARKER = Path("artifacts") / ".bundle_sha256"  # under root: which bundle was last unpacked there
CONTENTS = ("models", "reports")  # under artifacts/<dataset>


def bundle_paths(paths: config.Paths) -> list[Path]:
    """Only what the dashboard reads: no raw exports, API caches or logs."""
    files = [paths.models.parent / c for c in CONTENTS]
    return files + [paths.processed / f for f in ("films.parquet", "model_table.parquet", "collections.parquet")]


def make_bundle(paths: config.Paths, out: Path = BUNDLE_PATH) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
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
