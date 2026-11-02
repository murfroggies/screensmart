"""Package the trained models and reports so a hosted dashboard can run without them in git.

Data and artifacts stay out of the repository. `python -m screensmart bundle` writes one
archive; upload it to a GitHub release of the private repo, and the hosted dashboard fetches
it on first start using the BUNDLE_REPO and BUNDLE_GITHUB_TOKEN secrets.
"""
from __future__ import annotations

import os
import tarfile
import tempfile
from pathlib import Path

import requests

from . import config
from .utils import log

BUNDLE_NAME = "screensmart_bundle.tar.gz"
RELEASE_TAG = "dashboard-bundle"
CONTENTS = ("models", "reports")  # under artifacts/<dataset>


def bundle_paths(paths: config.Paths) -> list[Path]:
    """Only what the dashboard reads: no raw exports, API caches or logs."""
    files = [paths.models.parent / c for c in CONTENTS]
    return files + [paths.processed / "films.parquet", paths.processed / "model_table.parquet"]


def make_bundle(paths: config.Paths, out: Path) -> Path:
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


def fetch_bundle(root: Path = config.ROOT) -> bool:
    """Download and unpack the bundle from the private release. False when not configured."""
    repo, token = os.environ.get("BUNDLE_REPO"), os.environ.get("BUNDLE_GITHUB_TOKEN")
    if not (repo and token):
        return False
    auth = {"Authorization": f"Bearer {token}"}
    release = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{RELEASE_TAG}", headers=auth, timeout=30)
    release.raise_for_status()
    asset = next(a for a in release.json()["assets"] if a["name"] == BUNDLE_NAME)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / BUNDLE_NAME
        with requests.get(asset["url"], headers={**auth, "Accept": "application/octet-stream"}, stream=True, timeout=300) as r:
            r.raise_for_status()
            with archive.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        extract_bundle(archive, root)
    return True
