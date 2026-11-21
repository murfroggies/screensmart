"""Project-wide settings. Every threshold the proposal calls "provisional" lives here."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 42

# Study population and time-based split (proposal 3.2 and 3.3).
STUDY_YEARS = range(2018, 2025)
TRAIN_YEARS = range(2018, 2023)
VAL_YEAR = 2023
TEST_YEAR = 2024

# Release tiers by peak theater count (proposal 3.5.2). Indicative; confirm against
# reports/<dataset>/figures/peak_theaters.png before final evaluation.
TIER_LIMITED_MAX = 600      # limited: peak < 600
TIER_WIDE_MIN = 2500        # wide: peak >= 2500, standard in between
TIERS = ["limited", "standard", "wide"]

# Films whose widest release is below this are festival or qualifying runs with
# no real allocation decision (proposal 3.3). Set from the EDA histogram.
MIN_PEAK_THEATERS = 25
# Event cinema (opera, concerts, sport, TV episodes): every release from these is an event screening.
EVENT_DISTRIBUTORS = ("Fathom Events", "Trafalgar Releasing")

# Forecast ranges (proposal 3.5.1).
INTERVAL_COVERAGE = 0.80
MODEL_BUNDLE = "screensmart.joblib"  # trained models under artifacts/<ds>/models/

# Pandemic indicator window (proposal 1.4).
PANDEMIC_START = "2020-03-13"
PANDEMIC_END = "2021-06-30"

# Critic scores often appear only at or after release. Off by default so the
# forecaster stays strictly pre-release; switch on for the "early reception" ablation.
USE_CRITIC_SCORES = False

# Hyperparameter search budget per model (Optuna trials).
OPTUNA_TRIALS = int(os.environ.get("SCREENSMART_TRIALS", 30))

# Star-power shrinkage: a name with n past films gets (n*mean + K*global)/(n+K).
STAR_SHRINK_K = 3

# Predicted-gross bands fed to Stage Two, in dollars.
GROSS_BANDS = [0, 1e6, 5e6, 20e6, 50e6, float("inf")]
GROSS_BAND_LABELS = ["under_1M", "1M_5M", "5M_20M", "20M_50M", "over_50M"]

# Distributor tiers (proposal 3.4). Matched case-insensitively as substrings.
MAJOR_STUDIOS = [
    "walt disney", "buena vista", "warner bros", "universal", "sony pictures releasing",
    "columbia", "paramount", "20th century", "twentieth century",
]
MINI_MAJORS = [
    "lionsgate", "lions gate", "stx", "metro-goldwyn", "mgm", "united artists releasing",
    "amazon mgm", "focus features", "searchlight", "a24", "neon", "open road",
    "bleecker street", "roadside attractions", "entertainment studios", "angel studios",
    "sony pictures classics", "summit",
]
DISTRIBUTOR_TIERS = ["major", "mini_major", "independent"]

GENRES = [
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama",
    "Family", "Fantasy", "History", "Horror", "Music", "Mystery", "Romance",
    "Science Fiction", "Thriller", "War", "Western",
]
RATINGS = ["G", "PG", "PG-13", "R", "NR"]


@dataclass(frozen=True)
class Paths:
    """All file locations for one dataset ("real" or "demo"), kept fully separate."""

    dataset: str

    @property
    def data(self) -> Path:
        return ROOT / "data" / self.dataset

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def cache(self) -> Path:
        return self.data / "cache"

    @property
    def interim(self) -> Path:
        return self.data / "interim"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def models(self) -> Path:
        return ROOT / "artifacts" / self.dataset / "models"

    @property
    def reports(self) -> Path:
        return ROOT / "artifacts" / self.dataset / "reports"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    @property
    def is_demo(self) -> bool:
        return self.dataset == "demo"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.cache, self.interim, self.processed, self.models, self.figures):
            p.mkdir(parents=True, exist_ok=True)
        return self


def default_dataset() -> str:
    """Use real data when a box office file has been dropped in, else the demo set."""
    env = os.environ.get("SCREENSMART_DATASET")
    if env:
        return env
    raw = ROOT / "data" / "real" / "raw"
    has_real = raw.exists() and any(raw.glob("boxoffice*"))
    return "real" if has_real else "demo"


def get_paths(dataset: str | None = None) -> Paths:
    return Paths(dataset or default_dataset()).ensure()


def load_env() -> None:
    """Read KEY=VALUE lines from ROOT/.env into os.environ (no extra dependency)."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.strip():
            os.environ.setdefault(key.strip(), value.strip())
