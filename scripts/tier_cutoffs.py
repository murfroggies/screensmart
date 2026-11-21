"""How the tier cut-offs sit in the data, using 2018 to 2023 films only (2024 is never read).

    .venv/bin/python scripts/tier_cutoffs.py [--dataset real]

Writes docs/tier_cutoffs.md and docs/tier_cutoffs_peak_theaters.png. Changes nothing in config.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from screensmart import config  # noqa: E402
from screensmart.config import Paths  # noqa: E402

SCHEMES = {"600 / 2,500 (current)": (600, 2500), "600 / 2,000": (600, 2000), "1,000 / 2,500": (1000, 2500)}
BIN = 100
DOCS = ROOT / "docs"


def tiers(peak: pd.Series, lo: int, hi: int) -> pd.Series:
    """Same rule as utils.tier_from_theaters: limited < lo <= standard < hi <= wide."""
    return pd.Series(np.where(peak >= hi, "wide", np.where(peak >= lo, "standard", "limited")), index=peak.index)


def share_table(films: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    t = tiers(films["peak_theaters"], lo, hi).to_numpy()
    years = films["year"].astype(str).to_numpy()
    rows = pd.DataFrame({"year": np.concatenate([years, np.full(len(years), "2018-2023")]),
                         "tier": np.concatenate([t, t])})  # every film once by year, once in the total
    by = pd.crosstab(rows["year"], rows["tier"], normalize="index").mul(100)
    n = rows["year"].value_counts()
    by = by.reindex(columns=config.TIERS, fill_value=0).round(1)
    by.insert(0, "films", n.reindex(by.index))
    return by.loc[sorted(i for i in by.index if i != "2018-2023") + ["2018-2023"]]


def md_table(df: pd.DataFrame, index_name: str) -> str:
    cols = [index_name] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, row in df.iterrows():
        cells = [f"{int(v):,}" if c == "films" else f"{v:,.1f}" for c, v in row.items()]
        lines.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(lines)


def histogram(peak: pd.Series, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(peak, bins=np.arange(0, peak.max() + BIN, BIN), color="#9AA0A6", edgecolor="white", linewidth=0.4)
    for v, style in ((600, "-"), (2500, "-"), (1000, ":"), (2000, ":")):
        ax.axvline(v, color="#C0392B" if style == "-" else "#2E86C1", ls=style, lw=1.2)
        ax.text(v, ax.get_ylim()[1] * 0.97, f" {v:,}", fontsize=8, va="top")
    ax.set_xlabel(f"Peak theaters ({BIN}-theater bins)")
    ax.set_ylabel("Films")
    ax.set_title("Peak theaters, 2018 to 2023 films (solid: current cut-offs, dotted: alternatives)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real")
    args = ap.parse_args()
    paths = Paths(args.dataset)
    t = pd.read_parquet(paths.processed / "model_table.parquet", columns=["film_id", "year", "split", "peak_theaters"])
    films = t[t["split"].isin(["train", "val"])].copy()  # 2018-2022 and 2023: the test year stays out
    assert films["year"].max() < config.TEST_YEAR
    peak = films["peak_theaters"]
    DOCS.mkdir(exist_ok=True)
    fig_name = "tier_cutoffs_peak_theaters.png"
    histogram(peak, DOCS / fig_name)

    bins = pd.cut(peak, np.arange(0, 5000 + BIN, BIN), right=False).value_counts().sort_index()
    bins.index = [f"{int(b.left):,} to {int(b.right) - 1:,}" for b in bins.index]
    mid = bins.iloc[3:35]  # 300 to 3,499, where all three schemes put their cut-offs
    # Sparsest stretch of five bins (500 theaters) between the limited and wide ends.
    roll = bins.rolling(5).sum()
    window = roll.iloc[10:35]  # windows ending between 1,000 and 3,499
    end = window.idxmin()
    j = list(bins.index).index(end)
    sparse_lo, sparse_hi = (j - 4) * BIN, (j + 1) * BIN
    avg_sparse = bins.iloc[j - 4:j + 1].mean()
    avg_above = bins.iloc[20:44].mean()  # 2,000 to 4,399
    low_bin = mid.idxmin()
    below = bins.iloc[3:11]  # 300 to 1,099
    near = {c: int(((peak - c).abs() < BIN).sum()) for c in (600, 1000, 2000, 2500)}

    parts = [
        "# Tier cut-offs: how they sit in the data",
        "",
        f"Films released 2018 to 2023 that are in the modelling table ({len(films):,} films). 2024 films are left "
        "out so this check cannot be tuned to the test year. Tiers use peak theaters: limited below the lower "
        "cut-off, wide at or above the upper one, standard in between. Nothing in `config.py` was changed.",
        "",
        f"Made by `scripts/tier_cutoffs.py`.",
        "",
        "## Peak theaters",
        "",
        f"![Histogram of peak theaters]({fig_name})",
        "",
        f"Counts per {BIN}-theater bin, 300 to 3,499:",
        "",
        md_table(mid.to_frame("films"), "peak theaters"),
        "",
        "## Share of films per tier by year",
        "",
    ]
    for name, (lo, hi) in SCHEMES.items():
        parts += [f"### {name}", "", "Percent of each year's films; `films` is the count.", "",
                  md_table(share_table(films, lo, hi), "year"), ""]
    parts += [
        "## Where the gaps are",
        "",
        f"- From 300 to 1,099 theaters the counts fall from {below.iloc[0]} to between {below.iloc[3:].min()} and "
        f"{below.iloc[3:].max()} per {BIN}-theater bin, with no empty stretch. 600 sits on that slope, not in a gap: "
        f"{near[600]} films are within {BIN} theaters of it.",
        f"- The emptiest single bin between 300 and 3,499 is {low_bin} ({mid.min()} films), a narrow dip just above 1,000.",
        f"- The sparsest 500-theater stretch above 1,000 is {sparse_lo:,} to {sparse_hi - 1:,}: "
        f"{avg_sparse:.1f} films per {BIN}-theater bin, against {avg_above:.1f} per bin from 2,000 to 4,399.",
        f"- From about 2,000 to 4,400 the counts are roughly flat, so 2,500 does not fall in a gap: "
        f"{near[2500]} films are within {BIN} theaters of it.",
        f"- Films within {BIN} theaters of each candidate cut-off: "
        + ", ".join(f"{c:,}: {n}" for c, n in near.items()) + ". Fewer films near a cut-off means fewer films "
        "whose tier would flip with a small change in theater count.",
        "",
        "This note describes the data only. It does not recommend a change.",
        "",
    ]
    (DOCS / "tier_cutoffs.md").write_text("\n".join(parts))
    print(f"wrote docs/tier_cutoffs.md and docs/{fig_name}; sparsest stretch {sparse_lo}-{sparse_hi - 1}, near {near}")


if __name__ == "__main__":
    main()
