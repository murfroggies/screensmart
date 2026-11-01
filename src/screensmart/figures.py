"""Report figures (matplotlib, saved as PNG under artifacts/<ds>/reports/figures/)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .explain import friendly

TIER_COLORS = {"limited": "#7A8CA3", "standard": "#E0A43B", "wide": "#2F6FB0"}
ACCENT, GREY, RED = "#2F6FB0", "#8A8F98", "#C2453D"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def _save(fig, path: Path, demo: bool):
    if demo:
        fig.text(0.99, 0.01, "DEMO DATA - synthetic, not a finding", ha="right", va="bottom",
                 fontsize=7, color=RED, alpha=0.8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def peak_theaters(films: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = films["peak_theaters"].clip(lower=1)
    ax.hist(x, bins=np.logspace(0, np.log10(5000), 60), color=GREY)
    ax.set_xscale("log")
    for v, lab in ((config.MIN_PEAK_THEATERS, "excluded below"), (config.TIER_LIMITED_MAX, "limited | standard"),
                   (config.TIER_WIDE_MIN, "standard | wide")):
        ax.axvline(v, color=RED if v == config.MIN_PEAK_THEATERS else ACCENT, ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.92, f" {lab} ({v:,})", fontsize=7, rotation=90, va="top")
    ax.set_xlabel("Peak theater count (log scale)")
    ax.set_ylabel("Films")
    ax.set_title("Where the tier boundaries fall in the data")
    _save(fig, out, demo)


def stage1_models(table: pd.DataFrame, out: Path, demo: bool):
    t = table.sort_values("test_RMSE_log")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(t))
    ax.barh(y - 0.2, t["val_RMSE_log"], 0.4, label="2023 validation", color=GREY)
    ax.barh(y + 0.2, t["test_RMSE_log"], 0.4, label="2024 test", color=ACCENT)
    ax.set_yticks(y, t["model"])
    ax.invert_yaxis()
    ax.set_xlabel("RMSE on log opening gross (lower is better)")
    ax.set_title("Stage One model comparison")
    ax.legend(frameon=False)
    _save(fig, out, demo)


def pred_vs_actual(pred: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for tier, g in pred.groupby("tier"):
        ax.errorbar(g["opening_gross"] / 1e6, g["forecast_point"] / 1e6,
                    yerr=[((g["forecast_point"] - g["forecast_low"]) / 1e6).clip(lower=0),
                          ((g["forecast_high"] - g["forecast_point"]) / 1e6).clip(lower=0)],
                    fmt="o", ms=3, alpha=0.6, elinewidth=0.5, color=TIER_COLORS[tier], label=tier)
    lim = [pred[["opening_gross", "forecast_low"]].min().min() / 1e6 * 0.8, pred["forecast_high"].max() / 1e6 * 1.2]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual opening weekend ($M)")
    ax.set_ylabel("Forecast with 80% range ($M)")
    ax.set_title("2024 test films")
    ax.legend(frameon=False, title="Actual tier")
    _save(fig, out, demo)


def interval_calibration(cal: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for (method, g), c in zip(cal.groupby("method"), [ACCENT, GREY, "#E0A43B"]):
        ax.plot(g["nominal_%"], g["empirical_%"], "o-", label=method, color=c)
    ax.plot([45, 95], [45, 95], color="black", lw=0.8, ls=":")
    ax.set_xlabel("Stated coverage (%)")
    ax.set_ylabel("Actual coverage on 2024 (%)")
    ax.set_title("Are the forecast ranges honest?")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, out, demo)


def importance(imp: pd.Series, out: Path, demo: bool, title: str, xlabel: str):
    s = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh([friendly(i) for i in s.index], s.to_numpy(), color=ACCENT)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _save(fig, out, demo)


def confusion(cm: list[list[int]], out: Path, demo: bool):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), config.TIERS)
    ax.set_yticks(range(3), config.TIERS)
    ax.set_xlabel("Recommended")
    ax.set_ylabel("Actual")
    ax.set_title("Stage Two on 2024")
    _save(fig, out, demo)


def reliability(rel: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls=":")
    ax.scatter(rel["confidence"], rel["accuracy"], s=rel["n"] * 3, color=ACCENT, alpha=0.8)
    ax.plot(rel["confidence"], rel["accuracy"], color=ACCENT, lw=1)
    ax.set_xlim(0.3, 1)
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("Stated confidence")
    ax.set_ylabel("Share of recommendations that were right")
    ax.set_title("Tier confidence reliability (2024)")
    _save(fig, out, demo)


def buzz(table: pd.DataFrame, out: Path, demo: bool):
    t = table.pivot(index="feature_set", columns="model", values="test_RMSE_log")
    order = ["facts", *[i for i in t.index if i.startswith("facts+")], "all", *[i for i in t.index if i == "all+critic"]]
    t = t.reindex(order)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    t.plot.barh(ax=axes[0], color=[GREY, ACCENT][: t.shape[1]])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Test RMSE, log opening (lower is better)")
    axes[0].set_ylabel("")
    axes[0].set_title("Accuracy by feature set")
    axes[0].legend(frameon=False)
    if "test_median_width_ratio" in table:
        w = table.dropna(subset=["test_median_width_ratio"]).set_index("feature_set").reindex(order)
        axes[1].barh(w.index, w["test_median_width_ratio"], color=ACCENT)
        axes[1].invert_yaxis()
        for i, (cov, wid) in enumerate(zip(w["test_coverage_%"], w["test_median_width_ratio"])):
            axes[1].text(wid, i, f"  {cov:.0f}% covered", va="center", fontsize=7)
        axes[1].set_xlabel("80% range: high end / low end (narrower is better)")
        axes[1].set_title("Range width at the same coverage")
    _save(fig, out, demo)


def causal_estimates(est: pd.DataFrame, out: Path, demo: bool, truth: dict | None):
    e = est.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    labels = [f"{a} ({b})" if b != "-" else a for a, b in zip(e["estimator"], e["estimand"])]
    ax.scatter(e["pct_effect"], range(len(e)), color=[RED if "Naive" in l else ACCENT for l in labels], zorder=3)
    for i, r in e.iterrows():
        if pd.notna(r["pct_ci_low"]):
            ax.plot([r["pct_ci_low"], r["pct_ci_high"]], [i, i], color=ACCENT, lw=2, alpha=0.6)
    if truth:
        ax.axvline(truth["true_ATE_pct"], color="black", ls="--", lw=1, label=f"true ATE {truth['true_ATE_pct']:.0f}%")
        ax.axvline(truth["true_ATT_pct"], color=GREY, ls=":", lw=1, label=f"true ATT {truth['true_ATT_pct']:.0f}%")
        ax.legend(frameon=False, fontsize=7)
    ax.set_yticks(range(len(e)), labels)
    ax.set_xlabel("Effect of a wide (vs standard) release on total domestic gross, %")
    ax.set_title("Release-width effect: naive vs adjusted")
    _save(fig, out, demo)


def overlap(propensity: list, treated: list, out: Path, demo: bool):
    p, t = np.array(propensity), np.array(treated)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    bins = np.linspace(0, 1, 30)
    ax.hist(p[t == 0], bins, alpha=0.6, color=TIER_COLORS["standard"], label="standard")
    ax.hist(p[t == 1], bins, alpha=0.6, color=TIER_COLORS["wide"], label="wide")
    ax.set_xlabel("Estimated probability of a wide release")
    ax.set_ylabel("Films")
    ax.set_title("Overlap between wide and standard films")
    ax.legend(frameon=False)
    _save(fig, out, demo)


def balance(bal: pd.DataFrame, out: Path, demo: bool):
    b = bal.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    y = np.arange(len(b))
    ax.scatter(b["before"].abs(), y, color=RED, label="before matching")
    ax.scatter(b["after_matching"].abs(), y, color=ACCENT, label="after matching")
    ax.axvline(0.1, color="black", ls=":", lw=0.8)
    ax.set_yticks(y, [friendly(f) for f in b["feature"]])
    ax.set_xlabel("|standardised mean difference| (below 0.1 = balanced)")
    ax.set_title("Covariate balance")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, out, demo)


def placebo(draws: list, actual: float, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.hist(np.array(draws) * 100, bins=30, color=GREY)
    ax.axvline(actual * 100, color=RED, lw=1.5, label=f"real estimate ({actual * 100:.0f} log-pts)")
    ax.set_xlabel("Matching estimate with shuffled treatment (log points x100)")
    ax.set_title("Permutation placebo")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, out, demo)


def fairness(f: pd.DataFrame, out: Path, demo: bool):
    g = f[f["distributor_tier"] != "all"].set_index("distributor_tier")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    axes[0].bar(g.index, g["MdAPE_%"], color=ACCENT)
    axes[0].set_title("Median forecast error (%)")
    axes[1].bar(g.index, g["mean_signed_error_pct"], color=[RED if v < 0 else ACCENT for v in g["mean_signed_error_pct"]])
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("Forecast bias (%; below 0 = under-forecast)")
    axes[2].bar(g.index, g["tier_accuracy"], color=ACCENT)
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Tier accuracy")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    _save(fig, out, demo)


def genre_breakdown(g: pd.DataFrame, out: Path, demo: bool):
    d = g.sort_values("MdAPE_%")
    fig, axes = plt.subplots(1, 2, figsize=(9, max(3, 0.28 * len(d) + 1)), sharey=True)
    axes[0].barh([f"{a} ({n})" for a, n in zip(d["genre"], d["n"])], d["MdAPE_%"], color=ACCENT)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Median forecast error (%)")
    axes[1].barh(range(len(d)), d["tier_accuracy"], color=GREY)
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Tier accuracy")
    fig.suptitle("2024 results by genre (films in brackets; genres overlap)", fontsize=10)
    _save(fig, out, demo)


def eda_films_by_year(counts: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bottom = np.zeros(len(counts))
    for tier in counts.columns:
        ax.bar(counts.index.astype(str), counts[tier], bottom=bottom, label=tier, color=TIER_COLORS[tier])
        bottom += counts[tier].to_numpy()
    ax.set_ylabel("Films")
    ax.set_title("Films by year and release tier")
    ax.legend(frameon=False)
    _save(fig, out, demo)


def eda_opening_distribution(d: pd.DataFrame, out: Path, demo: bool):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].hist(d["opening_gross"] / 1e6, bins=60, color=GREY)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Opening weekend ($M)")
    axes[0].set_ylabel("Films (log scale)")
    axes[0].set_title("Raw dollars: a very long tail")
    bins = np.linspace(d["log_opening"].min(), d["log_opening"].max(), 40)
    for tier, g in d.groupby("tier"):
        axes[1].hist(g["log_opening"], bins=bins, alpha=0.65, label=tier, color=TIER_COLORS[tier])
    ticks = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
    axes[1].set_xticks(np.log(ticks), ["$1K", "$10K", "$100K", "$1M", "$10M", "$100M"])
    axes[1].set_xlabel("Opening weekend (log scale)")
    axes[1].set_title("Log dollars, by tier")
    axes[1].legend(frameon=False)
    _save(fig, out, demo)


def eda_theaters(d: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for tier, g in d.groupby("tier"):
        ax.scatter(g["opening_theaters"].clip(lower=1), g["peak_theaters"], s=7, alpha=0.5, label=tier, color=TIER_COLORS[tier])
    ax.plot([1, 5000], [1, 5000], color="black", lw=0.8)
    for v in (config.TIER_LIMITED_MAX, config.TIER_WIDE_MIN):
        ax.axvline(v, color=GREY, ls=":", lw=0.8)
        ax.axhline(v, color=GREY, ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Theaters on opening weekend")
    ax.set_ylabel("Peak theaters")
    ax.set_title("Films above the line widened after opening")
    ax.legend(frameon=False, title="Tier by peak")
    _save(fig, out, demo)


def eda_seasonality(monthly: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(monthly.index.astype(str), monthly["median"] / 1e6, color=ACCENT)
    ax.set_xlabel("Release month")
    ax.set_ylabel("Median opening ($M)")
    ax.set_title("Seasonality, excluding the pandemic window")
    _save(fig, out, demo)


def eda_genres(g: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(6.5, max(3, 0.28 * len(g) + 1)))
    ax.barh([f"{i} ({n})" for i, n in zip(g.index, g["size"])], g["median"] / 1e6, color=ACCENT)
    ax.invert_yaxis()
    ax.set_xlabel("Median opening ($M)")
    ax.set_title("Median opening by genre (films in brackets)")
    _save(fig, out, demo)


def eda_coverage(coverage: dict, out: Path, demo: bool):
    s = pd.Series(coverage).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.barh(s.index, 100 * s.to_numpy(), color=[RED if v == 0 else ACCENT for v in s])
    for i, v in enumerate(s):
        ax.text(100 * v + 1, i, f"{100 * v:.0f}%", va="center", fontsize=8)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Films with data (%)")
    ax.set_title("How complete each data source is")
    _save(fig, out, demo)


def eda_correlations(corr: pd.DataFrame, out: Path, demo: bool):
    labels = ["Log opening" if c == "log_opening" else friendly(c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, shrink=0.7, label="Spearman correlation")
    ax.set_title("Correlations between numeric features")
    _save(fig, out, demo)


def eda_buzz(d: pd.DataFrame, out: Path, demo: bool):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for tier, g in d.groupby("tier"):
        ax.scatter(np.exp(g["log_wiki_views_28d"]), g["opening_gross"] / 1e6, s=7, alpha=0.5, label=tier, color=TIER_COLORS[tier])
    ax.set_xscale("log")
    ax.set_yscale("log")
    rho = d["log_wiki_views_28d"].corr(d["log_opening"], method="spearman")
    ax.set_xlabel("Wikipedia views, 28 days before release")
    ax.set_ylabel("Opening weekend ($M)")
    ax.set_title(f"Pre-release attention vs opening (Spearman {rho:.2f})")
    ax.legend(frameon=False)
    _save(fig, out, demo)
