"""Causal effect of a wide release on revenue (proposal 2.8 and 3.6, Objective 2, causal part).

Question: for films that could plausibly go either standard (600-2,499 theaters) or wide
(2,500+), how much does going wide raise total domestic gross, once the film's own
strength is controlled for? Studios give wide releases to films they already expect to do
well, so the naive wide-vs-standard gap mixes the effect of the decision with appeal.

Estimators, from naive to flexible:
  1. naive difference in mean log gross
  2. regression adjustment (OLS on treatment + confounders)
  3. propensity-score matching, 1:1 nearest neighbour without replacement, caliper 0.2 SD -> ATT
  4. AIPW / doubly robust with cross-fitting (LightGBM outcome models) -> ATE and ATT
  5. causal forest (EconML CausalForestDML; Wager & Athey, 2018) -> ATE and per-film CATE

Identification rests on unconfoundedness: budget, buzz, genre, franchise, distributor and
timing capture the systematic differences between wide and standard films. That cannot be
verified, so it is probed with Rosenbaum bounds on the matched pairs, a negative-control
outcome (Wikipedia attention 4-8 weeks before release, which the release width cannot
cause), and a permutation placebo.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import SIGNAL_FAMILIES, SIGNAL_FEATURES, FeatureTransformer, feature_set
from .utils import log, tier_from_theaters

S = config.SEED
CONFOUNDER_SET = "all"
EXCLUDE = {"pandemic", "post_pandemic"}  # kept as year controls below instead


def pct(log_effect: float) -> float:
    return float(100 * (np.exp(log_effect) - 1))


def _ps_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))


def crossfit_propensity(X: pd.DataFrame, t: np.ndarray, folds: int = 5) -> np.ndarray:
    e = np.zeros(len(t))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=S).split(X, t):
        e[te] = _ps_model().fit(X.iloc[tr], t[tr]).predict_proba(X.iloc[te])[:, 1]
    return e


def smd(X: pd.DataFrame, t: np.ndarray, w: np.ndarray | None = None) -> pd.Series:
    """Standardised mean differences, treated minus control (|SMD| < 0.1 is the usual bar)."""
    w = np.ones(len(t)) if w is None else w
    out = {}
    for c in X.columns:
        x = X[c].to_numpy()
        m1 = np.average(x[t == 1], weights=w[t == 1])
        m0 = np.average(x[t == 0], weights=w[t == 0])
        sd = np.sqrt((x[t == 1].var() + x[t == 0].var()) / 2)
        out[c] = (m1 - m0) / sd if sd > 0 else 0.0
    return pd.Series(out)


def match(logit_e: np.ndarray, t: np.ndarray, caliper_sd: float = 0.2, seed: int = S) -> list[tuple[int, int]]:
    """Greedy 1:1 nearest-neighbour matching on the logit propensity, without replacement."""
    caliper = caliper_sd * logit_e.std()
    treated = np.flatnonzero(t == 1)
    controls = set(np.flatnonzero(t == 0))
    rng = np.random.default_rng(seed)
    pairs = []
    for i in rng.permutation(treated):
        if not controls:
            break
        c = np.fromiter(controls, int)
        d = np.abs(logit_e[c] - logit_e[i])
        j = int(np.argmin(d))
        if d[j] <= caliper:
            pairs.append((i, int(c[j])))
            controls.remove(int(c[j]))
    return pairs


def rosenbaum_bounds(diffs: np.ndarray, gammas=(1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4)) -> pd.DataFrame:
    """Upper-bound one-sided p-values of Wilcoxon's signed-rank test on matched-pair
    differences when hidden bias can change the odds of treatment by up to Gamma."""
    d = diffs[diffs != 0]
    n = len(d)
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    t_plus = ranks[d > 0].sum()
    rows = []
    for g in gammas:
        p = g / (1 + g)
        mean = p * n * (n + 1) / 2
        var = p * (1 - p) * n * (n + 1) * (2 * n + 1) / 6
        rows.append({"gamma": g, "p_upper": float(1 - norm.cdf((t_plus - mean) / np.sqrt(var)))})
    return pd.DataFrame(rows)


def aipw(X: pd.DataFrame, t: np.ndarray, y: np.ndarray, e: np.ndarray, folds: int = 5) -> dict:
    """Cross-fitted augmented IPW: ATE and ATT with influence-function standard errors."""
    mu0, mu1 = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in KFold(folds, shuffle=True, random_state=S).split(X):
        for arm, mu in ((0, mu0), (1, mu1)):
            idx = tr[t[tr] == arm]
            m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=S, verbose=-1)
            mu[te] = m.fit(X.iloc[idx], y[idx]).predict(X.iloc[te])
    e = np.clip(e, 0.02, 0.98)
    psi = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    ate, se = psi.mean(), psi.std(ddof=1) / np.sqrt(len(y))
    p1 = t.mean()
    psi_att = (t * (y - mu0) - (1 - t) * e / (1 - e) * (y - mu0)) / p1
    att, se_att = psi_att.mean(), psi_att.std(ddof=1) / np.sqrt(len(y))
    return {"ATE": float(ate), "ATE_se": float(se), "ATT": float(att), "ATT_se": float(se_att)}


def causal_forest(X: pd.DataFrame, t: np.ndarray, y: np.ndarray):
    from econml.dml import CausalForestDML

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cf = CausalForestDML(
            model_y=LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                                  random_state=S, verbose=-1),
            model_t=LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                                   random_state=S, verbose=-1),
            discrete_treatment=True, n_estimators=1000, min_samples_leaf=10, cv=5, random_state=S,
        )
        cf.fit(y, t, X=X)
        cate = cf.effect(X)
        lo, hi = cf.effect_interval(X, alpha=0.1)
        ate_lo, ate_hi = cf.ate_interval(X, alpha=0.05)
    return cf, cate, lo, hi, (float(cf.ate(X)), float(ate_lo), float(ate_hi))


def _design(d: pd.DataFrame, drop: tuple[str, ...] = ()) -> pd.DataFrame:
    """Confounders: every pre-release feature (minus `drop`) plus year indicators."""
    cols = [c for c in feature_set(CONFOUNDER_SET) if c not in EXCLUDE and c not in drop]
    tf = FeatureTransformer(cols).fit(d, d["distributor_tier"])
    X = tf.transform(d, d["distributor_tier"])
    for y_ in sorted(d["year"].unique())[1:]:
        X[f"year_{y_}"] = (d["year"] == y_).astype(float).to_numpy()
    return X


def definition_samples(table: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """The same wide-vs-standard question under three definitions of the treatment.

    Peak theaters are partly a result of the opening: a film that does well gets more
    screens, so peak-based tiers can credit the release width with the film's own success.
    Theaters on opening weekend are fixed before any ticket is sold, so they are the
    cleaner measure of the decision. Comparing the definitions shows how much this matters.
    """
    d = table
    if "run_complete" in d:
        d = d[d["run_complete"].astype(bool)]
    opening = d["opening_theaters"].map(tier_from_theaters)
    out = {}
    peak = d[d["tier"].isin(["standard", "wide"])].reset_index(drop=True)
    out["Peak theaters (main analysis)"] = (peak, (peak["tier"] == "wide").astype(int).to_numpy())
    at_open = d[opening.isin(["standard", "wide"])].reset_index(drop=True)
    out["Opening-weekend theaters"] = (at_open, (at_open["opening_theaters"] >= config.TIER_WIDE_MIN).astype(int).to_numpy())
    stable = d[d["tier"].isin(["standard", "wide"]) & (d["tier"] == opening)].reset_index(drop=True)
    out["Peak, excluding films that changed tier after opening"] = (stable, (stable["tier"] == "wide").astype(int).to_numpy())
    return out


def _check_row(name: str, d: pd.DataFrame, t: np.ndarray, truth: pd.DataFrame | None,
               drop: tuple[str, ...] = ()) -> dict:
    X, y = _design(d, drop), d["log_total"].to_numpy()
    e = crossfit_propensity(X, t)
    keep = (e > 0.05) & (e < 0.95)
    dr = aipw(X[keep].reset_index(drop=True), t[keep], y[keep], e[keep])
    *_, (cf_ate, cf_lo, cf_hi) = causal_forest(X, t, y)
    row = {"definition": name, "n": int(len(d)), "n_wide": int(t.sum()), "n_standard": int((1 - t).sum()),
           "naive_pct": pct(y[t == 1].mean() - y[t == 0].mean()),
           "aipw_ate_pct": pct(dr["ATE"]), "aipw_ci_pct": [pct(dr["ATE"] - 1.96 * dr["ATE_se"]),
                                                           pct(dr["ATE"] + 1.96 * dr["ATE_se"])],
           "aipw_overlap_films": int(keep.sum()),
           "forest_ate_pct": pct(cf_ate), "forest_ci_pct": [pct(cf_lo), pct(cf_hi)]}
    if truth is not None:
        true = d[["film_id"]].merge(truth[["film_id", "true_effect_wide_log"]], on="film_id", how="left")
        row["true_ate_pct"] = pct(float(true["true_effect_wide_log"].mean()))
    log.info("causal check [%s]: forest %+.0f%%, AIPW %+.0f%% (n=%d)", name, row["forest_ate_pct"],
             row["aipw_ate_pct"], row["n"])
    return row


def definition_check(table: pd.DataFrame, truth: pd.DataFrame | None = None) -> list[dict]:
    return [_check_row(name, d, t, truth) for name, (d, t) in definition_samples(table).items()]


# Late searches can respond to a wide release being announced. Controlling for them would
# then remove part of the effect being measured, so the estimate is repeated without them.
CONFOUNDER_CHECKS = {
    "All signals (main analysis)": (),
    "Without Google Trends": tuple(SIGNAL_FAMILIES["trends"]),
    "Film facts only, no public signals": tuple(SIGNAL_FEATURES),
}


def confounder_check(table: pd.DataFrame, truth: pd.DataFrame | None = None) -> list[dict]:
    d, t = definition_samples(table)["Peak theaters (main analysis)"]
    return [_check_row(name, d, t, truth, drop) for name, drop in CONFOUNDER_CHECKS.items()]


def run(table: pd.DataFrame, truth: pd.DataFrame | None = None, recommendations: pd.DataFrame | None = None,
        n_placebo: int = 200) -> dict:
    d = table[table["tier"].isin(["standard", "wide"])]
    n_truncated = int((~d["run_complete"].astype(bool)).sum()) if "run_complete" in d else 0
    if n_truncated:
        d = d[d["run_complete"].astype(bool)]
    d = d.reset_index(drop=True)
    t = (d["tier"] == "wide").astype(int).to_numpy()
    X = _design(d)
    y = d["log_total"].to_numpy()
    log.info("causal: %d films (%d wide, %d standard), %d confounders", len(d), t.sum(), (1 - t).sum(), X.shape[1])

    out: dict = {"n": int(len(d)), "n_wide": int(t.sum()), "n_standard": int((1 - t).sum()),
                 "outcome": "log total domestic gross",
                 "excluded_unfinished_runs": n_truncated, "treatment": "wide (2,500+ theaters) vs standard (600-2,499)"}

    naive = y[t == 1].mean() - y[t == 0].mean()
    ols = LinearRegression().fit(np.column_stack([t, StandardScaler().fit_transform(X)]), y).coef_[0]

    e = crossfit_propensity(X, t)
    keep = (e > 0.05) & (e < 0.95)
    out["overlap"] = {"trimmed_outside_0.05_0.95": int((~keep).sum()), "propensity": e.tolist(), "treated": t.tolist()}
    logit = np.log(np.clip(e, 1e-4, 1 - 1e-4) / (1 - np.clip(e, 1e-4, 1 - 1e-4)))

    pairs = match(logit, t)
    pi = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    diffs = y[pi[0]] - y[pi[1]]
    att_match, se_match = diffs.mean(), diffs.std(ddof=1) / np.sqrt(len(diffs))
    w_matched = np.zeros(len(t))
    w_matched[pi[0]] = 1
    w_matched[pi[1]] = 1
    m = w_matched > 0
    bal = pd.DataFrame({"before": smd(X, t), "after_matching": smd(X[m], t[m])})
    bal = bal.reindex(bal["before"].abs().sort_values(ascending=False).index)
    out["balance"] = bal.head(20).round(3).reset_index().rename(columns={"index": "feature"}).to_dict("records")
    out["balance_summary"] = {"max_abs_smd_before": float(bal["before"].abs().max()),
                              "max_abs_smd_after": float(bal["after_matching"].abs().max()),
                              "share_below_0.1_after": float((bal["after_matching"].abs() < 0.1).mean())}

    dr = aipw(X[keep].reset_index(drop=True), t[keep], y[keep], e[keep])
    cf, cate, cate_lo, cate_hi, (cf_ate, cf_lo, cf_hi) = causal_forest(X, t, y)

    est = [
        {"estimator": "Naive difference", "estimand": "-", "log_effect": naive, "ci_low": np.nan, "ci_high": np.nan},
        {"estimator": "Regression adjustment (OLS)", "estimand": "ATE", "log_effect": ols, "ci_low": np.nan, "ci_high": np.nan},
        {"estimator": f"Propensity matching ({len(pairs)} pairs)", "estimand": "ATT", "log_effect": att_match,
         "ci_low": att_match - 1.96 * se_match, "ci_high": att_match + 1.96 * se_match},
        {"estimator": f"AIPW, cross-fitted (overlap, {int(keep.sum())} films)", "estimand": "ATE", "log_effect": dr["ATE"],
         "ci_low": dr["ATE"] - 1.96 * dr["ATE_se"], "ci_high": dr["ATE"] + 1.96 * dr["ATE_se"]},
        {"estimator": f"AIPW, cross-fitted (overlap, {int(keep.sum())} films)", "estimand": "ATT", "log_effect": dr["ATT"],
         "ci_low": dr["ATT"] - 1.96 * dr["ATT_se"], "ci_high": dr["ATT"] + 1.96 * dr["ATT_se"]},
        {"estimator": "Causal forest (EconML)", "estimand": "ATE", "log_effect": cf_ate, "ci_low": cf_lo, "ci_high": cf_hi},
    ]
    estimates = pd.DataFrame(est)
    for c in ("log_effect", "ci_low", "ci_high"):
        estimates[c.replace("log_effect", "pct_effect").replace("ci_", "pct_ci_")] = estimates[c].map(
            lambda v: pct(v) if pd.notna(v) else np.nan)
    out["estimates"] = estimates.to_dict("records")

    # ---- robustness -----------------------------------------------------------------
    rb = rosenbaum_bounds(diffs)
    sig = rb[rb["p_upper"] < 0.05]
    out["rosenbaum"] = rb.to_dict("records")
    out["rosenbaum_gamma_at_loss"] = float(rb.loc[rb["p_upper"] >= 0.05, "gamma"].min()) \
        if (rb["p_upper"] >= 0.05).any() else float("inf")
    out["rosenbaum_note"] = (f"Effect stays significant at 5% for hidden bias up to Gamma={sig['gamma'].max()}"
                             if len(sig) else "Not significant even without hidden bias")

    nc = np.log1p(d["wiki_views_early"].to_numpy(dtype=float))
    ok = ~np.isnan(nc) & keep
    if ok.sum() > 50:
        nc_dr = aipw(X[ok].reset_index(drop=True), t[ok], nc[ok], e[ok])
        out["negative_control"] = {"outcome": "log Wikipedia views 29-56 days before release",
                                   "ATE": nc_dr["ATE"], "ci": [nc_dr["ATE"] - 1.96 * nc_dr["ATE_se"],
                                                               nc_dr["ATE"] + 1.96 * nc_dr["ATE_se"]],
                                   "n": int(ok.sum())}

    rng = np.random.default_rng(S)
    placebo = []
    for _ in range(n_placebo):
        tp = rng.permutation(t)
        ep = _ps_model().fit(X, tp).predict_proba(X)[:, 1]
        lp = np.log(np.clip(ep, 1e-4, 1 - 1e-4) / (1 - np.clip(ep, 1e-4, 1 - 1e-4)))
        pp = match(lp, tp, seed=int(rng.integers(1e9)))
        if pp:
            placebo.append(float(np.mean([y[i] - y[j] for i, j in pp])))
    placebo = np.array(placebo)
    out["permutation_placebo"] = {"n": len(placebo), "mean": float(placebo.mean()), "sd": float(placebo.std()),
                                  "p_value": float(np.mean(np.abs(placebo) >= abs(att_match))),
                                  "draws": placebo.tolist()}

    # ---- heterogeneity and case studies ---------------------------------------------
    d = d.assign(cate=cate, cate_lo=cate_lo, cate_hi=cate_hi, propensity=e)
    out["cate_by_distributor_tier"] = d.groupby("distributor_tier")["cate"].agg(["mean", "size"]).reset_index() \
        .assign(pct=lambda g: g["mean"].map(pct)).to_dict("records")
    d["strength_quintile"] = pd.qcut(d["propensity"].rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
    out["cate_by_propensity_quintile"] = d.groupby("strength_quintile", observed=True)["cate"].mean() \
        .map(pct).reset_index().rename(columns={"cate": "pct"}).to_dict("records")
    out["cate_distribution"] = d["cate"].tolist()

    if truth is not None:
        tr = d[["film_id"]].merge(truth[["film_id", "true_effect_wide_log"]], on="film_id", how="left")
        true = tr["true_effect_wide_log"].to_numpy()
        out["ground_truth"] = {"true_ATE": float(np.nanmean(true)), "true_ATT": float(np.nanmean(true[t == 1])),
                               "true_ATE_pct": pct(np.nanmean(true)), "true_ATT_pct": pct(np.nanmean(true[t == 1])),
                               "cate_corr_with_truth": float(pd.Series(cate).corr(pd.Series(true)))}

    out["treatment_definition_check"] = definition_check(table, truth)
    out["confounder_check"] = confounder_check(table, truth)
    out["case_studies"] = case_studies(d, recommendations)
    out["_films"] = d[["film_id", "title", "year", "tier", "distributor_tier", "propensity", "cate", "cate_lo",
                       "cate_hi"]]
    return out


def case_studies(d: pd.DataFrame, rec: pd.DataFrame | None) -> list[dict]:
    """Four 2024 films that illustrate the analysis, compared with what actually happened."""
    test = d[d["year"] == config.TEST_YEAR]
    if rec is not None:
        test = test.merge(rec, on="film_id", how="left")
    if test.empty:
        return []
    picks = []
    wide, std = test[test["tier"] == "wide"], test[test["tier"] == "standard"]
    for label, frame, asc in (("Wide release, largest estimated gain", wide, False),
                              ("Wide release, smallest estimated gain", wide, True),
                              ("Standard release, largest estimated gain from going wide", std, False),
                              ("Standard release, smallest estimated gain from going wide", std, True)):
        if frame.empty:
            continue
        r = frame.sort_values("cate", ascending=asc).iloc[0]
        item = {"label": label, "title": r["title"], "film_id": r["film_id"], "actual_tier": r["tier"],
                "distributor_tier": r["distributor_tier"], "est_effect_pct": pct(r["cate"]),
                "est_effect_90ci_pct": [pct(r["cate_lo"]), pct(r["cate_hi"])]}
        for k in ("recommended_tier", "p_recommended", "forecast_low", "forecast_point", "forecast_high",
                  "actual_opening"):
            if k in r and pd.notna(r[k]):
                item[k] = r[k] if isinstance(r[k], str) else float(r[k])
        picks.append(item)
    return picks
