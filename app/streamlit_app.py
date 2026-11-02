"""ScreenSmart dashboard (proposal 3.7).

    streamlit run app/streamlit_app.py

Forecast tab: enter a film, get an opening-weekend forecast with an 80% range, a
recommended release tier with its probability and confidence, the features that pushed
the forecast up or down, and similar past films. The other tabs show how the models were
evaluated, the buzz experiment, the causal analysis of release width, and the fairness view.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from screensmart import config
from screensmart.config import Paths
from screensmart.deploy import fetch_bundle
from screensmart.explain import friendly
from screensmart.predict import Forecaster, fetch_tmdb, fetch_wikipedia, fetch_youtube

st.set_page_config(page_title="ScreenSmart", page_icon="🎬", layout="wide")
config.load_env()

TIER_COLORS = {"limited": "#7A8CA3", "standard": "#E0A43B", "wide": "#2F6FB0"}
RATINGS = config.RATINGS


# ----------------------------------------------------------------------------- data
def available_datasets() -> list[str]:
    out = []
    for ds in ("real", "demo"):
        if (Paths(ds).models / "screensmart.joblib").exists():
            out.append(ds)
    return out


@st.cache_resource(show_spinner="Loading models...")
def get_forecaster(ds: str) -> Forecaster:
    return Forecaster(Paths(ds))


def read_report(paths: Paths, name: str):
    p = paths.reports / name
    if not p.exists():
        return None
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix == ".json":
        return json.loads(p.read_text())
    return p.read_text()


def money(x: float) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if x >= 1e9:
        return f"${x / 1e9:.2f}B"
    if x >= 1e6:
        return f"${x / 1e6:.1f}M"
    return f"${x / 1e3:.0f}K"


def md_money(x: float) -> str:
    """money() for Markdown contexts, where a pair of $ signs would render as LaTeX."""
    return money(x).replace("$", "\\$")


@st.cache_resource(show_spinner="Downloading trained models...")
def fetch_hosted_bundle() -> bool:
    return fetch_bundle()


try:  # hosted only: API keys and the bundle location live in Streamlit secrets
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except FileNotFoundError:
    pass

datasets = available_datasets()
if "real" not in datasets and fetch_hosted_bundle():
    datasets = available_datasets()
if not datasets:
    st.error("No trained models yet. Run `python -m screensmart demo-data` then `python -m screensmart all`.")
    st.stop()

with st.sidebar:
    st.title("🎬 ScreenSmart")
    st.caption("Opening-weekend forecasts and release-tier recommendations for the US theatrical market.")
    ds = st.radio("Dataset", datasets, format_func=lambda d: {"real": "Real data", "demo": "Demo (synthetic)"}[d])
    paths = Paths(ds)
    fc = get_forecaster(ds)
    m = fc.summary
    st.markdown(f"**Stage One:** `{m['stage1']['best_model']}`  \n**Stage Two:** `{m['stage2']['best_model']}`")
    st.caption(f"Trained {m['trained_at'][:16].replace('T', ' ')} UTC on {m['n_train']} films (2018-2022), "
               f"tuned on {m['n_val']} (2023), tested on {m['n_test']} (2024).")
    st.divider()
    st.caption("Advisory only: a programmer always makes the final call.")

if paths.is_demo:
    st.warning("**Demo data.** These models were trained on synthetic films generated to mimic the real data "
               "layout. Nothing here is a finding about the real box office. Add your Box Office Mojo export to "
               "`data/real/raw/` and rerun the pipeline to switch to real data.", icon="⚠️")

tab_fc, tab_perf, tab_buzz, tab_causal, tab_fair, tab_eda, tab_card = st.tabs(
    ["Forecast a film", "Model performance", "Buzz experiment", "Release-width effect", "Fairness", "Explore the data",
     "Model card"])


# ----------------------------------------------------------------------------- forecast tab
FIELDS = {
    "title": "", "release_date": dt.date.today() + dt.timedelta(days=30), "distributor": None,
    "genres": [], "rating": "PG-13", "runtime": 110, "english": True, "budget_m": None, "cast": "",
    "director": "", "collection": "(none)", "prev_open_m": None,
    "wiki_views_28d": None, "wiki_views_7d": None, "wiki_growth": None,
    "trends_peak": None, "trends_mean": None, "trends_slope": None,
    "yt_views": None, "yt_likes": None, "yt_comments": None, "yt_days_before": None,
    "reddit_posts": None, "reddit_comments": None, "reddit_sentiment": None,
    "n_openings": None, "n_major": None, "n_same_genre": None,
}
for k, v in FIELDS.items():
    st.session_state.setdefault(f"f_{k}", v)


def _num(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def load_example(film_id: str):
    r = fc.history.set_index("film_id").loc[film_id]
    s = st.session_state
    s["f_title"] = r["title"]
    s["f_release_date"] = pd.Timestamp(r["release_date"]).date()
    s["f_distributor"] = r["distributor"] if isinstance(r["distributor"], str) else None
    s["f_genres"] = [g for g in str(r.get("genres", "")).split("|") if g in config.GENRES]
    cert = str(r.get("certification") or r.get("rated") or "NR").upper()
    s["f_rating"] = cert if cert in RATINGS else "NR"
    s["f_runtime"] = int(r["runtime"]) if pd.notna(r.get("runtime")) else 110
    s["f_english"] = str(r.get("original_language", "en")) in ("en", "nan")
    s["f_budget_m"] = _num(r.get("budget") / 1e6) if pd.notna(r.get("budget")) else None
    s["f_cast"] = ", ".join(str(r.get("cast", "")).split("|")) if isinstance(r.get("cast"), str) else ""
    s["f_director"] = str(r.get("director", "")) if isinstance(r.get("director"), str) else ""
    coll = r.get("collection")
    s["f_collection"] = coll if isinstance(coll, str) and coll.strip() else "(none)"
    s["f_prev_open_m"] = None
    for k in ["wiki_views_28d", "wiki_views_7d", "wiki_growth", "trends_peak", "trends_mean", "trends_slope",
              "yt_views", "yt_likes", "yt_comments", "yt_days_before", "reddit_posts", "reddit_comments",
              "reddit_sentiment"]:
        s[f"f_{k}"] = _num(r.get(k))
    for k in ("n_openings", "n_major", "n_same_genre"):
        s[f"f_{k}"] = None
    s["example_actual"] = {"opening": float(r["opening_gross"]), "tier": r["tier"],
                           "peak": int(r["peak_theaters"]), "title": r["title"]}


def apply_tmdb(t: dict):
    s = st.session_state
    s["f_genres"] = [g for g in t["genres"].split("|") if g in config.GENRES]
    s["f_rating"] = t["certification"] if t["certification"] in RATINGS else "NR"
    if t.get("runtime") and 40 <= t["runtime"] <= 240:
        s["f_runtime"] = int(t["runtime"])
    s["f_english"] = t.get("original_language") == "en"
    s["f_budget_m"] = float(t["budget"]) / 1e6 if t.get("budget") else None
    s["f_cast"] = ", ".join(x for x in t["cast"].split("|") if x)
    s["f_director"] = t["director"].split("|")[0]
    coll = t.get("collection") or ""
    s["f_collection"] = "(none)" if not coll else coll if coll in fc.known_collections() else "(new franchise not in data)"


with tab_fc:
    test = fc.table[fc.table["split"] == "test"].sort_values("opening_gross", ascending=False)
    c1, c2 = st.columns([3, 1])
    with c1:
        ex = st.selectbox("Start from a 2024 test film (the models never saw these)", ["(enter a new film)"] +
                          test["film_id"].tolist(),
                          format_func=lambda i: i if i.startswith("(") else
                          f"{test.set_index('film_id').loc[i, 'title']} ({test.set_index('film_id').loc[i, 'tier']})")
    with c2:
        st.write("")
        st.write("")
        if st.button("Load film", disabled=ex.startswith("("), width="stretch"):
            load_example(ex)
            st.rerun()

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("Film details")
        st.text_input("Title", key="f_title")
        if st.button("Fill in from TMDb", help="Looks the title up on TMDb and fills in the film details below. "
                                               "Needs TMDB_API_KEY in .env."):
            try:
                t = fetch_tmdb(st.session_state["f_title"], st.session_state["f_release_date"])
            except RuntimeError as err:
                st.session_state["tmdb_note"] = str(err)
            else:
                if t is None:
                    st.session_state["tmdb_note"] = "No TMDb key set. Add TMDB_API_KEY to .env and restart the app."
                elif not t:
                    st.session_state["tmdb_note"] = "No confident TMDb match for that title and year."
                else:
                    apply_tmdb(t)
                    st.session_state["tmdb_note"] = f"Filled in from TMDb (title match {t['match_score']:.0f}/100). Check before using."
                    st.rerun()
        if st.session_state.get("tmdb_note"):
            st.caption(st.session_state["tmdb_note"])
        a, b = st.columns(2)
        a.date_input("Planned release date", key="f_release_date")
        dists = fc.known_distributors()
        b.selectbox("Distributor", dists, key="f_distributor", index=None, placeholder="Choose or type...",
                    accept_new_options=True)
        st.multiselect("Genres", config.GENRES, key="f_genres")
        a, b, c = st.columns(3)
        a.selectbox("Rating", RATINGS, key="f_rating")
        b.number_input("Runtime (min)", 40, 240, key="f_runtime")
        c.number_input("Budget ($M, optional)", 0.0, 500.0, key="f_budget_m", step=1.0)
        st.checkbox("English language", key="f_english")
        a, b = st.columns(2)
        a.text_input("Lead cast (comma separated)", key="f_cast")
        b.text_input("Director", key="f_director")
        a, b = st.columns(2)
        a.selectbox("Franchise", ["(none)", "(new franchise not in data)"] + fc.known_collections(), key="f_collection")
        b.number_input("Previous entry's opening ($M)", 0.0, 500.0, key="f_prev_open_m",
                       help="Only needed when the earlier film is not in the data.")

        with st.expander("Pre-release signals (leave blank if unknown)", expanded=True):
            st.caption("Blank values are filled with the median for similar films and flagged as missing, "
                       "exactly as in training.")
            a, b = st.columns([2, 1])
            a.markdown("**Wikipedia** (last 4 weeks before release)")
            if b.button("Fetch live", help="Looks up the film's English Wikipedia article and its page views",
                        width="stretch"):
                with st.spinner("Fetching page views..."):
                    w = fetch_wikipedia(st.session_state["f_title"], st.session_state["f_release_date"])
                if w:
                    for k in ("wiki_views_28d", "wiki_views_7d", "wiki_growth"):
                        st.session_state[f"f_{k}"] = w[k]
                    st.session_state["wiki_note"] = f"From [{w['article']}] ({w['days']} days of data)."
                    st.rerun()
                else:
                    st.session_state["wiki_note"] = "No matching article or no page views yet."
            if st.session_state.get("wiki_note"):
                st.caption(st.session_state["wiki_note"])
            a, b, c = st.columns(3)
            a.number_input("Views, 4 weeks", 0.0, key="f_wiki_views_28d", step=1000.0)
            b.number_input("Views, last week", 0.0, key="f_wiki_views_7d", step=100.0)
            c.number_input("Growth (log ratio)", -5.0, 5.0, key="f_wiki_growth", step=0.05)

            a, b = st.columns([2, 1])
            a.markdown("**YouTube trailer**")
            yt_url = st.text_input("Trailer link (optional)", key="yt_url",
                                   help="Needs YOUTUBE_API_KEY in .env to fetch the counts.")
            if yt_url and b.button("Fetch counts", width="stretch"):
                y = fetch_youtube(yt_url, st.session_state["f_release_date"])
                if y:
                    for k, v in y.items():
                        st.session_state[f"f_{k}"] = v
                    st.rerun()
                else:
                    st.caption("Could not fetch (no API key set, or video not found).")
            a, b, c, d = st.columns(4)
            a.number_input("Views", 0.0, key="f_yt_views", step=1e5)
            b.number_input("Likes", 0.0, key="f_yt_likes", step=1e3)
            c.number_input("Comments", 0.0, key="f_yt_comments", step=100.0)
            d.number_input("Days before release", 0.0, 2000.0, key="f_yt_days_before")

            st.markdown("**Google Trends** (film vs anchor term, 0-100)")
            a, b, c = st.columns(3)
            a.number_input("Peak", 0.0, 1000.0, key="f_trends_peak")
            b.number_input("Mean", 0.0, 1000.0, key="f_trends_mean")
            c.number_input("4-week slope", -100.0, 100.0, key="f_trends_slope")

            st.markdown("**Reddit** (last 4 weeks)")
            a, b, c = st.columns(3)
            a.number_input("Posts", 0.0, key="f_reddit_posts")
            b.number_input("Comments", 0.0, key="f_reddit_comments", step=10.0)
            c.number_input("Sentiment (-1 to 1)", -1.0, 1.0, key="f_reddit_sentiment", step=0.05)

        with st.expander("Competition on the opening weekend"):
            st.caption("Worked out from the release calendar when the date is in the data; override for future dates.")
            a, b, c = st.columns(3)
            a.number_input("Films opening", 0, 40, key="f_n_openings")
            b.number_input("Major-studio openings", 0, 20, key="f_n_major")
            c.number_input("Same-genre openings", 0, 20, key="f_n_same_genre")

    s = st.session_state
    coll = s["f_collection"]
    film = {
        "title": s["f_title"] or "Untitled", "release_date": pd.Timestamp(s["f_release_date"]),
        "distributor": s["f_distributor"] or "", "genres": s["f_genres"], "certification": s["f_rating"],
        "runtime": s["f_runtime"], "original_language": "en" if s["f_english"] else "xx",
        "budget": s["f_budget_m"] * 1e6 if s["f_budget_m"] else np.nan,
        "cast": [c.strip() for c in s["f_cast"].split(",") if c.strip()],
        "director": s["f_director"].strip(),
        "collection": "" if coll == "(none)" else ("__new__" if coll.startswith("(new") else coll),
        **{k: (np.nan if s[f"f_{k}"] is None else s[f"f_{k}"]) for k in
           ["wiki_views_28d", "wiki_views_7d", "wiki_growth", "trends_peak", "trends_mean", "trends_slope",
            "yt_views", "yt_likes", "yt_comments", "yt_days_before", "reddit_posts", "reddit_comments",
            "reddit_sentiment"]},
    }
    example = s.get("example_actual")
    if example and example["title"] == film["title"]:
        film["film_id"] = ex if not ex.startswith("(") else "__new__"
    overrides = {"n_openings_same_weekend": s["f_n_openings"], "n_major_openings_same_weekend": s["f_n_major"],
                 "n_same_genre_same_weekend": s["f_n_same_genre"],
                 "franchise_prev_log_open": math.log(s["f_prev_open_m"] * 1e6) if s["f_prev_open_m"] else None}

    with right:
        st.subheader("Forecast")
        if not film["genres"]:
            st.info("Pick at least one genre, then the forecast updates as you edit.")
        r = fc.predict(film, overrides)
        cov = int(100 * config.INTERVAL_COVERAGE)
        a, b, c = st.columns(3)
        a.metric("Opening weekend", md_money(r.point))
        b.metric(f"Low end ({cov}% range)", md_money(r.low))
        c.metric(f"High end ({cov}% range)", md_money(r.high))
        a, b, c = st.columns(3)
        a.metric("Recommended tier", r.tier.title())
        b.metric("Tier probability", f"{100 * r.proba[r.tier]:.0f}%")
        c.metric("Confidence", r.confidence)
        if example and example["title"] == film["title"]:
            inside = r.low <= example["opening"] <= r.high
            st.success(f"**Actual:** opened to {md_money(example['opening'])} on a peak of {example['peak']:,} theaters "
                       f"({example['tier']}). {'Inside' if inside else 'Outside'} the range; tier "
                       f"{'matches' if example['tier'] == r.tier else 'differs'}.", icon="🎯")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[r.low, r.high], y=[0, 0], mode="lines", line=dict(width=14, color="#BFD3EA"),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[r.point], y=[0], mode="markers", marker=dict(size=16, color="#2F6FB0"),
                                 name="forecast", hovertemplate="%{x:$,.0f}<extra>forecast</extra>"))
        if example and example["title"] == film["title"]:
            fig.add_trace(go.Scatter(x=[example["opening"]], y=[0], mode="markers", name="actual",
                                     marker=dict(size=14, symbol="x", color="#C2453D"),
                                     hovertemplate="%{x:$,.0f}<extra>actual</extra>"))
        xs = [r.low, r.high] + ([example["opening"]] if example and example["title"] == film["title"] else [])
        ticks = [m * 10 ** e for e in range(3, 10) for m in (1, 2, 5)
                 if min(xs) / 1.5 <= m * 10 ** e <= max(xs) * 1.5]
        fig.update_layout(height=120, margin=dict(l=10, r=10, t=10, b=30), yaxis=dict(visible=False),
                          xaxis=dict(type="log", title="Opening weekend (log scale)", tickvals=ticks,
                                     ticktext=[money(t) for t in ticks]),
                          legend=dict(orientation="h", y=1.3))
        st.plotly_chart(fig, width="stretch")

        p = pd.DataFrame({"tier": list(r.proba), "p": list(r.proba.values())})
        fig = go.Figure(go.Bar(x=p["p"], y=p["tier"], orientation="h", marker_color=[TIER_COLORS[t] for t in p["tier"]],
                               text=[f"{v:.0%}" for v in p["p"]], textposition="outside"))
        fig.update_layout(height=150, margin=dict(l=10, r=30, t=25, b=10), xaxis=dict(range=[0, 1.1], visible=False),
                          title=dict(text="Tier probabilities", font=dict(size=13)))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Tiers by peak theaters: limited < {config.TIER_LIMITED_MAX:,}, standard "
                   f"{config.TIER_LIMITED_MAX:,}–{config.TIER_WIDE_MIN - 1:,}, wide ≥ {config.TIER_WIDE_MIN:,}.")

        if len(r.drivers):
            st.markdown("**What moved the forecast**")
            d = r.drivers[~r.drivers["feature"].str.startswith("missing_") | (r.drivers["contribution_log"].abs() > 0.02)]
            d = d.head(10).iloc[::-1]
            fig = go.Figure(go.Bar(x=d["pct"], y=d["label"], orientation="h",
                                   marker_color=["#2F6FB0" if v > 0 else "#C2453D" for v in d["pct"]],
                                   hovertemplate="%{y}: %{x:+.0f}%<extra></extra>"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=30),
                              xaxis=dict(title="Effect on the forecast vs a typical film (%)", ticksuffix="%"))
            st.plotly_chart(fig, width="stretch")
            st.caption(f"SHAP contributions from the {fc.s1.best} forecaster, relative to the average film "
                       f"({md_money(math.exp(r.base_value))}). Effects multiply.")

        st.markdown("**Similar past films**")
        st.dataframe(r.comparables, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- performance tab
with tab_perf:
    s1t, s2t = read_report(paths, "stage1_models.csv"), read_report(paths, "stage2_models.csv")
    st.subheader("Stage One: opening-weekend forecast")
    st.caption("Models tuned on forward-chaining folds inside 2018-2022, chosen on 2023, scored once on 2024. "
               "RMSE_log is on log dollars; MdAPE is the median absolute % error.")
    cols = ["model", "cv_RMSE_log", "val_RMSE_log", "test_RMSE_log", "test_MAPE_%", "test_MdAPE_%", "test_RMSE_$M",
            "test_R2_log", "test_within_2x_%"]
    st.dataframe(s1t[cols].sort_values("val_RMSE_log").style.format(precision=3), hide_index=True,
                 width="stretch")
    a, b = st.columns(2)
    a.image(str(paths.figures / "pred_vs_actual.png"))
    b.image(str(paths.figures / "interval_calibration.png"))
    iv = read_report(paths, "stage1_intervals.csv")
    st.markdown("**80% ranges on 2024**")
    st.dataframe(iv.style.format(precision=2), hide_index=True, width="stretch")
    if (paths.figures / "stage1_importance.png").exists():
        st.image(str(paths.figures / "stage1_importance.png"), width=640)

    genre = read_report(paths, "genre_breakdown.csv")
    if genre is not None:
        st.markdown("**2024 results by genre**")
        st.image(str(paths.figures / "genre_breakdown.png"))
        st.dataframe(genre.style.format(precision=2), hide_index=True, width="stretch")
        st.caption("A film counts once for each of its genres. Genres with fewer than 10 test films are left out.")

    st.subheader("Stage Two: tier recommendation")
    cols = ["model", "cv_macro_F1", "val_macro_F1", "test_macro_F1", "test_accuracy", "test_one_away_accuracy",
            "test_ECE", "test_brier"]
    st.dataframe(s2t[cols].sort_values("val_macro_F1", ascending=False).style.format(precision=3),
                 hide_index=True, width="stretch")
    t = m["stage2"]["test"]
    a, b, c, d = st.columns(4)
    a.metric("Accuracy (2024)", f"{t['accuracy']:.1%}")
    b.metric("Macro F1", f"{t['macro_F1']:.3f}")
    c.metric("Right or adjacent tier", f"{t['one_away_accuracy']:.1%}")
    d.metric("Calibration error (ECE)", f"{t['ECE']:.3f}")
    st.caption(f"Probability calibration: {t.get('calibration', 'n/a')}.")
    a, b, c = st.columns(3)
    a.image(str(paths.figures / "confusion_matrix.png"))
    b.image(str(paths.figures / "reliability.png"))
    c.image(str(paths.figures / "stage2_importance.png"))
    if (paths.figures / "stage2_shap.png").exists():
        st.image(str(paths.figures / "stage2_shap.png"), width=640)
        st.caption("SHAP for the winning classifier, measured on 2023 films so 2024 stays untouched.")
    st.image(str(paths.figures / "peak_theaters.png"), caption="Peak theater counts and the tier boundaries (2018-2023)")


# ----------------------------------------------------------------------------- buzz tab
with tab_buzz:
    st.subheader("Do pre-release signals help? Film facts vs facts + public interest")
    bt, head = read_report(paths, "buzz_experiment.csv"), read_report(paths, "buzz_headline.json")
    if bt is None:
        st.info("Run `python -m screensmart analyze` to produce the buzz experiment.")
    else:
        fam = head.pop("_families", None)
        if fam and fam["not_collected"]:
            st.caption(f"Signals in this run: {', '.join(fam['collected']) or 'none'}. Not collected yet: "
                       f"{', '.join(fam['not_collected'])} (add API keys and run `collect`).")
        for model, h in head.items():
            lo, hi = h["delta_RMSE_log_95CI"]
            st.metric(f"{model}: change in test RMSE_log from adding signals", f"{h['delta_RMSE_log']:+.3f}",
                      f"95% CI {lo:+.3f} to {hi:+.3f}", delta_color="off")
        st.image(str(paths.figures / "buzz_experiment.png"))
        st.dataframe(bt[["feature_set", "model", "n_features", "cv_RMSE_log", "test_RMSE_log", "test_MdAPE_%",
                         "test_R2_log", "test_within_2x_%", "test_coverage_%", "test_median_width_ratio"]]
                     .style.format(precision=3), hide_index=True, width="stretch")
        s2b = read_report(paths, "buzz_stage2.csv")
        if s2b is not None and len(s2b):
            st.markdown("**Effect on the tier recommendation**")
            st.dataframe(s2b[["feature_set", "classifier", "accuracy", "macro_F1", "one_away_accuracy", "ECE"]]
                         .style.format(precision=3), hide_index=True)


# ----------------------------------------------------------------------------- causal tab
with tab_causal:
    st.subheader("Does a wider release cause more revenue?")
    c = read_report(paths, "causal.json")
    if c is None:
        st.info("Run `python -m screensmart analyze` to produce the causal analysis.")
    else:
        st.caption(f"{c['treatment']}; outcome: {c['outcome']}. {c['n_wide']} wide and {c['n_standard']} standard "
                   "films, 2018-2024. Estimates control for budget, buzz, genre, franchise, distributor, timing and year.")
        est = pd.DataFrame(c["estimates"])
        st.image(str(paths.figures / "causal_estimates.png"))
        st.dataframe(est[["estimator", "estimand", "pct_effect", "pct_ci_low", "pct_ci_high"]]
                     .rename(columns={"pct_effect": "effect %", "pct_ci_low": "95% CI low", "pct_ci_high": "95% CI high"})
                     .style.format(precision=1, na_rep="–"), hide_index=True, width="stretch")
        if "ground_truth" in c:
            g = c["ground_truth"]
            st.info(f"Demo ground truth: true ATE {g['true_ATE_pct']:.0f}%, true ATT {g['true_ATT_pct']:.0f}%. "
                    f"Per-film estimates correlate {g['cate_corr_with_truth']:.2f} with the true effects.")
        st.markdown("**Is the comparison fair?**")
        a, b = st.columns(2)
        a.image(str(paths.figures / "propensity_overlap.png"))
        b.image(str(paths.figures / "balance.png"))
        bs = c["balance_summary"]
        st.caption(f"Largest imbalance before matching {bs['max_abs_smd_before']:.2f}, after {bs['max_abs_smd_after']:.2f}; "
                   f"{100 * bs['share_below_0.1_after']:.0f}% of the top covariates are below 0.1 after matching. "
                   f"{c['overlap']['trimmed_outside_0.05_0.95']} films with propensity outside 0.05-0.95 were trimmed "
                   "for AIPW, so its estimate describes films where both choices were realistic.")
        st.markdown("**Robustness**")
        a, b = st.columns(2)
        with a:
            st.write(f"Rosenbaum bounds: {c['rosenbaum_note']}.")
            st.dataframe(pd.DataFrame(c["rosenbaum"]).style.format({"p_upper": "{:.4f}"}), hide_index=True)
            if "negative_control" in c:
                nc = c["negative_control"]
                st.write(f"Negative control ({nc['outcome']}): estimated 'effect' {nc['ATE']:+.3f} log points "
                         f"(95% CI {nc['ci'][0]:+.3f} to {nc['ci'][1]:+.3f}). Release width cannot cause attention "
                         "that came before it, so this should be near zero.")
        with b:
            st.image(str(paths.figures / "placebo.png"))
            pp = c["permutation_placebo"]
            st.caption(f"Shuffling the treatment {pp['n']} times gives estimates centred on {pp['mean']:+.3f}; "
                       f"permutation p-value {pp['p_value']:.3f}.")
        chk = c.get("treatment_definition_check")
        if chk:
            st.markdown("**Does the definition of 'wide' change the answer?**")
            st.caption("Peak theaters partly reflect how well a film opened, because hits get more screens. Opening-weekend "
                       "theaters are fixed before any ticket is sold, so they measure the decision more cleanly.")
            rows = [{"Treatment defined by": r["definition"], "Films": r["n"], "Wide": r["n_wide"], "Standard": r["n_standard"],
                     "Naive %": r["naive_pct"], "Causal forest %": r["forest_ate_pct"],
                     "Forest 95% CI": f"{r['forest_ci_pct'][0]:+.0f}% to {r['forest_ci_pct'][1]:+.0f}%",
                     "AIPW %": r["aipw_ate_pct"],
                     "AIPW 95% CI": f"{r['aipw_ci_pct'][0]:+.0f}% to {r['aipw_ci_pct'][1]:+.0f}%",
                     **({"True effect %": r["true_ate_pct"]} if "true_ate_pct" in r else {})} for r in chk]
            st.dataframe(pd.DataFrame(rows).style.format(precision=0), hide_index=True, width="stretch")
        chk = c.get("confounder_check")
        if chk:
            st.markdown("**Does controlling for late buzz change the answer?**")
            st.caption("Searches just before release can respond to a wide release being announced. Controlling for them "
                       "could then remove part of the effect, so the estimate is repeated without them. Dropping them "
                       "also risks leaving out real differences in appeal, so these rows bracket the answer.")
            rows = [{"Controls": r["definition"], "Films": r["n"], "Causal forest %": r["forest_ate_pct"],
                     "Forest 95% CI": f"{r['forest_ci_pct'][0]:+.0f}% to {r['forest_ci_pct'][1]:+.0f}%",
                     "AIPW %": r["aipw_ate_pct"],
                     "AIPW 95% CI": f"{r['aipw_ci_pct'][0]:+.0f}% to {r['aipw_ci_pct'][1]:+.0f}%",
                     **({"True effect %": r["true_ate_pct"]} if "true_ate_pct" in r else {})} for r in chk]
            st.dataframe(pd.DataFrame(rows).style.format(precision=0), hide_index=True, width="stretch")
        st.markdown("**Who gains most from going wide?**")
        a, b = st.columns(2)
        a.dataframe(pd.DataFrame(c["cate_by_distributor_tier"])[["distributor_tier", "size", "pct"]]
                    .rename(columns={"pct": "mean effect %", "size": "films"}).style.format(precision=1), hide_index=True)
        b.dataframe(pd.DataFrame(c["cate_by_propensity_quintile"]).rename(
            columns={"strength_quintile": "likelihood of wide release", "pct": "mean effect %"}).style.format(precision=1),
            hide_index=True)
        st.markdown("**Case studies (2024)**")
        for cs in c["case_studies"]:
            line = (f"**{cs['label']}:** *{cs['title']}* ({cs['distributor_tier']}, released {cs['actual_tier']}). "
                    f"Estimated gain from wide: {cs['est_effect_pct']:+.0f}% "
                    f"(90% CI {cs['est_effect_90ci_pct'][0]:+.0f}% to {cs['est_effect_90ci_pct'][1]:+.0f}%).")
            if "recommended_tier" in cs:
                line += (f" ScreenSmart recommended **{cs['recommended_tier']}** ({cs['p_recommended']:.0%}); forecast "
                         f"{md_money(cs['forecast_low'])}–{md_money(cs['forecast_high'])} vs actual {md_money(cs['actual_opening'])}.")
            st.markdown("- " + line)
        st.caption("These estimates assume the measured features capture every systematic difference between wide "
                   "and standard films (unconfoundedness). That cannot be verified; the checks above probe it.")


# ----------------------------------------------------------------------------- fairness tab
with tab_fair:
    st.subheader("Does the system disadvantage smaller distributors?")
    f = read_report(paths, "fairness.csv")
    if f is None:
        st.info("Run `python -m screensmart analyze` to produce the fairness view.")
    else:
        st.image(str(paths.figures / "fairness.png"))
        st.dataframe(f.style.format(precision=2), hide_index=True, width="stretch")
        st.caption("2024 test films. Negative bias = under-forecast. Under-recommended = recommended a narrower tier "
                   "than the film actually got. Tier labels reflect past programming decisions, so any historic "
                   "under-allocation of smaller distributors is inherited by the recommender.")


# ----------------------------------------------------------------------------- explore tab
with tab_eda:
    st.subheader("Exploring the data")
    es = read_report(paths, "eda_summary.json")
    if es is None:
        st.info("Run `python -m screensmart build` to produce the exploratory analysis.")
    else:
        st.caption(f"{es['note']} {es['films_analysed']:,} of {es['films_total']:,} films analysed.")
        st.image(str(paths.figures / "eda_coverage.png"), width=640)
        a, b = st.columns(2)
        a.image(str(paths.figures / "eda_films_by_year.png"))
        b.image(str(paths.figures / "eda_seasonality.png"))
        st.image(str(paths.figures / "eda_opening_distribution.png"))
        a, b = st.columns(2)
        a.image(str(paths.figures / "eda_opening_vs_peak_theaters.png"))
        if (paths.figures / "eda_wikipedia_vs_opening.png").exists():
            b.image(str(paths.figures / "eda_wikipedia_vs_opening.png"))
        a, b = st.columns(2)
        a.image(str(paths.figures / "eda_genres.png"))
        b.image(str(paths.figures / "eda_correlations.png"))
    dd = read_report(paths, "data_dictionary.csv")
    if dd is not None:
        with st.expander(f"Data dictionary ({len(dd)} columns)"):
            st.dataframe(dd, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- model card
with tab_card:
    card = read_report(paths, "model_card.md")
    st.markdown(card or "Run `python -m screensmart analyze` to write the model card.")
    ex = read_report(paths, "exclusions.json")
    if ex:
        with st.expander("Data exclusions log"):
            st.json(ex)
    ar = read_report(paths, "anomaly_review.csv")
    if ar is not None:
        with st.expander(f"Anomaly review ({len(ar)} flagged films)"):
            st.dataframe(ar, hide_index=True, width="stretch")
