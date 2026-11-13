"""ScreenSmart dashboard (proposal 3.7).

    streamlit run app/streamlit_app.py

Forecast page: pick or enter a film and get an opening-weekend forecast with an 80% range, a recommended
release tier with its probability and confidence, a plain-language summary, what pushed the forecast up or
down, and similar past films. The evidence pages show how the models did on 2024, the buzz experiment, the
causal analysis of release width, the fairness view, the data and the model card.
"""
from __future__ import annotations

import datetime as dt
import functools
import html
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
from screensmart.deploy import unpack_bundle
from screensmart.explain import friendly
from screensmart.features import distributor_key
from screensmart.predict import Forecaster, fetch_tmdb, fetch_wikipedia, fetch_youtube

st.set_page_config(page_title="ScreenSmart", page_icon="🎬", layout="wide", initial_sidebar_state="collapsed")
config.load_env()

TIERS = ("limited", "standard", "wide")
TIER_COLORS = {"limited": "#A78BFA", "standard": "#F5B83D", "wide": "#2DD4BF"}
TIER_RANGE = {"limited": f"under {config.TIER_LIMITED_MAX:,} theaters",
              "standard": f"{config.TIER_LIMITED_MAX:,}–{config.TIER_WIDE_MIN - 1:,} theaters",
              "wide": f"{config.TIER_WIDE_MIN:,}+ theaters"}
BLUE, TEAL, RED, AMBER, GREY = "#5B9DFF", "#2DD4BF", "#F87171", "#F5B83D", "#94A3B8"
GRID = "rgba(128,128,128,0.16)"
COV = int(100 * config.INTERVAL_COVERAGE)
RATINGS = config.RATINGS
NEW = "__new__"
MODEL_NAMES = {"historical_lookup": "Lookup baseline", "ridge": "Ridge", "lasso": "Lasso", "random_forest": "Random forest",
               "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "Neural net (MLP)",
               "logistic": "Logistic regression", "svm": "SVM", "knn": "k-nearest neighbours"}
FEATURE_SETS = {"facts": "Film facts only", "facts+wikipedia": "+ Wikipedia", "facts+trends": "+ Google Trends",
                "facts+youtube": "+ YouTube", "facts+reddit": "+ Reddit", "all": "+ all buzz signals",
                "facts+critic": "+ critic scores", "all+critic": "+ all buzz + critic scores"}

CSS = """
<style>
.ss-top{display:flex;justify-content:space-between;align-items:center;gap:10px 18px;flex-wrap:wrap;
  padding:2px 0 12px;border-bottom:1px solid rgba(128,128,128,.2)}
.ss-brand{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:1.3rem;display:flex;align-items:center;gap:10px}
.ss-logo{width:30px;height:30px;border-radius:9px;display:inline-grid;place-items:center;font-size:.85rem;color:#0A0F1E;
  background:linear-gradient(135deg,#2DD4BF,#5B9DFF)}
.ss-h1{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:1.9rem;line-height:1.15;margin-top:6px}
.ss-hero{border-radius:16px;padding:20px 22px;border:1px solid rgba(var(--tier-rgb),.45);
  background:linear-gradient(135deg,rgba(var(--tier-rgb),.20),rgba(var(--tier-rgb),.03) 65%)}
.ss-hero-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media (max-width:700px){.ss-hero-grid{grid-template-columns:1fr}}
.ss-eyebrow{font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;opacity:.7;font-weight:600}
.ss-tier{display:inline-block;margin-top:8px;padding:4px 14px;border-radius:10px;color:#0A0F1E;
  font-family:'Space Grotesk',sans-serif;font-size:1.75rem;font-weight:700;letter-spacing:.04em}
.ss-big{font-family:'Space Grotesk',sans-serif;font-size:2.25rem;font-weight:700;line-height:1.1;margin-top:6px}
.ss-sub{font-size:.88rem;opacity:.8;margin-top:6px}
.ss-chip{display:inline-flex;align-items:center;padding:3px 10px;border-radius:999px;font-size:.78rem;font-weight:600;
  background:rgba(128,128,128,.16);margin:10px 6px 0 0}
.ss-high,.ss-ok{background:rgba(45,212,191,.2)} .ss-medium{background:rgba(245,184,61,.22)}
.ss-low,.ss-bad{background:rgba(248,113,113,.22)}
.ss-pbar{display:flex;height:12px;border-radius:999px;overflow:hidden;margin:16px 0 8px;background:rgba(128,128,128,.15)}
.ss-plegend{display:flex;gap:16px;flex-wrap:wrap;font-size:.82rem}
.ss-sw{width:10px;height:10px;border-radius:3px;display:inline-block;margin-right:6px}
.ss-story{font-size:.95rem;line-height:1.6;margin-top:14px;padding-top:12px;border-top:1px solid rgba(128,128,128,.22)}
.ss-actual{border-radius:14px;padding:14px 18px;border:1px dashed rgba(245,184,61,.6);background:rgba(245,184,61,.07)}
.ss-actual-row{font-size:1rem;margin-top:6px}
.ss-case{font-size:.9rem;line-height:1.55}
.ss-verdict{font-size:1.02rem;line-height:1.5;margin-bottom:14px;padding-bottom:12px;border-bottom:1px solid rgba(128,128,128,.22)}
.ss-close{margin-top:10px;font-size:.86rem;font-weight:600;color:#F5B83D}
.ss-foot{margin-top:12px;font-size:.78rem;opacity:.65}
.ss-chip[title],.ss-sub[title]{cursor:help}
.ss-empty{border-radius:16px;padding:20px 22px;border:1px dashed rgba(128,128,128,.45);background:rgba(128,128,128,.06)}
.ss-empty-title{font-family:'Space Grotesk',sans-serif;font-size:1.35rem;font-weight:700;margin:6px 0 10px}
.ss-empty ul{list-style:none;padding:0;margin:0;display:grid;gap:6px;font-size:.98rem}
.ss-done{opacity:.55} .ss-todo{font-weight:600}
</style>
"""


# ----------------------------------------------------------------------------- helpers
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


def esc(s) -> str:
    return html.escape(str(s))


def rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def model_name(key: str) -> str:
    return MODEL_NAMES.get(key, key)


def money_ticks(lo: float, hi: float, most: int = 7) -> list[float]:
    for steps in ((1, 2, 5), (1, 5), (1,)):  # thin the ticks out on wide ranges
        ticks = [m * 10 ** e for e in range(3, 11) for m in steps if lo / 1.3 <= m * 10 ** e <= hi * 1.3]
        if len(ticks) <= most:
            break
    return ticks


def chart(fig: go.Figure, height: int, **layout):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=10, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", size=13),
                      hoverlabel=dict(font_family="Inter, sans-serif"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def page_title(title: str):
    st.html(f'<div class="ss-h1">{esc(title)}</div>')


def safe(fn):
    """One failing page shows a message instead of taking the whole app down."""
    @functools.wraps(fn)
    def run():
        try:
            fn()
        except Exception as err:  # Streamlit's stop/rerun signals are BaseException, so they pass through
            st.error("This page couldn't load, but the rest of ScreenSmart still works. Try another page or reload.",
                     icon=":material/error:")
            with st.expander("Technical details"):
                st.exception(err)
    return run


@st.cache_data(show_spinner=False)
def _read(path: str, mtime: float):
    p = Path(path)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix == ".json":
        return json.loads(p.read_text())
    return p.read_text()


def read_report(paths: Paths, name: str):
    p = paths.reports / name
    return _read(str(p), p.stat().st_mtime) if p.exists() else None


def show_figure(paths: Paths, name: str, caption: str | None = None):
    p = paths.figures / name
    if p.exists():
        st.image(str(p), caption=caption)


def missing_report(command: str = "analyze"):
    st.info(f"Not produced yet. Run `python -m screensmart {command}` and reload.", icon=":material/hourglass_empty:")


# ----------------------------------------------------------------------------- data
def available_datasets() -> list[str]:
    return [ds for ds in ("real", "demo") if (Paths(ds).models / "screensmart.joblib").exists()]


@st.cache_resource(show_spinner="Loading models...")
def get_forecaster(ds: str) -> Forecaster:
    return Forecaster(Paths(ds))


@st.cache_resource(show_spinner="Unpacking trained models...")
def unpack_hosted_bundle() -> bool:
    return unpack_bundle()


try:  # hosted only: API keys live in Streamlit secrets
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except FileNotFoundError:
    pass

st.html(CSS)
datasets = available_datasets()
if "real" not in datasets and unpack_hosted_bundle():
    datasets = available_datasets()
if not datasets:
    st.error("No trained models yet. Run `python -m screensmart demo-data` then `python -m screensmart all`.")
    st.stop()

if len(datasets) > 1:
    with st.sidebar:
        ds = st.radio("Dataset", datasets, format_func=lambda d: {"real": "Real data", "demo": "Demo (synthetic)"}[d])
else:
    ds = datasets[0]
paths = Paths(ds)
try:
    fc = get_forecaster(ds)
except Exception as err:
    st.error("The trained models couldn't be loaded. Rebuild the bundle with `python -m screensmart bundle` "
             "and redeploy.", icon=":material/error:")
    with st.expander("Technical details"):
        st.exception(err)
    st.stop()
m = fc.summary
DIST_NAMES = {distributor_key(n): n for n in reversed(fc.known_distributors())}  # most common spelling wins

# Widget values are dropped when their page isn't shown; reassigning keeps the film form across pages.
for k in [k for k in st.session_state if k.startswith("f_") or k in ("pick", "yt_url")]:
    st.session_state[k] = st.session_state[k]


def header():
    st.html('<div class="ss-top"><div class="ss-brand"><span class="ss-logo">▶</span>ScreenSmart</div></div>')
    if paths.is_demo:
        st.warning("Demo data (synthetic films).", icon=":material/science:")


# ----------------------------------------------------------------------------- forecast page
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
SIGNALS = ["wiki_views_28d", "wiki_views_7d", "wiki_growth", "trends_peak", "trends_mean", "trends_slope",
           "yt_views", "yt_likes", "yt_comments", "yt_days_before", "reddit_posts", "reddit_comments",
           "reddit_sentiment"]
NOTES = ("tmdb_note", "wiki_note", "yt_note")


def _num(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def test_films() -> pd.DataFrame:
    return fc.table[fc.table["split"] == "test"].sort_values("opening_gross", ascending=False)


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
    for k in SIGNALS:
        s[f"f_{k}"] = _num(r.get(k))
    for k in ("n_openings", "n_major", "n_same_genre"):
        s[f"f_{k}"] = None
    s["yt_url"] = ""
    for k in NOTES:
        s.pop(k, None)
    s["example_actual"] = {"film_id": film_id, "opening": float(r["opening_gross"]), "tier": r["tier"],
                           "peak": int(r["peak_theaters"]), "title": r["title"]}


def on_pick():
    s = st.session_state
    if s["pick"] != NEW:
        load_example(s["pick"])
        return
    for k, v in FIELDS.items():
        s[f"f_{k}"] = v
    s["yt_url"] = ""
    for k in NOTES + ("example_actual",):
        s.pop(k, None)


def init_form():
    s = st.session_state
    for k, v in FIELDS.items():
        s.setdefault(f"f_{k}", v)
    s.setdefault("yt_url", "")
    if "pick" not in s:  # first visit: open on a well-known 2024 film so the page shows a real result
        ids = test_films()["film_id"].tolist()
        s["pick"] = "dune-part-two-2024" if "dune-part-two-2024" in ids else ids[0]
        load_example(s["pick"])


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


def do_tmdb():
    s = st.session_state
    try:
        t = fetch_tmdb(s["f_title"], s["f_release_date"])
    except Exception as err:  # network or API trouble should never break the form
        s["tmdb_note"] = f"TMDb lookup failed: {err}"
        return
    if t is None:
        s["tmdb_note"] = "Live TMDb lookup isn't set up on this copy (no TMDB_API_KEY). Fill the details in by hand."
    elif not t:
        s["tmdb_note"] = "No confident TMDb match for that title and year."
    else:
        apply_tmdb(t)
        s["tmdb_note"] = f"Filled in from TMDb (title match {t['match_score']:.0f}/100)."


def do_wiki():
    s = st.session_state
    try:
        w = fetch_wikipedia(s["f_title"], s["f_release_date"])
    except Exception as err:
        s["wiki_note"] = f"Wikipedia lookup failed: {err}"
        return
    if not w:
        s["wiki_note"] = "No matching Wikipedia article, or no page views yet."
        return
    for k in ("wiki_views_28d", "wiki_views_7d", "wiki_growth"):
        s[f"f_{k}"] = w[k]
    s["wiki_note"] = f"From the article “{w['article']}” ({w['days']} days of data)."


def do_youtube():
    s = st.session_state
    try:
        y = fetch_youtube(s["yt_url"], s["f_release_date"])
    except Exception as err:
        s["yt_note"] = f"YouTube lookup failed: {err}"
        return
    if not y:
        s["yt_note"] = "Couldn't fetch the counts (no YOUTUBE_API_KEY on this copy, or the video wasn't found)."
        return
    for k, v in y.items():
        s[f"f_{k}"] = v
    s["yt_note"] = "Trailer counts filled in."


def note(key: str):
    if st.session_state.get(key):
        st.caption(st.session_state[key])


REQUIRED = (("f_title", "Title"), ("f_release_date", "Release date"), ("f_distributor", "Distributor"),
            ("f_genres", "Genre"))


def missing_fields() -> list[str]:
    return [name for key, name in REQUIRED if not st.session_state.get(key)]


def film_form():
    s = st.session_state
    filled = sum(s.get(f"f_{k}") is not None for k in ("wiki_views_28d", "yt_views", "trends_peak", "reddit_posts"))
    tmdb_key, yt_key = bool(os.environ.get("TMDB_API_KEY")), bool(os.environ.get("YOUTUBE_API_KEY"))
    with st.container(border=True):
        st.markdown("#### Film profile")
        basics, buzz, comp = st.tabs(["Film", f"Buzz · {filled}/4", "Competition"])
        with basics:
            a, b = st.columns([3, 1.4], vertical_alignment="bottom")
            a.text_input("Title *", key="f_title", placeholder="e.g. Dune: Part Two")
            b.button("Fill from TMDb", on_click=do_tmdb, icon=":material/travel_explore:", width="stretch",
                     disabled=not (tmdb_key and s.get("f_title")),
                     help="Fills genre, rating, runtime, budget, cast and franchise." if tmdb_key
                     else "Needs a TMDb API key in this app's secrets.")
            note("tmdb_note")
            a, b = st.columns(2)
            a.date_input("Release date *", key="f_release_date")
            b.selectbox("Distributor *", fc.known_distributors(), key="f_distributor", index=None,
                        placeholder="Choose or type...", accept_new_options=True)
            st.multiselect("Genres *", config.GENRES, key="f_genres", placeholder="Pick one or more")
            a, b, c = st.columns(3)
            a.selectbox("Rating", RATINGS, key="f_rating")
            b.number_input("Runtime (min)", 40, 240, key="f_runtime")
            c.number_input("Budget ($M)", 0.0, 500.0, key="f_budget_m", step=1.0, help="Leave blank if unknown.")
            st.toggle("English-language film", key="f_english")
            with st.expander("Cast, director and franchise"):
                a, b = st.columns(2)
                a.text_input("Lead cast", key="f_cast", placeholder="Comma separated",
                             help="Names are matched to their past box office.")
                b.text_input("Director", key="f_director")
                a, b = st.columns(2)
                a.selectbox("Franchise", ["(none)", "(new franchise not in data)"] + fc.known_collections(),
                            key="f_collection")
                b.number_input("Previous entry's opening ($M)", 0.0, 500.0, key="f_prev_open_m",
                               help="Only needed when the earlier film isn't in the data.")
        with buzz:
            a, b = st.columns([2, 1], vertical_alignment="bottom")
            a.markdown("**Wikipedia page views**")
            b.button("Fetch live", on_click=do_wiki, icon=":material/bolt:", width="stretch",
                     disabled=not s.get("f_title"), help="Looks up the film's Wikipedia article. No key needed.")
            note("wiki_note")
            a, b = st.columns(2)
            a.number_input("Views, last 4 weeks", 0.0, key="f_wiki_views_28d", step=1000.0)
            b.number_input("Views, last week", 0.0, key="f_wiki_views_7d", step=100.0)
            st.markdown("**Google Trends**")
            a, b = st.columns(2)
            a.number_input("Peak interest", 0.0, 1000.0, key="f_trends_peak",
                           help="Search interest relative to an anchor term, as on trends.google.com.")
            b.number_input("Average interest", 0.0, 1000.0, key="f_trends_mean")
            st.markdown("**YouTube trailer**")
            a, b = st.columns([2, 1], vertical_alignment="bottom")
            a.text_input("Trailer link", key="yt_url", placeholder="https://youtube.com/watch?v=...")
            b.button("Fetch counts", on_click=do_youtube, icon=":material/bolt:", width="stretch",
                     disabled=not (yt_key and s.get("yt_url")),
                     help=None if yt_key else "Needs a YouTube API key in this app's secrets.")
            note("yt_note")
            a, b, c = st.columns(3)
            a.number_input("Views", 0.0, key="f_yt_views", step=1e5)
            b.number_input("Likes", 0.0, key="f_yt_likes", step=1e3)
            c.number_input("Comments", 0.0, key="f_yt_comments", step=100.0)
            st.markdown("**Reddit**")
            a, b = st.columns(2)
            a.number_input("Posts, last 4 weeks", 0.0, key="f_reddit_posts")
            b.number_input("Comments, last 4 weeks", 0.0, key="f_reddit_comments", step=10.0)
            with st.expander("Advanced"):
                a, b = st.columns(2)
                a.number_input("Wikipedia growth", -5.0, 5.0, key="f_wiki_growth", step=0.05,
                               help="Last week against the weeks before (log ratio). Fetch live fills it.")
                b.number_input("Google Trends 4-week slope", -100.0, 100.0, key="f_trends_slope",
                               help="Above 0 means interest is rising.")
                a, b = st.columns(2)
                a.number_input("Days from trailer to release", 0.0, 2000.0, key="f_yt_days_before",
                               help="Fetch counts fills it.")
                b.number_input("Reddit sentiment", -1.0, 1.0, key="f_reddit_sentiment", step=0.05,
                               help="−1 very negative, 0 neutral, 1 very positive.")
        with comp:
            a, b, c = st.columns(3)
            blank = "Leave blank to use the release calendar."
            a.number_input("Films opening", 0, 40, key="f_n_openings", help=blank)
            b.number_input("Major-studio openings", 0, 20, key="f_n_major", help=blank)
            c.number_input("Same-genre openings", 0, 20, key="f_n_same_genre", help=blank)


def build_film() -> tuple[dict, dict, dict | None]:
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
        **{k: (np.nan if s[f"f_{k}"] is None else s[f"f_{k}"]) for k in SIGNALS},
    }
    example = s.get("example_actual")
    if example and example["title"] == film["title"]:
        film["film_id"] = example["film_id"]  # keep the film itself out of its own history
    else:
        example = None
    overrides = {"n_openings_same_weekend": s["f_n_openings"], "n_major_openings_same_weekend": s["f_n_major"],
                 "n_same_genre_same_weekend": s["f_n_same_genre"],
                 "franchise_prev_log_open": math.log(s["f_prev_open_m"] * 1e6) if s["f_prev_open_m"] else None}
    return film, overrides, example


def key_drivers(r) -> pd.DataFrame:
    d = r.drivers
    return d[~d["feature"].str.startswith("missing_") | (d["contribution_log"].abs() > 0.02)] if len(d) else d


def nice_label(feature: str, label: str) -> str:
    """Distributor drivers with the distributor's real name ("A24", not "A24 Films" or "Ifc Films")."""
    if not feature.startswith("distname_"):
        return label
    key, on = feature[len("distname_"):], not label.startswith("Distributor isn't")
    if key == "other":
        return "Less common distributor" if on else "Well-known distributor"
    name = DIST_NAMES.get(key, key.replace("_", " ").title())
    return f"Distributor is {name}" if on else f"Distributor isn't {name}"


def story(r) -> str:
    d = key_drivers(r)
    if len(d):  # blank fields filled with the typical value are not reasons a programmer can act on
        d = d[~d["feature"].str.startswith("missing_") & ~d["label"].str.endswith("filled with median)")]
    out = []
    for sign, word in ((1, "Biggest lifts"), (-1, "Biggest drags")):
        top = d[np.sign(d["contribution_log"]) == sign].head(2) if len(d) else d
        if len(top):
            items = ", ".join(f"{esc(nice_label(f, lab))} ({v:+.0f}%)"
                              for f, lab, v in zip(top["feature"], top["label"], top["pct"]))
            out.append(f"<b>{word}:</b> {items}")
    return "<br>".join(out)


def runner_up(r) -> tuple[str, float]:
    t, p = sorted(r.proba.items(), key=lambda kv: -kv[1])[1]
    return t, float(p)


def hero(r):
    p = r.proba
    segs = "".join(f'<div style="width:{100 * p[t]:.1f}%;background:{TIER_COLORS[t]}"></div>' for t in TIERS)
    legend = "".join(f'<span><i class="ss-sw" style="background:{TIER_COLORS[t]}"></i>{t.title()} '
                     f'<b>{p[t]:.0%}</b></span>' for t in TIERS)
    t2, p2 = runner_up(r)
    close = (f'<div class="ss-close">Close call: {t2} is {p2:.0%} likely.</div>' if p2 >= 0.25 else "")
    drivers = story(r)
    hit = m["stage1"]["interval"]["coverage_%"]
    st.html(f"""<div class="ss-hero" style="--tier-rgb:{rgb(TIER_COLORS[r.tier])}">
      <div class="ss-verdict">Plan a <b>{r.tier}</b> release: {TIER_RANGE[r.tier]} at peak, about
        <b>{money(r.point)}</b> on opening weekend.</div>
      <div class="ss-hero-grid">
        <div><div class="ss-eyebrow">Recommended release</div>
          <div class="ss-tier" style="background:{TIER_COLORS[r.tier]}">{r.tier.upper()}</div>
          <div class="ss-sub">{TIER_RANGE[r.tier]} at peak</div>
          <span class="ss-chip" title="Chance this tier is the right one, from the tier model.">{p[r.tier]:.0%} probability</span><span
            class="ss-chip ss-{r.confidence.lower()}" title="High: at least 75% likely. Medium: 50–75%. Low: under 50%."
            >{r.confidence} confidence</span></div>
        <div><div class="ss-eyebrow">Expected opening weekend</div>
          <div class="ss-big">{money(r.point)}</div>
          <div class="ss-sub" title="On 2024 films, ranges built this way held the real opening {hit:.0f}% of the time."
            >{COV}% range {money(r.low)} – {money(r.high)}</div></div>
      </div>
      <div class="ss-pbar">{segs}</div><div class="ss-plegend">{legend}</div>{close}
      {f'<div class="ss-story">{drivers}</div>' if drivers else ''}
      <div class="ss-foot">Advisory: the booking decision stays with you.</div></div>""")


def empty_state(missing: list[str]):
    items = "".join(f'<li class="{"ss-todo" if name in missing else "ss-done"}">'
                    f'{"○" if name in missing else "✓"} {name}</li>' for _, name in REQUIRED)
    st.html(f"""<div class="ss-empty"><div class="ss-eyebrow">Recommendation</div>
      <div class="ss-empty-title">Needed for a forecast</div><ul>{items}</ul></div>""")


def actual_card(r, ex):
    inside, match = r.low <= ex["opening"] <= r.high, ex["tier"] == r.tier

    def chip(ok, yes, no):
        return f'<span class="ss-chip {"ss-ok" if ok else "ss-bad"}">{"✓ " + yes if ok else "✗ " + no}</span>'
    st.html(f"""<div class="ss-actual"><div class="ss-eyebrow">Actual · 2024</div>
      <div class="ss-actual-row"><b>{money(ex['opening'])}</b> opening weekend · peak of {ex['peak']:,} theaters ·
        released {ex['tier']}</div>
      {chip(inside, f"Inside the {COV}% range", f"Outside the {COV}% range")}{chip(match, "Tier matches", "Tier differs")}
    </div>""")


def range_chart(r, ex):
    comps = r.comparables
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[r.low, r.high], y=[0, 0], mode="lines", line=dict(width=24, color="rgba(91,157,255,0.30)"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[r.low, r.high], y=[0.55, 0.55], mode="text", text=[money(r.low), money(r.high)],
                             hoverinfo="skip", showlegend=False))
    if len(comps):
        fig.add_trace(go.Scatter(
            x=comps["opening_$M"] * 1e6, y=[-1] * len(comps), mode="markers", name="Similar films", showlegend=False,
            marker=dict(size=13, color=[TIER_COLORS.get(t, GREY) for t in comps["tier"]],
                        line=dict(width=1, color="rgba(0,0,0,0.35)")),
            customdata=np.stack([comps["title"], comps["year"], comps["tier"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>Opened %{x:$,.0f} · %{customdata[2]}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[r.point], y=[0], mode="markers", name="Forecast",
                             marker=dict(size=20, symbol="diamond", color=BLUE, line=dict(width=2, color="white")),
                             hovertemplate="Forecast %{x:$,.0f}<extra></extra>"))
    xs = [r.low, r.high] + list(comps["opening_$M"] * 1e6 if len(comps) else [])
    if ex:
        fig.add_trace(go.Scatter(x=[ex["opening"]], y=[0], mode="markers", name="Actual",
                                 marker=dict(size=18, symbol="star", color=AMBER, line=dict(width=1, color="white")),
                                 hovertemplate="Actual %{x:$,.0f}<extra></extra>"))
        xs.append(ex["opening"])
    xs = [x for x in xs if x and x > 0]
    ticks = money_ticks(min(xs), max(xs))
    chart(fig, 210, margin=dict(l=8, r=8, t=34, b=8), showlegend=True,
          legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right"),
          xaxis=dict(type="log", tickvals=ticks, ticktext=[money(t) for t in ticks],
                     range=[math.log10(min(xs) / 1.6), math.log10(max(xs) * 1.6)]),
          yaxis=dict(tickvals=[0, -1], ticktext=["This film", "Similar films"], range=[-1.7, 1.0], showgrid=False))


def driver_chart(r, k: int = 8):
    d = key_drivers(r).head(k)
    other = math.log(r.point) - r.base_value - d["contribution_log"].sum()
    def flag(col, v):  # missing_budget = 0 means the budget *was* given, so say that plainly
        name = friendly(col)
        name = name[0].upper() + name[1:].replace("_", " ") if name == col else name
        return f"{name} {'not given' if v > 0 else 'given'}"
    names = [flag(f[len("missing_"):], v) if f.startswith("missing_") else nice_label(f, lab)
             for f, v, lab in zip(d["feature"], d["value"], d["label"])]
    labels = ["Typical film"] + names + ["All other factors", "This film"]
    vals = [r.base_value] + d["contribution_log"].tolist() + [other, 0]
    text = ([money(math.exp(r.base_value))] + [f"{100 * (math.exp(v) - 1):+.0f}%" for v in vals[1:-1]]
            + [money(r.point)])
    path = np.cumsum(vals[:-1])
    lo, hi = min(path.min(), r.base_value) - 0.6, max(path.max(), r.base_value) + 0.9
    ticks = money_ticks(math.exp(lo), math.exp(hi), most=5)
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=vals, measure=["absolute"] + ["relative"] * (len(vals) - 2) + ["total"],
        text=text, textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{text}<extra></extra>",
        increasing=dict(marker=dict(color=TEAL)), decreasing=dict(marker=dict(color=RED)),
        totals=dict(marker=dict(color=BLUE)), connector=dict(line=dict(color="rgba(128,128,128,0.45)", width=1))))
    chart(fig, 70 + 34 * len(labels), margin=dict(l=8, r=30, t=8, b=8), showlegend=False,
          xaxis=dict(range=[lo, hi], tickvals=[math.log(t) for t in ticks], ticktext=[money(t) for t in ticks]),
          yaxis=dict(autorange="reversed", showgrid=False))


def slate_row(film, r) -> dict:
    return {"Film": film["title"], "Release date": film["release_date"].date(), "Distributor": film["distributor"],
            "Tier": r.tier, "Probability": float(r.proba[r.tier]), "Confidence": r.confidence,
            "Forecast": float(r.point), "Low": float(r.low), "High": float(r.high)}


def add_to_slate(row: dict):
    slate = st.session_state.setdefault("slate", [])
    slate[:] = [x for x in slate if x["Film"] != row["Film"]] + [row]
    st.toast(f"Added {row['Film']} to Compare.", icon=":material/playlist_add_check:")


def summary_html(film, r, ex) -> str:
    rows = "".join(f"<tr><td>{esc(nice_label(f, lab))}</td><td>{v:+.0f}%</td></tr>"
                   for f, lab, v in zip(*(key_drivers(r).head(8)[c] for c in ("feature", "label", "pct"))))
    cm = r.comparables
    comps = "".join(f"<tr><td>{esc(t)}</td><td>{y}</td><td>{tier}</td><td>{money(o * 1e6)}</td><td>{p:,}</td></tr>"
                    for t, y, tier, o, p in zip(cm["title"], cm["year"], cm["tier"], cm["opening_$M"],
                                                cm["peak_theaters"]))
    actual = (f"<p><b>Actual:</b> {money(ex['opening'])} opening, peak {ex['peak']:,} theaters, released "
              f"{ex['tier']}.</p>" if ex else "")
    t2, p2 = runner_up(r)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>ScreenSmart · {esc(film['title'])}</title>
<style>body{{font-family:Inter,Arial,sans-serif;max-width:760px;margin:32px auto;padding:0 16px;color:#0F172A}}
h1{{margin:0 0 4px}}table{{border-collapse:collapse;width:100%;margin:8px 0 20px}}
td,th{{border-bottom:1px solid #D3DBE8;padding:6px 8px;text-align:left}}.k{{color:#475569}}
.box{{border:1px solid #D3DBE8;border-radius:12px;padding:14px 18px;margin:16px 0}}</style></head><body>
<h1>{esc(film['title'])}</h1>
<p class="k">{film['release_date']:%d %b %Y} · {esc(film['distributor'])} · {esc(', '.join(film['genres']))} ·
{esc(film['certification'])} · {film['runtime']} min</p>
<div class="box"><p><b>Recommended release: {r.tier.upper()}</b> ({TIER_RANGE[r.tier]} at peak) ·
{r.proba[r.tier]:.0%} probability · {r.confidence} confidence. Next most likely: {t2} ({p2:.0%}).</p>
<p><b>Expected opening weekend: {money(r.point)}</b> · {COV}% range {money(r.low)} – {money(r.high)}</p>{actual}</div>
<h3>Drivers</h3><table><tr><th>Factor</th><th>Effect</th></tr>{rows}</table>
<h3>Similar past films</h3><table><tr><th>Film</th><th>Year</th><th>Tier</th><th>Opening</th><th>Peak theaters</th></tr>
{comps}</table>
<p class="k">ScreenSmart · generated {dt.date.today():%d %b %Y} · advisory only, the booking decision stays with you.</p>
</body></html>"""


def results(film, overrides, ex):
    missing = missing_fields()
    if missing and not ex:
        empty_state(missing)
        return
    try:
        r = fc.predict(film, overrides)
    except Exception as err:
        st.error("ScreenSmart couldn't make a forecast from these details. Check the inputs, or start from a 2024 film.",
                 icon=":material/error:")
        with st.expander("Technical details"):
            st.exception(err)
        return
    hero(r)
    a, b = st.columns(2)
    a.button("Add to comparison", on_click=add_to_slate, args=(slate_row(film, r),), icon=":material/playlist_add:",
             width="stretch")
    b.download_button("Download summary", summary_html(film, r, ex), f"screensmart_{film['title'][:40]}.html",
                      mime="text/html", icon=":material/download:", width="stretch", on_click="ignore")
    if ex:
        actual_card(r, ex)
    st.markdown(f"##### Forecast and {COV}% range")
    range_chart(r, ex)
    if len(r.drivers):
        st.markdown("##### Drivers", help="Starts from a typical film and applies each factor in turn. "
                                          "Effects multiply, so +50% then −20% gives +20%.")
        driver_chart(r)
    st.markdown("##### Similar past films")
    cmp = r.comparables.rename(columns={"title": "Film", "year": "Year", "distributor": "Distributor",
                                        "opening_$M": "Opening", "peak_theaters": "Peak theaters", "tier": "Tier"})
    cmp = cmp[["Film", "Year", "Tier", "Opening", "Peak theaters", "Distributor"]]
    st.dataframe(cmp, hide_index=True, width="stretch", column_config={
        "Year": st.column_config.NumberColumn(format="%d"),
        "Opening": st.column_config.NumberColumn(format="$%.1fM"),
        "Peak theaters": st.column_config.ProgressColumn(format="%d", min_value=0,
                                                         max_value=int(fc.table["peak_theaters"].max()))})


def page_forecast():
    init_form()
    page_title("Forecast")
    test = test_films().set_index("film_id")
    pick, _ = st.columns([2, 3])
    pick.selectbox("Start from", [NEW] + test.index.tolist(), key="pick", on_change=on_pick,
                   format_func=lambda i: "＋ New film" if i == NEW else
                   f"{test.loc[i, 'title']} · 2024 · opened {test.loc[i, 'tier']}",
                   help="Pick a 2024 film to compare the forecast with what happened, or start a new one.")
    left, right = st.columns([0.92, 1.08], gap="large")
    with left:
        film_form()
    film, overrides, ex = build_film()
    with right:
        results(film, overrides, ex)


# ----------------------------------------------------------------------------- compare page
def page_compare():
    page_title("Compare")
    slate = st.session_state.get("slate", [])
    if not slate:
        st.info("No films yet. Use **Add to comparison** on the Forecast page.", icon=":material/playlist_add:")
        return
    df = pd.DataFrame(slate).sort_values(["Release date", "Forecast"], ascending=[True, False]).reset_index(drop=True)
    fig = go.Figure()
    for tier in TIERS:
        q = df[df["Tier"] == tier]
        if len(q):
            fig.add_trace(go.Scatter(
                x=q["Forecast"], y=q["Film"], mode="markers", name=tier.title(),
                marker=dict(size=16, symbol="diamond", color=TIER_COLORS[tier], line=dict(width=1, color="white")),
                error_x=dict(type="data", symmetric=False, array=q["High"] - q["Forecast"],
                             arrayminus=q["Forecast"] - q["Low"], thickness=10, width=0,
                             color=f"rgba({rgb(TIER_COLORS[tier])},0.35)"),
                customdata=np.stack([q["Low"].map(money), q["High"].map(money), q["Probability"]], axis=-1),
                hovertemplate="<b>%{y}</b><br>Forecast %{x:$,.0f}<br>Range %{customdata[0]} – %{customdata[1]}"
                              f"<br>{tier} · %{{customdata[2]:.0%}}<extra></extra>"))
    ticks = money_ticks(df["Low"].min(), df["High"].max())
    chart(fig, 90 + 46 * len(df), margin=dict(l=8, r=8, t=34, b=8),
          xaxis=dict(type="log", tickvals=ticks, ticktext=[money(t) for t in ticks], title="Opening weekend"),
          yaxis=dict(autorange="reversed", showgrid=False))
    show = df.assign(Probability=100 * df["Probability"], Tier=df["Tier"].str.title(),
                     **{c: df[c].map(money) for c in ("Forecast", "Low", "High")})
    sel = st.dataframe(show, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
                       column_config={"Probability": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                                                    max_value=100),
                                      "Low": f"{COV}% low", "High": f"{COV}% high"})
    a, b, c = st.columns(3)
    chosen = df.loc[sel.selection.rows, "Film"].tolist()
    if a.button(f"Remove selected ({len(chosen)})", disabled=not chosen, icon=":material/delete:", width="stretch"):
        st.session_state["slate"] = [x for x in slate if x["Film"] not in chosen]
        st.rerun()
    if b.button("Clear all", icon=":material/clear_all:", width="stretch"):
        st.session_state["slate"] = []
        st.rerun()
    c.download_button("Download CSV", df.to_csv(index=False), "screensmart_comparison.csv", mime="text/csv",
                      icon=":material/download:", width="stretch", on_click="ignore")


# ----------------------------------------------------------------------------- accuracy page
def page_performance():
    page_title(f"Accuracy · {m['n_test']} films from 2024")
    s1, base, iv, t = m["stage1"]["test"], m["stage1"]["baseline_test"], m["stage1"]["interval"], m["stage2"]["test"]
    st.markdown("#### Opening-weekend forecast")
    a, b, c, d = st.columns(4)
    a.metric("Within 2× of the actual", f"{s1['within_2x_%']:.0f}%", f"{s1['within_2x_%'] - base['within_2x_%']:+.0f} pts vs baseline",
             border=True, help="Forecast between half and double the real opening. The baseline averages similar "
                               "past films.")
    b.metric("Variation explained (R²)", f"{s1['R2_log']:.2f}", f"{s1['R2_log'] - base['R2_log']:+.2f} vs baseline",
             border=True, help="Share of the film-to-film differences in (log) opening the forecast accounts for. 1 is perfect.")
    c.metric("Typical error (median %)", f"{s1['MdAPE_%']:.0f}%", f"{s1['MdAPE_%'] - base['MdAPE_%']:+.0f} pts vs baseline",
             delta_color="inverse", border=True,
             help="Half the films were forecast closer than this, half further off.")
    d.metric(f"{COV}% range hit rate", f"{iv['coverage_%']:.0f}%", f"target {iv['nominal_%']:.0f}%", delta_color="off", delta_arrow="off",
             border=True, help=f"How often the real opening fell inside the range. A typical range's high end is about "
                               f"{iv['median_width_ratio']:.0f}× its low end.")

    p = read_report(paths, "test_predictions.csv")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("##### Forecast vs what happened")
        if p is None:
            missing_report("train")
        else:
            show = st.toggle(f"Show {COV}% ranges")
            fig = go.Figure()
            for tier in TIERS:
                q = p[p["tier"] == tier]
                fig.add_trace(go.Scatter(
                    x=q["opening_gross"], y=q["forecast_point"], mode="markers", name=f"Opened {tier}",
                    marker=dict(color=TIER_COLORS[tier], size=8, opacity=0.85, line=dict(width=0.5, color="rgba(0,0,0,.3)")),
                    error_y=dict(type="data", symmetric=False, array=q["forecast_high"] - q["forecast_point"],
                                 arrayminus=q["forecast_point"] - q["forecast_low"], thickness=1, width=0,
                                 color="rgba(128,128,128,0.35)", visible=show),
                    customdata=q["title"], hovertemplate="<b>%{customdata}</b><br>Actual %{x:$,.0f}<br>"
                                                         "Forecast %{y:$,.0f}<extra></extra>"))
            lo, hi = p["opening_gross"].min() / 2, p["opening_gross"].max() * 2
            for k, dash in ((1, "solid"), (2, "dot"), (0.5, "dot")):
                fig.add_trace(go.Scatter(x=[lo, hi], y=[lo * k, hi * k], mode="lines", hoverinfo="skip", showlegend=False,
                                         line=dict(color="rgba(128,128,128,0.55)", width=1, dash=dash)))
            ticks = money_ticks(lo, hi)
            axis = dict(type="log", tickvals=ticks, ticktext=[money(x) for x in ticks])
            chart(fig, 430, margin=dict(l=8, r=8, t=34, b=8), xaxis=dict(title="Actual opening", **axis),
                  yaxis=dict(title="Forecast", range=[math.log10(lo), math.log10(hi)], **axis))
    with right:
        st.markdown("##### Models compared")
        s1t = read_report(paths, "stage1_models.csv")
        if s1t is not None:
            s1t = s1t.sort_values("val_RMSE_log", ascending=False)
            best = m["stage1"]["best_model"]
            fig = go.Figure()
            fig.add_trace(go.Bar(y=[model_name(x) for x in s1t["model"]], x=s1t["val_RMSE_log"], orientation="h",
                                 name="2023 validation",
                                 marker_color=[TEAL if x == best else "rgba(128,128,128,0.45)" for x in s1t["model"]],
                                 hovertemplate="%{y}: %{x:.2f}<extra>2023</extra>"))
            fig.add_trace(go.Scatter(y=[model_name(x) for x in s1t["model"]], x=s1t["test_RMSE_log"], mode="markers",
                                     name="2024 test", marker=dict(symbol="line-ns-open", size=16, color=AMBER,
                                                                          line=dict(width=3)),
                                     hovertemplate="%{y}: %{x:.2f}<extra>2024</extra>"))
            chart(fig, 430, margin=dict(l=8, r=8, t=34, b=8), xaxis=dict(title="Error (log RMSE), lower is better"))

    st.markdown("#### Screen-tier recommendation")
    a, b, c, d = st.columns(4)
    a.metric("Right tier", f"{t['accuracy']:.0%}", border=True, help="Share of 2024 films given their actual tier.")
    b.metric("Right or next-door tier", f"{t['one_away_accuracy']:.0%}", border=True,
             help="Actual tier, or the one next to it. Limited vs wide mix-ups are rare.")
    c.metric("Balanced tier score", f"{t['macro_F1']:.2f}", border=True,
             help="Macro F1: averages the three tiers so the small limited tier counts as much as the others. 1 is perfect.")
    d.metric("Probability gap", f"{t['ECE']:.3f}", border=True,
             help="Expected calibration error: how far stated probabilities sit from real hit rates. 0 is perfect.")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### Recommended vs actual tier")
        cm = np.array(t["confusion_matrix"])
        fig = go.Figure(go.Heatmap(z=cm, x=[x.title() for x in TIERS], y=[x.title() for x in TIERS], text=cm,
                                   texttemplate="%{text}", textfont=dict(size=17, color="#FFFFFF"),
                                   colorscale=[[0, "#334155"], [1, "#0E8F82"]], xgap=3, ygap=3,
                                   showscale=False, hovertemplate="Actual %{y}, recommended %{x}: %{z} films<extra></extra>"))
        chart(fig, 330, xaxis=dict(title="Recommended", side="top", showgrid=False),
              yaxis=dict(title="Actual", autorange="reversed", showgrid=False), margin=dict(l=8, r=8, t=50, b=8))
    with right:
        st.markdown("##### Stated vs actual probability")
        rel = read_report(paths, "stage2_reliability.csv")
        if rel is not None:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="rgba(128,128,128,0.55)", dash="dot"),
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=rel["confidence"], y=rel["accuracy"], mode="lines+markers", showlegend=False,
                                     marker=dict(size=np.clip(np.sqrt(rel["n"]) * 3, 6, 26), color=BLUE),
                                     line=dict(color=BLUE), customdata=rel["n"],
                                     hovertemplate="Said %{x:.0%}, right %{y:.0%} (%{customdata} films)<extra></extra>"))
            chart(fig, 330, xaxis=dict(title="Stated probability", tickformat=".0%", range=[0.2, 1.02]),
                  yaxis=dict(title="Actually right", tickformat=".0%", range=[0, 1.05]))

    genre = read_report(paths, "genre_breakdown.csv")
    if genre is not None:
        st.markdown("##### Results by genre")
        g = genre.sort_values("MdAPE_%")
        fig = go.Figure(go.Bar(x=g["genre"], y=g["MdAPE_%"], marker_color=BLUE, customdata=np.stack(
            [g["n"], g["interval_coverage_%"], g["tier_accuracy"]], axis=-1),
            hovertemplate="<b>%{x}</b><br>Typical error %{y:.0f}%<br>%{customdata[0]} films · range hit rate "
                          "%{customdata[1]:.0f}% · tier right %{customdata[2]:.0%}<extra></extra>"))
        chart(fig, 300, yaxis=dict(title="Typical error (median %)", ticksuffix="%"))

    with st.expander("Full results tables"):
        if s1t is not None:
            st.markdown("**Opening-weekend models**")
            st.dataframe(s1t.sort_values("val_RMSE_log").style.format(precision=3), hide_index=True, width="stretch")
        ivt = read_report(paths, "stage1_intervals.csv")
        if ivt is not None:
            st.markdown(f"**{COV}% ranges on 2024**")
            st.dataframe(ivt.style.format(precision=2), hide_index=True, width="stretch")
        s2t = read_report(paths, "stage2_models.csv")
        if s2t is not None:
            st.markdown("**Tier classifiers**")
            st.dataframe(s2t.sort_values("val_macro_F1", ascending=False).style.format(precision=3), hide_index=True,
                         width="stretch")
        if genre is not None:
            st.markdown("**By genre**")
            st.dataframe(genre.style.format(precision=2), hide_index=True, width="stretch")
    with st.expander("Feature importance, SHAP and tier boundaries"):
        a, b = st.columns(2)
        with a:
            show_figure(paths, "stage1_importance.png")
            show_figure(paths, "stage2_importance.png")
        with b:
            show_figure(paths, "stage2_shap.png")
            show_figure(paths, "peak_theaters.png")


# ----------------------------------------------------------------------------- buzz page
def page_buzz():
    page_title("Buzz experiment")
    bt, head = read_report(paths, "buzz_experiment.csv"), read_report(paths, "buzz_headline.json")
    if bt is None or head is None:
        missing_report()
        return
    head.pop("_families", None)
    model = "lightgbm" if "lightgbm" in head else next(iter(head))
    h = head[model]
    row = bt[bt["model"] == model].set_index("feature_set")
    facts, full = row.loc["facts"], row.loc["all"]
    lo, hi = h["delta_RMSE_log_95CI"]
    a, b, c = st.columns(3)
    a.metric("Typical error with buzz added", f"{100 * (full['test_RMSE_log'] / facts['test_RMSE_log'] - 1):+.0f}%",
             f"{h['delta_RMSE_log']:+.2f} log RMSE", delta_color="inverse", border=True)
    b.metric("Forecasts within 2×", f"{full['test_within_2x_%']:.0f}%",
             f"{full['test_within_2x_%'] - facts['test_within_2x_%']:+.0f} pts vs facts only", border=True)
    c.metric("95% confidence interval", f"{lo:+.2f} to {hi:+.2f}", "excludes zero" if hi < 0 else "includes zero",
             delta_color="normal" if hi < 0 else "off", delta_arrow="off", border=True,
             help="Paired bootstrap over 2024 films for the change in log RMSE. Below zero throughout means buzz helps.")
    st.markdown(f"##### Error by signal set ({model_name(model)} and Ridge)")
    order = [f for f in FEATURE_SETS if f in set(bt["feature_set"]) and "critic" not in f]
    fig = go.Figure()
    for name, color in (("ridge", GREY), (model, TEAL)):
        q = bt[bt["model"] == name].set_index("feature_set").reindex(order)
        fig.add_trace(go.Bar(x=[FEATURE_SETS[f] for f in order], y=q["test_RMSE_log"], name=model_name(name),
                             marker_color=color, text=[f"{v:.2f}" for v in q["test_RMSE_log"]], textposition="outside",
                             hovertemplate="%{x}: %{y:.3f}<extra>" + model_name(name) + "</extra>"))
    chart(fig, 340, barmode="group", margin=dict(l=8, r=8, t=34, b=8),
          yaxis=dict(title="Error on 2024, lower is better", range=[0, bt["test_RMSE_log"].max() * 1.15]))
    with st.expander("Full results and critic-score comparison"):
        st.dataframe(bt[["feature_set", "model", "n_features", "cv_RMSE_log", "test_RMSE_log", "test_MdAPE_%",
                         "test_R2_log", "test_within_2x_%", "test_coverage_%", "test_median_width_ratio"]]
                     .style.format(precision=3), hide_index=True, width="stretch")
        s2b = read_report(paths, "buzz_stage2.csv")
        if s2b is not None and len(s2b):
            st.markdown("**Effect on the tier recommendation**")
            st.dataframe(s2b[["feature_set", "classifier", "accuracy", "macro_F1", "one_away_accuracy", "ECE"]]
                         .style.format(precision=3), hide_index=True)


# ----------------------------------------------------------------------------- causal page
def check_card(col, ok: bool, title: str, body: str):
    with col.container(border=True, height="stretch"):
        icon = ":green[:material/check_circle:]" if ok else ":orange[:material/warning:]"
        st.markdown(f"{icon} **{title}**")
        st.caption(body)


def page_causal():
    page_title("Effect of going wide")
    c = read_report(paths, "causal.json")
    if c is None:
        missing_report()
        return
    est = pd.DataFrame(c["estimates"])
    forest = est[est["estimator"].str.startswith("Causal forest")].iloc[0]
    aipw = est[est["estimator"].str.startswith("AIPW") & (est["estimand"] == "ATE")]
    naive = est[est["estimator"].str.startswith("Naive")]
    a, b, c3 = st.columns(3)
    a.metric("Estimated gain from going wide", f"{forest['pct_effect']:+.0f}%",
             f"95% CI {forest['pct_ci_low']:+.0f}% to {forest['pct_ci_high']:+.0f}%", delta_color="off", delta_arrow="off",
             border=True)
    if len(aipw):
        r = aipw.iloc[0]
        b.metric("Second method (AIPW)", f"{r['pct_effect']:+.0f}%",
                 f"95% CI {r['pct_ci_low']:+.0f}% to {r['pct_ci_high']:+.0f}%", delta_color="off", delta_arrow="off",
                 border=True)
    if len(naive):
        c3.metric("Simple wide vs standard gap", f"{naive.iloc[0]['pct_effect']:+,.0f}%", border=True,
                  help="No adjustment. Stronger films get wider releases, so this mostly reflects film strength.")

    st.markdown("##### Estimates by method")
    e = est.iloc[::-1]
    mult = 1 + e["pct_effect"] / 100
    fig = go.Figure(go.Scatter(
        x=mult, y=[f"{a} ({b})" if b != "-" else a for a, b in zip(e["estimator"], e["estimand"])], mode="markers",
        marker=dict(size=13, color=[GREY if s.startswith("Naive") else TEAL if s.startswith("Causal forest") else BLUE
                                    for s in e["estimator"]]),
        error_x=dict(type="data", symmetric=False, array=(e["pct_ci_high"] - e["pct_effect"]).fillna(0) / 100,
                     arrayminus=(e["pct_effect"] - e["pct_ci_low"]).fillna(0) / 100, thickness=3, width=6,
                     color="rgba(148,163,184,0.85)"),
        customdata=e["pct_effect"], hovertemplate="%{y}: %{customdata:+.0f}%<extra></extra>"))
    ticks = [1, 1.5, 2, 3, 5, 10, 15]
    chart(fig, 300, xaxis=dict(type="log", tickvals=ticks, range=[0, math.log10(mult.max() * 1.15)], ticktext=[f"{100 * (t - 1):+.0f}%" for t in ticks],
                               title="Change in total gross from going wide"), yaxis=dict(showgrid=False))

    st.markdown("##### Robustness checks")
    cols = st.columns(4)
    nc, pp, bs = c.get("negative_control"), c["permutation_placebo"], c["balance_summary"]
    if nc:
        check_card(cols[0], nc["ci"][0] <= 0 <= nc["ci"][1], "Fake-outcome test",
                   f"No 'effect' on attention from before the decision: {nc['ATE']:+.2f} "
                   f"(95% CI {nc['ci'][0]:+.2f} to {nc['ci'][1]:+.2f}).")
    p_text = f"p < {1 / pp['n']:.3f}" if pp["p_value"] == 0 else f"p = {pp['p_value']:.3f}"
    check_card(cols[1], pp["p_value"] < 0.05, "Shuffled-label test",
               f"Random 'wide' labels give about {pp['mean']:+.3f} over {pp['n']} shuffles, far from the real "
               f"estimate ({p_text}).")
    check_card(cols[2], True, "Hidden-bias test", c["rosenbaum_note"] + " (Rosenbaum bounds).")
    check_card(cols[3], bs["max_abs_smd_after"] < 0.1, "Like-for-like matching",
               f"Biggest gap between matched groups {bs['max_abs_smd_before']:.2f} → {bs['max_abs_smd_after']:.2f}; "
               f"{100 * bs['share_below_0.1_after']:.0f}% of factors below 0.1 (standardised difference).")

    def check_table(rows, label):
        out = [{label: r["definition"], "Films": r["n"], "Causal forest": f"{r['forest_ate_pct']:+.0f}%",
                "Forest 95% CI": f"{r['forest_ci_pct'][0]:+.0f}% to {r['forest_ci_pct'][1]:+.0f}%",
                "AIPW": f"{r['aipw_ate_pct']:+.0f}%",
                "AIPW 95% CI": f"{r['aipw_ci_pct'][0]:+.0f}% to {r['aipw_ci_pct'][1]:+.0f}%"} for r in rows]
        st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch")

    if c.get("treatment_definition_check"):
        st.markdown("##### Definition of wide")
        check_table(c["treatment_definition_check"], "Wide defined by")
    if c.get("confounder_check"):
        st.markdown("##### Late-buzz controls")
        check_table(c["confounder_check"], "Controls")

    st.markdown("##### Estimated gain by segment")
    a, b = st.columns(2, gap="large")
    dt_ = pd.DataFrame(c["cate_by_distributor_tier"])
    fig = go.Figure(go.Bar(x=dt_["distributor_tier"].str.replace("_", "-").str.title(), y=dt_["pct"], marker_color=BLUE,
                           text=[f"{v:+.0f}%" for v in dt_["pct"]], textposition="outside", customdata=dt_["size"],
                           hovertemplate="%{x}: %{y:+.0f}% (%{customdata} films)<extra></extra>"))
    with a:
        chart(fig, 280, yaxis=dict(title="Average estimated gain", ticksuffix="%", range=[0, dt_["pct"].max() * 1.25]),
              xaxis=dict(title="Distributor size"))
    q = pd.DataFrame(c["cate_by_propensity_quintile"])
    fig = go.Figure(go.Bar(x=q["strength_quintile"], y=q["pct"], marker_color=TEAL, text=[f"{v:+.0f}%" for v in q["pct"]],
                           textposition="outside", hovertemplate="%{x}: %{y:+.0f}%<extra></extra>"))
    with b:
        chart(fig, 280, yaxis=dict(title="Average estimated gain", ticksuffix="%", range=[0, q["pct"].max() * 1.25]),
              xaxis=dict(title="How likely the film was to go wide (Q1 least, Q5 most)"))

    st.markdown("##### Case studies from 2024")
    cols = st.columns(2)
    for i, cs in enumerate(c["case_studies"]):
        with cols[i % 2].container(border=True):
            st.markdown(f"**{cs['title']}**  \n:gray[{cs['label']}]")
            body = (f"{cs['distributor_tier'].replace('_', '-').capitalize()} distributor, released **{cs['actual_tier']}**. Estimated "
                    f"gain from going wide **{cs['est_effect_pct']:+.0f}%** (90% CI {cs['est_effect_90ci_pct'][0]:+.0f}% to "
                    f"{cs['est_effect_90ci_pct'][1]:+.0f}%).")
            if "recommended_tier" in cs:
                body += (f" ScreenSmart recommended **{cs['recommended_tier']}** ({cs['p_recommended']:.0%}); forecast "
                         f"{md_money(cs['forecast_low'])}–{md_money(cs['forecast_high'])}, actual "
                         f"{md_money(cs['actual_opening'])}.")
            st.markdown(body)
    with st.expander("Overlap, placebo, balance and Rosenbaum tables"):
        a, b = st.columns(2)
        with a:
            show_figure(paths, "propensity_overlap.png")
            show_figure(paths, "placebo.png")
        with b:
            show_figure(paths, "balance.png")
            st.dataframe(pd.DataFrame(c["rosenbaum"]).style.format({"p_upper": "{:.4f}"}), hide_index=True)
        st.dataframe(est[["estimator", "estimand", "pct_effect", "pct_ci_low", "pct_ci_high"]]
                     .rename(columns={"pct_effect": "effect %", "pct_ci_low": "95% CI low", "pct_ci_high": "95% CI high"})
                     .style.format(precision=1, na_rep="–"), hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- fairness page
def page_fairness():
    page_title("Fairness by distributor size")
    f = read_report(paths, "fairness.csv")
    if f is None:
        missing_report()
        return
    allrow = f[f["distributor_tier"] == "all"].iloc[0]
    g = f[f["distributor_tier"] != "all"].copy()
    g = g.set_index("distributor_tier").reindex([t for t in ("major", "mini_major", "independent")
                                                 if t in set(g["distributor_tier"])]).reset_index()
    g["label"] = g["distributor_tier"].str.replace("_", "-").str.title() + " (" + g["n"].astype(int).astype(str) + ")"
    panels = [("MdAPE_%", "Typical error (median %)", "%"),
              ("mean_signed_error_pct", "Average under/over-forecast", "%"),
              ("interval_coverage_%", f"{COV}% range hit rate", "%"),
              ("under_recommended_%", "Recommended a narrower tier", "%")]
    cols = st.columns(2, gap="large")
    for i, (col, title, suffix) in enumerate(panels):
        with cols[i % 2]:
            st.markdown(f"##### {title} · all films {allrow[col]:.0f}{suffix}")
            fig = go.Figure(go.Bar(x=g["label"], y=g[col], marker_color=BLUE,
                                   text=[f"{v:+.0f}{suffix}" if col.startswith("mean") else f"{v:.0f}{suffix}" for v in g[col]],
                                   textposition="outside", hovertemplate="%{x}: %{y:.1f}" + suffix + "<extra></extra>"))
            fig.add_hline(y=allrow[col], line=dict(color="rgba(148,163,184,0.9)", dash="dot", width=2))
            span = [min(0, g[col].min() * 1.3), max(0, g[col].max() * 1.3)]
            chart(fig, 260, yaxis=dict(ticksuffix=suffix, range=span), margin=dict(l=8, r=8, t=16, b=8))
    worst = g.sort_values("mean_signed_error_pct").iloc[0]
    st.warning(f"{worst['distributor_tier'].replace('_', '-').capitalize()} films: forecasts "
               f"{abs(worst['mean_signed_error_pct']):.0f}% low on average, {COV}% range hit rate "
               f"{worst['interval_coverage_%']:.0f}%.", icon=":material/balance:")
    with st.expander("Full table"):
        st.dataframe(f.style.format(precision=2), hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- data page
def page_data():
    page_title("Data · 2018–2023")
    d = fc.table[fc.table["split"] != "test"].copy()
    d["release_date"] = pd.to_datetime(d["release_date"])
    a, b, c, e = st.columns(4)
    a.metric("Films explored", f"{len(d):,}", border=True)
    b.metric("Median opening", money(d["opening_gross"].median()), border=True)
    c.metric("Biggest opening", money(d["opening_gross"].max()), border=True)
    e.metric("Share released wide", f"{(d['tier'] == 'wide').mean():.0%}", border=True)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### Films per year, by tier")
        ct = pd.crosstab(d["year"], d["tier"]).reindex(columns=list(TIERS), fill_value=0)
        fig = go.Figure([go.Bar(x=ct.index, y=ct[t], name=t.title(), marker_color=TIER_COLORS[t]) for t in TIERS])
        chart(fig, 300, barmode="stack", margin=dict(l=8, r=8, t=34, b=8), xaxis=dict(dtick=1))
    with right:
        st.markdown("##### Opening-weekend distribution")
        lg = np.log10(d["opening_gross"].clip(lower=1e3))
        ticks = money_ticks(10 ** lg.min(), 10 ** lg.max())
        fig = go.Figure(go.Histogram(x=lg, nbinsx=40, marker_color=BLUE, hovertemplate="%{y} films<extra></extra>"))
        chart(fig, 300, xaxis=dict(tickvals=np.log10(ticks), ticktext=[money(t) for t in ticks], title="Opening weekend (log scale)"),
              yaxis=dict(title="Films"))
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### Opening vs peak theaters")
        fig = go.Figure([go.Scatter(x=d.loc[d["tier"] == t, "peak_theaters"], y=d.loc[d["tier"] == t, "opening_gross"],
                                    mode="markers", name=t.title(), marker=dict(color=TIER_COLORS[t], size=6, opacity=0.75),
                                    customdata=d.loc[d["tier"] == t, "title"],
                                    hovertemplate="<b>%{customdata}</b><br>%{x:,} theaters · %{y:$,.0f}<extra></extra>")
                         for t in TIERS])
        for x in (config.TIER_LIMITED_MAX, config.TIER_WIDE_MIN):
            fig.add_vline(x=x, line=dict(color="rgba(128,128,128,0.6)", dash="dot"))
        ticks = money_ticks(d["opening_gross"].min(), d["opening_gross"].max())
        chart(fig, 340, margin=dict(l=8, r=8, t=34, b=8), xaxis=dict(title="Peak theaters"),
              yaxis=dict(type="log", tickvals=ticks, ticktext=[money(t) for t in ticks], title="Opening weekend"))
    with right:
        st.markdown("##### Median opening by release month")
        mo = d.groupby(d["release_date"].dt.month)["opening_gross"].agg(["median", "size"]).reindex(range(1, 13))
        fig = go.Figure(go.Bar(x=[dt.date(2000, i, 1).strftime("%b") for i in mo.index], y=mo["median"], marker_color=TEAL,
                               customdata=mo["size"], hovertemplate="%{x}: median %{y:$,.0f} (%{customdata} films)<extra></extra>"))
        chart(fig, 340, yaxis=dict(title="Median opening weekend", tickprefix="$", tickformat="~s"))
    st.markdown("##### Genres")
    gen = d.assign(genre=d["genres"].fillna("").str.split("|")).explode("genre")
    gen = gen[gen["genre"] != ""].groupby("genre")["opening_gross"].agg(["size", "median"]).sort_values("size")
    fig = go.Figure(go.Bar(y=gen.index, x=gen["size"], orientation="h", marker_color=BLUE, customdata=gen["median"],
                           hovertemplate="%{y}: %{x} films · median opening %{customdata:$,.0f}<extra></extra>"))
    chart(fig, 26 * len(gen) + 40, xaxis=dict(title="Films"), yaxis=dict(showgrid=False))
    with st.expander("Coverage, correlations and data dictionary"):
        a, b = st.columns(2)
        with a:
            show_figure(paths, "eda_coverage.png")
        with b:
            show_figure(paths, "eda_correlations.png")
        dd = read_report(paths, "data_dictionary.csv")
        if dd is not None:
            st.markdown(f"**Data dictionary** ({len(dd)} columns)")
            st.dataframe(dd, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- model card page
def page_card():
    page_title("Model card")
    card = read_report(paths, "model_card.md")
    if card is None:
        missing_report()
        return
    st.download_button("Download the model card", card, "screensmart_model_card.md", icon=":material/download:")
    with st.container(border=True):
        st.markdown(card)
    ex = read_report(paths, "exclusions.json")
    if ex:
        with st.expander("Data exclusions log"):
            st.json(ex)
    ar = read_report(paths, "anomaly_review.csv")
    if ar is not None:
        with st.expander(f"Anomaly review ({len(ar)} flagged films)"):
            st.dataframe(ar, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- navigation
pages = {
    "": [st.Page(safe(page_forecast), title="Forecast", icon=":material/movie:", default=True),
         st.Page(safe(page_compare), title="Compare", icon=":material/compare_arrows:", url_path="compare")],
    "Evidence": [
        st.Page(safe(page_performance), title="Accuracy", icon=":material/target:", url_path="accuracy"),
        st.Page(safe(page_buzz), title="Buzz", icon=":material/trending_up:", url_path="buzz"),
        st.Page(safe(page_causal), title="Going wide", icon=":material/open_in_full:", url_path="going-wide"),
        st.Page(safe(page_fairness), title="Fairness", icon=":material/balance:", url_path="fairness"),
        st.Page(safe(page_data), title="Data", icon=":material/database:", url_path="data"),
        st.Page(safe(page_card), title="Model card", icon=":material/description:", url_path="model-card")],
}
page = st.navigation(pages, position="top")
header()
page.run()
