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
from urllib.parse import quote
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from screensmart import config
from screensmart.config import Paths
from screensmart.deploy import bundle_is_newer, unpack_bundle
from screensmart.model_card import write_model_card
from screensmart.features import distributor_key
from screensmart.acquire.sources import tmdb_client, tmdb_details, trends_explore_url
from screensmart.autofill import autofill_film, search_films, upcoming_films
from screensmart.credits import CLOSING, CREDITS, TMDB_URL, TRENDS_LINE, TRENDS_URL
from screensmart.advice import (group_drivers, sig_money, size_confidence_chip, size_disagreement, slate_view,
                                stage_availability, tier_opening_ranges, weekend_gap_note)
from screensmart.predict import (Forecaster, fetch_tmdb, fetch_trends, fetch_wikipedia, fetch_youtube, find_trailer,
                                 redact, stage_for, trends_from_csv)

st.set_page_config(page_title="ScreenSmart", page_icon="🎬", layout="wide", initial_sidebar_state="collapsed")
config.load_env()

TIERS = ("limited", "standard", "wide")
TIER_COLORS = {"limited": "#A78BFA", "standard": "#F59E0B", "wide": "#E5383B"}
TIER_RANGE = {"limited": f"under {config.TIER_LIMITED_MAX:,} theaters",
              "standard": f"{config.TIER_LIMITED_MAX:,} to {config.TIER_WIDE_MIN - 1:,} theaters",
              "wide": f"{config.TIER_WIDE_MIN:,}+ theaters"}
GOLD, CREAM = "#F5C451", "#F3EDE2"
BLUE, TEAL, RED, AMBER, GREY = GOLD, "#34D399", "#F0544F", CREAM, "#A8A29E"  # chart roles: main, lift, drag, actual, muted
GRID = "rgba(243,237,226,0.08)"
COV = int(100 * config.INTERVAL_COVERAGE)
RATINGS = config.RATINGS
NEW = "__new__"
STAGE_LABELS = {"facts": ":material/event_upcoming: 5+ weeks before", "early": ":material/date_range: 1 to 4 weeks before",
                "final": ":material/today: Day before release"}
STAGE_PLAIN = {"facts": "5+ weeks before", "early": "1 to 4 weeks before", "final": "Day before release"}
STAGE_SHORT = {"facts": "5+ weeks before release", "early": "1 to 4 weeks before release",
               "final": "the day before release"}
STAGE_TEXT = {"facts": "Film facts only: buzz this far out isn't measured yet.",
              "early": "Uses film facts plus buzz from 8 to 5 weeks before release, the latest weeks that are "
                       "complete at this point.",
              "final": "Film facts plus buzz up to the day before release."}
POSTER = "https://image.tmdb.org/t/p/{size}{path}"
POSTERS = json.loads((Path(__file__).with_name("posters.json")).read_text()) \
    if Path(__file__).with_name("posters.json").exists() else {}
MODEL_NAMES = {"historical_lookup": "Lookup baseline", "ridge": "Ridge", "lasso": "Lasso", "random_forest": "Random forest",
               "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "Neural net (MLP)",
               "logistic": "Logistic regression", "svm": "SVM", "knn": "k-nearest neighbours"}
FEATURE_SETS = {"facts": "Film facts only", "facts+wikipedia": "+ Wikipedia", "facts+trends": "+ Google Trends",
                "facts+youtube": "+ YouTube", "facts+reddit": "+ Reddit", "all": "+ all buzz signals",
                "facts+critic": "+ critic scores", "all+critic": "+ all buzz + critic scores"}
# One plain line per model, shown on hover in "Models compared". The chosen model makes the forecasts; the rest
# are there for comparison.
MODEL_PLAIN = {"historical_lookup": "Averages the openings of similar past films. The starting point to beat.",
               "ridge": "A simpler straight-line model, used for comparison.",
               "lasso": "A simpler straight-line model that drops weak inputs, used for comparison.",
               "random_forest": "Many decision trees averaged together.",
               "lightgbm": "Decision trees built one after another, each fixing the last one's mistakes.",
               "xgboost": "Decision trees built one after another, like LightGBM.",
               "catboost": "Decision trees built one after another, like LightGBM.",
               "mlp": "A small neural network."}

# Lucide icons (ISC licence), drawn inline so they take the text colour.
ICON = {
    "clapper": '<path d="M20.2 6 3 11l-.9-2.4c-.3-1.1.3-2.2 1.3-2.5l13.5-4c1.1-.3 2.2.3 2.5 1.3Z"/><path d="m6.2 5.3 3.1 3.9"/>'
               '<path d="m12.4 3.4 3.1 4"/><path d="M3 11h18v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/>',
    "ticket": '<path d="M2 9a3 3 0 0 1 0 6v2a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-2a3 3 0 0 1 0-6V7a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z"/>'
              '<path d="M13 5v2"/><path d="M13 17v2"/><path d="M13 11v2"/>',
}


def icon(name: str, size: int = 18, color: str = CREAM) -> str:
    """An <img> with the icon as a data URI: st.html strips inline <svg>."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICON[name]}</svg>')
    return (f'<img class="ss-ico" src="data:image/svg+xml;utf8,{quote(svg)}" width="{size}" height="{size}" alt="">')


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&display=swap');
[data-testid="stApp"]{background:#0A0A0E}
[data-testid="stMainBlockContainer"]{padding-top:4.2rem}
h1,h2,h3,h4,h5,h6{letter-spacing:-.005em}
/* compact header */
.ss-top{display:flex;align-items:center;flex-wrap:wrap;gap:6px 18px;padding:2px 0 12px;
  border-bottom:1px solid rgba(243,237,226,.10)}
.ss-brand{font-family:'Bebas Neue',sans-serif;font-size:1.8rem;letter-spacing:.06em;display:flex;align-items:center;
  gap:10px;line-height:1}
.ss-logo{width:30px;height:30px;border-radius:7px;display:inline-grid;place-items:center;background:#C92A2E}
.ss-tag{font-size:.9rem;color:#C4C0B8}
.ss-hint{display:flex;gap:6px 16px;flex-wrap:wrap;list-style:none;margin:0 0 0 auto;padding:0;font-size:.8rem;color:#C4C0B8}
.ss-hint li{display:flex;align-items:center;gap:6px;margin:0}
.ss-hint b{width:20px;height:20px;border-radius:50%;display:inline-grid;place-items:center;font-size:.72rem;
  color:#0A0A0E;background:#F5C451}
.ss-h1{font-size:1.7rem;font-weight:700;line-height:1.2;margin-top:6px}
.ss-ico{display:inline-block;vertical-align:middle}
/* white text sits on the darker red (5.4:1); the brighter red stays for accents */
[data-testid="stBaseButton-primary"]{background:#C92A2E;border-color:#C92A2E;color:#FFFFFF}
[data-testid="stBaseButton-primary"]:hover{background:#B0242A;border-color:#B0242A;color:#FFFFFF}
[data-testid="stMultiSelect"] [data-tag]{background:#C92A2E;color:#FFFFFF}
/* red text on the selected segment's red tint needs a lighter red (6.6:1) */
[data-variant="segmented_control"][aria-checked="true"],
[data-variant="segmented_control"][aria-checked="true"] *{color:#FF6B6E}
/* 2024 examples */
.ss-rail-h{font-size:.8rem;font-weight:600;color:#C4C0B8;margin:0 0 -6px}
.ss-poster{position:relative;border-radius:6px;overflow:hidden;aspect-ratio:2/3;background:#17161D;max-width:96px;
  margin:0 auto;box-shadow:0 0 0 1px rgba(243,237,226,.10)}
.ss-poster:hover{box-shadow:0 0 0 2px rgba(245,196,81,.7)}
.ss-poster img{width:100%;height:100%;object-fit:cover;display:block}
.ss-poster.on{box-shadow:0 0 0 2px #F5C451}
.ss-badge{position:absolute;left:4px;top:4px;padding:1px 5px;border-radius:4px;font-size:.58rem;font-weight:700;
  letter-spacing:.06em;text-transform:uppercase;color:#0A0A0E}
.ss-noposter{display:grid;place-items:center;height:100%;padding:8px;text-align:center;color:#C4C0B8;background:#17161D}
.ss-noposter b{font-size:.8rem;font-weight:600;color:#F3EDE2}
.st-key-rail [data-testid="stColumn"]{min-width:0}
.st-key-rail button{min-height:0;padding:2px 0}
.st-key-rail button p{font-size:.72rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:96px}
@media (max-width:640px){.st-key-rail [data-testid="stHorizontalBlock"]{flex-wrap:nowrap;overflow-x:auto;padding-bottom:6px}
  .st-key-rail [data-testid="stColumn"]{min-width:84px!important;width:84px!important;flex:0 0 84px!important}}
/* result card */
.ss-card{display:grid;grid-template-columns:104px minmax(0,1fr);gap:18px;padding:18px;border-radius:12px;
  background:#17161D;border:1px solid rgba(243,237,226,.12);border-top:3px solid rgb(var(--tier-rgb))}
@media (max-width:1180px){.ss-card{grid-template-columns:1fr}.ss-card .ss-cposter{display:none}}
.ss-cposter img,.ss-cposter .ss-noposter{width:104px;aspect-ratio:2/3;object-fit:cover;border-radius:6px;display:block}
.ss-cmain{min-width:0}
.ss-chead{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:10px}
.ss-ctitle{font-size:1.2rem;font-weight:700;line-height:1.25;margin-top:2px}
.ss-tierbadge{flex:none;display:flex;flex-direction:column;align-items:flex-end;padding:6px 12px;border-radius:8px;
  background:rgb(var(--tier-rgb));color:#0A0A0E;line-height:1.2}
.ss-tierbadge b{font-size:1.05rem;font-weight:800;letter-spacing:.04em;text-transform:uppercase}
.ss-tierbadge span{font-size:.76rem;font-weight:600}
.ss-verdict{font-size:1rem;line-height:1.5;margin-bottom:12px}
.ss-eyebrow{font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;color:#C4C0B8;font-weight:600}
.ss-nums{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding-top:12px;border-top:1px solid rgba(243,237,226,.12)}
@media (max-width:560px){.ss-nums{grid-template-columns:1fr}}
.ss-sure{margin-top:10px}
.ss-big{font-size:1.75rem;font-weight:700;letter-spacing:-.01em;line-height:1.1;margin-top:4px;color:#F5C451}
.ss-sub{font-size:.86rem;color:#C4C0B8;margin-top:4px}
.ss-chip{display:inline-flex;align-items:center;padding:3px 10px;border-radius:999px;font-size:.76rem;font-weight:600;
  background:rgba(243,237,226,.10);margin:8px 6px 0 0}
.ss-high,.ss-ok{background:rgba(52,211,153,.2)} .ss-medium{background:rgba(245,158,11,.24)}
.ss-low,.ss-bad{background:rgba(240,84,79,.25)}
.ss-chip[title],.ss-sub[title]{cursor:help}
.ss-pbar{display:flex;height:8px;border-radius:999px;overflow:hidden;margin:14px 0 8px;background:rgba(243,237,226,.08)}
.ss-plegend{display:flex;gap:14px;flex-wrap:wrap;font-size:.8rem}
.ss-sw{width:10px;height:10px;border-radius:3px;display:inline-block;margin-right:6px}
.ss-early{margin-bottom:10px;padding:8px 12px;border-radius:8px;font-size:.84rem;line-height:1.45;
  background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.4)}
.ss-close{margin-top:8px;font-size:.84rem;font-weight:600;color:#F59E0B}
.ss-story{font-size:.9rem;line-height:1.6;margin-top:12px;padding-top:10px;border-top:1px solid rgba(243,237,226,.12)}
.ss-foot{margin-top:10px;font-size:.78rem;color:#C4C0B8}
.ss-record{margin-top:8px;font-size:.84rem;color:#C4C0B8}
.ss-auto{margin:4px 0 10px;padding:10px 14px;border-radius:10px;background:#17161D;border:1px solid rgba(243,237,226,.12);
  font-size:.84rem;line-height:1.45}
.ss-auto-h{font-weight:700;font-size:.88rem;margin-bottom:2px}
.ss-auto-check{margin-top:8px;color:#F5C451}
.ss-auto ul{margin:0;padding-left:18px;display:grid;gap:3px}
.ss-auto p{margin:6px 0 0;color:#C4C0B8;font-size:.78rem}
.ss-warn{margin:0 0 12px;padding:10px 12px;border-radius:8px;font-size:.88rem;line-height:1.45;
  background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.55)}
.ss-missing{margin-top:12px;padding:12px 16px;border-radius:12px;background:#17161D;border:1px solid rgba(245,158,11,.45)}
.ss-missing-h{font-weight:700;font-size:1rem}
.ss-missing p{margin:4px 0 6px;font-size:.86rem;color:#C4C0B8}
.ss-missing ul{margin:0;padding-left:18px;display:grid;gap:6px;font-size:.88rem;line-height:1.45}
/* tier scale */
.ss-scale{padding:14px 16px 12px;border-radius:12px;background:#17161D;border:1px solid rgba(243,237,226,.12)}
.ss-scale-track{position:relative;margin-top:26px}
.ss-scale-bar,.ss-scale-lab{display:grid;grid-template-columns:repeat(3,1fr);gap:3px}
.ss-seg{height:14px;background:rgba(var(--seg-rgb),.22)}
.ss-seg:first-child{border-radius:7px 0 0 7px}.ss-seg:last-child{border-radius:0 7px 7px 0}
.ss-seg.on{background:rgb(var(--seg-rgb))}
.ss-scale-lab{margin-top:8px;font-size:.8rem;line-height:1.35;color:#C4C0B8}
.ss-scale-lab b{display:flex;align-items:center;gap:6px;font-size:.86rem;color:#F3EDE2}
.ss-scale-lab .on b:after{content:"Recommended";font-size:.68rem;font-weight:700;padding:1px 6px;border-radius:4px;
  background:#F3EDE2;color:#0A0A0E}
.ss-pin{position:absolute;top:-24px;height:40px;transform:translateX(-50%);display:flex;flex-direction:column;
  align-items:center;gap:2px;font-size:.74rem;font-weight:700;color:#F3EDE2;white-space:nowrap}
.ss-pin i{flex:1;width:3px;border-radius:2px;background:#F3EDE2;box-shadow:0 0 0 1px rgba(10,10,14,.8)}
.ss-scale-cap{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px 14px;font-size:.8rem;color:#C4C0B8;
  margin-top:12px;padding-top:10px;border-top:1px solid rgba(243,237,226,.10)}
/* actual result, empty state */
.ss-actual{border-radius:12px;padding:12px 16px;border:1px solid rgba(245,196,81,.45);background:rgba(245,196,81,.06)}
.ss-actual-row{font-size:.98rem;margin-top:4px}
.ss-empty{border-radius:12px;padding:22px;border:1px dashed rgba(243,237,226,.25);background:rgba(243,237,226,.03)}
.ss-empty-title{font-size:1.3rem;font-weight:700;margin:4px 0 10px}
.ss-empty ul{list-style:none;padding:0;margin:0;display:grid;gap:8px;font-size:1rem}
.ss-done{color:#C4C0B8} .ss-todo{font-weight:600}
.ss-case{font-size:.9rem;line-height:1.55}
.ss-credit{margin-top:28px;padding-top:12px;border-top:1px solid rgba(243,237,226,.08);font-size:.74rem;color:#ADA9A2}
.ss-source{margin-top:-4px;font-size:.76rem;color:#C4C0B8}
.ss-source a,.ss-credits a{color:#F5C451}
.ss-credits ul{list-style:none;margin:0;padding:0;display:grid;gap:8px;font-size:.86rem;line-height:1.45}
.ss-credits li{display:grid;grid-template-columns:150px minmax(0,1fr);gap:4px 12px;align-items:baseline}
.ss-credits li b{display:flex;align-items:center;gap:8px}
@media (max-width:640px){.ss-credits li{grid-template-columns:1fr}}
.ss-tmdb img{height:12px;width:auto;display:block}
.ss-credits p{margin:12px 0 0;padding-top:10px;border-top:1px solid rgba(243,237,226,.10);font-size:.84rem;color:#C4C0B8}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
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
    """Loaded once per server and shared by every session."""
    return Forecaster(Paths(ds))


# Forecasts are cached per film and settings, so a rerun that changes nothing else (a tab, a toggle, a new
# session opening on the same film) reuses them. Each call returns its own copy, so callers may annotate it.
@st.cache_data(show_spinner=False, max_entries=256)
def forecast(ds: str, film: dict, overrides: dict, stage: str):
    return get_forecaster(ds).predict(film, overrides, stage)


@st.cache_data(show_spinner=False, max_entries=256)
def weekend_sweep(ds: str, film: dict, overrides: dict, stage: str, weeks: int) -> pd.DataFrame:
    return get_forecaster(ds).weekends(film, overrides, stage, weeks)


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
stale = "real" in datasets and not (Paths("real").models / "early.joblib").exists()  # unpacked before stages existed
@st.cache_resource(show_spinner=False)
def bundle_changed() -> bool:
    """Checked once per server: a redeploy restarts it, so the committed bundle can't change while it runs."""
    return bundle_is_newer()


if ("real" not in datasets or stale or bundle_changed()) and unpack_hosted_bundle():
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


STEPS = ("Pick a film", "Read the screen plan", "Add it to the weekend slate")


def header(steps: bool = False):
    hint = ('<ol class="ss-hint" aria-label="How it works">'
            + "".join(f"<li><b>{i}</b>{esc(t)}</li>" for i, t in enumerate(STEPS, 1)) + "</ol>") if steps else ""
    st.html(f'<header class="ss-top"><div class="ss-brand"><span class="ss-logo">{icon("clapper", 17, "#FFFFFF")}'
            f'</span>ScreenSmart</div><div class="ss-tag">Opening-weekend forecast and release-width recommendation '
            f'for US films</div>{hint}</header>')
    if paths.is_demo:
        st.warning("Demo data (synthetic films).", icon=":material/science:")


# ----------------------------------------------------------------------------- forecast page
def next_friday(d: dt.date) -> dt.date:
    return d + dt.timedelta(days=(4 - d.weekday()) % 7)


FIELDS = {
    "title": "", "release_date": next_friday(dt.date.today() + dt.timedelta(days=30)), "distributor": None,
    "genres": [], "rating": "PG-13", "runtime": 110, "english": True, "budget_m": None, "cast": "",
    "director": "", "collection": "(none)", "prev_open_m": None,
    "wiki_views_28d": None, "wiki_views_7d": None, "wiki_growth": None,
    "trends_peak": None, "trends_mean": None, "trends_slope": None,
    "yt_views": None, "yt_likes": None, "yt_comments": None, "yt_days_before": None,
    "reddit_posts": None, "reddit_comments": None, "reddit_sentiment": None,
    "early_wiki_views_28d": None, "early_wiki_views_7d": None, "early_wiki_growth": None,
    "early_trends_peak": None, "early_trends_mean": None, "early_trends_slope": None,
    "n_openings": None, "n_major": None, "n_same_genre": None, "poster": None, "stage": None, "tmdb_id": None,
}
SIGNALS = ["wiki_views_28d", "wiki_views_7d", "wiki_growth", "trends_peak", "trends_mean", "trends_slope",
           "yt_views", "yt_likes", "yt_comments", "yt_days_before", "reddit_posts", "reddit_comments",
           "reddit_sentiment"]
EARLY = ["early_wiki_views_28d", "early_wiki_views_7d", "early_wiki_growth", "early_trends_peak",
         "early_trends_mean", "early_trends_slope"]
NOTES = ("tmdb_note", "wiki_note", "yt_note", "trends_note")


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
    s["f_tmdb_id"] = r.get("tmdb_id") if pd.notna(r.get("tmdb_id")) else None
    s["f_prev_open_m"] = None
    for k in SIGNALS:
        s[f"f_{k}"] = _num(r.get(k))
    early = fc.early_signals.loc[film_id] if film_id in fc.early_signals.index else pd.Series(dtype=float)
    for k in EARLY:
        s[f"f_{k}"] = _num(early.get(k))
    s["f_stage"] = "final"
    for k in ("n_openings", "n_major", "n_same_genre"):
        s[f"f_{k}"] = None
    s["yt_url"] = ""
    for k in NOTES:
        s.pop(k, None)
    s["f_poster"] = POSTERS.get(film_id, {}).get("poster")
    s["example_actual"] = {"film_id": film_id, "opening": float(r["opening_gross"]), "tier": r["tier"],
                           "peak": int(r["peak_theaters"]), "title": r["title"]}


def on_pick():
    s = st.session_state
    s.pop("autofill_report", None)
    if s["pick"] != NEW:
        load_example(s["pick"])
        return
    for k, v in FIELDS.items():
        s[f"f_{k}"] = v
    s["f_stage"] = stage_for(s["f_release_date"])
    s["yt_url"] = ""
    for k in NOTES + ("example_actual",):
        s.pop(k, None)


def on_date():
    st.session_state["f_stage"] = stage_for(st.session_state["f_release_date"])


def pick_film(film_id: str):
    st.session_state["pick"] = film_id
    load_example(film_id)


def init_form():
    s = st.session_state
    for k, v in FIELDS.items():
        s.setdefault(f"f_{k}", v)
    s.setdefault("yt_url", "")
    if "pick" not in s:  # first visit: open on a well-known 2024 film so the page shows a real result
        ids = test_films()["film_id"].tolist()
        s["pick"] = "dune-part-two-2024" if "dune-part-two-2024" in ids else ids[0]
        load_example(s["pick"])


# ----------------------------------------------------------------------------- find a film (autofill)
# Every lookup is cached for a day to stay inside the free API limits. Failures are not cached, so a used-up
# YouTube quota or a Google Trends block is tried again next time.
DAY = "1d"


def _tmdb():
    key = os.environ.get("TMDB_API_KEY")
    return tmdb_client(key) if key else None


@st.cache_data(ttl=DAY, show_spinner=False, max_entries=500)
def tmdb_search(query: str, today: dt.date) -> list[dict]:
    http, auth = _tmdb()
    return search_films(query, http, auth, today)


@st.cache_data(ttl=DAY, show_spinner=False)
def tmdb_upcoming(today: dt.date) -> list[dict]:
    http, auth = _tmdb()
    return upcoming_films(http, auth, today)


@st.cache_data(ttl=DAY, show_spinner=False, max_entries=500)
def tmdb_film(tmdb_id: int) -> dict:
    http, auth = _tmdb()
    return tmdb_details(tmdb_id, 100.0, http, auth)


@st.cache_data(ttl=DAY, show_spinner=False, max_entries=500)
def wiki_lookup(title: str, release_date: dt.date, today: dt.date):
    return fetch_wikipedia(title, release_date, today=today)


@st.cache_data(ttl=DAY, show_spinner=False, max_entries=500)
def trailer_lookup(title: str, release_date: dt.date):
    return find_trailer(title, release_date)


@st.cache_data(ttl=DAY, show_spinner=False, max_entries=500)
def trends_lookup(title: str, release_date: dt.date, today: dt.date):
    return fetch_trends(title, release_date, today=today)


def run_autofill(tmdb_id: int):
    today = dt.date.today()
    return autofill_film(
        tmdb_film(int(tmdb_id)), known_distributors=fc.known_distributors(), franchise_choice=fc.franchise_choice,
        history=fc.history, stages=fc.stages(), today=today, stage_for=stage_for,
        wikipedia=lambda t, d: wiki_lookup(t, d.date(), today),
        trailer=lambda t, d: trailer_lookup(t, d.date()),
        trends=lambda t, d: trends_lookup(t, d.date(), today))


def request_autofill(tmdb_id):
    if tmdb_id is not None:
        st.session_state["autofill_req"] = int(tmdb_id)


def apply_autofill():
    """Put a finished autofill into the form. Runs before any form widget is drawn."""
    s = st.session_state
    a = s.pop("autofill_pending", None)
    if a is None:
        return
    for k, v in FIELDS.items():  # start clean, so nothing from the previous film is left behind
        s[f"f_{k}"] = v
    for k, v in a.fields.items():
        s[f"f_{k}"] = v
    s["yt_url"] = a.extra.get("yt_url", "")
    s["pick"] = NEW
    for k in NOTES + ("example_actual",):
        s.pop(k, None)
    s["autofill_report"] = {"title": a.fields.get("title", ""), "filled": a.filled, "check": a.check}


def when_label(f: dict) -> str:
    d = pd.to_datetime(f.get("release_date") or None, errors="coerce")
    if pd.isna(d):
        return "date not set"
    return f"opens {d:%a %d %b %Y}" if d.date() >= dt.date.today() else f"released {d:%d %b %Y}"


@st.fragment
def film_finder():
    """Type to search TMDb, or pick an upcoming US release; either fills the whole form."""
    s = st.session_state
    if not os.environ.get("TMDB_API_KEY"):
        st.caption("Find a film needs a TMDb API key in this app's secrets. Fill in the boxes below by hand.")
        return
    today = dt.date.today()
    st.caption("Search any film by title and click Use, or choose from the list of upcoming releases.")
    # Streamlit drops a widget's value (the key goes) when the user visits another page; a plain copy brings the
    # search back. A box the user cleared on purpose keeps its key, so it stays empty.
    if "find_q" not in s and s.get("find_q_kept"):
        s["find_q"] = s["find_q_kept"]
    q = st.text_input("Find a film", key="find_q", type="search", live="400ms",
                      placeholder="Type a title, then click Use",
                      help="Searches TMDb as you type; pressing Enter searches straight away and keeps your text. "
                           "Upcoming US releases are listed first. Click Use to fill in the details, the buzz and the "
                           "franchise, then see the forecast.")
    s["find_q_kept"] = q or ""  # follows what the user typed, so clearing the box on purpose still clears it
    if q and len(q.strip()) >= 2:
        try:
            hits = tmdb_search(q.strip(), today)
        except Exception as err:
            hits = []
            st.caption(f"TMDb search failed: {redact(err)[:120]}")
        if q.strip() and not hits:
            st.caption("No films found on TMDb.")
        for h in hits[:6]:
            a, b, c = st.columns([0.45, 3.2, 0.9], vertical_alignment="center", gap="small")
            url = poster_url(h["poster_path"], "w92")
            a.html(f'<img src="{url}" alt="" style="width:30px;border-radius:3px;display:block">' if url else "")
            b.markdown(f"**{h['title']}**" + (f" ({h['year']})" if h["year"] else "") + f"  \n:gray[{when_label(h)}]")
            c.button("Use", key=f"use_{h['tmdb_id']}", on_click=request_autofill, args=(h["tmdb_id"],),
                     width="stretch", help=f"Fill in {h['title']}")
    try:
        up = tmdb_upcoming(today)
    except Exception as err:
        up = []
        st.caption(f"TMDb's upcoming list failed: {redact(err)[:120]}")
    if up:
        names = {f["tmdb_id"]: f"{f['title']} · {when_label(f)}" for f in up}
        st.selectbox(f"Or choose from upcoming US releases (next 8 weeks, {len(up)} films)", list(names), index=None,
                     key="upcoming_pick", format_func=names.get, placeholder="Choose a film",
                     on_change=lambda: request_autofill(s.get("upcoming_pick")))
    req = s.pop("autofill_req", None)
    if req:
        with st.spinner("Filling in the film from TMDb, our data, Wikipedia, YouTube and Google Trends..."):
            try:
                s["autofill_pending"] = run_autofill(req)
            except Exception as err:
                st.error(f"Couldn't fill in that film: {redact(err)[:160]}", icon=":material/error:")
                return
        st.rerun(scope="app")


def autofill_report():
    r = st.session_state.get("autofill_report")
    if not r or r["title"] != st.session_state.get("f_title"):
        return
    filled = "".join(f"<li>{esc(x)}</li>" for x in r["filled"])
    check = "".join(f"<li>{esc(x)}</li>" for x in r["check"])
    st.html(f"""<section class="ss-auto" aria-label="What was filled in">
      <div class="ss-auto-h">Filled in automatically</div><ul>{filled}</ul>
      {f'<div class="ss-auto-h ss-auto-check">Please check</div><ul>{check}</ul>' if check else ''}
      <p>Every box below stays editable.</p></section>""")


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
    s["f_poster"] = t.get("poster_path") or None
    s["f_tmdb_id"] = t.get("tmdb_id")  # so the film never counts as an earlier part of its own series
    # Matched by TMDb collection id too, so a series TMDb renamed since the data was collected still links up.
    s["f_collection"] = fc.franchise_choice(t.get("collection"), t.get("collection_id"), t.get("tmdb_id"))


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
        s["wiki_note"] = "No matching Wikipedia article."
        return
    filled = []
    if w.get("early"):
        for k in EARLY[:3]:
            s[f"f_{k}"] = w["early"][k]
        filled.append("weeks 8 to 5")
    if w.get("final"):
        for k in ("wiki_views_28d", "wiki_views_7d", "wiki_growth"):
            s[f"f_{k}"] = w["final"][k]
        filled.append("the last 4 weeks")
    note = f"Found “{w['article']}”." + (f" Filled in {' and '.join(filled)}." if filled else "")
    if not w.get("early"):
        note += f" Weeks 8 to 5 are over on {w['early_on']:%d %b %Y}; fetch again then."
    elif not w.get("final"):
        note += f" The last 4 weeks are over on {w['final_on']:%d %b %Y}."
    s["wiki_note"] = note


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


def do_trends():
    """Read an uploaded Google Trends CSV into the Trends boxes, computed as in training."""
    s = st.session_state
    f = s.get("trends_file")
    if f is None:
        return
    try:
        t = trends_from_csv(f.getvalue().decode("utf-8-sig"), s["f_release_date"])
    except Exception as err:  # a wrong or edited file should never break the form
        s["trends_note"] = f"Couldn't read that file: {err}"
        return
    filled = []
    if t["early"]:
        for k in ("peak", "mean", "slope"):
            s[f"f_early_trends_{k}"] = round(t["early"][f"early_trends_{k}"], 2)
        filled.append("weeks 8 to 5")
    if t["final"]:
        for k in ("peak", "mean", "slope"):
            s[f"f_trends_{k}"] = round(t["final"][f"trends_{k}"], 2)
        filled.append("the last 8 weeks")
    term = re.sub(r":\s*\([^)]*\)\s*$", "", t["film_term"])  # "Dune movie: (United States)" -> "Dune movie"
    s["trends_note"] = (f"Read {len(t['weeks'])} weeks for “{term}”. "
                        + (f"Filled in {' and '.join(filled)}." if filled else
                           "Those weeks aren't over yet, so nothing was filled in."))


def trends_upload():
    """Link to Google Trends with the training query, and an upload for the CSV it downloads."""
    s = st.session_state
    title = (s.get("f_title") or "").strip()
    st.markdown("**Google Trends**", help="Weekly US search interest for the film, compared with the term "
                "“movie tickets” so films are on one scale. ScreenSmart turns the file into the same numbers "
                "it was trained on.")
    a, b = st.columns([1, 1.6], vertical_alignment="bottom")
    a.link_button("Open Google Trends", trends_explore_url(title or "film", s["f_release_date"]),
                  icon=":material/open_in_new:", width="stretch", disabled=not title,
                  help="Opens “<title> movie” against “movie tickets”, United States, from 56 days to 1 day "
                       "before release.")
    b.file_uploader("Upload the CSV from Google Trends", type="csv", key="trends_file", on_change=do_trends,
                    help="On Google Trends, use the download button on “Interest over time”.")
    st.html(f'<div class="ss-source">{trends_source()}</div>')
    note("trends_note")


def note(key: str):
    if st.session_state.get(key):
        st.caption(st.session_state[key])


REQUIRED = (("f_title", "Title"), ("f_release_date", "Release date"), ("f_distributor", "Distributor"),
            ("f_genres", "Genre"))


def missing_fields() -> list[str]:
    return [name for key, name in REQUIRED if not st.session_state.get(key)]


def film_form():
    s = st.session_state
    tmdb_key, yt_key = bool(os.environ.get("TMDB_API_KEY")), bool(os.environ.get("YOUTUBE_API_KEY"))
    with st.container(border=True):
        st.markdown("#### 1 · The film")
        film_finder()
        autofill_report()
        if s.get("f_stage") not in fc.stages():
            auto = stage_for(s["f_release_date"])
            s["f_stage"] = auto if auto in fc.stages() else "final"
        st.segmented_control("When is this forecast made?", fc.stages(), key="f_stage", required=True, width="stretch",
                             format_func=STAGE_LABELS.get,
                             help="Each point uses a model trained only on what is known by then. The release date "
                                  "sets it; a 2024 film can be replayed at any point.")
        stage = s["f_stage"]
        st.caption(STAGE_TEXT[stage] + stage_wait(stage))
        used = used_sources()
        final_keys = tuple(k for src, k in (("wikipedia", "wiki_views_28d"), ("youtube", "yt_views"),
                                            ("trends", "trends_peak"), ("reddit", "reddit_posts")) if src in used)
        keys = {"facts": (), "early": ("early_wiki_views_28d", "early_trends_peak"), "final": final_keys}[stage]
        filled = sum(s.get(f"f_{k}") is not None for k in keys)
        basics, buzz, comp = st.tabs([":material/movie: Film",
                                      ":material/campaign: Buzz" + (f" · {filled}/{len(keys)}" if keys else ""),
                                      ":material/event: Same weekend"])
        with basics:
            a, b = st.columns([3, 1.4], vertical_alignment="bottom")
            a.text_input("Title *", key="f_title", placeholder="e.g. Dune: Part Two")
            b.button("Fill from TMDb", on_click=do_tmdb, icon=":material/travel_explore:", width="stretch",
                     disabled=not (tmdb_key and s.get("f_title")),
                     help="Fills genre, rating, runtime, budget, cast and franchise." if tmdb_key
                     else "Needs a TMDb API key in this app's secrets.")
            note("tmdb_note")
            a, b = st.columns(2)
            a.date_input("Release date *", key="f_release_date", on_change=on_date)
            b.selectbox("Distributor *", fc.known_distributors(), key="f_distributor", index=None,
                        placeholder="Choose or type...", accept_new_options=True)
            st.multiselect("Genres *", config.GENRES, key="f_genres", placeholder="Pick one or more")
            with st.expander("More details: rating, runtime, budget, cast and franchise"):
                st.caption("Optional. Find a film fills these in, and a blank box gets a typical value.")
                a, b, c = st.columns(3)
                a.selectbox("Rating", RATINGS, key="f_rating")
                b.number_input("Runtime (min)", 40, 240, key="f_runtime")
                c.number_input("Budget ($M)", 0.0, 500.0, key="f_budget_m", step=1.0, help="Leave blank if unknown.")
                st.toggle("English-language film", key="f_english")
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
            if stage == "facts":
                st.caption("Buzz joins the forecast once weeks 8 to 5 before release are over. Until then the "
                           "forecast rests on the film facts, and its range is wider.")
            elif stage == "early":
                early_buzz()
            else:
                final_buzz(yt_key, used)
        with comp:
            future = pd.Timestamp(s["f_release_date"]) > fc.calendar_end
            if future:
                st.caption(f"The release calendar ends {fc.calendar_end:%b %Y}. Blank boxes count as a typical "
                           "weekend; type in the films you know are opening.")
            a, b, c = st.columns(3)
            blank = ("Leave blank for a typical weekend." if future else "Leave blank to use the release calendar.")
            a.number_input("Films opening", 0, 40, key="f_n_openings", help=blank)
            b.number_input("Major-studio openings", 0, 20, key="f_n_major", help=blank)
            c.number_input("Same-genre openings", 0, 20, key="f_n_same_genre", help=blank)


def stage_wait(stage: str) -> str:
    """For a film still to come: when the chosen stage's buzz will be complete, or, when it already is, when the
    later forecasts become available."""
    s = st.session_state
    if s.get("example_actual") and s["example_actual"]["title"] == s["f_title"]:
        return ""
    rd, today = pd.Timestamp(s["f_release_date"]), pd.Timestamp.today().normalize()
    ready = {"early": rd - pd.Timedelta(days=28), "final": rd - pd.Timedelta(days=1)}.get(stage)
    if ready is not None and ready > today:
        return f" That buzz is complete on {ready:%d %b %Y}; until then its boxes stay blank."
    later = stage_availability(stage, rd, today)
    return f" {later}" if later else ""


def early_buzz():
    a, b = st.columns([2, 1], vertical_alignment="bottom")
    a.markdown("**Wikipedia page views**")
    b.button("Fetch live", on_click=do_wiki, icon=":material/bolt:", width="stretch",
             disabled=not st.session_state.get("f_title"), help="Looks up the film's Wikipedia article. No key needed.")
    note("wiki_note")
    a, b = st.columns(2)
    a.number_input("Views, weeks 8 to 5 before", 0.0, key="f_early_wiki_views_28d", step=1000.0)
    b.number_input("Views, week 5 before", 0.0, key="f_early_wiki_views_7d", step=100.0)
    trends_upload()
    if "youtube" in used_sources():
        st.caption("Trailer counts join in the day-before forecast.")
    with st.expander("Advanced"):
        a, b = st.columns(2)
        a.number_input("Wikipedia growth", -5.0, 5.0, key="f_early_wiki_growth", step=0.05,
                       help="Week 5 against weeks 8 to 6 (log ratio). Fetch live fills it.")
        st.caption("Google Trends, weeks 8 to 5 before. The upload fills these in.")
        a, b, c = st.columns(3)
        a.number_input("Peak interest", 0.0, 1000.0, key="f_early_trends_peak",
                       help="Weekly search interest scaled by the “movie tickets” anchor (anchor average = 50).")
        b.number_input("Average interest", 0.0, 1000.0, key="f_early_trends_mean")
        c.number_input("Slope", -100.0, 100.0, key="f_early_trends_slope", help="Above 0 means interest is rising.")


def used_sources() -> set[str]:
    """Buzz sources the trained model covers well enough to use (from the build's coverage check)."""
    cov = (read_report(paths, "exclusions.json") or {}).get("source_coverage", {})
    return {k for k, v in cov.items() if v and v.get("used")}


def final_buzz(yt_key: bool, used: set[str]):
    s = st.session_state
    a, b = st.columns([2, 1], vertical_alignment="bottom")
    a.markdown("**Wikipedia page views**")
    b.button("Fetch live", on_click=do_wiki, icon=":material/bolt:", width="stretch",
             disabled=not s.get("f_title"), help="Looks up the film's Wikipedia article. No key needed.")
    note("wiki_note")
    a, b = st.columns(2)
    a.number_input("Views, last 4 weeks", 0.0, key="f_wiki_views_28d", step=1000.0)
    b.number_input("Views, last week", 0.0, key="f_wiki_views_7d", step=100.0)
    trends_upload()
    if "youtube" in used:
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
    if "reddit" in used:
        st.markdown("**Reddit**")
        a, b = st.columns(2)
        a.number_input("Posts, last 4 weeks", 0.0, key="f_reddit_posts")
        b.number_input("Comments, last 4 weeks", 0.0, key="f_reddit_comments", step=10.0)
    notes = (["YouTube trailer counts aren't part of this forecast yet."] if "youtube" not in used else []) \
        + (["Reddit wasn't collected."] if "reddit" not in used else [])
    if notes:
        st.caption(" ".join(notes))
    with st.expander("Advanced"):
        a, b = st.columns(2)
        a.number_input("Wikipedia growth", -5.0, 5.0, key="f_wiki_growth", step=0.05,
                       help="Last week against the weeks before (log ratio). Fetch live fills it.")
        st.caption("Google Trends, the 8 weeks before release. The upload fills these in.")
        a, b, c = st.columns(3)
        a.number_input("Peak interest", 0.0, 1000.0, key="f_trends_peak",
                       help="Weekly search interest scaled by the “movie tickets” anchor (anchor average = 50).")
        b.number_input("Average interest", 0.0, 1000.0, key="f_trends_mean")
        c.number_input("4-week slope", -100.0, 100.0, key="f_trends_slope", help="Above 0 means interest is rising.")
        a, b = st.columns(2)
        if "youtube" in used:
            a.number_input("Days from trailer to release", 0.0, 2000.0, key="f_yt_days_before",
                           help="Fetch counts fills it.")
        if "reddit" in used:
            b.number_input("Reddit sentiment", -1.0, 1.0, key="f_reddit_sentiment", step=0.05,
                           help="−1 very negative, 0 neutral, 1 very positive.")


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
        "tmdb_id": s.get("f_tmdb_id"),
        **{k: (np.nan if s[f"f_{k}"] is None else s[f"f_{k}"]) for k in SIGNALS + EARLY},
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
    """One explanation line per input field (advice.group_drivers), set by explain()."""
    return getattr(r, "grouped", r.drivers)


def explain(r, film):
    """Attach the grouped explanation and the Missing details to a forecast."""
    s = st.session_state
    typed = {k for k, on in (("budget", bool(s.get("f_budget_m"))),
                             ("star", bool(s.get("f_cast", "").strip() or s.get("f_director", "").strip()))) if on}
    r.grouped, r.missing = group_drivers(r.drivers, r.imputed, is_franchise=bool(film.get("collection")), typed=typed)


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
    out = []
    for sign, word in ((1, "Pushed the forecast up"), (-1, "Pushed it down")):
        top = d[np.sign(d["contribution_log"]) == sign].head(2) if len(d) else d
        if len(top):  # just the names here; the sizes are under "Why this forecast"
            items = ", ".join(esc(nice_label(f, lab)) for f, lab in zip(top["feature"], top["label"]))
            out.append(f"<b>{word}:</b> {items}")
    return "<br>".join(out)


def runner_up(r) -> tuple[str, float]:
    t, p = sorted(r.proba.items(), key=lambda kv: -kv[1])[1]
    return t, float(p)


def poster_url(path: str | None, size: str = "w342") -> str | None:
    return POSTER.format(size=size, path=path) if path else None


def poster_html(path: str | None, title: str, tier: str | None = None, on: bool = False) -> str:
    img = (f'<img src="{poster_url(path)}" alt="{esc(title)} poster" loading="lazy">' if path else
           f'<div class="ss-noposter"><div>{icon("clapper", 30)}<br><b>{esc(title)}</b></div></div>')
    badge = (f'<span class="ss-badge" style="background:{TIER_COLORS[tier]}">{tier}</span>' if tier else "")
    return f'<div class="ss-poster{" on" if on else ""}">{img}{badge}</div>'


def hero(r, film, warning: str | None):
    p = r.proba
    segs = "".join(f'<div style="width:{100 * p[t]:.1f}%;background:{TIER_COLORS[t]}"></div>' for t in TIERS)
    legend = "".join(f'<span><i class="ss-sw" style="background:{TIER_COLORS[t]}"></i>{t.title()} '
                     f'<b>{p[t]:.0%}</b></span>' for t in TIERS)
    t2, p2 = runner_up(r)
    close = (f'<div class="ss-close">Close call: {t2} is {p2:.0%} likely.</div>' if p2 >= 0.25 else "")
    drivers = story(r)
    hit = r.test.get("coverage_%", m["stage1"]["interval"]["coverage_%"])
    days_out = (film["release_date"].normalize() - pd.Timestamp.today().normalize()).days
    upcoming = "film_id" not in film and days_out > 1
    record = (f'On 2024 films, forecasts made {STAGE_SHORT[r.stage]} had the real opening inside the range '
              f'{hit:.0f}% of the time. The best guess was between half and double it '
              f'{r.test["within_2x_%"]:.0f}% of the time.' if "within_2x_%" in r.test else "")
    early = (f'<div class="ss-early"><b>{days_out} days to release.</b> The range narrows as release nears.</div>'
             if upcoming and r.stage != "final" else "")
    warn = (f'<div class="ss-warn" role="note"><b>Check this recommendation.</b> {esc(warning)}</div>'
            if warning else "")
    conf_text, conf_tip = size_confidence_chip(p[r.tier], r.tier, r.point, tier_ranges(ds), r.confidence)
    path = st.session_state.get("f_poster")
    art = (f'<img src="{poster_url(path)}" alt="{esc(film["title"])} poster">' if path else
           f'<div class="ss-noposter"><div>{icon("clapper", 28)}</div></div>')
    st.html(f"""<section class="ss-card" style="--tier-rgb:{rgb(TIER_COLORS[r.tier])}" aria-label="Screen plan">
      <div class="ss-cposter">{art}</div>
      <div class="ss-cmain">
        <div class="ss-chead"><div><div class="ss-eyebrow">2 · Screen plan · {film['release_date']:%d %b %Y}</div>
            <div class="ss-ctitle">{esc(film['title'])}</div></div>
          <div class="ss-tierbadge" title="Recommended release width"><b>{r.tier}</b><span>{TIER_RANGE[r.tier]}</span></div></div>
        {early}<div class="ss-verdict">Plan a <b>{r.tier}</b> release: {TIER_RANGE[r.tier]} at peak.
          Likely opening: <b>{sig_money(r.low)} to {sig_money(r.high)}</b>. Best guess: <b>{sig_money(r.point)}</b>.</div>
        {warn}
        <div class="ss-nums">
          <div><div class="ss-eyebrow" title="On 2024 films, ranges built this way held the real opening {hit:.0f}% of the time."
              >Likely opening range</div>
            <div class="ss-big">{sig_money(r.low)} to {sig_money(r.high)}</div></div>
          <div><div class="ss-eyebrow" title="The middle of the range: the single most likely figure.">Best guess</div>
            <div class="ss-big">{sig_money(r.point)}</div></div>
        </div>
        <div class="ss-record">{record}</div>
        <div class="ss-sure">
          <div><div class="ss-eyebrow" title="How sure the size recommendation is. It is not about the money forecast:
              for that, read the likely opening range above.">How sure about the size</div>
            <span class="ss-chip" title="Chance this tier is the right one, from the tier model.">{p[r.tier]:.0%} chance {r.tier} is right</span><span
              class="ss-chip ss-{r.confidence.lower()}" title="{esc(conf_tip)}">{conf_text}</span>{close}</div>
        </div>
        <div class="ss-pbar">{segs}</div><div class="ss-plegend">{legend}</div>
        {f'<div class="ss-story">{drivers}</div>' if drivers else ''}
        <div class="ss-foot">Advisory: the booking decision stays with you.</div>
      </div>
    </section>""")


def missing_box(r):
    """The blank fields and what each did to this forecast."""
    if not r.missing:
        return
    items = "".join(f"<li>{esc(x['text'])}</li>" for x in r.missing)
    st.html(f"""<section class="ss-missing" aria-label="Missing details"><div class="ss-missing-h">Missing details</div>
      <p>These were left blank, so the model filled in a typical value. Each one changed this forecast:</p>
      <ul>{items}</ul></section>""")


@st.cache_data(show_spinner=False)
def tier_ranges(ds: str) -> dict:
    """Usual opening weekend per tier, 2018 to 2023 films (10th to 90th percentile)."""
    return tier_opening_ranges(fc.table)


@st.cache_data(show_spinner=False)
def tier_peaks(ds: str) -> dict:
    t = fc.table[fc.table["split"] != "test"]
    return t.groupby("tier")["peak_theaters"].median().round(-2).astype(int).to_dict()


SCALE_MAX = 4500  # right end of the wide segment on the tier scale, in theaters


def scale_pos(theaters: float) -> float:
    """Where a theater count sits on the tier scale, in percent: each tier takes an equal third."""
    lo, hi = config.TIER_LIMITED_MAX, config.TIER_WIDE_MIN
    for i, (a, b) in enumerate(((0, lo), (lo, hi), (hi, SCALE_MAX))):
        if theaters < b or i == 2:
            return 100 * (i + min(max((theaters - a) / (b - a), 0), 1)) / 3


def tier_scale(r):
    """The three tiers on one bar, the recommended one filled, with a marker at a typical peak for it."""
    peak = tier_peaks(ds).get(r.tier, config.TIER_WIDE_MIN)
    segs = "".join(f'<div class="ss-seg{" on" if t == r.tier else ""}" style="--seg-rgb:{rgb(TIER_COLORS[t])}"></div>'
                   for t in TIERS)
    labels = "".join(f'<div class="{"on" if t == r.tier else ""}"><b>{t.title()}</b>{TIER_RANGE[t]}</div>' for t in TIERS)
    st.html(f"""<div class="ss-scale" role="img" aria-label="Recommended {r.tier} release: {TIER_RANGE[r.tier]}.
        A typical {r.tier} release peaks at {peak:,} theaters.">
      <div class="ss-scale-track"><div class="ss-scale-bar">{segs}</div>
        <span class="ss-pin" style="left:{scale_pos(peak):.1f}%">{peak:,}<i></i></span></div>
      <div class="ss-scale-lab">{labels}</div>
      <div class="ss-scale-cap"><span>Marker: a typical {r.tier} release peaks at <b>{peak:,}</b> theaters</span>
        <span>Each tier takes a third of the bar, so it is not to scale.</span></div></div>""")


def empty_state(missing: list[str]):
    items = "".join(f'<li class="{"ss-todo" if name in missing else "ss-done"}">'
                    f'{"○" if name in missing else "✓"} {name}</li>' for _, name in REQUIRED)
    st.html(f"""<div class="ss-empty"><div class="ss-eyebrow">2 · Screen plan</div>
      <div class="ss-empty-title">Needed for a forecast</div><ul>{items}</ul></div>""")


def poster_rail(n: int = 8):
    t = test_films()
    t = t[[bool(POSTERS.get(f, {}).get("poster")) for f in t["film_id"]]]  # examples always show a poster
    wide = t[t["tier"] == "wide"]
    wide = pd.concat([wide[wide["film_id"] == "dune-part-two-2024"], wide[wide["film_id"] != "dune-part-two-2024"]])
    picks = pd.concat([wide.head(4), t[t["tier"] == "standard"].head(2), t[t["tier"] == "limited"].head(2)])
    st.html('<div class="ss-rail-h"><b>Test it on real 2024 films.</b> The models never saw these, so each forecast '
            'sits next to what really happened. To plan an upcoming film, use Find a film below.</div>')
    cols = st.container(key="rail").columns(n, gap="small")
    for col, row in zip(cols, picks.head(n).itertuples()):
        with col:
            st.html(poster_html(POSTERS[row.film_id]["poster"], row.title, row.tier,
                                on=st.session_state.get("pick") == row.film_id))
            st.button(row.title, key=f"rail_{row.film_id}", on_click=pick_film, args=(row.film_id,),
                      width="stretch", type="tertiary", help=f"{row.title} (opened {row.tier})")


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
    fig.add_trace(go.Scatter(x=[r.low, r.high], y=[0, 0], mode="lines", line=dict(width=24, color="rgba(245,196,81,0.22)"),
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
                             marker=dict(size=20, symbol="diamond", color=GOLD, line=dict(width=2, color="#0A0A0E")),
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


def move_release(d: dt.date):
    st.session_state["f_release_date"] = d


def best_weekend(film, overrides, r, ex):
    st.caption("The same film opening on other weeks around its date, with each weekend's season, holidays and "
               "competing releases. Studios save the biggest dates for their biggest films, so read a gap between "
               "weekends as a guide, not a promise.")
    span = st.segmented_control("Weeks either side", [2, 4, 6, 8], default=4, required=True, key="wk_span",
                                format_func=lambda w: f"±{w} weeks")
    w = weekend_sweep(ds, film, overrides, r.stage, span)
    now = w[w["shift_weeks"] == 0].iloc[0]
    best = w.loc[w["point"].idxmax()]
    label = [f"{d.day}<br>{d:%b}" for d in w["release_date"]]
    fig = go.Figure()
    for tier in TIERS:
        q = w[w["tier"] == tier]
        if not len(q):
            continue
        fig.add_trace(go.Scatter(
            x=[label[i] for i in q.index], y=q["point"], mode="markers", name=tier.title(),
            marker=dict(size=[22 if i == best.name else 15 for i in q.index], symbol="diamond", color=TIER_COLORS[tier],
                        line=dict(width=[3 if i == now.name else 1 for i in q.index],
                                  color=[GOLD if i == now.name else "rgba(255,255,255,.6)" for i in q.index])),
            error_y=dict(type="data", symmetric=False, array=q["high"] - q["point"], arrayminus=q["point"] - q["low"],
                         thickness=4, width=0, color=f"rgba({rgb(TIER_COLORS[tier])},0.22)"),
            customdata=list(zip(q["low"].map(money), q["high"].map(money), q["p_tier"],
                                [f"{a:.0f} ({b:.0f} major)" if pd.notna(a) else "not in the calendar"
                                 for a, b in zip(q["n_openings_same_weekend"], q["n_major_openings_same_weekend"])],
                                q["point"].map(money),
                                q["holiday"].replace("", "No holiday"), q["release_date"].dt.strftime("%a %d %b %Y"))),
            hovertemplate="<b>%{customdata[6]}</b><br>Forecast %{customdata[4]}<br>" + f"{COV}% range " + "%{customdata[0]} – %{customdata[1]}"
                          f"<br>{tier} · " + "%{customdata[2]:.0%}<br>Other films opening: %{customdata[3]}"
                          "<br>%{customdata[5]}<extra></extra>"))
    fig.add_annotation(x=label[now.name], y=math.log10(now["point"]), text="Your date", showarrow=True, arrowhead=0,
                       ay=-34, font=dict(color=GOLD, size=12), arrowcolor=GOLD)
    if best.name != now.name:
        fig.add_annotation(x=label[best.name], y=math.log10(best["point"]), text="Best", showarrow=True, arrowhead=0,
                           ay=-34, font=dict(color=CREAM, size=12), arrowcolor=CREAM)
    for i, h in w["holiday"].items():
        if h:
            fig.add_annotation(x=label[i], y=1.0, yref="paper", yanchor="bottom", text=h.replace(" Day", ""),
                               showarrow=False, font=dict(size=10, color=GREY), textangle=-30)
    ticks = money_ticks(w["low"].min(), w["high"].max())
    chart(fig, 360, margin=dict(l=8, r=8, t=70, b=8), showlegend=False,
          xaxis=dict(showgrid=False, tickangle=0, tickfont=dict(size=11 if len(w) <= 9 else 9)),
          yaxis=dict(type="log", tickvals=ticks, ticktext=[money(t) for t in ticks], title="Opening weekend"))
    if (w["release_date"] > fc.calendar_end).any():
        st.caption(f"The release calendar ends {fc.calendar_end:%b %Y}, so later weekends count as typical for "
                   "competition; season and holidays still apply.")
    if best.name == now.name:
        st.success(f"{now['release_date']:%d %b %Y} is the strongest weekend in this window.", icon=":material/star:")
        return
    gain = best["point"] / now["point"] - 1
    msg = (f"Opening **{best['release_date']:%a %d %b %Y}** instead: about **{money(best['point'])}** "
           f"({gain:+.0%}), {best['tier']} release.")
    gap = weekend_gap_note(best["point"], now["point"])
    if ex:  # a replay: the real date is history, so only show the comparison
        st.info(msg, icon=":material/event_available:")
    else:
        a, b = st.columns([2.2, 1], vertical_alignment="center")
        a.markdown(msg)
        b.button(f"Move to {best['release_date']:%d %b}", on_click=move_release, args=(best["release_date"].date(),),
                 icon=":material/event_available:", width="stretch")
    if gap:
        st.caption(gap)


def driver_chart(r, k: int = 8):
    d = key_drivers(r).head(k)
    other = math.log(r.point) - r.base_value - d["contribution_log"].sum()
    names = [nice_label(f, lab) for f, lab in zip(d["feature"], d["label"])]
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
    return {"Poster": poster_url(st.session_state.get("f_poster"), "w92"), "Film": film["title"],
            "Release date": film["release_date"].date(), "Distributor": film["distributor"],
            "Forecast made": STAGE_PLAIN[r.stage], "Tier": r.tier, "Probability": float(r.proba[r.tier]),
            "Confidence": r.confidence,
            "Forecast": float(r.point), "Low": float(r.low), "High": float(r.high)}


def add_to_slate(row: dict):
    slate = st.session_state.setdefault("slate", [])
    slate[:] = [x for x in slate if x["Film"] != row["Film"]] + [row]
    st.toast(f"{row['Film']} added to the weekend slate.", icon=":material/confirmation_number:")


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
    record = (f"On 2024 films, the best guess for forecasts made {STAGE_SHORT[r.stage]} was between half and "
              f"double the real opening {r.test['within_2x_%']:.0f}% of the time." if "within_2x_%" in r.test else "")
    check = size_disagreement(r.point, r.tier, tier_ranges(ds), t2, p2)
    conf_text = size_confidence_chip(r.proba[r.tier], r.tier, r.point, tier_ranges(ds), r.confidence)[0]
    warning = f"<p><b>Check this recommendation.</b> {esc(check)}</p>" if check else ""
    missing = ("<h3>Missing details</h3><ul>" + "".join(f"<li>{esc(x['text'])}</li>" for x in r.missing) + "</ul>"
               if getattr(r, "missing", None) else "")
    url = poster_url(st.session_state.get("f_poster"), "w185")
    poster = f'<img src="{url}" alt="" style="width:120px;border-radius:8px;float:right;margin:0 0 12px 16px">' if url else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>ScreenSmart · {esc(film['title'])}</title>
<style>body{{font-family:Inter,Arial,sans-serif;max-width:760px;margin:32px auto;padding:0 16px;color:#16141A}}
h1{{margin:0 0 4px;letter-spacing:.02em}}table{{border-collapse:collapse;width:100%;margin:8px 0 20px}}
td,th{{border-bottom:1px solid #E2DDD3;padding:6px 8px;text-align:left}}.k{{color:#5B5560}}
.box{{border:2px dashed #C9C1B3;border-radius:14px;padding:14px 18px;margin:16px 0;background:#FBF8F2}}
.tier{{display:inline-block;padding:2px 10px;border-radius:6px;background:{TIER_COLORS[r.tier]};color:#fff;font-weight:700}}</style>
</head><body>{poster}
<h1>{esc(film['title'])}</h1>
<p class="k">{film['release_date']:%d %b %Y} · {esc(film['distributor'])} · {esc(', '.join(film['genres']))} ·
{esc(film['certification'])} · {film['runtime']} min</p>
<div class="box"><p><span class="tier">{r.tier.upper()}</span> {TIER_RANGE[r.tier]} at peak ·
{r.proba[r.tier]:.0%} chance {r.tier} is right · {conf_text}. Next most likely: {t2} ({p2:.0%}).</p>
<p><b>Likely opening: {sig_money(r.low)} to {sig_money(r.high)}. Best guess: {sig_money(r.point)}.</b></p>
<p class="k">Forecast made {STAGE_SHORT[r.stage]}. {STAGE_TEXT[r.stage]} {record}</p>{warning}{actual}</div>
{missing}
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
        r = forecast(ds, film, overrides, st.session_state.get("f_stage") or "final")
    except Exception as err:
        st.error("ScreenSmart couldn't make a forecast from these details. Check the inputs, or start from a 2024 film.",
                 icon=":material/error:")
        with st.expander("Technical details"):
            st.exception(err)
        return
    explain(r, film)
    warning = size_disagreement(r.point, r.tier, tier_ranges(ds), *runner_up(r))
    if warning:  # the size and money forecasts disagree: say what to do, and never call it confident
        r.confidence = "Low"
    hero(r, film, warning)
    missing_box(r)
    a, b = st.columns(2)
    a.button("Add to weekend slate", on_click=add_to_slate, args=(slate_row(film, r),),
             icon=":material/confirmation_number:", width="stretch", type="primary")
    b.download_button("Download summary", summary_html(film, r, ex), f"screensmart_{film['title'][:40]}.html",
                      mime="text/html", icon=":material/download:", width="stretch", on_click="ignore")
    if ex:
        actual_card(r, ex)
    st.markdown("##### More detail")
    with st.expander("Why this forecast", icon=":material/insights:"):
        if len(r.drivers):
            st.caption("Starts from a typical film and applies each factor in turn. Effects multiply, so +50% "
                       "then −20% gives +20%.")
            driver_chart(r)
        else:
            st.caption("No breakdown is available for this forecast.")
    with st.expander("Similar past films", icon=":material/movie:"):
        st.caption("The likely opening range (bar) and best guess (diamond), next to the openings of similar past "
                   "films.")
        range_chart(r, ex)
        cmp = r.comparables.assign(Poster=[poster_url(POSTERS.get(f, {}).get("poster"), "w92") or ""
                                           for f in r.comparables["film_id"]])
        cmp = cmp.rename(columns={"title": "Film", "year": "Year", "distributor": "Distributor",
                                  "opening_$M": "Opening", "peak_theaters": "Peak theaters", "tier": "Tier"})
        cmp = cmp[["Poster", "Film", "Year", "Tier", "Opening", "Peak theaters", "Distributor"]]
        # Widths add up to 600 px: the whole table fits the results panel at 1440 px wide (about 660 px), and
        # Peak theaters, which ends at about 500 px, stays fully visible at 1280 px (about 570 px).
        st.dataframe(cmp, hide_index=True, width="stretch", row_height=64, column_config={
            "Poster": st.column_config.ImageColumn("", width=44),
            "Film": st.column_config.TextColumn(width=150),
            "Year": st.column_config.NumberColumn(format="%d", width=52),
            "Tier": st.column_config.TextColumn(width=60),
            "Opening": st.column_config.NumberColumn(format="$%.1fM", width=78),
            "Peak theaters": st.column_config.ProgressColumn(format="%d", min_value=0, width=120,
                                                             max_value=int(fc.table["peak_theaters"].max())),
            "Distributor": st.column_config.TextColumn(width=96)})
    with st.expander("Try other weekends", icon=":material/date_range:"):
        best_weekend(film, overrides, r, ex)
    with st.expander("Where this sits among the three sizes", icon=":material/straighten:"):
        st.caption(f"Limited is {TIER_RANGE['limited']}, standard {TIER_RANGE['standard']} and wide "
                   f"{TIER_RANGE['wide']}, counted at the film's peak.")
        tier_scale(r)


TMDB_LOGO = (Path(__file__).with_name("tmdb_logo.svg").read_text()
             if Path(__file__).with_name("tmdb_logo.svg").exists() else "")


def trends_source() -> str:
    return esc(TRENDS_LINE).replace(esc(TRENDS_URL), f'<a href="{TRENDS_URL}" target="_blank" rel="noopener">{TRENDS_URL}</a>')


def credit_html(text: str, links) -> str:
    """One credit line with its links made clickable (or added after it when the label isn't in the text)."""
    out, extra = esc(text), []
    for label, url in links:
        a = f'<a href="{url}" target="_blank" rel="noopener">{esc(label)}</a>'
        if esc(label) in out and label != "TMDB":
            out = out.replace(esc(label), a, 1)
        elif label != "TMDB":
            extra.append(a)
    return out + (" " + " · ".join(extra) if extra else "")


def credits_section():
    """Data sources and credits, worded as each source's terms ask (src/screensmart/credits.py)."""
    logo = (f'<a class="ss-tmdb" href="{TMDB_URL}" target="_blank" rel="noopener" title="The Movie Database (TMDB)">'
            f'<img src="data:image/svg+xml;utf8,{quote(TMDB_LOGO)}" alt="The Movie Database (TMDB)" height="12"></a>'
            if TMDB_LOGO else "")
    rows = "".join(f'<li><b>{esc(src)}{logo if src == "TMDB" else ""}</b><span>{credit_html(text, links)}</span></li>'
                   for src, text, links in CREDITS)
    with st.expander("Data sources and credits", icon=":material/info:"):
        st.html(f'<section class="ss-credits" aria-label="Data sources and credits"><ul>{rows}</ul>'
                f'<p>{esc(CLOSING)}</p></section>')


def page_forecast():
    init_form()
    apply_autofill()
    test = test_films().set_index("film_id")
    rail, pick = st.columns([2.35, 1], gap="large", vertical_alignment="center")
    with rail:
        poster_rail()
    pick.selectbox("Or choose any film", [NEW] + test.index.tolist(), key="pick", on_change=on_pick,
                   format_func=lambda i: "＋ New film" if i == NEW else
                   f"{test.loc[i, 'title']} · 2024 · opened {test.loc[i, 'tier']}",
                   help="A 2024 film shows the forecast next to what really happened. New film starts a blank form.")
    left, right = st.columns([0.92, 1.08], gap="large")
    with left:
        film_form()
    film, overrides, ex = build_film()
    with right:
        results(film, overrides, ex)
    credits_section()


# ----------------------------------------------------------------------------- weekend slate page
def page_compare():
    page_title("Weekend slate")
    slate = st.session_state.get("slate", [])
    if not slate:
        st.html(f"""<div class="ss-empty"><div class="ss-eyebrow">3 · Plan the weekend</div>
          <div class="ss-empty-title">No films on the slate yet</div>
          <ul><li>{icon("ticket", 16)} Open <b>Plan a release</b>, pick a film, then press <b>Add to weekend slate</b>.</li>
          </ul></div>""")
        st.page_link(PAGES["forecast"], label="Plan a release", icon=":material/theaters:")
        return
    df, show, summary = slate_view(slate)  # biggest best guess first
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
                hovertemplate="<b>%{y}</b><br>Best guess %{x:$,.0f}<br>Likely range %{customdata[0]} to %{customdata[1]}"
                              f"<br>{tier} · %{{customdata[2]:.0%}}<extra></extra>"))
    ticks = money_ticks(df["Low"].min(), df["High"].max())
    chart(fig, 90 + 46 * len(df), margin=dict(l=8, r=8, t=34, b=8),
          xaxis=dict(type="log", tickvals=ticks, ticktext=[money(t) for t in ticks], title="Opening weekend"),
          yaxis=dict(autorange="reversed", showgrid=False))
    if summary:
        line = summary.replace("$", "\\$")  # Markdown would read a pair of $ signs as maths
        st.markdown(f"**{line}**")
    # Widths add up to about 1,100 px, so every column fits at 1280 px wide; at 1440 they stretch.
    sel = st.dataframe(show, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
                       column_config={
                           "Film": st.column_config.TextColumn(width=170),
                           "Best guess": st.column_config.TextColumn(width=90),
                           "Likely range": st.column_config.TextColumn(width=135, help=f"{COV}% range"),
                           "Size": st.column_config.TextColumn(width=75),
                           "Chance": st.column_config.ProgressColumn(
                               format="%.0f%%", min_value=0, max_value=100, width=110,
                               help="Chance the recommended size is right, from the size model."),
                           "Confidence": st.column_config.TextColumn(
                               width=95, help="Confidence in the size, not in the money forecast."),
                           "Release date": st.column_config.DateColumn(width=100),
                           "Distributor": st.column_config.TextColumn(width=150),
                           "Forecast made": st.column_config.TextColumn(width=140)})
    a, b, c = st.columns(3)
    chosen = df.loc[sel.selection.rows, "Film"].tolist()
    if a.button(f"Remove selected ({len(chosen)})", disabled=not chosen, icon=":material/delete:", width="stretch"):
        st.session_state["slate"] = [x for x in slate if x["Film"] not in chosen]
        st.rerun()
    if b.button("Clear the slate", icon=":material/clear_all:", width="stretch"):
        st.session_state["slate"] = []
        st.rerun()
    csv = df.drop(columns="Poster").rename(columns={"Forecast": "Best guess", "Low": f"{COV}% low", "High": f"{COV}% high"})
    c.download_button("Download CSV", csv.to_csv(index=False), "screensmart_slate.csv",
                      mime="text/csv", icon=":material/download:", width="stretch", on_click="ignore")


# ----------------------------------------------------------------------------- accuracy page
def metric_card(col, label: str, value: str, delta: str | None = None, *, note: str, help: str, **kw):
    """A score card with one plain-English line under it. The technical name stays in the tooltip."""
    with col:
        st.metric(label, value, delta, border=True, help=help, **kw)
        st.caption(note)


def chart_title(title: str, note: str, help: str | None = None):
    """A chart heading with one plain-English line under it."""
    st.markdown(f"##### {title}", help=help)
    st.caption(note)


def figure_block(name: str, title: str, note: str, tech: str):
    if (paths.figures / name).exists():
        st.markdown(f"**{title}**", help=tech)
        st.caption(note)
        show_figure(paths, name)


def page_performance():
    page_title(f"Accuracy · {m['n_test']} films from 2024")
    s1, base, iv, t = m["stage1"]["test"], m["stage1"]["baseline_test"], m["stage1"]["interval"], m["stage2"]["test"]
    st.markdown("#### Opening-weekend forecast")
    a, b, c, d = st.columns(4)
    metric_card(a, "Within 2× of the actual", f"{s1['within_2x_%']:.0f}%",
                f"{s1['within_2x_%'] - base['within_2x_%']:+.0f} pts vs baseline",
                note="How often the best guess was between half and double the real opening.",
                help="The baseline averages the openings of similar past films.")
    metric_card(b, "Variation explained", f"{100 * s1['R2_log']:.0f}%",
                f"{100 * (s1['R2_log'] - base['R2_log']):+.0f} pts vs baseline",
                note="How much of the difference between films' openings the forecast accounts for (100% would be "
                     "perfect).",
                help=f"Technical name: R² on the log scale, {s1['R2_log']:.2f} (baseline {base['R2_log']:.2f}).")
    metric_card(c, "Typical error", f"{s1['MdAPE_%']:.0f}%", f"{s1['MdAPE_%'] - base['MdAPE_%']:+.0f} pts vs baseline",
                delta_color="inverse",
                note="Half the films were forecast closer than this, half further off.",
                help="Technical name: median absolute percentage error (MdAPE).")
    metric_card(d, f"Openings inside the {COV}% range", f"{iv['coverage_%']:.0f}%", f"target {iv['nominal_%']:.0f}%",
                delta_color="off", delta_arrow="off",
                note=f"How often the real opening fell inside the likely range. The aim is {iv['nominal_%']:.0f}%.",
                help=f"A typical range's high end is about {iv['median_width_ratio']:.0f}x its low end. Technical "
                     f"name: interval coverage.")

    stages = read_report(paths, "early_forecast.csv")
    if stages is not None:
        horizon_chart(stages)

    p = read_report(paths, "test_predictions.csv")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        chart_title("Forecast vs what happened",
                    "Each dot is a 2024 film. Dots on the solid line were forecast exactly. The dotted lines mark half "
                    "and double the real opening.")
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
        best = m["stage1"]["best_model"]
        chart_title("Models compared",
                    f"The highlighted model, {model_name(best)}, makes the forecasts. Ridge and Lasso are simpler "
                    f"models used for comparison, and the others are alternatives that weren't chosen. Shorter bars "
                    f"mean smaller errors. Hover a bar for what each model is.",
                    help="Bars: error on 2023 films, used to choose the model. Marks: error on 2024 films. Technical "
                         "name: RMSE of log opening.")
        s1t = read_report(paths, "stage1_models.csv")
        if s1t is not None:
            s1t = s1t.sort_values("val_RMSE_log", ascending=False)
            fig = go.Figure()
            fig.add_trace(go.Bar(y=[model_name(x) for x in s1t["model"]], x=s1t["val_RMSE_log"], orientation="h",
                                 name="2023 validation",
                                 marker_color=[TEAL if x == best else "rgba(128,128,128,0.45)" for x in s1t["model"]],
                                 customdata=[("Makes the forecasts. " if x == best else "") + MODEL_PLAIN.get(x, "")
                                             for x in s1t["model"]],
                                 hovertemplate="<b>%{y}</b>: %{x:.2f} log RMSE<br>%{customdata}<extra>2023</extra>"))
            fig.add_trace(go.Scatter(y=[model_name(x) for x in s1t["model"]], x=s1t["test_RMSE_log"], mode="markers",
                                     name="2024 test", marker=dict(symbol="line-ns-open", size=16, color=AMBER,
                                                                          line=dict(width=3)),
                                     hovertemplate="%{y}: %{x:.2f}<extra>2024</extra>"))
            chart(fig, 430, margin=dict(l=8, r=8, t=34, b=8), xaxis=dict(title="Error, lower is better"))

    st.markdown("#### Screen-tier recommendation")
    a, b, c, d = st.columns(4)
    metric_card(a, "Right tier", f"{t['accuracy']:.0%}",
                note="How often the recommended size matched the real release.",
                help="Share of 2024 films given their actual tier. Technical name: accuracy.")
    metric_card(b, "Right or next-door tier", f"{t['one_away_accuracy']:.0%}",
                note="The right size, or one step away. Limited vs wide mix-ups are rare.",
                help="Technical name: one-away accuracy.")
    metric_card(c, "Balanced tier score", f"{t['macro_F1']:.2f}",
                note="Release-size accuracy, with limited, standard and wide counted equally.",
                help="So the small limited tier counts as much as the others. 1 is perfect. Technical name: macro-F1.")
    metric_card(d, "Stated chances are off by", f"{100 * t['ECE']:.1f} points", "on average", delta_color="off",
                delta_arrow="off",
                note="How far the size model's stated chances sit from how often it was right.",
                help=f"When the tier model says, for example, 70%, how far the real hit rate sits from 70%, averaged "
                     f"over 2024 films. 0 is perfect. Technical name: expected calibration error (ECE) = "
                     f"{t['ECE']:.3f}.")
    left, right = st.columns(2, gap="large")
    with left:
        chart_title("Recommended vs actual tier",
                    "Each box counts 2024 films. The boxes from top left to bottom right are the right calls.",
                    help="Technical name: confusion matrix.")
        cm = np.array(t["confusion_matrix"])
        fig = go.Figure(go.Heatmap(z=cm, x=[x.title() for x in TIERS], y=[x.title() for x in TIERS], text=cm,
                                   texttemplate="%{text}", textfont=dict(size=17, color="#FFFFFF"),
                                   colorscale=[[0, "#211F28"], [1, "#B3222B"]], xgap=3, ygap=3,
                                   showscale=False, hovertemplate="Actual %{y}, recommended %{x}: %{z} films<extra></extra>"))
        chart(fig, 330, xaxis=dict(title="Recommended", side="top", showgrid=False),
              yaxis=dict(title="Actual", autorange="reversed", showgrid=False), margin=dict(l=8, r=8, t=50, b=8))
    with right:
        chart_title("Stated vs actual probability",
                    "When the model said, say, 70%, was it right about 70% of the time? Points near the dotted line "
                    "mean yes.", help="Technical name: reliability diagram (calibration curve).")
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
        chart_title("Results by genre", "Typical forecast error for each genre. Shorter bars are better.",
                    help="Median absolute percentage error (MdAPE) per genre. Hover for the range hit rate and tier "
                         "accuracy.")
        g = genre.sort_values("MdAPE_%")
        fig = go.Figure(go.Bar(x=g["genre"], y=g["MdAPE_%"], marker_color=BLUE, customdata=np.stack(
            [g["n"], g["interval_coverage_%"], g["tier_accuracy"]], axis=-1),
            hovertemplate="<b>%{x}</b><br>Typical error %{y:.0f}%<br>%{customdata[0]} films · range hit rate "
                          "%{customdata[1]:.0f}% · tier right %{customdata[2]:.0%}<extra></extra>"))
        chart(fig, 300, yaxis=dict(title="Typical error (median %)", ticksuffix="%"))

    with st.expander("Full results tables"):
        st.caption("Every score, with its technical column name. Models other than the one making the forecasts "
                   "are simpler models used for comparison. RMSE_log is the error on a log scale: lower is better.")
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
        if stages is not None:
            st.markdown("**By when the forecast is made**")
            st.dataframe(stages.drop(columns=["n", "nominal_%"]).style.format(precision=3), hide_index=True,
                         width="stretch")
        if genre is not None:
            st.markdown("**By genre**")
            st.dataframe(genre.style.format(precision=2), hide_index=True, width="stretch")
    with st.expander("Which inputs matter most, and where the sizes split"):
        a, b = st.columns(2)
        with a:
            figure_block("stage1_importance.png", "Opening-weekend forecast",
                         "Which inputs moved the opening forecasts most.",
                         "Technical name: mean absolute SHAP value, on log opening.")
            figure_block("stage2_importance.png", "Size recommendation",
                         "How much worse the size model does when each input is scrambled.",
                         "Technical name: permutation importance, drop in macro-F1.")
        with b:
            figure_block("stage2_shap.png", "Size recommendation, input by input",
                         "Which inputs moved the forecasts most.",
                         "Technical name: mean absolute SHAP value, change in tier probability, on 2023 films.")
            figure_block("peak_theaters.png", "Where the sizes split",
                         "How many theaters past films reached at their peak, with the 600 and 2,500 lines that set the sizes.",
                         "Peak theater count, 2018 to 2023 films, log scale.")


STAGE_ROWS = {"Facts only (retrained)": "facts", "Month out, early model (facts + early buzz)": "early",
              "Final week (main model, full buzz)": "final"}


def horizon_chart(t: pd.DataFrame):
    t = t[t["forecast"].isin(STAGE_ROWS)].assign(stage=lambda d: d["forecast"].map(STAGE_ROWS))
    t = t.set_index("stage").reindex([k for k in ("facts", "early", "final") if k in set(t["stage"])])
    chart_title("As release nears", "How the forecast does when it is made 5+ weeks, 1 to 4 weeks, or a day before "
                                    "release.",
                help="The same 2024 films, forecast at each point with only what was known by then. Each point has "
                     "its own model.")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        fig = go.Figure()
        shades = {"facts": "rgba(243,237,226,0.35)", "early": "rgba(245,196,81,0.65)", "final": GOLD}
        for k, row in t.iterrows():
            vals = [row["within_2x_%"], row["coverage_%"], 100 * row["accuracy"]]
            fig.add_trace(go.Bar(x=["Within 2× of the actual", f"{COV}% range hit rate", "Right tier"], y=vals,
                                 name=STAGE_SHORT[k].capitalize(), marker_color=shades[k],
                                 text=[f"{v:.0f}%" for v in vals], textposition="outside",
                                 hovertemplate="%{x}: %{y:.0f}%<extra>" + STAGE_SHORT[k] + "</extra>"))
        chart(fig, 320, barmode="group", margin=dict(l=8, r=8, t=60, b=8),
              legend=dict(orientation="h", y=1.18, x=0), yaxis=dict(range=[0, 108], ticksuffix="%"))
    with right:
        fig = go.Figure(go.Bar(
            y=[STAGE_SHORT[k].capitalize() for k in t.index], x=t["median_width_ratio"], orientation="h",
            marker_color=[shades[k] for k in t.index], text=[f"{v:.0f}×" for v in t["median_width_ratio"]],
            textposition="outside", hovertemplate="%{y}: high end %{x:.0f}× the low end<extra></extra>"))
        chart(fig, 320, title=dict(text=f"Typical {COV}% range width (high ÷ low)", font=dict(size=13)),
              margin=dict(l=8, r=8, t=60, b=8), xaxis=dict(range=[0, t["median_width_ratio"].max() * 1.25]),
              yaxis=dict(autorange="reversed", showgrid=False))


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
             "vs film facts only", delta_color="off", delta_arrow="off", border=True,
             help=f"Change in log RMSE on 2024 films: {h['delta_RMSE_log']:+.2f}.")
    b.metric("Forecasts within 2×", f"{full['test_within_2x_%']:.0f}%",
             f"{full['test_within_2x_%'] - facts['test_within_2x_%']:+.0f} pts vs facts only", border=True)
    f_rmse = facts["test_RMSE_log"]
    c.metric("Likely change in error (95%)", f"{100 * lo / f_rmse:+.0f}% to {100 * hi / f_rmse:+.0f}%",
             "buzz helps in every case" if hi < 0 else "buzz may not help", delta_color="normal" if hi < 0 else "off",
             delta_arrow="off", border=True,
             help=f"Range of plausible changes in error from adding buzz, from resampling the 2024 films. Technical "
                  f"name: paired bootstrap 95% confidence interval for the change in log RMSE, {lo:+.2f} to {hi:+.2f}.")
    st.markdown(f"##### Error by signal set ({model_name(model)} and Ridge)",
                help="Ridge is a simpler straight-line model, used for comparison.")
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
def check_card(col, ok: bool, title: str, body: str, tech: str | None = None):
    with col.container(border=True, height="stretch"):
        icon = ":green[:material/check_circle:]" if ok else ":orange[:material/warning:]"
        st.markdown(f"{icon} **{title}**", help=tech)
        st.caption(body)


def plain_method(estimator: str, estimand: str) -> str:
    """Plain name for a causal method; the technical name goes in the tooltip or the full table."""
    for start, name in (("Naive", "Simple comparison"), ("Regression adjustment", "Adjusted comparison"),
                        ("Propensity matching", "Matched comparison"), ("AIPW", "Doubly robust estimate"),
                        ("Causal forest", "Film-by-film estimate")):
        if estimator.startswith(start):
            return name + (", wide films only" if estimand == "ATT" else "")
    return estimator


def hidden_bias_sentence(c: dict) -> str:
    """The Rosenbaum sensitivity result as a sentence."""
    ok = [r["gamma"] for r in c.get("rosenbaum", []) if r["p_upper"] < 0.05]
    if not ok:
        return "A small hidden factor that pushed some films toward going wide could explain the gain away."
    g = max(ok)
    lead = "at least" if math.isinf(c.get("rosenbaum_gamma_at_loss", 0) or 0) else "up to"
    return (f"Even if a hidden factor made some films {lead} {g:g} times as likely to go wide, the gain would still "
            f"show up clearly.")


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
             f"likely {forest['pct_ci_low']:+.0f}% to {forest['pct_ci_high']:+.0f}%", delta_color="off", delta_arrow="off",
             border=True, help="Compares each film with similar films that opened standard, then averages. "
                               "Technical name: causal forest (EconML), average treatment effect with 95% CI.")
    if len(aipw):
        r = aipw.iloc[0]
        b.metric("Doubly robust estimate", f"{r['pct_effect']:+.0f}%",
                 f"likely {r['pct_ci_low']:+.0f}% to {r['pct_ci_high']:+.0f}%", delta_color="off", delta_arrow="off",
                 border=True, help=f"A second method that stays right if either of its two models is right. "
                                   f"Technical name: {r['estimator']}, ATE with 95% CI.")
    if len(naive):
        c3.metric("Simple wide vs standard gap", f"{naive.iloc[0]['pct_effect']:+,.0f}%", border=True,
                  help="No adjustment. Stronger films get wider releases, so this mostly reflects film strength.")

    st.markdown("##### Estimates by method")
    e = est.iloc[::-1]
    mult = 1 + e["pct_effect"] / 100
    fig = go.Figure(go.Scatter(
        x=mult, y=[plain_method(a, b) for a, b in zip(e["estimator"], e["estimand"])], mode="markers",
        marker=dict(size=13, color=[GREY if s.startswith("Naive") else TEAL if s.startswith("Causal forest") else BLUE
                                    for s in e["estimator"]]),
        error_x=dict(type="data", symmetric=False, array=(e["pct_ci_high"] - e["pct_effect"]).fillna(0) / 100,
                     arrayminus=(e["pct_effect"] - e["pct_ci_low"]).fillna(0) / 100, thickness=3, width=6,
                     color="rgba(148,163,184,0.85)"),
        customdata=np.stack([e["pct_effect"], [f"{a} ({b})" if b != "-" else a for a, b in zip(e["estimator"], e["estimand"])]],
                            axis=-1),
        hovertemplate="%{y}: %{customdata[0]:+.0f}%<br>%{customdata[1]}<extra></extra>"))
    ticks = [1, 1.5, 2, 3, 5, 10, 15]
    chart(fig, 300, xaxis=dict(type="log", tickvals=ticks, range=[0, math.log10(mult.max() * 1.15)], ticktext=[f"{100 * (t - 1):+.0f}%" for t in ticks],
                               title="Change in total gross from going wide"), yaxis=dict(showgrid=False))

    st.markdown("##### Robustness checks")
    cols = st.columns(4)
    nc, pp, bs = c.get("negative_control"), c["permutation_placebo"], c["balance_summary"]
    if nc:
        check_card(cols[0], nc["ci"][0] <= 0 <= nc["ci"][1], "Fake-outcome test",
                   "Going wide shows no 'effect' on attention from before the decision was made, as it should.",
                   f"Negative-control outcome (log Wikipedia views 29 to 56 days before release): "
                   f"{nc['ATE']:+.2f}, 95% CI {nc['ci'][0]:+.2f} to {nc['ci'][1]:+.2f}.")
    p_text = f"p < {1 / pp['n']:.3f}" if pp["p_value"] == 0 else f"p = {pp['p_value']:.3f}"
    check_card(cols[1], pp["p_value"] < 0.05, "Shuffled-label test",
               f"Handing out 'wide' at random gives almost no gain over {pp['n']} shuffles, far from "
               f"the real estimate.",
               f"Permutation placebo: mean {pp['mean']:+.3f} over {pp['n']} shuffles, {p_text}.")
    check_card(cols[2], True, "Hidden-bias test", hidden_bias_sentence(c),
               f"Rosenbaum bounds: {c['rosenbaum_note']}.")
    check_card(cols[3], bs["max_abs_smd_after"] < 0.1, "Like-for-like matching",
               f"After matching, the wide and standard films are much more alike: the biggest difference fell by "
               f"{100 * (1 - bs['max_abs_smd_after'] / bs['max_abs_smd_before']):.0f}%, and "
               f"{100 * bs['share_below_0.1_after']:.0f}% of factors are now closely matched.",
               f"Standardised mean difference: largest {bs['max_abs_smd_before']:.2f} before, "
               f"{bs['max_abs_smd_after']:.2f} after; closely matched means below 0.1.")

    def check_table(rows, label):
        out = [{label: r["definition"], "Films": r["n"], "Film-by-film estimate": f"{r['forest_ate_pct']:+.0f}%",
                "Likely range": f"{r['forest_ci_pct'][0]:+.0f}% to {r['forest_ci_pct'][1]:+.0f}%",
                "Doubly robust estimate": f"{r['aipw_ate_pct']:+.0f}%",
                "Likely range ": f"{r['aipw_ci_pct'][0]:+.0f}% to {r['aipw_ci_pct'][1]:+.0f}%"} for r in rows]
        st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch", column_config={
            "Film-by-film estimate": st.column_config.TextColumn(help="Causal forest (EconML), average effect"),
            "Likely range": st.column_config.TextColumn(help="Causal forest 95% confidence interval"),
            "Doubly robust estimate": st.column_config.TextColumn(help="AIPW, cross-fitted, average effect (ATE)"),
            "Likely range ": st.column_config.TextColumn(help="AIPW 95% confidence interval")})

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
                    f"gain from going wide **{cs['est_effect_pct']:+.0f}%** (likely {cs['est_effect_90ci_pct'][0]:+.0f}% to "
                    f"{cs['est_effect_90ci_pct'][1]:+.0f}%, a 90% interval).")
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
    try:
        card = write_model_card(paths, save=False)
    except FileNotFoundError:
        card = None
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
PAGES = {
    "forecast": st.Page(safe(page_forecast), title="Plan a release", icon=":material/theaters:", default=True),
    "slate": st.Page(safe(page_compare), title="Weekend slate", icon=":material/confirmation_number:", url_path="slate"),
}
pages = {
    "": [PAGES["forecast"], PAGES["slate"]],
    "Behind the forecast": [
        st.Page(safe(page_performance), title="Accuracy", icon=":material/target:", url_path="accuracy"),
        st.Page(safe(page_buzz), title="Audience buzz", icon=":material/campaign:", url_path="buzz"),
        st.Page(safe(page_causal), title="Going wide", icon=":material/open_in_full:", url_path="going-wide"),
        st.Page(safe(page_fairness), title="Fairness", icon=":material/balance:", url_path="fairness"),
        st.Page(safe(page_data), title="Box office data", icon=":material/movie_filter:", url_path="data"),
        st.Page(safe(page_card), title="Model card", icon=":material/badge:", url_path="model-card")],
}
page = st.navigation(pages, position="top")
header(steps=page.title == PAGES["forecast"].title)
page.run()
st.html('<div class="ss-credit">Posters and film details from TMDB. This product uses the TMDB API but is not '
        'endorsed or certified by TMDB.</div>')
