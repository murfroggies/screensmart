# ScreenSmart

A two-stage forecasting and recommendation system for screen allocation in the US theatrical market.
This is the implementation of the capstone proposal by Jeanette Tan En Jie (Sunway University, 2026).

- **Stage One** forecasts a film's opening-weekend gross as a calibrated 80% range.
- **Stage Two** turns that forecast into a release-tier recommendation (limited, standard or wide) with a probability.
- **Forecasts by stage**: the same two stages are trained again on what is known 5+ weeks out (film facts) and
  1–4 weeks out (facts plus buzz from weeks 8 to 5), so a film can be planned before its final buzz exists.
- **Best-weekend finder** scores the same film on the weekends around its date (season, holidays and the
  release calendar's competition) and offers to move the release to the strongest one.
- **Buzz experiment** measures how much pre-release public interest improves the forecast over film facts alone.
- **Causal analysis** estimates whether a wider release *causes* more revenue once a film's own strength is controlled for.
- **Fairness view** checks whether smaller distributors are systematically disadvantaged.
- **Streamlit dashboard** wraps all of it for a programmer who isn't a data scientist.

## Quick start

```bash
make setup        # venv + dependencies (+ macOS libomp fix for LightGBM/XGBoost)
make demo         # synthetic demo data, then build -> train -> analyze (about 10 min)
make app          # dashboard at http://localhost:8501
make test
```

`make demo` runs everything on **synthetic data** that has the same raw layout as the real sources.
That lets you check the pipeline and dashboard before the real data is in. Every figure, report and
dashboard page built from it is stamped *DEMO DATA*. The generator plants known effects (buzz carries
information the film facts do not, studios pick wide releases for stronger films, and a heterogeneous
true effect of going wide), so the demo also checks that each analysis recovers what it should.

## Running on the real data

1. **Box office backbone.** Box Office Mojo's terms and robots.txt forbid automated scraping, so
   ScreenSmart never fetches it. Put the public export you are using (proposal Table 3.1) in
   `data/real/raw/` as `boxoffice.csv` (`.csv.gz` and `.parquet` also work). Two layouts are recognised:
   - *daily*: `date, title, gross, theaters, distributor` (one row per film per day). Opening weekend is
     rolled up as the Fri–Sun gross, the peak is the widest theater count, and total is the sum.
   - *per release*: `title, release_date, opening_gross, opening_theaters, widest_release, total_gross, distributor`.

   Column names are matched loosely; see `CANDIDATES` in `src/screensmart/acquire/boxoffice.py`.
2. **API keys.** `cp .env.example .env` and fill in what you have. Wikipedia needs no key.
   | Source | Key | Notes |
   |---|---|---|
   | Wikipedia page views | none | daily views, 8 weeks before release |
   | TMDb | `TMDB_API_KEY` | genre, runtime, budget, cast, director, rating, franchise |
   | OMDb | `OMDB_API_KEY` | Rotten Tomatoes / Metacritic (off as features by default) |
   | YouTube Data API v3 | `YOUTUBE_API_KEY` | about 95 films/day on the free quota; the cache resumes |
   | Reddit (PRAW) | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` | r/movies, r/boxoffice, r/trailers |
   | Google Trends (pytrends) | none | unofficial and rate-limited; rerun to resume |
   TMDb collects every year in the data, not just the study window, because star power and
   franchise history look back at earlier films. Everything else covers 2018–2024 only.
   A collector stops after 5 failures in a row (usually a bad key or used-up quota) and never
   replaces an existing file with an empty one.

   If you only have the earlier partial TMDb pull, convert it first (a full TMDb collection replaces it):
   ```bash
   .venv/bin/python -m screensmart import-tmdb --dataset real --tmdb-details "<folder>/tmdb_details.csv" --films-table "<folder>/boxoffice_films_2018_2024.csv"
   ```
3. Collect, then run:
   ```bash
   make collect      # or: .venv/bin/python -m screensmart collect --sources wikipedia,tmdb --limit 200
   make real
   make app          # pick "Real data" in the sidebar
   ```
   Every collector caches one JSON per film under `data/real/cache/<source>/`, so an interrupted run
   picks up where it stopped. Sources you haven't collected are simply missing. Their features are
   imputed and flagged, and the source coverage is printed in the model card.
4. **Review before reporting.** Open `artifacts/real/reports/anomaly_review.csv`. To override a default
   keep/remove decision, list `film_id,decision` rows in `data/manual/anomaly_decisions_real.csv` and
   rerun `build`. Check `figures/peak_theaters.png` before fixing the tier thresholds (600 / 2,500) in
   `src/screensmart/config.py`.

## How the proposal maps to the code

| Proposal | Where |
|---|---|
| 3.2 Data acquisition | `acquire/boxoffice.py` (loader), `acquire/sources.py` (six collectors) |
| 3.3 Cleaning, fuzzy title matching, missing values, winsorising | `preprocess.py`, `utils.fuzzy_match`, `features.FeatureTransformer`, `stage1.winsorise` |
| 3.3 Anomaly detection (domain rules, IQR + robust z on gross per theater, Isolation Forest, review log) | `preprocess.screen_anomalies` |
| 3.3 Time split 2018–22 / 2023 / 2024, forward-chaining CV | `dataset.py` |
| 3.4 Data dictionary, generated with live completeness figures | `data_dictionary.py` → `docs/data_dictionary.md` |
| 4.1 Exploratory analysis on 2018–2023 only | `eda.py` → `figures/eda_*.png`, `eda_summary.json` |
| 3.4 Features (star power with shrinkage, franchise history, holiday distance, competition, distributor tier, signals) | `features.py` |
| 3.5.1 Stage One: lookup baseline, Ridge, Lasso, RF, LightGBM, XGBoost, CatBoost, MLP; Optuna; quantile regression + conformal | `stage1.py`, `models.py` |
| 3.5.2 Stage Two: two-stage features (out-of-fold forecast + band), six classifiers, balanced weights, SMOTENC, calibration check | `stage2.py` |
| 3.6 MAPE / RMSE / R², range calibration, accuracy, macro and per-class F1, confusion matrix, reliability | `evaluate.py` |
| Forecasts by stage (facts only, early buzz, final), scored on 2024 | `early.py` → `models/early.joblib`, `early_forecast.csv` |
| 3.6 Buzz experiment with paired bootstrap, plus an early-reception (critic score) comparison when scores exist | `experiments.py` |
| 3.6 Causal: naive, OLS, propensity matching, AIPW, causal forest; Rosenbaum bounds, negative control, permutation placebo; case studies | `causal.py` |
| 3.6 Fairness by distributor tier; 3.5.1 results by genre | `fairness.py` |
| 2.6 SHAP explanations: Stage One per film, Stage Two global for any classifier | `explain.py`, `stage2.shap_importance` |
| 3.7 Streamlit dashboard | `app/streamlit_app.py`, `predict.py` |
| 3.9 Model card | `model_card.py` → `artifacts/<ds>/reports/model_card.md` |

## Outputs

Everything for a dataset lands in `artifacts/<dataset>/`:

- `models/screensmart.joblib`: the trained two-stage system
- `reports/metrics.json`, `model_card.md`, `stage1_models.csv`, `stage1_intervals.csv`, `stage2_models.csv`,
  `test_predictions.csv`, `buzz_experiment.csv`, `buzz_headline.json`, `causal.json`, `causal_cate.csv`,
  `fairness.csv`, `genre_breakdown.csv`, `stage2_shap.csv`, `eda_summary.json`, `data_dictionary.md`,
  `exclusions.json`, `anomaly_review.csv`, `match_review.csv`
- `reports/figures/*.png`: every chart used in the dashboard, ready for the report

## Design choices worth knowing

- **No theater counts as inputs.** Width is the decision being recommended, so neither stage sees it.
  Stage One therefore forecasts the opening a film would get under *typical past allocation*. Whether
  a different width would change that is a causal question, which is why the causal analysis exists.
- **One model per forecast stage.** The main model reads buzz up to the day before release, and a film with no buzz
  looks obscure to it. So the dashboard picks the model from the release date: film facts only more than 4 weeks
  out, facts plus buzz from weeks 8 to 5 within the last 4 weeks, and the main model from the day before. Each is
  tuned and calibrated the same way (`python -m screensmart early --dataset real`, also run by `make real`).
- **Stage Two trains on out-of-fold forecasts** (leave one year out), so it learns how far to trust a
  forecast it could not have memorised.
- **Calibration only if it helps.** Platt scaling on about 200 validation films can make probabilities
  worse, so the pipeline compares raw against cross-validated calibrated ECE within 2023 and keeps the better one.
- **Critic scores are off by default** (`USE_CRITIC_SCORES` in `config.py`) because they often appear
  only at release. Turn them on for an "early reception" ablation.
- **Peak vs opening theaters.** Tiers use peak theaters as the proposal specifies, but peaks partly reflect how well
  a film opened. The causal analysis therefore repeats the estimate using opening-weekend theaters, and again without
  films that changed tier after opening (`causal.definition_samples`).
- **The held-out year.** EDA, the tier-boundary chart and Stage Two SHAP use 2018–2023 only, to keep 2024 out of any decision.
- **Causal sample** is standard vs wide films only, where the decision is a realistic choice. The outcome is
  log total domestic gross. `wiki_views_early` (days 29–56 before release) is held out of the features
  as the negative-control outcome.

## Deploying the dashboard (Streamlit Community Cloud)

Raw data, caches and `artifacts/` stay out of git. The one exception is the bundle the hosted app unpacks on first
start, so **keep this repo private**: the bundle holds film-level box office data and the trained models.

1. Run `python -m screensmart bundle --dataset real`, which writes
   `deploy/screensmart_bundle.tar.gz` (models, reports and the two processed tables, no raw data or caches).
2. Commit it and push.
3. Create an app pointing at `app/streamlit_app.py`. No secrets are needed, though API keys enable live fetches.

Streamlit Cloud installs `app/requirements.txt` (it looks next to the entrypoint first) and `packages.txt`. That list
leaves out the training-only libraries and uses `xgboost-cpu`, so the hosted app downloads about 300 MB instead of
about 700 MB on each boot. Keep its versions in step with `requirements.txt`. The app adds `src/` to the import path itself.
The look (a dark cinema theme and its fonts) lives in `.streamlit/config.toml`, with the cinema styling in the app.
Posters come from `app/posters.json`, built from the cached TMDb ids by `python scripts/fetch_posters.py` (rerun it
after collecting new films). The app loads the images from TMDb's image server, so it needs no key for them.

A changed bundle is unpacked again on the next start (the app keeps the hash of the last one it unpacked), so a
retrain reaches the hosted app with the push. Each push restarts the hosted app, and a browser tab left open across a restart can show
"Importing a module script failed" on every input. Reloading the page fixes it, so avoid pushing just before a demo.
After a retrain, commit a new bundle (each one adds its size to the git history), then reboot the app.
