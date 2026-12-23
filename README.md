# ScreenSmart

**Live app: <https://screensmart-jeanette.streamlit.app>**

ScreenSmart helps a cinema programmer decide how widely a US film should open. Give it a film and it says:

- how much the film is likely to make on its opening weekend, as a range (80% of real openings fall inside
  ranges built this way) with a central estimate;
- whether to plan a **limited** (under 600 theaters), **standard** (600 to 2,499) or **wide** (2,500+) release,
  with how likely that tier is to be right;
- what pushed the forecast up or down, which past films were similar, and which nearby weekend looks strongest.

It is advisory: the booking decision stays with the programmer. It is the final year project of Jeanette Tan En Jie
(Sunway University, 2026); the plan is the proposal, Chapter 3.

Behind the forecast, the app also shows how accurate the models were on 2024 films, what public buzz adds, whether
going wide *causes* bigger openings, and whether smaller distributors are treated fairly.

<p align="center">
  <img src="docs/ui/after4/01_dune_card.png" alt="ScreenSmart's screen plan for Dune: Part Two: plan a wide release, likely opening $5.9M to $210M, best guess $70M, 97% chance wide is right" width="620">
  <br><em>The screen plan for Dune: Part Two (2024), forecast the day before release. It really opened with $82.6M and peaked at 4,074 theaters.</em>
</p>

## How it works

- **Stage One** forecasts opening-weekend gross with an 80% range (LightGBM, with conformalised quantile ranges).
- **Stage Two** recommends the tier with a probability (logistic regression).
- **Three forecast points.** The same two stages are trained on what is known 5+ weeks before release (film
  facts), 1 to 4 weeks before (facts plus buzz from weeks 8 to 5), and the day before (all buzz). The release date
  picks the point.
- Models are chosen on 2023 films only. 2024 is the held-out test year.

```mermaid
flowchart LR
    A["Public data<br/>Box Office Mojo, TMDb, OMDb,<br/>Wikipedia, Google Trends, YouTube"] --> B["Cleaning and review<br/>1,446 US films, 2018 to 2024"]
    B --> C["Features known<br/>before the forecast date"]
    C --> D["Stage One<br/>LightGBM + CQR<br/>opening weekend, 80% range"]
    D --> E["Stage Two<br/>logistic regression<br/>limited / standard / wide"]
    C --> E
    E --> F["Streamlit dashboard<br/>screen plan, weekend slate,<br/>accuracy pages"]
    C --> G["Causal analysis<br/>AIPW + causal forest<br/>effect of opening wide"]
    G --> F
```

## Data

Films released in US cinemas from 2018 to 2024: 1,023 for training (2018 to 2022), 202 for validation (2023) and
221 for the test (2024). Earlier films are kept only as history for star power and franchise features.

| Source | What it gives | Used |
|---|---|---|
| Box Office Mojo daily export | Opening weekend, theaters, distributor | Yes, the backbone |
| TMDb | Genre, runtime, budget, rating, cast, director, franchise | Yes |
| Wikipedia page views | Daily views in the 8 weeks before release | Yes |
| Google Trends | Weekly search interest against the anchor term "movie tickets" | Yes |
| YouTube | The official trailer's views, likes and comments | Yes |
| OMDb | Rotten Tomatoes and Metacritic scores | Collected, not used as features (they appear only at release) |
| Reddit | Posts and comments | Not collected: Reddit's API now needs approval for new apps, and it wasn't granted in time |

**Cleaning**, in short: split titles of the same film are merged, preview days are separated from the opening,
films with incomplete openings or under 3 days of data are dropped, as are event screenings, re-releases, runtimes
outside 40 to 240 minutes and openings that don't fit their theater count. Films with a peak under 25 theaters
are left out. Wikipedia views include renamed and redirected article titles. Every rule, its count per split and
every manual decision with its reason are in [docs/data_review.md](docs/data_review.md). Column definitions are
in [docs/data_dictionary.md](docs/data_dictionary.md).

**Datasets and final models.** The collected data, the cleaned model table, the manual review decisions, the frozen
models from the final run (21 November 2026) and every result file behind the report are in
[datasets_and_models/](datasets_and_models/). Its [README_DATA.md](datasets_and_models/README_DATA.md) explains each
folder and how to put them where the code expects them.

## Results on 2024 films

| | ScreenSmart | Lookup baseline |
|---|---|---|
| Forecast within 2x of the real opening | 49% | 33% |
| Typical (median) error | 57% | 86% |
| Variation explained (R² on the log scale) | 0.76 | 0.25 |
| Real openings inside the 80% range | 82% | no range |
| Right tier | 71% | |
| Balanced tier score (macro-F1) | 0.71 | |

Adding public buzz to film facts cuts the forecast error (log RMSE) by about a fifth, from 1.44 to 1.16. Going wide
is estimated to raise a comparable film's total gross by 154% (doubly robust estimate, likely range +83% to +255%;
the causal forest gives +136%). Full tables,
including the comparison with the first run of 2 November, are in [docs/final_results.md](docs/final_results.md).

<table>
  <tr>
    <td width="50%"><img src="datasets_and_models/artifacts/real/reports/figures/pred_vs_actual.png" alt="Forecast against actual opening weekend for the 221 test films, on log scales, with 80% ranges"></td>
    <td width="50%"><img src="datasets_and_models/artifacts/real/reports/figures/interval_calibration.png" alt="Stated against actual coverage of the forecast ranges"></td>
  </tr>
  <tr>
    <td><em>Forecast against real opening for the 221 test films, with each film's 80% range.</em></td>
    <td><em>The ranges keep their promise: CQR covers close to the stated level, raw quantile regression does not.</em></td>
  </tr>
</table>

**What public buzz adds.** Each signal helps on its own, and all three together help most.

<img src="datasets_and_models/artifacts/real/reports/figures/buzz_experiment.png" alt="Test error and range width for each feature set" width="900">

**What drives the forecast.** Wikipedia views in the last week before release matter most, then Google search
interest and budget.

<img src="datasets_and_models/artifacts/real/reports/figures/stage1_importance.png" alt="Mean SHAP contribution of the top features to the log opening" width="700">

**Does opening wide cause bigger grosses?** The naive gap (+948%) mixes the effect of going wide with how strong
the films already were. Every adjusted method gives a much smaller effect.

<img src="datasets_and_models/artifacts/real/reports/figures/causal_estimates.png" alt="Effect of a wide release on total gross by method: naive difference against adjusted estimates" width="760">

**Fairness.** Forecasts are less accurate and lower than they should be for independent films and mini-majors
than for the major studios.

<img src="datasets_and_models/artifacts/real/reports/figures/fairness.png" alt="Median error, bias and tier accuracy by distributor type" width="900">

## Using the app

1. Open the app at <https://screensmart-jeanette.streamlit.app>.
2. To replay a 2024 film, click one of the posters or choose it from "Or choose any film". The forecast appears
   next to what really happened.
3. To plan a new film, type its title in **Find a film** and click **Use**, or choose it from the list of
   upcoming US releases. ScreenSmart fills in the details from TMDb, the franchise and its previous film's opening
   from its data, a guess at the distributor, Wikipedia views, the official trailer's counts and, when Google
   allows it, Google Trends. Then it shows the forecast.
4. Read the **Please check** list: the distributor is always a guess, and the same-weekend competition is counted
   as typical until you type the number of films opening that weekend. Every box stays editable.
5. If Google blocked the Trends lookup, use **Open Google Trends** in the Buzz tab and upload the CSV it downloads.

<p align="center">
  <img src="docs/ui/after3/03_weekend_slate_1280.png" alt="The weekend slate comparing the forecast ranges of films opening on the same weekend" width="760">
  <br><em>The weekend slate puts the films you are weighing side by side, so the one with the strongest case for more screens stands out.</em>
</p>

A worked example with a film the models had never seen is in
[docs/case_sunrise_on_the_reaping.md](docs/case_sunrise_on_the_reaping.md).

## Reproducing everything

```bash
make setup     # Python 3.11 venv and dependencies (plus the macOS libomp fix for LightGBM and XGBoost)
make collect   # pull TMDb, Wikipedia, Google Trends, YouTube and OMDb for the film list
make real      # build the tables, train, analyse, and train the early-stage models (30 Optuna trials)
make app       # the dashboard at http://localhost:8501
make test      # 95 automated tests
```

Before `make collect`:

- Put the Box Office Mojo daily export in `data/real/raw/` as `boxoffice.csv` (`.csv.gz` and `.parquet` also work).
  ScreenSmart never scrapes Box Office Mojo.
- Copy `.env.example` to `.env` and add `TMDB_API_KEY`, `YOUTUBE_API_KEY` and `OMDB_API_KEY`. Wikipedia and Google
  Trends need no key.

Raw data and API caches are not in git; a backup of `data/real/raw/` and `data/real/cache/` is kept separately.
Every collector caches one file per film, so an interrupted run picks up where it stopped. `make demo` runs the
whole pipeline on synthetic data in about 10 minutes, without any keys.

Results land in `artifacts/real/`: the models in `models/`, every report and the model card in `reports/`, and
the charts in `reports/figures/`. Deploying the dashboard is described step by step in
[docs/deploy.md](docs/deploy.md).

## Limitations

These match the model card (`artifacts/real/reports/model_card.md`).

- Box office is heavy-tailed: the forecast is a range, not a promise. Use the range, not the point.
- Stage One forecasts the opening under *past* allocation behaviour; it is not a forecast for a different width.
  The causal analysis looks at that separately and rests on assumptions that can't be fully checked.
- Tier labels come from what programmers actually did, so the recommender inherits past practice, including any
  under-allocation of smaller distributors. The fairness page monitors this.
- 2024 was checked against earlier versions of the models during development, so the 2024 results may be a little
  better than a truly fresh test would show.
- YouTube counts are totals when collected (November 2026), not on release day.
- Reddit was not collected, and TikTok isn't covered.
- Google Trends for titles that are common words also picks up unrelated searches, and some big films read as zero
  in weeks 8 to 5.
- Best-weekend comparisons are associations in past releases, not causal effects. Competition after the release
  calendar ends (January 2025) is unknown and treated as typical.
- Critic scores are not used as features.
- The tier cut-offs (600 and 2,500) come from the proposal; [docs/tier_cutoffs.md](docs/tier_cutoffs.md) shows how
  they sit in the data.

## Where things are

| Part | Code |
|---|---|
| Data collection | `src/screensmart/acquire/` (box office loader and the collectors) |
| Cleaning, anomaly screen, features | `preprocess.py`, `features.py` |
| Stage One and Stage Two | `stage1.py`, `stage2.py`, `models.py` |
| Forecasts at 5+ weeks and 1 to 4 weeks | `early.py` |
| Buzz experiment, causal analysis, fairness | `experiments.py`, `causal.py`, `fairness.py` |
| Explanations | `explain.py`, `advice.py` |
| Dashboard and Find a film | `app/streamlit_app.py`, `predict.py`, `autofill.py` |
| Model card, final results | `model_card.py`, `scripts/final_results.py` |
| Tests | `tests/test_core.py` |

Design notes:

- **No theater counts as inputs.** Width is the decision being recommended, so neither stage sees it.
- **Stage Two trains on out-of-fold forecasts**, so it learns how far to trust a forecast it could not have
  memorised.
- **Calibration only if it helps.** Platt scaling is used only when it lowers the calibration error on 2023.
- **The held-out year.** Exploratory analysis, the tier cut-off note and the explanations use 2018 to 2023 only.
