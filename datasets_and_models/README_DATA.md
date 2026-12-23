# ScreenSmart: datasets and trained models

Jeanette Tan En Jie (23035173), Capstone Project 2, Sunway University.
Source code: https://github.com/murfroggies/screensmart

This folder holds the data and models behind the results in the final report.
The working copies under `data/` and `artifacts/` are not tracked by git, so this
folder is the released copy. Copy its `data/` and `artifacts/` folders into the root
of the repository and they land where the code expects them.

## What is inside

| Folder | Contents |
|---|---|
| `data/real/raw/` | Data as collected: Box Office Mojo daily grosses (`boxoffice.csv.gz`), TMDb and OMDb film details, Google Trends, Wikipedia page views and YouTube trailer counts |
| `data/real/interim/` | Intermediate files from cleaning |
| `data/real/processed/` | The cleaned film table and the final model table (1,446 US films, 2018 to 2024) |
| `data/manual/` | Manual review decisions: title matches, anomalies, TMDb and Wikipedia overrides (Appendix A of the report) |
| `artifacts/real/models/` | The frozen models from the final run on 21 November 2026 (`screensmart.joblib`, `early.joblib`) |
| `artifacts/real/reports/` | Every result table and figure in Chapter 4 (`metrics.json`, buzz experiment, causal analysis, fairness, model card) |
| `artifacts/real/screensmart_bundle.tar.gz` | The slim bundle the live dashboard loads |

## How to use it

1. Clone the repository and install it as the README describes.
2. Copy `datasets_and_models/data` and `datasets_and_models/artifacts` into the repository root.
3. `make test` runs the tests, and `make app` starts the dashboard, which reads the files above.
   To collect the data again from scratch, follow the README (API keys needed).

## Data sources

Box Office Mojo (IMDbPro), TMDb, OMDb, Google Trends, Wikimedia page views and the
YouTube Data API. This product uses the TMDb API but is not endorsed or certified by
TMDb. The data is shared only for assessment of this project; each source's own terms apply.
