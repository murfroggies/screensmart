# Final results

The final real-data run (trained 2026-11-21, 30 Optuna trials per model) next to the original run of 2 November (trained 2026-11-02, 30 trials, kept in `artifacts/real_backup_2026-11-21/`). Settings, model lists and thresholds are the same in both runs. 2024 was used only to score the final models, never to choose or tune anything.

**The two runs are not scored on exactly the same films.** Between them the data cleaning changed which films are in each split: title merges, preview days, incomplete openings, thin records, event distributors and the manual review decisions (see `docs/data_review.md`). The 2024 test set went from 258 to 221 films. The data also changed: the franchise flag now counts only earlier parts, Wikipedia views now include renamed and redirected titles, and YouTube trailer data is now used. Differences between the runs mix the effect of these changes with the effect of scoring a different set of films.

| Films | 2 Nov run | Final run |
|---|---|---|
| Train (2018 to 2022) | 1,102 | 1,023 |
| Validation (2023) | 222 | 202 |
| Test (2024) | 258 | 221 |

## Stage One: opening-weekend forecast

Chosen model: XGBoost in the 2 Nov run, LightGBM in the Final run. The model is chosen on 2023 validation only. The lookup baseline gives the median opening of 2018 to 2022 films with the same main genre, distributor tier and franchise status, falling back to broader groups when a group has fewer than 5 films.

| 2024 test films | 2 Nov run: model | 2 Nov run: baseline | Final run: model | Final run: baseline |
|---|---|---|---|---|
| 2024 log RMSE (lower is better) | 1.192 | 1.973 | 1.161 | 2.059 |
| R² on the log scale | 0.726 | 0.251 | 0.763 | 0.253 |
| Median % error | 55.5% | 84.4% | 57.4% | 85.7% |
| Share within 2x of actual | 50.8% | 34.1% | 49.3% | 32.6% |
| 80% range: share of films inside | 81.0% | no range | 82.4% | no range |
| 80% range: typical width (high / low, median) | 22.8x | no range | 20.2x | no range |

Range method: CQR (LightGBM quantiles, conformalised on 2023). The baseline gives a single number, not a range.

## Stage Two: theater tier recommendation

Chosen model: Logistic regression in the 2 Nov run, Logistic regression in the Final run (chosen on 2023 macro-F1).

| 2024 test films | 2 Nov run | Final run |
|---|---|---|
| Accuracy | 67.1% | 71.0% |
| Macro-F1 | 0.670 | 0.710 |
| F1, limited | 0.663 | 0.740 |
| F1, standard | 0.555 | 0.571 |
| F1, wide | 0.793 | 0.819 |
| Within one tier | 96.9% | 99.5% |

Calibration. Platt scaling is fitted on 2023 and used only if it lowers the calibration error there (checked by cross-validation within 2023).

|  | 2 Nov run | Final run |
|---|---|---|
| Calibration used | platt (fit on 2023) | none (raw probabilities were better calibrated) |
| Calibration error (ECE), with Platt scaling | 0.045 | 0.068 (not used) |
| Calibration error (ECE), without | 0.153 | 0.095 |
| Accuracy, with Platt scaling | 67.1% | 72.9% (not used) |
| Accuracy, without | 69.4% | 71.0% |

In the Final run, Platt scaling did not lower the calibration error on 2023, so the pipeline kept the raw probabilities. The "(not used)" numbers fit the same calibrator on 2023 and score it on 2024 (`scripts/platt_reference.py`). They are shown for reference only: 2024 is never used to choose, so the choice made on 2023 stands.

Confusion matrix, 2 Nov run (rows: actual tier, columns: recommended tier):

| Actual \ recommended | limited | standard | wide | films |
|---|---|---|---|---|
| limited | 56 | 9 | 7 | 72 |
| standard | 40 | 48 | 24 | 112 |
| wide | 1 | 4 | 69 | 74 |

Confusion matrix, Final run (rows: actual tier, columns: recommended tier):

| Actual \ recommended | limited | standard | wide | films |
|---|---|---|---|---|
| limited | 54 | 11 | 1 | 66 |
| standard | 26 | 42 | 15 | 83 |
| wide | 0 | 11 | 61 | 72 |

Wide recommendations:

| 2024 test films | 2 Nov run | Final run |
|---|---|---|
| Recommended wide | 38.8% | 34.8% |
| Actually wide | 28.7% | 32.6% |

## Buzz experiment: what the public signals add

Each feature set is tuned and scored the same way. Families collected: trends, wikipedia in the 2 Nov run; trends, youtube, wikipedia in the Final run. Not collected in the Final run: reddit.

LightGBM, 2024 log RMSE (lower is better) and share within 2x:

| Feature set | 2 Nov run: log RMSE | Final run: log RMSE | 2 Nov run: within 2x | Final run: within 2x |
|---|---|---|---|---|
| Film facts only | 1.457 | 1.444 | 34.5% | 38.9% |
| Facts + Google Trends | 1.332 | 1.303 | 44.6% | 46.6% |
| Facts + Wikipedia | 1.326 | 1.267 | 44.2% | 43.0% |
| Facts + YouTube | not collected | 1.347 | not collected | 39.8% |
| Facts + all signals | 1.220 | 1.161 | 47.7% | 49.3% |
| Facts + critic scores | 1.420 | 1.379 | 35.7% | 37.6% |
| Facts + all signals + critic scores | 1.216 | 1.167 | 49.2% | 50.2% |

Ridge, 2024 log RMSE (lower is better) and share within 2x:

| Feature set | 2 Nov run: log RMSE | Final run: log RMSE | 2 Nov run: within 2x | Final run: within 2x |
|---|---|---|---|---|
| Film facts only | 1.436 | 1.422 | 31.0% | 32.1% |
| Facts + Google Trends | 1.344 | 1.319 | 38.0% | 35.7% |
| Facts + Wikipedia | 1.354 | 1.282 | 37.6% | 40.3% |
| Facts + YouTube | not collected | 1.375 | not collected | 36.2% |
| Facts + all signals | 1.298 | 1.214 | 38.4% | 45.7% |
| Facts + critic scores | 1.418 | 1.403 | 33.7% | 35.7% |
| Facts + all signals + critic scores | 1.293 | 1.207 | 41.1% | 45.7% |

All signals against film facts only: change in 2024 log RMSE, with a paired bootstrap 95% interval over test films (2,000 draws). Below zero means the signals help. The pipeline computes this interval for all signals together only, not for each family alone.

| Model | Run | Change in log RMSE | 95% interval | Share of draws where signals do not help |
|---|---|---|---|---|
| LightGBM | 2 Nov run | -0.237 | -0.354 to -0.122 | 0.000 |
| LightGBM | Final run | -0.283 | -0.428 to -0.144 | 0.000 |
| Ridge | 2 Nov run | -0.138 | -0.221 to -0.053 | 0.000 |
| Ridge | Final run | -0.208 | -0.300 to -0.113 | 0.000 |

## Causal estimate: what a wide release adds

Treatment: wide (2,500+ theaters) vs standard (600-2,499). Outcome: log total domestic gross. Films: 884 in the 2 Nov run (465 wide, 419 standard), 805 in the Final run (461 wide, 344 standard). Effects are % change in total gross.

| Method | Estimand | Run | Effect | 95% interval |
|---|---|---|---|---|
| Naive difference | - | 2 Nov run | 1,271% | n/a |
| Regression adjustment (OLS) | ATE | 2 Nov run | 178% | n/a |
| Propensity matching (142 pairs) | ATT | 2 Nov run | 332% | 238% to 452% |
| AIPW, cross-fitted (overlap, 423 films) | ATE | 2 Nov run | 178% | 101% to 286% |
| AIPW, cross-fitted (overlap, 423 films) | ATT | 2 Nov run | 223% | 105% to 408% |
| Causal forest (EconML) | ATE | 2 Nov run | 149% | 78% to 249% |
| Naive difference | - | Final run | 948% | n/a |
| Regression adjustment (OLS) | ATE | Final run | 152% | n/a |
| Propensity matching (133 pairs) | ATT | Final run | 213% | 149% to 293% |
| AIPW, cross-fitted (overlap, 375 films) | ATE | Final run | 154% | 83% to 255% |
| AIPW, cross-fitted (overlap, 375 films) | ATT | Final run | 217% | 102% to 396% |
| Causal forest (EconML) | ATE | Final run | 136% | 78% to 212% |

Checks:

| Check | 2 Nov run | Final run |
|---|---|---|
| Films trimmed for poor overlap (propensity outside 0.05 to 0.95) | 461 | 430 |
| Largest standardised difference, before matching | 1.384 | 1.349 |
| Largest standardised difference, after matching | 0.287 | 0.351 |
| Share of features with difference under 0.1 after matching | 66% | 58% |
| Rosenbaum sensitivity | Effect stays significant at 5% for hidden bias up to Gamma=4.0 | Effect stays significant at 5% for hidden bias up to Gamma=4.0 |
| Negative control (log Wikipedia views 29-56 days before release), effect in log units | -0.079 (-0.450 to 0.292), 379 films | -0.070 (-0.273 to 0.133), 354 films |
| Permutation placebo (200 shuffles of the treatment): mean, sd, p | 0.002, 0.087, p = 0.000 | -0.002, 0.090, p = 0.000 |

Other ways to define a wide release (AIPW and causal forest, average effect):

| Definition | Run | Films | AIPW | AIPW 95% interval | Causal forest | Forest 95% interval |
|---|---|---|---|---|---|---|
| Peak theaters (main analysis) | 2 Nov run | 884 | 178% | 101% to 286% | 149% | 78% to 249% |
| Opening-weekend theaters | 2 Nov run | 797 | 217% | 118% to 361% | 108% | 44% to 202% |
| Peak, excluding films that changed tier after opening | 2 Nov run | 784 | 199% | 78% to 403% | 123% | 56% to 217% |
| Peak theaters (main analysis) | Final run | 805 | 154% | 83% to 255% | 136% | 78% to 212% |
| Opening-weekend theaters | Final run | 723 | 145% | 66% to 261% | 107% | 49% to 189% |
| Peak, excluding films that changed tier after opening | Final run | 713 | 150% | 71% to 266% | 136% | 66% to 235% |

Fewer adjustment variables (AIPW and causal forest, average effect):

| Definition | Run | Films | AIPW | AIPW 95% interval | Causal forest | Forest 95% interval |
|---|---|---|---|---|---|---|
| All signals (main analysis) | 2 Nov run | 884 | 178% | 101% to 286% | 149% | 78% to 249% |
| Without Google Trends | 2 Nov run | 884 | 239% | 146% to 368% | 181% | 97% to 302% |
| Film facts only, no public signals | 2 Nov run | 884 | 279% | 176% to 421% | 256% | 109% to 506% |
| All signals (main analysis) | Final run | 805 | 154% | 83% to 255% | 136% | 78% to 212% |
| Without Google Trends | Final run | 805 | 115% | 60% to 190% | 153% | 87% to 242% |
| Film facts only, no public signals | Final run | 805 | 376% | 238% to 571% | 271% | 152% to 448% |

Causal forest effect by distributor tier:

| Distributor tier | 2 Nov run: films | 2 Nov run: effect | Final run: films | Final run: effect |
|---|---|---|---|---|
| independent | 278 | 152% | 207 | 132% |
| major | 322 | 147% | 318 | 144% |
| mini_major | 284 | 150% | 280 | 130% |

## Fairness by distributor tier

2024 test films. Bias below zero means the forecast was too low on average.

| Distributor tier | Run | Films | Median % error | Average bias (% under or over) | Inside 80% range | Tier accuracy | Recommended too small | Recommended too big |
|---|---|---|---|---|---|---|---|---|
| major | 2 Nov run | 58 | 34.7% | -9.3% | 86.2% | 79.3% | 8.6% | 12.1% |
| major | Final run | 56 | 41.5% | -11.7% | 96.4% | 85.7% | 7.1% | 7.1% |
| mini-major | 2 Nov run | 70 | 54.6% | -25.3% | 82.9% | 62.9% | 20.0% | 17.1% |
| mini-major | Final run | 68 | 59.0% | -29.4% | 76.5% | 60.3% | 20.6% | 19.1% |
| independent | 2 Nov run | 130 | 67.8% | -33.3% | 77.7% | 63.8% | 20.0% | 16.2% |
| independent | Final run | 97 | 65.7% | -36.0% | 78.4% | 70.1% | 19.6% | 10.3% |
| all | 2 Nov run | 258 | 55.5% | -26.3% | 81.0% | 67.1% | 17.4% | 15.5% |
| all | Final run | 221 | 57.4% | -28.4% | 82.4% | 71.0% | 16.7% | 12.2% |

## Results by stage

The same 2024 films forecast at three points before release. The stage forecasts were added on 13 November, so the 2 Nov run column comes from that day's run on the 2 November data and models (kept in the same backup).

| Stage | Run | Log RMSE | Median % error | Within 2x | Inside 80% range | Tier accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|
| 5+ weeks out (film facts only) | 2 Nov run | 1.457 | 73.7% | 34.5% | 85.3% | 63.2% | 0.631 |
| 5+ weeks out (film facts only) | Final run | 1.444 | 73.1% | 38.9% | 86.4% | 68.8% | 0.678 |
| 1 to 4 weeks out (facts + buzz from weeks 8 to 5) | 2 Nov run | 1.372 | 66.2% | 41.5% | 83.3% | 65.1% | 0.651 |
| 1 to 4 weeks out (facts + buzz from weeks 8 to 5) | Final run | 1.408 | 68.5% | 43.9% | 81.0% | 67.4% | 0.671 |
| Day before release (facts + buzz to the day before) | 2 Nov run | 1.192 | 55.5% | 50.8% | 81.0% | 67.1% | 0.670 |
| Day before release (facts + buzz to the day before) | Final run | 1.161 | 57.4% | 49.3% | 82.4% | 71.0% | 0.710 |

## Tier mix per year

Films in the model table, by release year. Tiers use peak theaters: limited under 600, standard 600 to 2,499, wide 2,500 and up.

| Year | 2 Nov run: films | limited | standard | wide | Final run: films | limited | standard | wide |
|---|---|---|---|---|---|---|---|---|
| 2018 | 302 | 39.7% | 30.1% | 30.1% | 269 | 39.8% | 26.4% | 33.8% |
| 2019 | 280 | 45.4% | 18.9% | 35.7% | 263 | 44.5% | 17.5% | 38.0% |
| 2020 | 125 | 53.6% | 28.8% | 17.6% | 116 | 54.3% | 27.6% | 18.1% |
| 2021 | 193 | 49.2% | 21.2% | 29.5% | 182 | 50.0% | 20.3% | 29.7% |
| 2022 | 202 | 41.1% | 26.2% | 32.7% | 193 | 41.5% | 24.4% | 34.2% |
| 2023 | 222 | 29.3% | 35.1% | 35.6% | 202 | 28.7% | 32.2% | 39.1% |
| 2024 | 258 | 27.9% | 43.4% | 28.7% | 221 | 29.9% | 37.6% | 32.6% |

## Tests

77 automated tests, all passing (`make test`, run before and after this run).

Made by `scripts/final_results.py`.
