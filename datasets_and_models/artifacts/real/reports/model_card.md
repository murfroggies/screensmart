# ScreenSmart model card

Dataset: **real**
Trained: 2026-11-21T07:04:06+00:00 · train 1023 films (2018-2022), validation 202 (2023), test 221 (2024).

2024 was held out from training and tuning, and the final models are scored on it once. Earlier versions of the models were checked against it during development (see Limitations).

## Purpose
Advisory decision support for US theatrical release width. For a film weeks or days from release it returns an opening-weekend forecast with an 80% range, a recommended tier (limited / standard / wide) with a probability, the features that moved the forecast, similar past films, and how the forecast changes across the weekends around the planned date. A person always makes the final call.

## Intended users
Distributor release planners and cinema-chain head-office programmers deciding how wide a film opens. The output is a tier and an opening-weekend range, not a theater count, a run length or a per-cinema screen schedule.

## Not intended for
- Per-cinema screen or showtime scheduling (needs proprietary attendance data).
- Films outside the US domestic market, or re-releases and event screenings.
- Automated decisions with no human review.

## Models
- **Stage One** (opening-weekend gross, log scale): `lightgbm`, chosen on 2023 from a lineup of historical lookup, Ridge, Lasso, random forest, LightGBM, XGBoost, CatBoost and an MLP, all tuned with Optuna on forward-chaining folds.
- **Ranges**: CQR (LightGBM quantiles, conformalised on 2023).
- **Stage Two** (tier): `logistic` on Stage One features plus the out-of-fold Stage One forecast and its band. Probability calibration: none (raw probabilities were better calibrated).
- **Forecast stages**: the dashboard picks a model from the release date. More than 4 weeks out, Stage One and Stage Two are retrained on film facts only; within the last 4 weeks, on facts plus buzz from weeks 8 to 5 before release (the window that has fully happened by then); from the day before release, the main models above. Each is tuned, conformalised and calibrated the same way.
- **Best-weekend finder**: scores the same film on weekday-matched dates up to 8 weeks either side of its release, with each date's season, holidays and calendar competition.

## Performance on 2024 (held out)
| Stage One | Model | Baseline (historical lookup) |
|---|---|---|
| Median absolute % error | 57.4% | 85.7% |
| MAPE | 97.0% | 472.7% |
| RMSE ($M) | 12.65 | 22.40 |
| R² (log scale) | 0.763 | 0.253 |
| Forecast within 2x of actual | 49.3% | 32.6% |

80% range: covers 82.4% of 2024 films; the high end is typically 20.2x the low end.

| Stage Two | 2024 |
|---|---|
| Accuracy | 0.710 |
| Macro F1 | 0.710 |
| F1 limited | 0.740 |
| F1 standard | 0.571 |
| F1 wide | 0.819 |
| Right tier or adjacent | 0.995 |
| Expected calibration error | 0.095 (uncalibrated 0.095) |

## Performance by forecast stage (2024)
| Forecast made | Within 2x | 80% range coverage | Typical range width | Tier accuracy | Macro F1 | ECE |
|---|---|---|---|---|---|---|
| 5+ weeks out: film facts only | 34.5% | 85.3% | 68x | 0.632 | 0.631 | 0.051 |
| 1-4 weeks out: facts + buzz from weeks 8 to 5 | 41.5% | 83.3% | 57x | 0.651 | 0.651 | 0.046 |
| Day before release: facts + buzz to the day before | 50.8% | 81.0% | 23x | 0.671 | 0.670 | 0.045 |

## Fairness across distributor tiers (2024)
| Group | n | Median APE | Bias | Range coverage | Tier accuracy | Under-recommended |
|---|---|---|---|---|---|---|
| all | 221 | 57.4% | -28.4% | 82.4% | 0.710 | 16.7% |
| independent | 97 | 65.7% | -36.0% | 78.4% | 0.701 | 19.6% |
| major | 56 | 41.5% | -11.7% | 96.4% | 0.857 | 7.1% |
| mini_major | 68 | 59.0% | -29.4% | 76.5% | 0.603 | 20.6% |

## Results by genre (2024)
A film counts once per genre; genres under 10 test films are left out.

| Genre | n | Median APE | Range coverage | Tier accuracy |
|---|---|---|---|---|
| Drama | 100 | 64.7% | 74.0% | 0.680 |
| Comedy | 74 | 52.3% | 82.4% | 0.716 |
| Action | 49 | 44.2% | 91.8% | 0.714 |
| Thriller | 48 | 51.6% | 87.5% | 0.625 |
| Horror | 44 | 49.7% | 88.6% | 0.659 |
| Adventure | 34 | 42.5% | 88.2% | 0.794 |
| Fantasy | 25 | 58.3% | 88.0% | 0.720 |
| Science Fiction | 25 | 47.4% | 96.0% | 0.800 |
| Animation | 24 | 65.8% | 79.2% | 0.625 |
| Romance | 21 | 68.9% | 61.9% | 0.714 |
| Family | 20 | 52.4% | 75.0% | 0.950 |
| Crime | 17 | 52.9% | 88.2% | 0.647 |
| History | 14 | 58.2% | 85.7% | 0.571 |
| Mystery | 14 | 73.6% | 85.7% | 0.786 |
| Music | 10 | 81.4% | 80.0% | 0.700 |

## Causal estimate under different definitions of 'wide'
| Treatment defined by | Films | Causal forest ATE | AIPW ATE (overlap) |
|---|---|---|---|
| Peak theaters (main analysis) | 805 | +136% | +154% |
| Opening-weekend theaters | 723 | +107% | +145% |
| Peak, excluding films that changed tier after opening | 713 | +136% | +150% |

## Causal estimate with and without late buzz as a control
| Controls | Films | Causal forest ATE | AIPW ATE (overlap) |
|---|---|---|---|
| All signals (main analysis) | 805 | +136% | +154% |
| Without Google Trends | 805 | +153% | +115% |
| Film facts only, no public signals | 805 | +271% | +376% |

## Data
US theatrical releases 2018-2024 (earlier films used only as history for star power and franchise features). Source coverage: tmdb 97%, wikipedia 88%, trends 99%, youtube 97%, reddit not collected, omdb 93%.

Exclusions, in order:
- rolled up from box office file: 7318 films left
- peak theaters < 25 (festival / qualifying runs): removed 1477, 5841 films left
- missing opening gross or theaters: removed 412, 5429 films left
- anomaly screen (see anomaly_review.csv): removed 429, 5000 films left
- study window 2018-2024 (earlier films kept only as history for star power and franchise): 1446 films left

## Limitations and ethical notes
- Box office is heavy-tailed; the forecast is a range, not a promise. Use the range, not the point.
- Stage One forecasts the opening a film would get under *historical* allocation behaviour; it is not a counterfactual for a different width. The causal analysis addresses that question separately and rests on unconfoundedness, which cannot be verified (see the Rosenbaum bounds and placebo tests).
- Tier labels come from what programmers actually did, so the recommender inherits past practice, including any past under-allocation of smaller distributors; the fairness table monitors this.
- 2024 was checked against earlier versions of the models during development, so choices made along the way may have been nudged by it, and the 2024 results may be a little better than a truly fresh test would show.
- YouTube view, like and comment counts are totals at collection time (November 2026), not the counts on release day.
- Reddit was not collected: Reddit's API now needs approval for new apps, and approval was not granted in time. TikTok is not covered (no reliable open access).
- Google Trends searches for titles that are common words (for example 'Together') also pick up unrelated searches.
- Google Trends in weeks 8 to 5 is scaled against the same weeks of an anchor term, but Trends rounds to whole numbers relative to a later peak, so some big films read as zero this early.
- Best-weekend comparisons are associations in past releases, not causal effects: studios keep the strongest dates for their strongest films. Competition after the release calendar ends is unknown and treated as typical.
- Critic scores are not used as features (they often appear only at release).
- Tier thresholds (600 / 2,500) are provisional and should be confirmed against the peak-theater histogram.
