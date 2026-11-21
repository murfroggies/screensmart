# ScreenSmart data dictionary

Generated from the `real` dataset (1,446 films, 2018-2024).
A column with one distinct value has no data behind it yet and cannot affect the models.

## Target

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `log_opening` | Box Office Mojo export | Log of Fri-Sun opening-weekend gross in dollars. Stage One target; winsorised at 0.5%/99.5% in training only. | 100.0% | 1,444 |
| `tier` | Box Office Mojo export | Stage Two target. Peak theaters: limited < 600, standard up to 2,499, wide 2,500+. | 100.0% | 3 |

## Causal outcome

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `log_total` | Box Office Mojo export | Log of total domestic gross. Used only in the causal analysis, for films with at least 120 days of data. | 100.0% | 1,446 |

## Causal treatment check

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `opening_theaters` | Box Office Mojo export | Most theaters during the opening weekend. Never a model input. | 100.0% | 949 |

## Tier definition

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `peak_theaters` | Box Office Mojo export | Most theaters at any point in the run. Never a model input. | 100.0% | 1,079 |

## Negative control

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `wiki_views_early` | Wikipedia | Page views 29-56 days before release. Never a model input; placebo outcome in the causal analysis. | 83.3% | 1,195 |

## Film attribute

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `n_genres` | TMDb | Number of genres listed. | 100.0% | 8 |
| `runtime` | TMDb | Runtime in minutes. | 97.2% | 113 |
| `is_english` | TMDb | 1 if the original language is English (unknown counts as English). | 100.0% | 2 |
| `log_budget` | TMDb | Log of production budget in dollars. Budgets of $1,000 or less are treated as missing. | 61.3% | 230 |
| `star_power` | TMDb + Box Office Mojo export | Best shrunk prior-average log opening among lead cast and director, using only earlier films (shrinkage K=3). | 97.2% | 949 |
| `star_known` | TMDb + Box Office Mojo export | How many of the lead cast and director have an earlier film in the data. | 100.0% | 6 |
| `genre_action` | TMDb | 1 if the film lists the genre Action. | 100.0% | 2 |
| `genre_adventure` | TMDb | 1 if the film lists the genre Adventure. | 100.0% | 2 |
| `genre_animation` | TMDb | 1 if the film lists the genre Animation. | 100.0% | 2 |
| `genre_comedy` | TMDb | 1 if the film lists the genre Comedy. | 100.0% | 2 |
| `genre_crime` | TMDb | 1 if the film lists the genre Crime. | 100.0% | 2 |
| `genre_documentary` | TMDb | 1 if the film lists the genre Documentary. | 100.0% | 2 |
| `genre_drama` | TMDb | 1 if the film lists the genre Drama. | 100.0% | 2 |
| `genre_family` | TMDb | 1 if the film lists the genre Family. | 100.0% | 2 |
| `genre_fantasy` | TMDb | 1 if the film lists the genre Fantasy. | 100.0% | 2 |
| `genre_history` | TMDb | 1 if the film lists the genre History. | 100.0% | 2 |
| `genre_horror` | TMDb | 1 if the film lists the genre Horror. | 100.0% | 2 |
| `genre_music` | TMDb | 1 if the film lists the genre Music. | 100.0% | 2 |
| `genre_mystery` | TMDb | 1 if the film lists the genre Mystery. | 100.0% | 2 |
| `genre_romance` | TMDb | 1 if the film lists the genre Romance. | 100.0% | 2 |
| `genre_science_fiction` | TMDb | 1 if the film lists the genre Science Fiction. | 100.0% | 2 |
| `genre_thriller` | TMDb | 1 if the film lists the genre Thriller. | 100.0% | 2 |
| `genre_war` | TMDb | 1 if the film lists the genre War. | 100.0% | 2 |
| `genre_western` | TMDb | 1 if the film lists the genre Western. | 100.0% | 2 |
| `rating_g` | TMDb / OMDb | 1 if the US rating is G; unknown ratings count as NR. | 100.0% | 2 |
| `rating_pg` | TMDb / OMDb | 1 if the US rating is PG; unknown ratings count as NR. | 100.0% | 2 |
| `rating_pg13` | TMDb / OMDb | 1 if the US rating is PG13; unknown ratings count as NR. | 100.0% | 2 |
| `rating_r` | TMDb / OMDb | 1 if the US rating is R; unknown ratings count as NR. | 100.0% | 2 |
| `rating_nr` | TMDb / OMDb | 1 if the US rating is NR; unknown ratings count as NR. | 100.0% | 2 |

## Franchise history

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `is_franchise` | TMDb collections | 1 if another film in the same TMDb collection was released before this one (sequels made later do not count). Without the collection parts: an earlier entry in the box office history. | 100.0% | 2 |
| `franchise_prev_log_open` | TMDb + Box Office Mojo export | Log opening of the most recent earlier film in the same collection. | 11.0% | 159 |
| `franchise_n_prior` | TMDb + Box Office Mojo export | Number of earlier films in the same collection. | 100.0% | 9 |

## Holiday and timing

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `days_to_holiday` | Calendar (holidays package) | Days to the nearest federal holiday, Valentine's Day, Easter or Halloween. | 100.0% | 31 |
| `holiday_window` | Calendar (holidays package) | 1 if within 3 days of such a holiday. | 100.0% | 2 |
| `summer` | Calendar (holidays package) | 1 if released May to August. | 100.0% | 2 |
| `year_end` | Calendar (holidays package) | 1 if released from 15 November to 31 December. | 100.0% | 2 |
| `month_sin` | Calendar (holidays package) | Release month, circular encoding (sine). | 100.0% | 11 |
| `month_cos` | Calendar (holidays package) | Release month, circular encoding (cosine). | 100.0% | 11 |
| `midweek_open` | Calendar (holidays package) | 1 if the first day in release is Monday to Thursday. | 100.0% | 2 |
| `pandemic` | Calendar (holidays package) | 1 if released 2020-03-13 to 2021-06-30. | 100.0% | 2 |
| `post_pandemic` | Calendar (holidays package) | 1 if released after 2021-06-30. | 100.0% | 2 |

## Release context

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `n_openings_same_weekend` | Box Office Mojo export | Other films opening the same weekend. | 100.0% | 10 |
| `n_major_openings_same_weekend` | Box Office Mojo export | Other major-studio films opening the same weekend. | 100.0% | 5 |
| `n_same_genre_same_weekend` | Box Office Mojo export + TMDb | Other films with the same primary genre opening the same weekend. | 100.0% | 4 |

## Public preference: search

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `trends_peak` | Google Trends | Log of peak weekly US interest in the 8 weeks before release, as a ratio to a fixed anchor term ('movie tickets'). | 100.0% | 1,233 |
| `trends_mean` | Google Trends | Log of mean weekly interest over the same 8 weeks, as the same ratio. | 100.0% | 1,240 |
| `trends_slope` | Google Trends | Signed log of the slope of that ratio over the last 4 weeks before release. | 100.0% | 1,220 |

## Public preference: trailer

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `log_yt_views` | YouTube | Log trailer views. Counts are as of collection, not release day (known limitation). | 97.7% | 1,413 |
| `log_yt_likes` | YouTube | Log trailer likes, as of collection. | 96.7% | 1,327 |
| `log_yt_comments` | YouTube | Log trailer comments, as of collection. | 96.1% | 1,038 |
| `yt_like_ratio` | YouTube | (likes + 1) / (views + 100). | 96.7% | 1,397 |
| `yt_days_before` | YouTube | Days from trailer upload to release. | 97.7% | 228 |

## Public preference: social

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `log_reddit_posts` | Reddit | Log posts naming the film in r/movies, r/boxoffice and r/trailers in the last 4 weeks before release. | 0.0% | 0 |
| `log_reddit_comments` | Reddit | Log comments on those posts. | 0.0% | 0 |
| `reddit_sentiment` | Reddit | Mean VADER compound sentiment of those post titles. | 0.0% | 0 |

## Public preference: attention

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `log_wiki_views_28d` | Wikipedia | Log page views in the 28 days before release. | 86.6% | 1,251 |
| `log_wiki_views_7d` | Wikipedia | Log page views in the 7 days before release. | 86.6% | 1,243 |
| `wiki_growth` | Wikipedia | Log ratio of mean daily views in the last week to the three weeks before it. | 85.5% | 1,236 |

## Early reception

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `rt_score` | OMDb | Rotten Tomatoes score. Off by default: often only known at release. | 82.4% | 96 |
| `metacritic` | OMDb | Metacritic score. Off by default: often only known at release. | 76.8% | 82 |

## Distributor

| Column | Source | Definition | Complete | Distinct |
|---|---|---|---|---|
| `dist_major` | Config mapping | 1 if the distributor is in the major tier (see config.py). | 100.0% | 2 |
| `dist_mini_major` | Config mapping | 1 if the distributor is in the mini-major tier (see config.py). | 100.0% | 2 |
| `dist_independent` | Config mapping | 1 if the distributor is in the independent tier (see config.py). | 100.0% | 2 |

## Columns learned during training

- `distname_<distributor>`: one-hot for each distributor with at least 15 training films; all others share `distname_other`. Learned from the training years.
- `missing_<family>`: 1 when a feature family was blank for this film. Blank values are filled with the median for the film's distributor tier, from the training years.
- Stage Two also receives `pred_log_open` (the Stage One forecast, out-of-fold for training years) and `band_<range>` (its dollar band).
