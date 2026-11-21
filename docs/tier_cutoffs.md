# Tier cut-offs: how they sit in the data

Films released 2018 to 2023 that are in the modelling table (1,324 films). 2024 films are left out so this check cannot be tuned to the test year. Tiers use peak theaters: limited below the lower cut-off, wide at or above the upper one, standard in between. Nothing in `config.py` was changed.

Made by `scripts/tier_cutoffs.py`.

## Peak theaters

![Histogram of peak theaters](tier_cutoffs_peak_theaters.png)

Counts per 100-theater bin, 300 to 3,499:

| peak theaters | films |
|---|---|
| 300 to 399 | 73 |
| 400 to 499 | 47 |
| 500 to 599 | 50 |
| 600 to 699 | 46 |
| 700 to 799 | 25 |
| 800 to 899 | 26 |
| 900 to 999 | 22 |
| 1,000 to 1,099 | 27 |
| 1,100 to 1,199 | 6 |
| 1,200 to 1,299 | 22 |
| 1,300 to 1,399 | 11 |
| 1,400 to 1,499 | 12 |
| 1,500 to 1,599 | 12 |
| 1,600 to 1,699 | 12 |
| 1,700 to 1,799 | 16 |
| 1,800 to 1,899 | 7 |
| 1,900 to 1,999 | 15 |
| 2,000 to 2,099 | 19 |
| 2,100 to 2,199 | 21 |
| 2,200 to 2,299 | 14 |
| 2,300 to 2,399 | 16 |
| 2,400 to 2,499 | 23 |
| 2,500 to 2,599 | 20 |
| 2,600 to 2,699 | 15 |
| 2,700 to 2,799 | 21 |
| 2,800 to 2,899 | 22 |
| 2,900 to 2,999 | 11 |
| 3,000 to 3,099 | 33 |
| 3,100 to 3,199 | 20 |
| 3,200 to 3,299 | 17 |
| 3,300 to 3,399 | 19 |
| 3,400 to 3,499 | 24 |

## Share of films per tier by year

### 600 / 2,500 (current)

Percent of each year's films; `films` is the count.

| year | films | limited | standard | wide |
|---|---|---|---|---|
| 2018 | 302 | 39.7 | 30.1 | 30.1 |
| 2019 | 280 | 45.4 | 18.9 | 35.7 |
| 2020 | 125 | 53.6 | 28.8 | 17.6 |
| 2021 | 193 | 49.2 | 21.2 | 29.5 |
| 2022 | 202 | 41.1 | 26.2 | 32.7 |
| 2023 | 222 | 29.3 | 35.1 | 35.6 |
| 2018-2023 | 1,324 | 42.1 | 26.6 | 31.3 |

### 600 / 2,000

Percent of each year's films; `films` is the count.

| year | films | limited | standard | wide |
|---|---|---|---|---|
| 2018 | 302 | 39.7 | 21.5 | 38.7 |
| 2019 | 280 | 45.4 | 11.8 | 42.9 |
| 2020 | 125 | 53.6 | 20.8 | 25.6 |
| 2021 | 193 | 49.2 | 17.1 | 33.7 |
| 2022 | 202 | 41.1 | 21.3 | 37.6 |
| 2023 | 222 | 29.3 | 26.6 | 44.1 |
| 2018-2023 | 1,324 | 42.1 | 19.6 | 38.4 |

### 1,000 / 2,500

Percent of each year's films; `films` is the count.

| year | films | limited | standard | wide |
|---|---|---|---|---|
| 2018 | 302 | 51.0 | 18.9 | 30.1 |
| 2019 | 280 | 51.4 | 12.9 | 35.7 |
| 2020 | 125 | 61.6 | 20.8 | 17.6 |
| 2021 | 193 | 54.9 | 15.5 | 29.5 |
| 2022 | 202 | 49.0 | 18.3 | 32.7 |
| 2023 | 222 | 43.2 | 21.2 | 35.6 |
| 2018-2023 | 1,324 | 51.1 | 17.6 | 31.3 |

## Where the gaps are

- From 300 to 1,099 theaters the counts fall from 73 to between 22 and 46 per 100-theater bin, with no empty stretch. 600 sits on that slope, not in a gap: 95 films are within 100 theaters of it.
- The emptiest single bin between 300 and 3,499 is 1,100 to 1,199 (6 films), a narrow dip just above 1,000.
- The sparsest 500-theater stretch above 1,000 is 1,400 to 1,899: 11.8 films per 100-theater bin, against 20.3 per bin from 2,000 to 4,399.
- From about 2,000 to 4,400 the counts are roughly flat, so 2,500 does not fall in a gap: 43 films are within 100 theaters of it.
- Films within 100 theaters of each candidate cut-off: 600: 95, 1,000: 47, 2,000: 33, 2,500: 43. Fewer films near a cut-off means fewer films whose tier would flip with a small change in theater count.

This note describes the data only. It does not recommend a change.
