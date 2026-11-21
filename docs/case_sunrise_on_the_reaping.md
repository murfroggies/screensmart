# Case study: The Hunger Games: Sunrise on the Reaping

A real forecast for a film the models have never seen. It opened in US cinemas on Friday 20 November 2026
(Lionsgate). The forecasts below were made on Saturday 21 November 2026 with only what was known by each point,
using the dashboard's own code (`predict.Forecaster`). Filling in the dashboard form with the inputs below gives
the same numbers; this was checked by running the dashboard with them. No model was retrained or changed.

## Actual opening weekend

Actual opening weekend (Fri 20 to Sun 22 November 2026): __________ &nbsp; Peak theaters: __________ &nbsp; Source: __________

## Inputs, exactly as typed into the dashboard

Start with **Or choose any film: ＋ New film**.

### Film tab

| Field | Value | Where it came from |
|---|---|---|
| When is this forecast made? | Day before release (also 5+ weeks before, 1 to 4 weeks before) | The three stages compared below |
| Title | The Hunger Games: Sunrise on the Reaping | |
| Release date | 2026/11/20 | Box Office Mojo release calendar |
| Distributor | Lionsgate | The spelling the data uses most for Lionsgate (291 films) |
| Genres | Science Fiction, Action, Adventure | TMDb (id 1300968) |
| Rating | PG-13 | TMDb, US certification |
| Runtime (min) | 158 | TMDb |
| Budget ($M) | 185 | TMDb |
| English-language film | On | TMDb (original language: English) |
| Lead cast | Joseph Zada, Mckenna Grace, Ralph Fiennes | TMDb, top three billed |
| Director | Francis Lawrence | TMDb |
| Franchise | The Hunger Games – New Trilogy Collection | Pick this from the list. See note 1. |
| Previous entry's opening ($M) | blank | Not needed: the model finds The Ballad of Songbirds & Snakes (2023, $44.7M opening) in its data |

Type the title, release date and distributor; "Fill from TMDb" then fills the genres, rating, runtime, budget,
language, cast and director, and sets Franchise to "(new franchise not in data)" (see note 1). The TMDb record was
checked against the film: director Francis Lawrence, 158 minutes, PG-13. It is the right film, so no TMDb override
was needed.

Note 1. TMDb now calls the series "The Hunger Games Prequel Collection". The model's data knows it under its
earlier name, "The Hunger Games – New Trilogy Collection", which lists both The Ballad of Songbirds & Snakes and this
film. "Fill from TMDb" therefore sets Franchise to "(new franchise not in data)"; change it to the New Trilogy
Collection so the model uses the earlier film's opening.

### Buzz tab, Day before release

| Field | Value | Where it came from |
|---|---|---|
| Wikipedia: Views, last 4 weeks | 867380 | "Fetch live" (`fetch_wikipedia`): article "The Hunger Games: Sunrise on the Reaping", 23 Oct to 19 Nov 2026, including titles that redirect to it |
| Wikipedia: Views, last week | 454991 | Same, 13 to 19 Nov 2026 |
| Advanced: Wikipedia growth | 1.1969 | Same ("Fetch live" fills it exactly) |
| Google Trends | Upload `docs/case_sunrise_on_the_reaping_google_trends.csv` | See note 2. Fills Peak interest 29.84, Average interest 8.78, 4-week slope 7.36 under Advanced |
| YouTube: Trailer link | https://www.youtube.com/watch?v=fS35YSjopjE | See note 3 |
| YouTube: Views / Likes / Comments | 19434562 / 116485 / 5916 | "Fetch counts" (`fetch_youtube`), read 21 Nov 2026 |
| Advanced: Days from trailer to release | 220 | Trailer posted 13 Apr 2026 |

### Buzz tab, 1 to 4 weeks before

| Field | Value | Where it came from |
|---|---|---|
| Wikipedia: Views, weeks 8 to 5 before | 215612 | "Fetch live", 25 Sep to 22 Oct 2026 |
| Wikipedia: Views, week 5 before | 64978 | Same, 16 to 22 Oct 2026 |
| Advanced: Wikipedia growth | 0.2578 | Same |
| Google Trends | Upload the same CSV | Fills Peak interest 4.21, Average interest 3.66, Slope 0.42 under Advanced (weeks 8 to 5) |

At 5+ weeks before, the model uses film facts only, so the Buzz tab is not used.

Note 2. Google Trends was read with the same query, anchor term, dates and functions as the training collector:
"The Hunger Games: Sunrise on the Reaping movie" against "movie tickets", United States, daily from 25 September to
19 November 2026 (release minus 56 days to minus 1 day), on 21 November 2026. Google blocked the first request;
the collector's 60-second wait then worked. The CSV is in the format Google Trends downloads. The dashboard's
upload gives exactly the values the training code computes from the same data (peak 29.836, average 8.775,
slope 7.355; weeks 8 to 5: peak 4.212, average 3.665, slope 0.421). The "Open Google Trends" link in the dashboard
opens the same query, but Google may scale a new download slightly differently.

Note 3. The trailer was picked with the collector's rule: a YouTube search for "The Hunger Games: Sunrise on the
Reaping official trailer", published from 300 days before the buzz window up to the day before release, top 5
results, then `pick_trailer`. It chose "The Hunger Games: Sunrise on the Reaping (2026) Official Trailer – Joseph
Zada" on the Lionsgate Movies channel. The other candidates were Trailer 2, a fan-edit trailer and two re-uploads.
The counts were read the day after release, as the training data's counts were also read after release; on the day
before they would have been a little lower.

### Same weekend tab

| Field | Value | Where it came from |
|---|---|---|
| Films opening | 2 | See note 4 |
| Major-studio openings | 0 | |
| Same-genre openings | 0 | |

Note 4. The model's release calendar ends in January 2025, so these were typed in. Source: Box Office Mojo's
domestic release calendar for the week of 16 to 22 November 2026
(https://www.boxofficemojo.com/calendar/2026-11-16/), the same source as the training data. The model counts other
films opening in the same Monday to Sunday week that its cleaned data would keep: releases that reach at least 25
theaters, without re-releases or event screenings. For Wicked's week in 2024, for example, it counted only the two
other films with sizeable releases. That leaves the two other wide releases: I Play Rocky (Amazon MGM Studios) and
Paper Tiger (Neon). Both distributors count as mini-majors, so major-studio openings is 0, and neither film's first
genre is Science Fiction (TMDb: Drama and Crime). Left out: The Host and Rate It X (re-releases), A Beautiful Mind
(25th anniversary), BTS live viewings and GIANT - The Play (event screenings from Trafalgar Releasing), and ten
limited releases that may not reach 25 theaters. If Elsinore (Focus Features) or another limited release expands
past 25 theaters, the true count would be 3 or more.

## Forecasts

Tier ranges for the check: a wide release usually opens between $5.4M and $72M (10th to 90th percentile of 2018 to
2023 films). Amounts are rounded to two significant figures, as the dashboard shows them.

| | 5+ weeks before | 1 to 4 weeks before | Day before release |
|---|---|---|---|
| Likely opening (80% range) | $15M to $130M | $11M to $130M | $9.0M to $150M |
| Central estimate | $38M | $42M | $52M |
| Recommended tier | Wide (2,500+ theaters) | Wide | Wide |
| Probability of that tier | 85% | 99% | 99% |
| Other tiers | Standard 14%, limited 1% | Standard 1%, limited under 1% | Standard 1%, limited under 1% |
| Confidence | High | High | High |
| Tier check | Passes: $38M is inside $5.4M to $72M | Passes | Passes |
| Missing details | None | None | None |
| Track record on 2024 films | Within 2x of the real opening 39% of the time | 44% | 49% |

Unrounded central estimates: $38.1M, $41.8M and $51.7M.

### Top reasons

The effect of each factor on this forecast, starting from a typical film (one line per field, as the dashboard
shows them; the dashboard rounds the $185M budget to $180M in its labels).

**5+ weeks before (film facts only)**
- Lifts: Budget $185M (+498%), previous franchise film's opening (+53%), runtime 158 min (+35%)
- Drags: distributor isn't a major (−7%), year-end release (−7%), post-pandemic period (−5%)

**1 to 4 weeks before (facts plus buzz from weeks 8 to 5)**
- Lifts: Budget $185M (+328%), Wikipedia views in week 5 before (+51%), Wikipedia views in weeks 8 to 5 (+45%)
- Drags: year-end release (−7%), distributor isn't a major (−5%), mini-major distributor (−4%)

**Day before release (facts plus buzz to the day before)**
- Lifts: Wikipedia views in the last week (+334%), Budget $185M (+101%), Wikipedia views over the last 4 weeks
  (+54%)
- Drags: year-end release (−7%), post-pandemic period (−7%), trailer comments (−5%)

### Missing details

None at any stage: budget, cast, director and all buzz were filled in. Reddit was not collected for training, so the
model never uses it.

## How to read this

- The forecast rises as release nears ($38M, then $42M, then $52M) because the buzz in the last weeks was strong:
  Wikipedia views in the final week (455,000) were more than half of the four-week total.
- The range is wide at every stage. On 2024 films, forecasts made the day before release were within 2x of the real
  opening about half the time. Treat $9.0M to $150M as the plausible span, not $52M as a promise.
- For reference only, not used by the model: the previous film, The Ballad of Songbirds & Snakes (2023), opened to
  $44.7M on 3,776 theaters.
