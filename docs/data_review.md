# Data review: cleaning the box office file

Every rule applied to the Box Office Mojo daily file before modelling, with how many films it touched per split. Made by `scripts/data_review.py` after `screensmart build`; counts are for the current build.

Splits: train 2018 to 2022, validation 2023, test 2024. Films outside 2018 to 2024 are kept only as history for star power and franchise features.

## 1. Fixes to how daily rows become films

These change a film's numbers rather than remove it. Counts are films in the roll-up; in brackets, those still in the final data.

| Fix | Train 2018-22 | Validation 2023 | Test 2024 | History (before 2018, 2025) |
|---|---|---|---|---|
| Title merge: one film filed under two spellings is joined. Same distributor; titles equal once case and punctuation are removed, or the shorter one at the start or end of the longer one with no number, "part" or "re-release" in the extra words; dates overlapping or within 7 days. Same date under both: the larger figure is kept, never the sum. | 4 (3) | 2 (2) | 1 (1) | 0 (0) |
| Preview screenings: a run that starts with at most 2 days of records, then 3 or more days with none, in under half the theaters of the busiest day in the week after the gap. The release date and opening weekend come from after the gap; preview money stays in the total. | 11 (2) | 3 (0) | 2 (1) | 17 (4) |

Merged films: The Hitman's Wife's Bodyguard (+ "Hitman's Wife's Bodyguard"); The Loneliest Whale: The Search for 52 (+ "The Loneliest Whale: the Search for 52"); Jurassic World Dominion (+ "Jurassic World: Dominion"); Mrs Harris Goes to Paris (+ "Mrs. Harris Goes to Paris"); The Covenant (+ "Guy Ritchie's the Covenant"); Big George Foreman: The Miraculous Story of the Once and Future Heavyweight Champion of the World (+ "Big George Foreman"); Kraven the Hunter (+ "Kraven: The Hunter").

Previews split off, films in the final data: Finding Neverland (19 Nov 2004, opening $0.8M); Black Book (13 Apr 2007, opening $0.2M); Home of the Brave (11 May 2007, opening $0.0M); Jumanji: Welcome to the Jungle (20 Dec 2017, opening $36.2M); Hotel Transylvania 3: Summer Vacation (13 Jul 2018, opening $44.1M); Aquaman (19 Dec 2018, opening $67.9M); A Different Man (25 Sep 2024, opening $0.1M).

## 2. Removed before the anomaly screen

| Rule | Train 2018-22 | Validation 2023 | Test 2024 | History (before 2018, 2025) | All |
|---|---|---|---|---|---|
| Peak theaters under 25 (festival and qualifying runs) | 415 | 68 | 73 | 921 | 1,477 |
| No opening gross or theaters | 203 | 34 | 24 | 151 | 412 |

## 3. Anomaly screen

A film can break several rules. "Flagged" counts every film the rule caught; "only rule" counts films no other rule caught, so it shows what the rule adds.

| Rule | Default | Train 2018-22 | Validation 2023 | Test 2024 | History (before 2018, 2025) | All | Only rule (all splits) |
|---|---|---|---|---|---|---|---|
| Title looks like an event screening (opera, concert, anniversary, re-release...) | remove | 155 | 12 | 19 | 47 | 233 | 110 |
| Released by an event-cinema distributor (Fathom Events, Trafalgar Releasing) | remove | 156 | 7 | 19 | 10 | 192 | 25 |
| Runtime outside 40 to 240 minutes | remove | 3 | 0 | 0 | 7 | 10 | 7 |
| Opening weekend incomplete in the box office file | remove | 146 | 14 | 29 | 41 | 230 | 59 |
| Fewer than 3 days of box office data (unless cut off by the end of the file) | remove | 118 | 6 | 15 | 18 | 157 | 8 |
| Opening earnings per theater far from films on a similar number of theaters | remove | 7 | 1 | 0 | 1 | 9 | 2 |
| Opening gross zero or below | remove | 0 | 0 | 0 | 0 | 0 | 0 |
| Unusual mix of numbers (Isolation Forest): listed for review, kept | keep | 20 | 2 | 1 | 32 | 55 | 44 |

| Rule | Train 2018-22 | Validation 2023 | Test 2024 | History (before 2018, 2025) | All |
|---|---|---|---|---|---|
| Removed by the screen (after manual decisions) | 245 | 32 | 57 | 95 | 429 |
| Flagged but kept | 20 | 3 | 1 | 28 | 52 |

## 4. Manual decisions

From `data/manual/anomaly_decisions_real.csv` (keep or remove, any film):

| Film | Decision | Reason |
|---|---|---|
| Brittany Runs a Marathon (2019) | keep | A real Amazon Studios film, caught by the word "marathon" in the event-title rule. |
| The Covenant (2023) | keep | A real release, removed only because TMDb matched a different film with the same title (a short film, or one with no runtime). The right TMDb film is now set by id. |
| Go West (2023) | keep | A real release, removed only because TMDb matched a different film with the same title (a short film, or one with no runtime). Its wrong TMDb data is dropped. |
| The Crossing (2019) | keep | A real release, removed only because TMDb matched a different film with the same title (a short film, or one with no runtime). Its wrong TMDb data is dropped. |
| Shine (2018) | keep | A real release, removed only because TMDb matched a different film with the same title (a short film, or one with no runtime). Its wrong TMDb data is dropped. |
| Godzilla Minus One (2024) | remove | A re-release whose title does not say so. |
| Alita: Battle Angel (2020) | remove | A re-release whose title does not say so. |
| American Underdog (2021) | keep | Opened on Saturday 25 Dec 2021 (Christmas Day), so a Saturday first day is real, not a missing Friday. |
| A Journal for Jordan (2021) | keep | Opened on Saturday 25 Dec 2021 (Christmas Day), so a Saturday first day is real, not a missing Friday. |
| Sight (2024) | keep | A real Angel Studios release directed by Andrew Hyatt, removed only because TMDb's title search picked a 10-minute short (the same problem as The Covenant). The right TMDb film is now set by id. |

From `data/manual/match_decisions_real.csv` (uncertain title matches):

| Film | Source | Decision | Reason |
|---|---|---|---|
| Jesus (2024) | tmdb | drop | Wrong TMDb match ("Jesus 2", 2025): TMDb data dropped. |
| High School (2012) | tmdb | drop | Wrong TMDb match ("High School Trap"): TMDb data dropped. |
| Go West (2023) | tmdb | drop | TMDb matched a different film with the same title: TMDb data dropped. |
| The Crossing (2019) | tmdb | drop | TMDb matched a different film with the same title: TMDb data dropped. |
| Shine (2018) | tmdb | drop | TMDb matched a different film with the same title: TMDb data dropped. |

The other 21 uncertain TMDb matches were checked and are correct (marked keep).

From `data/manual/tmdb_overrides_real.csv`, used instead of a title search: The Covenant (2023) uses TMDb's "Guy Ritchie's The Covenant" (id 882569), and Sight (2024) uses TMDb's "Sight" directed by Andrew Hyatt (id 1057006).

From `data/manual/wikipedia_overrides_real.csv`: Sight (2024) reads page views from "Sight (2024 film)", the article's title in the eight weeks before release. It was later renamed "Sight (2023 film)". The other Wikipedia fixes are in section 5.

Kept as the rules decide:

- Films with "YYYY Re-release" in the title stay excluded. This also drops a few foreign films whose first US release Box Office Mojo labels that way (Cold War, Arctic, Mary Magdalene).
- Films removed for earning under $100 per theater on opening weekend stay removed: their cinema release was a token one alongside video on demand.
- The event-cinema rule also removes a few story films that Fathom Events booked as limited events, such as Winnie the Pooh: Blood and Honey and Lifemark. This is on purpose: an event booking is not the weekly allocation decision ScreenSmart models.

## 5. Wikipedia page views

Wikimedia counts a visit to a redirect only under the redirect's title, not under the article it leads to. A film whose article was renamed after release had its pre-release views on the old title, so they were missed. The collector now adds the daily views of every title that redirects to the film's article. A day with no data on any title stays missing.

Some release-time titles later became disambiguation pages, so they are no longer redirects. `data/manual/wikipedia_overrides_real.csv` can add such titles (`extra_titles`) and leave out a title that was a different page at the time (`exclude`). Every entry was checked against the article's move history.

Study films (train, validation and test). "Low" means a film on 2,000+ theaters whose 4-week views per opening dollar are under a tenth of the usual, which usually means the views were not found.

| | Before | With redirects | Now |
|---|---|---|---|
| No Wikipedia data | 194 | 171 | 171 |
| Some data but under 56 days | 114 | 95 | 93 |
| Low (2,000+ theaters) | 20 | 10 | 2 |

Counting redirects changed the Wikipedia numbers of 677 of 1,446 study films.

Manual entries (views in the 28 days before release, and in days 29 to 56 before):

| Film | Split | Fix | 28 days, before | 28 days, with redirects | 28 days, now | Days 29-56, before | Days 29-56, now |
|---|---|---|---|---|---|---|---|
| Alpha (2018) | train | Adds "Alpha (film)", the article's title until 2019. It is now a disambiguation page. | none | 401 | 127,719 | none | 28,570 |
| Escape Room (2019) | train | Adds "Escape Room (film)", the article's title from May 2018 to 2021. It is now a disambiguation page. | none | 57 | 154,720 | none | 38,165 |
| Love Again (2023) | val | Adds "Love Again (film)", the article's title from Nov 2022 to 2025. It is now a disambiguation page. | none | 8 | 112,016 | none | 42,868 |
| Ma (2019) | train | Adds "Ma (film)", the article's title until 2023. It is now a disambiguation page. | 2,248 | 2,248 | 602,463 | 1,098 | 103,537 |
| Anna (2019) | train | Adds "Anna (2019 film)", the article's title from Apr 2019 to 2021. It is now a disambiguation page. | none | 2,035 | 145,880 | none | 30,450 |
| Air (2023) | val | Adds "Air (2023 film)", the article's title from Jan 2023 to 2024. It is now a disambiguation page. | none | 413 | 458,410 | none | 337,396 |
| Tarot (2024) | test | Adds "Tarot (2024 film)", the article's title from Jan to Jul 2024. It is now a disambiguation page. | none | 89 | 122,748 | none | 39,953 |
| The Protege (2021) | train | Was matched to a 2007 Hong Kong film. Now reads "The Protégé", the 2021 film's article. | 2,651 | 2,677 | 75,166 | 1,727 | 26,599 |
| Clifford the Big Red Dog (2021) | train | Was matched to the franchise article. Now reads "Clifford the Big Red Dog (film)". | 55,185 | 61,761 | 118,780 | 19,917 | 68,053 |
| Get Out (2018) | train | Leaves out "Get Out" and "Get out" up to 17 Dec 2017: "Get Out" was a disambiguation page until the film's article moved there, and "Get out" pointed to it. | 931,790 | 1,020,524 | 1,020,524 | 144,816 | 598,823 |
| Sanju (2018) | train | Leaves out "Sanju" up to 31 May 2018: it pointed to the village article Sanjoo until the film's article moved there. | 513,810 | 639,841 | 639,841 | 1,542 | 462,878 |

The two films still low are concert films (Taylor Swift: The Eras Tour and Renaissance: A Film by Beyoncé), whose views are probably just low for their opening gross.

## 6. Result

| | Train 2018-22 | Validation 2023 | Test 2024 |
|---|---|---|---|
| Films in the model table | 1,023 | 202 | 221 |
| limited | 458 | 58 | 66 |
| standard | 233 | 65 | 83 |
| wide | 332 | 79 | 72 |

Before this cleaning:

| | Train 2018-22 | Validation 2023 | Test 2024 |
|---|---|---|---|
| Films in the model table | 1,102 | 222 | 258 |
| limited | 492 | 65 | 72 |
| standard | 274 | 78 | 112 |
| wide | 336 | 79 | 74 |
