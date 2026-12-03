import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from screensmart import config
from screensmart.acquire.boxoffice import _resolve, films_from_daily, opening_weekend_window
from screensmart.causal import match, rosenbaum_bounds
from screensmart.dataset import forward_chain_folds
from screensmart.features import FeatureTransformer, days_to_nearest_holiday, franchise_history, star_power
from screensmart.stage1 import HistoricalLookup, conformal_qhat
from screensmart.utils import distributor_tier, normalize_title, parse_money, tier_from_theaters


def test_normalize_title():
    assert normalize_title("The Batman") == normalize_title("Batman, The") == "batman"
    assert normalize_title("Rocky II") == "rocky 2"
    assert normalize_title("Amélie") == "amelie"
    assert normalize_title("Fast & Furious") == "fast and furious"


def test_parse_money():
    assert parse_money("$1,234,567") == 1234567
    assert np.isnan(parse_money("-"))
    assert parse_money(12.5) == 12.5


@pytest.mark.parametrize("day,expected_friday", [
    ("2024-03-01", "2024-03-01"),  # Friday
    ("2024-02-28", "2024-03-01"),  # Wednesday -> following Fri-Sun
    ("2024-03-02", "2024-03-01"),  # Saturday -> that weekend
])
def test_opening_weekend_window(day, expected_friday):
    fri, sun = opening_weekend_window(pd.Timestamp(day))
    assert fri == pd.Timestamp(expected_friday) and (sun - fri).days == 2


def test_films_from_daily_rolls_up_fri_to_sun():
    days = pd.date_range("2024-02-28", periods=12)  # Wed start
    df = pd.DataFrame({"date": days, "title": "Film", "gross": 100.0, "theaters": [3000] * 5 + [3500] * 7,
                       "distributor": "Universal Pictures"})
    out = films_from_daily(df, _resolve(df, None)).iloc[0]
    assert out["release_date"] == pd.Timestamp("2024-02-28")
    assert out["opening_gross"] == 300  # Fri, Sat, Sun only
    assert out["peak_theaters"] == 3500
    assert out["total_gross"] == 1200


def test_tiers_and_distributors():
    assert tier_from_theaters(599) == "limited"
    assert tier_from_theaters(600) == "standard"
    assert tier_from_theaters(2499) == "standard"
    assert tier_from_theaters(2500) == "wide"
    assert distributor_tier("Warner Bros.") == "major"
    assert distributor_tier("A24") == "mini_major"
    assert distributor_tier("Kino Lorber") == "independent"


def test_star_power_uses_only_earlier_films():
    history = pd.DataFrame({
        "release_date": pd.to_datetime(["2019-01-04", "2020-01-03", "2021-01-01"]),
        "opening_gross": [1e8, 1e8, 1e3], "cast": ["Star", "Star", "Other"], "director": ["", "", ""],
    })
    films = pd.DataFrame({"release_date": pd.to_datetime(["2019-01-04", "2020-06-05"]),
                          "cast": ["Star", "Star"], "director": ["", ""]})
    sp = star_power(films, history)
    global_mean = np.log(history["opening_gross"]).mean()
    assert sp["star_power"].iloc[0] == pytest.approx(global_mean)  # same-day film is not "earlier"
    assert sp["star_known"].iloc[0] == 0
    assert sp["star_power"].iloc[1] > global_mean and sp["star_known"].iloc[1] == 1


def test_franchise_history_looks_back_only():
    history = pd.DataFrame({"release_date": pd.to_datetime(["2018-05-04", "2021-05-07"]),
                            "opening_gross": [5e7, 9e7], "collection": ["X", "X"]})
    films = pd.DataFrame({"release_date": pd.to_datetime(["2021-05-07"]), "collection": ["X"]})
    fh = franchise_history(films, history)
    assert fh["franchise_prev_log_open"].iloc[0] == pytest.approx(np.log(5e7))
    assert fh["franchise_n_prior"].iloc[0] == 1


def test_holiday_distance():
    assert days_to_nearest_holiday(pd.Timestamp("2024-12-25")) == 0
    assert days_to_nearest_holiday(pd.Timestamp("2024-11-27")) == 1  # day before Thanksgiving


def test_feature_transformer_imputes_and_flags():
    X = pd.DataFrame({"log_budget": [17.0, np.nan, 15.0, np.nan], "runtime": [100, 110, 90, 95]})
    g = pd.Series(["major", "major", "independent", "independent"])
    tf = FeatureTransformer(["log_budget", "runtime"]).fit(X, g)
    out = tf.transform(X, g)
    assert out["log_budget"].tolist() == [17.0, 17.0, 15.0, 15.0]
    assert out["missing_budget"].tolist() == [0, 1, 0, 1]
    assert "missing_runtime" not in out


def test_forward_chain_folds_never_look_ahead():
    years = pd.Series([2018] * 3 + [2019] * 3 + [2020] * 3 + [2021] * 3)
    for tr, va in forward_chain_folds(years):
        assert years.iloc[tr].max() < years.iloc[va].min()


def test_conformal_qhat_gives_coverage():
    rng = np.random.default_rng(0)
    cal, test = rng.normal(size=2000), rng.normal(size=20000)
    q = conformal_qhat(np.abs(cal), 0.8)
    assert 0.78 < np.mean(np.abs(test) <= q) < 0.82


def test_historical_lookup_falls_back():
    meta = pd.DataFrame({"genres": ["Horror"] * 6 + ["Drama"], "distributor_tier": ["major"] * 7, "is_franchise": 0})
    hl = HistoricalLookup().fit(meta, np.array([10.0] * 6 + [20.0]))
    pred = hl.predict(pd.DataFrame({"genres": ["Horror", "Western"], "distributor_tier": ["major", "major"],
                                    "is_franchise": [0, 0]}))
    assert pred[0] == 10.0 and pred[1] == 10.0  # Western has no cell: falls back to tier median


def test_matching_respects_caliper_and_no_replacement():
    logit = np.array([0.0, 0.01, 5.0, 0.02, 9.0])
    t = np.array([1, 0, 1, 0, 0])
    pairs = match(logit, t, caliper_sd=0.05)
    assert len(pairs) == 1 and pairs[0][0] == 0


def test_rosenbaum_monotone_in_gamma():
    rng = np.random.default_rng(1)
    rb = rosenbaum_bounds(rng.normal(0.5, 1, 200))
    assert rb["p_upper"].is_monotonic_increasing
    assert rb["p_upper"].iloc[0] < 0.05


def test_config_split_is_ordered():
    assert max(config.TRAIN_YEARS) < config.VAL_YEAR < config.TEST_YEAR


def test_every_model_column_is_in_the_data_dictionary():
    from screensmart.data_dictionary import DEFINITIONS, model_columns
    assert [c for c in model_columns() if c not in DEFINITIONS] == []


def test_critic_feature_sets_add_only_critic_scores():
    from screensmart.features import CRITIC_FEATURES, feature_set
    assert set(feature_set("all+critic")) - set(feature_set("all")) == set(CRITIC_FEATURES) or config.USE_CRITIC_SCORES
    assert set(CRITIC_FEATURES) <= set(feature_set("facts+critic"))


def test_treatment_definitions_use_opening_theaters_and_drop_unfinished_runs():
    from screensmart.causal import definition_samples
    t = pd.DataFrame({
        "film_id": list("abcde"), "tier": ["wide", "wide", "standard", "standard", "wide"],
        "opening_theaters": [3000, 1000, 1000, 10, 3000], "run_complete": [True, True, True, True, False],
    })
    s = definition_samples(t)
    d, treat = s["Opening-weekend theaters"]
    assert list(d["film_id"]) == ["a", "b", "c"] and list(treat) == [1, 0, 0]  # d opened limited, e is unfinished
    d, treat = s["Peak, excluding films that changed tier after opening"]
    assert list(d["film_id"]) == ["a", "c"] and list(treat) == [1, 0]
    assert len(s["Peak theaters (main analysis)"][0]) == 4


def test_confounder_checks_keep_facts_and_drop_only_the_named_signals():
    from screensmart.causal import CONFOUNDER_CHECKS
    from screensmart.features import FACT_FEATURES, SIGNAL_FAMILIES, SIGNAL_FEATURES
    assert CONFOUNDER_CHECKS["All signals (main analysis)"] == ()
    assert set(CONFOUNDER_CHECKS["Without Google Trends"]) == set(SIGNAL_FAMILIES["trends"])
    facts_only = set(CONFOUNDER_CHECKS["Film facts only, no public signals"])
    assert facts_only == set(SIGNAL_FEATURES) and not facts_only & set(FACT_FEATURES)


def test_deploy_bundle_leaves_out_raw_data_and_caches():
    from screensmart.deploy import bundle_paths
    paths = bundle_paths(config.Paths("demo"))
    assert paths and all(p.is_relative_to(config.ROOT) for p in paths)
    assert not any(part in {"raw", "cache", "interim"} for p in paths for part in p.parts)


def test_unpack_bundle_restores_files_and_reports_a_missing_bundle(tmp_path):
    import tarfile
    from screensmart.deploy import unpack_bundle
    archive = tmp_path / "bundle.tar.gz"
    assert not unpack_bundle(archive, tmp_path / "root")
    source = tmp_path / "metrics.json"
    source.write_text("{}")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="artifacts/real/reports/metrics.json")
    assert unpack_bundle(archive, tmp_path / "root")
    assert (tmp_path / "root/artifacts/real/reports/metrics.json").read_text() == "{}"


def test_a_changed_bundle_is_unpacked_again_but_local_results_are_left_alone(tmp_path):
    import tarfile
    from screensmart.deploy import bundle_is_newer, unpack_bundle
    archive, root = tmp_path / "bundle.tar.gz", tmp_path / "root"
    source = tmp_path / "metrics.json"

    def pack(text):
        source.write_text(text)
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(source, arcname="artifacts/real/reports/metrics.json")

    pack("{}")
    assert not bundle_is_newer(archive, root)  # never unpacked here: local results win
    unpack_bundle(archive, root)
    assert not bundle_is_newer(archive, root)
    pack('{"retrained": true}')
    assert bundle_is_newer(archive, root)


def test_forecast_stage_follows_how_much_buzz_has_happened():
    from screensmart.predict import stage_for
    today = "2026-11-13"
    assert stage_for("2026-11-14", today) == "final"
    assert stage_for("2026-11-01", today) == "final"
    assert stage_for("2026-12-11", today) == "early"   # 28 days out: weeks 8-5 are over
    assert stage_for("2026-12-12", today) == "facts"   # 29 days out: day -29 is today


def test_genre_breakdown_counts_each_genre_and_drops_small_groups():
    from screensmart.fairness import by_genre
    n = 12
    test = pd.DataFrame({"genres": ["Action|Drama"] * n + ["Horror"], "log_opening": 15.0, "tier": "wide"})
    y = np.full(n + 1, 15.0)
    proba = np.tile([0.0, 0.0, 1.0], (n + 1, 1))
    g = by_genre(test, y, y - 1, y + 1, proba)
    assert set(g["genre"]) == {"Action", "Drama"} and g["n"].tolist() == [n, n]
    assert g["tier_accuracy"].tolist() == [1.0, 1.0] and g["interval_coverage_%"].tolist() == [100.0, 100.0]


class _FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code, self.ok = payload, status, status < 400

    def json(self):
        return self.payload


class _FakeTmdb:
    def get(self, url, params=None):
        if url.endswith("/search/movie"):
            return _FakeResponse({"results": [{"id": 1, "title": "Other Film", "release_date": "2024-03-01"},
                                              {"id": 2, "title": "Dune: Part Two", "release_date": "2024-02-27"}]})
        assert url.endswith("/movie/2")
        return _FakeResponse({
            "id": 2, "genres": [{"name": "Science Fiction"}, {"name": "Adventure"}], "runtime": 167, "budget": 190000000,
            "original_language": "en", "belongs_to_collection": {"name": "Dune Collection"},
            "credits": {"cast": [{"name": n} for n in "ABCD"],
                        "crew": [{"name": "Denis", "job": "Director"}, {"name": "X", "job": "Writer"}]},
            "release_dates": {"results": [{"iso_3166_1": "GB", "release_dates": [{"certification": "12A"}]},
                                          {"iso_3166_1": "US", "release_dates": [{"certification": "PG-13"}]}]},
        })


def test_tmdb_lookup_flattens_the_best_match():
    from screensmart.acquire.sources import tmdb_lookup
    r = tmdb_lookup("Dune: Part Two", 2024, _FakeTmdb(), {})
    assert r["tmdb_id"] == 2 and r["genres"] == "Science Fiction|Adventure" and r["certification"] == "PG-13"
    assert r["cast"] == "A|B|C" and r["director"] == "Denis" and r["collection"] == "Dune Collection"


def test_tmdb_client_accepts_either_kind_of_key():
    from screensmart.acquire.sources import tmdb_client
    assert tmdb_client("abc123")[1] == {"api_key": "abc123"}
    http, auth = tmdb_client("eyJhbGciOi.token")
    assert auth == {} and http.session.headers["Authorization"].startswith("Bearer ")


def test_collector_stops_on_repeated_failure_and_keeps_existing_file(tmp_path):
    from screensmart.acquire.common import Cache, run_collector
    out = tmp_path / "x.csv"
    out.write_text("keep me")
    films = pd.DataFrame({"film_id": [f"f{i}" for i in range(20)], "title": "t", "release_date": "2024-01-01"})
    calls = []

    def fetch(row):
        calls.append(row.film_id)
        raise RuntimeError("bad key")

    run_collector(films, Cache(tmp_path, "src"), fetch, lambda r, v: [v], out, "src")
    assert len(calls) == 5 and out.read_text() == "keep me"


def test_repair_title_fixes_broken_escapes_only():
    from screensmart.utils import repair_title
    assert repair_title("Poku00e9mon Detective Pikachu") == "Pokémon Detective Pikachu"
    assert repair_title("Los Domirriqueu00f1os 2") == "Los Domirriqueños 2"
    assert repair_title("Aquaman") == "Aquaman" and repair_title("Uncut Gems") == "Uncut Gems"


@pytest.mark.parametrize("title,is_event", [
    ("UFC 273: Volkanovski vs the Korean Zombie", True), ("Coldplay: Music of the Spheres: Live Broadcast from Buenos Aires", True),
    ("Puffs: Filmed Live Off Broadway", True), ("Dune: Part Two", False), ("The Opera House", False), ("Gladiator II", False),
])
def test_event_title_screen(title, is_event):
    from screensmart.preprocess import EVENT_PATTERN
    assert bool(EVENT_PATTERN.search(title)) is is_event


def test_pick_trailer_accepts_long_titles_and_rejects_others():
    from screensmart.acquire.sources import pick_trailer
    v = lambda t: {"title": t, "id": t}
    assert pick_trailer("21 Bridges", [v("21 Bridges (2019 Movie) Official Trailer – Chadwick Boseman")])["id"].startswith("21")
    assert pick_trailer("The Upside", [v("THE UPSIDE - Official Trailer [HD]")]) is not None
    assert pick_trailer("War", [v("Star Wars Official Trailer"), v("War Trailer Reaction")]) is None
    assert pick_trailer("UFC 273", [v("UFC 273 Previo")]) is None
    assert pick_trailer("Five Nights at Freddy's", [v("Five Nights At Freddy\u2019s | Official Trailer")]) is not None
    picked = pick_trailer("Barbie", [v("Barbie Teaser Trailer"), v("Barbie | Official Trailer"), v("Barbie Trailer Reaction")])
    assert picked["title"] == "Barbie | Official Trailer"
    assert pick_trailer("Barbie", [v("Barbie&#39;s Teaser Trailer"), v("Barbie Teaser Trailer")])["title"] == "Barbie Teaser Trailer"


def test_tmdb_failure_raises_instead_of_caching_no_match():
    from screensmart.acquire.sources import tmdb_lookup

    class Down:
        def get(self, url, params=None):
            return _FakeResponse({}, status=503)

    with pytest.raises(RuntimeError):
        tmdb_lookup("Any Film", 2024, Down(), {})


def test_weekly_interest_labels_weeks_and_ignores_release_day_onwards():
    from screensmart.acquire.sources import weekly_interest
    rd = pd.Timestamp("2024-03-01")
    days = pd.date_range(rd - pd.Timedelta(days=14), rd + pd.Timedelta(days=2))
    df = pd.DataFrame({"film movie": [10.0] * 7 + [20.0] * 7 + [999.0] * 3, "movie tickets": 50.0}, index=days)
    assert weekly_interest(df, "film movie", "movie tickets", rd) == {-2: [10.0, 50.0], -1: [20.0, 50.0]}


def test_trends_summary_survives_a_near_zero_anchor():
    from screensmart.preprocess import summarise_trends
    t = pd.DataFrame({"film_id": "a", "week": [-2, -1], "interest": [100.0, 100.0], "anchor": [0.0, 0.0]})
    out = summarise_trends(t)
    assert out.loc["a", "trends_peak"] == 5000  # 100 / anchor floor of 1 * 50, finite


def test_split_coverage_exposes_a_source_missing_from_one_period():
    from screensmart.preprocess import MIN_SOURCE_COVERAGE, split_coverage
    films = pd.DataFrame({"film_id": ["a", "b", "c"], "release_date": pd.to_datetime(["2019-01-04", "2023-01-06", "2024-01-05"])})
    cov = split_coverage(films, ["a", "b"])
    assert cov == {"train": 1.0, "val": 1.0, "test": 0.0} and min(cov.values()) < MIN_SOURCE_COVERAGE


def test_film_label_words_an_absent_yes_no_feature_as_absent():
    from screensmart.explain import film_label
    assert film_label("genre_horror", 0.0) == "Not Horror"
    assert film_label("genre_horror", 1.0) == "Genre: Horror"
    assert film_label("distname_ifc_films", 0) == "Distributor isn't Ifc Films"
    assert film_label("rating_r", 0) == "Not rated R"
    assert film_label("is_franchise", 0) == "Not a franchise entry"
    assert film_label("log_budget", 0) == "Budget"  # a real zero on a numeric feature keeps its name


def test_nearest_holiday_names_only_holidays_within_the_opening_window():
    from screensmart.features import nearest_holiday
    assert nearest_holiday("2024-11-27") == "Thanksgiving Day"   # Wednesday before Thanksgiving
    assert nearest_holiday("2024-12-25") == "Christmas Day"
    assert nearest_holiday("2024-03-01") is None


# ----------------------------------------------------------------------------- franchise flag
def _franchise_films(**extra):
    films = pd.DataFrame({
        "film_id": ["joker-2019", "top-gun-maverick-2022", "dune-2021", "venom-2018"],
        "title": ["Joker", "Top Gun: Maverick", "Dune", "Venom"],
        "release_date": pd.to_datetime(["2019-10-04", "2022-05-27", "2021-10-22", "2018-10-05"]),
        "distributor": "Warner Bros.", "distributor_tier": "major", "genres": "Drama", "cast": "", "director": "",
        "tmdb_id": [475557, 361743, 438631, 335983],
        "collection": ["Joker Collection", "Top Gun Collection", "Dune Collection", "Venom Collection"],
        "opening_gross": [9.6e7, 1.26e8, 4.1e7, 8.0e7],
    })
    return films.assign(**extra)


_PARTS = pd.DataFrame({
    "collection": ["Joker Collection", "Joker Collection", "Top Gun Collection", "Top Gun Collection",
                   "Dune Collection", "Dune Collection"],
    "part_tmdb_id": [475557, 889737, 744, 361743, 438631, 693134],
    "part_release_date": ["2019-10-01", "2024-10-01", "1986-05-16", "2022-05-24", "2021-09-15", "2024-02-27"],
})


def test_a_first_film_whose_sequel_came_later_is_not_a_franchise_entry():
    from screensmart.features import build_features, count_earlier_parts
    films = _franchise_films()
    films["franchise_earlier_parts"] = count_earlier_parts(films, _PARTS)
    X = build_features(films, history=films, schedule=films)
    assert X.loc[0, "is_franchise"] == 0  # Joker (2019): Folie a Deux came in 2024


def test_a_sequel_to_a_film_older_than_the_box_office_history_is_flagged():
    from screensmart.features import build_features, count_earlier_parts
    films = _franchise_films()
    films["franchise_earlier_parts"] = count_earlier_parts(films, _PARTS)
    X = build_features(films, history=films, schedule=films)
    assert films.loc[1, "franchise_earlier_parts"] == 1  # Top Gun (1986), not in our history
    assert X.loc[1, "is_franchise"] == 1 and X.loc[1, "franchise_n_prior"] == 0


def test_a_film_is_never_its_own_earlier_part():
    from screensmart.features import count_earlier_parts
    # Dune's TMDb date (Venice, 2021-09-15) is before its US opening: it must still not count itself.
    n = count_earlier_parts(_franchise_films(), _PARTS)
    assert n.iloc[2] == 0
    # A collection the parts file lacks is unknown (NaN), and no collection at all is 0.
    assert np.isnan(n.iloc[3])
    assert count_earlier_parts(_franchise_films(collection=""), _PARTS).eq(0).all()


def test_franchise_flag_falls_back_to_box_office_history_without_parts():
    from screensmart.features import build_features, count_earlier_parts
    films = _franchise_films(collection=["X", "X", "Y", "Venom Collection"])
    X = build_features(films, history=films, schedule=films)  # no franchise_earlier_parts column
    # Only Top Gun: Maverick follows an earlier film of its collection in the history (Joker, 2019).
    assert X["is_franchise"].tolist() == [0, 1, 0, 0]
    # With parts, a collection missing from them falls back the same way for that film only.
    films = _franchise_films()
    films["franchise_earlier_parts"] = count_earlier_parts(films, _PARTS)
    assert build_features(films, history=films, schedule=films)["is_franchise"].tolist() == [0, 1, 0, 0]


def test_dashboard_series_choice_counts_parts_before_the_release_date():
    from types import SimpleNamespace
    from screensmart.predict import Forecaster
    fc = SimpleNamespace(parts=_PARTS, history=_franchise_films())
    rows = pd.DataFrame({"release_date": pd.to_datetime(["2019-10-04", "2026-05-01"])})
    count = lambda film: Forecaster.earlier_parts(fc, rows, film).tolist()  # noqa: E731
    assert count({"collection": ""}) == [0, 0]
    assert count({"collection": "__new__"}) == [1, 1]
    assert count({"collection": "Joker Collection", "film_id": "joker-2019"}) == [0, 1]  # replay: own id from history
    assert count({"collection": "Top Gun Collection"}) == [1, 2]
    assert np.isnan(count({"collection": "Unknown Collection"})).all()


def test_collection_parts_skips_films_without_a_collection_link():
    from screensmart.acquire.sources import collection_parts

    class R:
        def __init__(self, code, body=None):
            self.status_code, self.ok, self._b = code, code == 200, body or {}

        def json(self):
            return self._b

    pages = {"/movie/1": R(404), "/movie/2": R(200, {"belongs_to_collection": {"id": 9, "name": "Top Gun Collection"}}),
             "/collection/9": R(200, {"name": "Top Gun Collection", "parts": [
                 {"id": 744, "title": "Top Gun", "release_date": "1986-05-16"},
                 {"id": 361743, "title": "Top Gun: Maverick", "release_date": ""}]})}
    http = SimpleNamespace(get=lambda url, params=None: pages[url[url.index("/", 8) + 2:]])
    v = collection_parts([1, 2], http, {})
    assert v["collection_id"] == 9 and [p["tmdb_id"] for p in v["parts"]] == [744, 361743]


def test_deploy_bundle_includes_the_collection_parts():
    from screensmart.deploy import bundle_paths
    names = [p.name for p in bundle_paths(config.Paths("real"))]
    assert "collections.parquet" in names and "films.parquet" in names


def test_a_rejected_match_leaves_that_source_missing_for_that_film_only(tmp_path):
    from screensmart.preprocess import drop_rejected_matches, read_match_decisions
    f = tmp_path / "match_decisions_real.csv"
    assert read_match_decisions(f) == set()  # no file, no drops
    f.write_text("film_id,source,decision\njesus-2024,tmdb,drop\ndeep-sea-2006,TMDb, Drop \n"
                 "jesus-2024,omdb,keep\nx,tmdb,maybe\n")
    drops = read_match_decisions(f)
    assert drops == {("jesus-2024", "tmdb"), ("deep-sea-2006", "tmdb")}
    src = pd.DataFrame({"film_id": ["jesus-2024", "deep-sea-2006", "dune-2021"], "genres": ["Drama"] * 3})
    assert drop_rejected_matches(src, "tmdb", drops)["film_id"].tolist() == ["dune-2021"]
    assert len(drop_rejected_matches(src, "omdb", drops)) == 3


# ----------------------------------------------------------------------------- leakage guards
OUTCOME_COLUMNS = {"opening_gross", "opening_theaters", "peak_theaters", "total_gross", "tier", "log_opening",
                   "log_total", "run_complete", "wiki_views_early", "days_in_release"}


def test_no_feature_set_contains_an_outcome_or_post_release_column():
    from screensmart.early import EARLY_FEATURES
    from screensmart.features import CRITIC_FEATURES, FACT_FEATURES, SIGNAL_FAMILIES, feature_set
    plain = ["facts", "all", *[f"facts+{f}" for f in SIGNAL_FAMILIES]]
    critic = ["facts+critic", "all+critic"]
    for name in plain + critic:
        assert not OUTCOME_COLUMNS & set(feature_set(name)), name
    for name in plain:  # critic scores often appear only at release, so only the "+critic" sets may use them
        assert not set(CRITIC_FEATURES) & set(feature_set(name)), name
    assert not OUTCOME_COLUMNS & set(FACT_FEATURES + EARLY_FEATURES)  # the early-forecast models' inputs


def _daily(release, late_value):
    """Days -56..-1 before release: steady values, then `late_value` from day -28 on."""
    days = pd.date_range(release - pd.Timedelta(days=56), release - pd.Timedelta(days=1))
    rel = (days - release).days
    return days, np.where(rel >= -28, late_value, 100 + (rel + 56))


def test_early_wiki_ignores_everything_after_day_minus_29():
    from screensmart.early import early_wiki
    rd = pd.Timestamp("2024-03-01")
    days, normal = _daily(rd, 0)
    _, spiked = _daily(rd, 10_000_000)
    early_only = {d.strftime("%Y%m%d"): int(v) for d, v in zip(days, normal) if (d - rd).days <= -29}
    full = {d.strftime("%Y%m%d"): int(v) for d, v in zip(days, spiked)}
    assert early_wiki(full, rd) == early_wiki(early_only, rd)
    assert early_wiki(full, rd)["early_wiki_views_28d"] == sum(early_only.values())


def test_early_trends_ignores_everything_after_day_minus_29(tmp_path):
    import json
    from screensmart.acquire.sources import TRENDS_ANCHOR, weekly_interest
    from screensmart.early import _trends
    rd, kw = pd.Timestamp("2024-03-01"), "Film movie"
    summaries = []
    for late in (None, 1e6):
        days, film = _daily(rd, 0 if late is None else late)
        anchor = np.where((days - rd).days >= -28, 0 if late is None else late, 50)
        df = pd.DataFrame({kw: film, TRENDS_ANCHOR: anchor}, index=days)
        if late is None:
            df = df[(df.index - rd).days <= -29]
        f = tmp_path / f"{late}.json"
        f.write_text(json.dumps({"weeks": weekly_interest(df, kw, TRENDS_ANCHOR, rd)}))
        summaries.append(_trends(f))
    assert summaries[0] == summaries[1] and summaries[0]["early_trends_peak"] > 0


# ----------------------------------------------------------------------------- box office cleaning
BO_COLS = {"date": "date", "title": "title", "gross": "revenue", "theaters": "theaters", "distributor": "distributor"}


def _days(title, start, grosses, theaters, dist="Universal Pictures"):
    dates = pd.date_range(start, periods=len(grosses)) if isinstance(start, str) else start
    th = theaters if isinstance(theaters, list) else [theaters] * len(grosses)
    return pd.DataFrame({"date": dates, "title": title, "revenue": grosses, "theaters": th, "distributor": dist})


def test_one_film_split_across_two_spellings_is_merged_without_double_counting():
    from screensmart.acquire.boxoffice import films_from_daily
    raw = pd.concat([
        _days("Jurassic World Dominion", "2022-06-10", [59.7e6], 4676),
        _days("Jurassic World: Dominion", "2022-06-11", [46.9e6, 38.6e6, 12.7e6], 4676),
        _days("Jurassic World Dominion", "2022-06-12", [30e6], 4676),  # same date under both: keep the larger
    ])
    f = films_from_daily(raw, BO_COLS)
    assert len(f) == 1 and f.loc[0, "title"] == "Jurassic World Dominion"
    assert f.loc[0, "opening_gross"] == pytest.approx(59.7e6 + 46.9e6 + 38.6e6)
    assert f.loc[0, "total_gross"] == pytest.approx(59.7e6 + 46.9e6 + 38.6e6 + 12.7e6)
    assert f.loc[0, "merged_titles"] == "Jurassic World: Dominion"


@pytest.mark.parametrize("a,b,same", [
    ("The Covenant", "Guy Ritchie's the Covenant", True),
    ("Big George Foreman: The Miraculous Story of the Once and Future Heavyweight Champion of the World",
     "Big George Foreman", True),
    ("Mrs. Harris Goes to Paris", "Mrs Harris Goes to Paris", True),
    ("Shrek", "Shrek 2", False),
    ("The Secret Life of Pets", "The Secret Life of Pets 2", False),
    ("The Grinch", "How the Grinch Stole Christmas2020 Re-release", False),
    ("Us", "Trust Us Now", False),
])
def test_same_film_title(a, b, same):
    from screensmart.acquire.boxoffice import same_film_title
    assert same_film_title(a, b) is same


def test_spellings_merge_only_with_the_same_distributor_and_nearby_dates():
    from screensmart.acquire.boxoffice import films_from_daily
    other_dist = pd.concat([_days("The Covenant", "2023-04-21", [2e6] * 3, 2611, "MGM"),
                            _days("Guy Ritchie's the Covenant", "2023-04-22", [1e5] * 3, 2611, "Sony")])
    far_apart = pd.concat([_days("The Covenant", "2023-04-21", [2e6] * 3, 2611, "MGM"),
                           _days("Guy Ritchie's the Covenant", "2023-05-10", [1e5] * 3, 2611, "MGM")])
    assert len(films_from_daily(other_dist, BO_COLS)) == 2
    assert len(films_from_daily(far_apart, BO_COLS)) == 2


def test_preview_screenings_before_a_gap_are_not_the_opening():
    from screensmart.acquire.boxoffice import films_from_daily
    # Aquaman: fan screenings on Sat 15 Dec, nothing for 5 days, then the release.
    raw = pd.concat([_days("Aquaman", "2018-12-15", [2.9e6], 1225, "Warner Bros."),
                     _days("Aquaman", "2018-12-21", [27.7e6, 21.3e6, 18.8e6, 10.9e6], 4125, "Warner Bros.")])
    f = films_from_daily(raw, BO_COLS).iloc[0]
    assert f["release_date"] == pd.Timestamp("2018-12-21") and f["preview_days"] == 1
    assert f["opening_gross"] == pytest.approx(27.7e6 + 21.3e6 + 18.8e6)
    assert f["total_gross"] == pytest.approx(2.9e6 + 27.7e6 + 21.3e6 + 18.8e6 + 10.9e6)  # previews stay in the total


def test_a_platform_release_or_a_busy_preview_stays_the_release():
    from screensmart.acquire.boxoffice import films_from_daily
    # A week in 10 cinemas, a gap, then 600: the first week is the release, not previews.
    platform = pd.concat([_days("Small Film", "2021-11-19", [5e4] * 5, 10, "A24"),
                          _days("Small Film", "2021-12-03", [4e5] * 3, 600, "A24")])
    assert films_from_daily(platform, BO_COLS).iloc[0]["release_date"] == pd.Timestamp("2021-11-19")
    # Early days in over half the later theater count are part of the run.
    busy = pd.concat([_days("Big Film", "2018-12-14", [3e6], 3000), _days("Big Film", "2018-12-21", [2e7] * 3, 4000)])
    assert films_from_daily(busy, BO_COLS).iloc[0]["release_date"] == pd.Timestamp("2018-12-14")


def test_incomplete_opening_weekend_is_flagged():
    from screensmart.acquire.boxoffice import films_from_daily
    from screensmart.preprocess import opening_incomplete
    raw = pd.concat([
        _days("Fridays Only", pd.to_datetime(["2021-07-16", "2021-07-23", "2021-07-30"]), [13e6, 3e6, 1e6], 3965),
        _days("Starts Saturday Wide", "2024-09-21", [1e6] * 5, 1949),  # Friday missing
        _days("Starts Saturday Small", "2024-03-23", [2e4] * 5, 40),
        _days("Complete", "2024-03-22", [1e6] * 5, 1000),
        _days("Wednesday Opener", pd.to_datetime(["2024-03-20", "2024-03-21", "2024-03-22", "2024-03-24"]),
              [1e6] * 4, 1000),  # Saturday of its opening weekend missing
    ])
    f = films_from_daily(raw, BO_COLS).set_index("title")
    flagged = opening_incomplete(f.reset_index()).set_axis(f.index)
    assert flagged.to_dict() == {"Fridays Only": True, "Starts Saturday Wide": True, "Starts Saturday Small": False,
                                 "Complete": False, "Wednesday Opener": True}


def test_thin_records_are_flagged_unless_cut_off_by_the_end_of_the_data():
    from screensmart.acquire.boxoffice import films_from_daily
    from screensmart.preprocess import thin_record
    raw = pd.concat([_days("Two Days", "2024-11-01", [9e4, 5e4], 1348),
                     _days("Long Run", "2024-11-01", [1e6] * 60, 3000),  # runs to the end of the file
                     _days("Late Release", "2024-12-30", [1e6] * 2, 3000)])
    f = films_from_daily(raw, BO_COLS)
    assert dict(zip(f["title"], thin_record(f))) == {"Two Days": True, "Long Run": False, "Late Release": False}


def _screen_input(n=40):
    rng = np.random.default_rng(0)
    th = rng.integers(100, 4000, n).astype(float)
    return pd.DataFrame({"film_id": [f"f{i}" for i in range(n)], "title": [f"Film {i}" for i in range(n)],
                         "release_date": pd.Timestamp("2022-03-04"), "distributor": "Universal Pictures",
                         "opening_gross": th * rng.uniform(2000, 4000, n), "opening_theaters": th,
                         "peak_theaters": th, "total_gross": th * 9000, "runtime": 110.0})


def test_event_cinema_distributors_are_removed_by_default(tmp_path):
    from screensmart.preprocess import screen_anomalies
    d = _screen_input()
    d.loc[0, ["distributor", "title"]] = ["Fathom Events", "Verdi: Aida"]
    d.loc[1, ["distributor", "title"]] = ["Trafalgar Releasing", "A Concert"]
    kept, flags = screen_anomalies(d, SimpleNamespace(dataset="unit-test", reports=tmp_path))
    assert flags.loc[[0, 1], "event_distributor"].all() and not flags.loc[2:, "event_distributor"].any()
    assert not {"f0", "f1"} & set(kept["film_id"])
    review = pd.read_csv(tmp_path / "anomaly_review.csv").set_index("film_id")
    assert review.loc["f0", "default_action"] == "remove"


def test_a_manual_decision_works_for_any_film_flagged_or_not(tmp_path):
    from screensmart.preprocess import anomaly_review, read_anomaly_decisions
    f = tmp_path / "anomaly_decisions_real.csv"
    f.write_text("film_id,decision\nf2,remove\nf0,keep\nf9,Remove \nghost-film,remove\nf3,maybe\n")
    dec = read_anomaly_decisions(f)
    assert dec.to_dict() == {"f2": "remove", "f0": "keep", "f9": "remove", "ghost-film": "remove"}
    d = _screen_input(10)
    flags = pd.DataFrame({"event_distributor": [True] + [False] * 9, "isolation_forest": [False] * 10}, index=d.index)
    r = anomaly_review(d, flags, dec).set_index("film_id")
    assert r.loc["f0", "default_action"] == "remove" and r.loc["f0", "decision"] == "keep"
    assert r.loc["f2", "reasons"] == "manual" and r.loc["f2", "decision"] == "remove"  # not flagged by any rule
    assert set(r.index) == {"f0", "f2", "f9"}


def test_tmdb_override_names_the_film_instead_of_searching(tmp_path, monkeypatch):
    from screensmart.acquire import sources
    monkeypatch.setattr(sources, "ROOT", tmp_path)
    assert sources.tmdb_overrides(SimpleNamespace(dataset="real")) == {}
    (tmp_path / "data" / "manual").mkdir(parents=True)
    (tmp_path / "data" / "manual" / "tmdb_overrides_real.csv").write_text("film_id,tmdb_id\ncovenant-2023,882569\n")
    assert sources.tmdb_overrides(SimpleNamespace(dataset="real")) == {"covenant-2023": 882569}


def test_collector_writes_cached_films_it_is_told_not_to_fetch(tmp_path):
    from screensmart.acquire.common import Cache, run_collector
    cache = Cache(tmp_path, "src")
    cache.put("removed", {"runtime": 7})
    films = pd.DataFrame({"film_id": ["kept", "removed", "never"], "title": "t", "release_date": "2024-01-01",
                          "_fetch": [True, False, False]})
    fetched = []
    out = run_collector(films, cache, lambda r: fetched.append(r.film_id) or {"runtime": 100},
                        lambda r, v: [v], tmp_path / "x.csv", "src")
    assert fetched == ["kept"] and sorted(out["film_id"]) == ["kept", "removed"]


def test_wikipedia_override_names_the_article_title_used_before_release(tmp_path, monkeypatch):
    from screensmart.acquire import sources
    monkeypatch.setattr(sources, "ROOT", tmp_path)
    (tmp_path / "data" / "manual").mkdir(parents=True)
    (tmp_path / "data" / "manual" / "wikipedia_overrides_real.csv").write_text(
        "film_id,article\nsight-2024,Sight (2024 film)\n")
    assert sources.wikipedia_overrides(SimpleNamespace(dataset="real")) == {"sight-2024": "Sight (2024 film)"}
    assert sources.tmdb_overrides(SimpleNamespace(dataset="real")) == {}


# ----------------------------------------------------------------------------- Wikipedia redirects
class _FakeWiki:
    """Wikipedia API and page view API for one renamed article: 'Sight (2024 film)' -> 'Sight (2023 film)'."""

    def __init__(self, views):
        self.views = views  # title -> {YYYYMMDD: views}

    def get(self, url, params=None, retries=6):
        if "api.php" in url:
            body = {"query": {"redirects": [{"from": params["titles"], "to": "Sight (2023 film)"}]
                              if params["titles"] != "Sight (2023 film)" else [],
                              "pages": {"1": {"title": "Sight (2023 film)",
                                              "redirects": [{"title": "Sight (2024 film)"}]}}}}
            return SimpleNamespace(ok=True, status_code=200, json=lambda: body)
        title = url.split("/user/")[1].split("/daily/")[0].replace("_", " ")
        items = [{"timestamp": f"{d}00", "views": v} for d, v in self.views.get(title, {}).items()]
        return SimpleNamespace(ok=bool(items), status_code=200 if items else 404, json=lambda: {"items": items})


def test_a_redirect_s_views_are_added_to_the_article_s():
    from screensmart.acquire.sources import article_views
    fake = _FakeWiki({"Sight (2023 film)": {"20240501": 5, "20240502": 7},
                      "Sight (2024 film)": {"20240430": 100, "20240501": 900}})
    for asked in ("Sight (2023 film)", "Sight (2024 film)"):  # the search result or an override naming the old title
        v = article_views(asked, pd.Timestamp("2024-03-29"), pd.Timestamp("2024-05-23"), fake)
        assert v["article"] == "Sight (2023 film)" and v["redirects"] == ["Sight (2024 film)"]
        assert v["views"] == {"20240430": 100, "20240501": 905, "20240502": 7}
        assert v["by_title"]["Sight (2024 film)"] == {"20240430": 100, "20240501": 900}


def test_wikipedia_file_reads_extra_titles_and_excludes(tmp_path, monkeypatch):
    from screensmart.acquire import sources
    monkeypatch.setattr(sources, "ROOT", tmp_path)
    (tmp_path / "data" / "manual").mkdir(parents=True)
    (tmp_path / "data" / "manual" / "wikipedia_overrides_real.csv").write_text(
        "film_id,article,extra_titles,exclude\n"
        "sight-2024,Sight (2024 film),,\n"
        "alpha-2018,,Alpha (film),\n"
        "get-out-2018,,,Get Out until 2017-12-17;Get out\n")
    m = sources.wikipedia_manual(SimpleNamespace(dataset="real"))
    assert m["sight-2024"] == {"article": "Sight (2024 film)", "extra": [], "exclude": []}
    assert m["alpha-2018"] == {"article": None, "extra": ["Alpha (film)"], "exclude": []}
    assert m["get-out-2018"]["exclude"] == [("Get Out", "2017-12-17"), ("Get out", None)]
    # rows with a blank article do not override the search
    assert sources.wikipedia_overrides(SimpleNamespace(dataset="real")) == {"sight-2024": "Sight (2024 film)"}


def test_extra_titles_are_added_and_excluded_days_are_dropped():
    from screensmart.acquire.sources import article_views
    fake = _FakeWiki({"Sight (2023 film)": {"20240501": 5, "20240502": 7},
                      "Sight (2024 film)": {"20240430": 100, "20240501": 900},
                      "Sight (film)": {"20240430": 40, "20240502": 60}})  # old title, now a disambiguation page
    a, b = pd.Timestamp("2024-03-29"), pd.Timestamp("2024-05-23")
    v = article_views("Sight (2023 film)", a, b, fake, extra=["Sight (film)", "Sight (2024 film)"])
    assert v["views"] == {"20240430": 140, "20240501": 905, "20240502": 67}  # a redirect named again is not doubled
    # the redirect was another page until 30 April: its views up to then are dropped, later ones kept
    v = article_views("Sight (2023 film)", a, b, fake, exclude=[("Sight (2024 film)", "2024-04-30")])
    assert v["views"] == {"20240501": 905, "20240502": 7}
    # a title excluded with no date is left out on every day; a day nothing else covers stays missing
    v = article_views("Sight (2023 film)", a, b, fake, exclude=[("Sight (2024 film)", None)])
    assert v["views"] == {"20240501": 5, "20240502": 7}
    assert v["by_title"]["Sight (2024 film)"] == {"20240430": 100, "20240501": 900}  # raw views kept for review


def test_days_with_no_data_on_any_title_stay_missing():
    from screensmart.acquire.sources import add_daily_views
    combined = add_daily_views([{"20240501": 5}, {"20240503": 2}, {}])
    assert combined == {"20240501": 5, "20240503": 2} and "20240502" not in combined


def test_early_window_reads_the_combined_views():
    from screensmart.acquire.sources import article_views
    from screensmart.early import early_wiki
    rd = pd.Timestamp("2024-05-24")
    days = pd.date_range(rd - pd.Timedelta(days=56), rd - pd.Timedelta(days=1))
    old = {d.strftime("%Y%m%d"): 1000 for d in days if (d - rd).days <= -29}  # read under the old title
    new = {d.strftime("%Y%m%d"): 3 for d in days}
    v = article_views("Sight (2023 film)", days[0], days[-1], _FakeWiki({"Sight (2024 film)": old,
                                                                         "Sight (2023 film)": new}))
    e = early_wiki(v["views"], rd)
    assert e["early_wiki_views_28d"] == 28 * 1000 + 28 * 3
    assert e == early_wiki({d: old[d] + new[d] for d in old}, rd)


# ----------------------------------------------------------------------------- dashboard contrast
def _contrast(fg: str, bg: str) -> float:
    """WCAG 2 contrast ratio between two #RRGGBB colours."""
    def lum(h):
        c = [int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_dashboard_text_colours_meet_wcag_aa():
    import re
    src = (config.ROOT / "app" / "streamlit_app.py").read_text()
    # White text sits on the darker red (the primary button and the genre chips), never on #E5383B.
    assert re.search(r'stBaseButton-primary"\]\{background:#C92A2E;[^}]*color:#FFFFFF', src)
    assert re.search(r'\[data-tag\]\{background:#C92A2E;color:#FFFFFF', src)
    assert _contrast("#FFFFFF", "#E5383B") < 4.5 <= _contrast("#FFFFFF", "#C92A2E")
    tiers = dict(re.findall(r'"(limited|standard|wide)": "(#[0-9A-Fa-f]{6})"', src.split("TIER_COLORS = ", 1)[1][:200]))
    pairs = [("#FF6B6E", "#200F13"),  # selected segment label on its red tint
             ("#C4C0B8", "#17161D"), ("#C4C0B8", "#0A0A0E"),  # muted text on cards and on the page
             ("#ADA9A2", "#0A0A0E"),  # TMDB credit line
             ("#F5C451", "#17161D"),  # the forecast figure
             *[("#0A0A0E", c) for c in tiers.values()]]  # dark text on tier badges
    assert len(tiers) == 3
    for fg, bg in pairs:
        assert _contrast(fg, bg) >= 4.5, (fg, bg)


# ----------------------------------------------------------------------------- forecast page advice
def test_tier_ranges_use_2018_to_2023_and_flag_estimates_outside_them():
    from screensmart.advice import tier_check, tier_opening_ranges
    rows = [{"split": s, "year": y, "tier": "wide", "opening_gross": g}
            for s, y, gs in (("train", 2019, range(1, 11)), ("val", 2023, range(11, 21)))
            for g in (x * 1e6 for x in gs)]
    rows += [{"split": "test", "year": 2024, "tier": "wide", "opening_gross": 1e9}]  # 2024 must be ignored
    ranges = tier_opening_ranges(pd.DataFrame(rows))
    lo, hi = ranges["wide"]
    assert lo == pytest.approx(2.9e6) and hi == pytest.approx(18.1e6)
    assert tier_check(5e6, "wide", ranges) is None
    msg = tier_check(0.43e6, "wide", ranges)
    assert msg == "A wide release usually opens between $2.9M and $18M. This forecast is $430K"
    assert tier_check(50e6, "wide", ranges) is None  # above the usual wide openings: no bigger size to suggest


def test_money_is_rounded_to_two_significant_figures():
    from screensmart.advice import sig_money
    assert [sig_money(x) for x in (6.7e6, 179.6e6, 55.8e6, 428e3, 1.23e9, 999_999, 37_400)] == \
        ["$6.7M", "$180M", "$56M", "$430K", "$1.2B", "$1.0M", "$37K"]


def _drivers(rows):
    d = pd.DataFrame(rows, columns=["feature", "label", "contribution_log", "value"])
    return d.assign(pct=100 * (np.exp(d["contribution_log"]) - 1))


def test_blank_budget_gets_one_line_and_a_missing_details_entry():
    import math
    from screensmart.advice import group_drivers
    d = _drivers([("log_budget", "Budget", math.log(1.10), math.log(30e6)),  # the typical value filled in
                  ("missing_budget", "Missing data: Budget", math.log(0.40), 1.0),
                  ("summer", "Summer release", math.log(1.2), 1.0)])
    lines, missing = group_drivers(d, imputed={"log_budget"})
    assert "Budget not given" in lines["label"].tolist()
    assert not lines["label"].str.contains("Missing data").any() and "log_budget" not in lines["feature"].tolist()
    assert lines["contribution_log"].sum() == pytest.approx(d["contribution_log"].sum())  # nothing lost
    assert [m["text"] for m in missing] == [
        "Budget not given: forecast lowered by about 56%. Films without a known budget are usually small. "
        "Add it if you know it."]


def test_filled_budget_folds_its_flag_into_one_budget_line():
    import math
    from screensmart.advice import group_drivers
    d = _drivers([("log_budget", "Budget", math.log(4.0), math.log(190e6)),
                  ("missing_budget", "Missing data: Budget", math.log(1.5), 0.0)])
    lines, missing = group_drivers(d)
    assert lines["label"].tolist() == ["Budget: $190M"] and missing == []
    assert lines["pct"].iloc[0] == pytest.approx(500)  # x4 then x1.5


def test_blank_buzz_without_a_flag_is_reported_and_cast_wording_follows_input():
    import math
    from screensmart.advice import group_drivers
    d = _drivers([("trends_peak", "Google search interest (peak)", math.log(1.3), 40.0),
                  ("trends_mean", "Google search interest (average)", 0.0, 20.0),
                  ("star_power", "Star power", math.log(1.5), 1.0),
                  ("missing_star", "Missing data: Star", math.log(1.1), 1.0)])
    lines, missing = group_drivers(d, imputed={"trends_peak", "trends_mean"}, typed={"star"})
    labels = {m["key"]: m["text"] for m in missing}
    assert labels["trends"].startswith("Google search interest not given: forecast raised by about 30%.")
    assert labels["star"].startswith("Cast and director not in the box office history: forecast raised by about 65%.")


GOOGLE_TRENDS_CSV = "Category: All categories\n\nDay,{film}: (United States),movie tickets: (United States)\n{rows}\n"


def test_trends_csv_upload_matches_the_training_values(tmp_path):
    import json
    from screensmart.acquire.sources import TRENDS_ANCHOR, parse_trends_csv, weekly_interest
    from screensmart.early import _trends
    from screensmart.predict import trends_from_csv
    from screensmart.preprocess import summarise_trends
    rd = pd.Timestamp("2026-12-25")
    days = pd.date_range(rd - pd.Timedelta(days=56), rd - pd.Timedelta(days=1))
    rng = np.random.default_rng(3)
    film = [("<1" if i < 5 else str(int(v))) for i, v in enumerate(rng.integers(0, 100, len(days)))]
    anchor = [str(int(v)) for v in rng.integers(20, 80, len(days))]
    text = GOOGLE_TRENDS_CSV.format(film="Example Action Film movie", rows="\n".join(
        f"{d:%Y-%m-%d},{a},{b}" for d, a, b in zip(days, film, anchor)))
    daily, film_col, anchor_col = parse_trends_csv(text)
    assert film_col == "Example Action Film movie: (United States)" and anchor_col.startswith(TRENDS_ANCHOR)
    assert daily[film_col].iloc[0] == 0 and daily.index[0] == days[0]  # "<1" read as 0, as pytrends gives it

    # Training path: pytrends-style daily frame -> collector weeks -> preprocess / early.
    kw = "Example Action Film movie"
    py = pd.DataFrame({kw: [0 if v == "<1" else int(v) for v in film], TRENDS_ANCHOR: [int(v) for v in anchor]},
                      index=days)
    weeks = weekly_interest(py, kw, TRENDS_ANCHOR, rd)
    rows = pd.DataFrame([{"film_id": "x", "week": w, "interest": v[0], "anchor": v[1]} for w, v in weeks.items()])
    train_final = summarise_trends(rows).iloc[0].to_dict()
    (tmp_path / "x.json").write_text(json.dumps({"weeks": {str(w): v for w, v in weeks.items()}}))
    train_early = _trends(tmp_path / "x.json")

    got = trends_from_csv(text, rd)
    assert got["weeks"] == list(range(-8, 0))
    assert got["final"] == pytest.approx(train_final) and got["early"] == pytest.approx(train_early)


def test_trends_csv_without_the_anchor_is_rejected():
    from screensmart.acquire.sources import parse_trends_csv
    with pytest.raises(ValueError, match="movie tickets"):
        parse_trends_csv("Category: All categories\n\nDay,Dune movie: (United States)\n2026-01-01,5\n2026-01-02,7\n")


# ----------------------------------------------------------------------------- hosted bundle and best weekend
def _stage_results(best1="lightgbm", best2="logistic"):
    from screensmart.stage1 import Stage1Result
    from screensmart.stage2 import Stage2Result
    s1 = Stage1Result("all", None, {"ridge": "r", "random_forest": "rf", "lightgbm": "lgb", "mlp": "nn"}, {}, best1,
                      pd.DataFrame(), {"val": {"x": 1}}, quantile_models={0.5: ("q5l", "q5h"), 0.8: ("q8l", "q8h")},
                      cqr_qhat={0.5: 0.2, 0.8: 0.6})
    s2 = Stage2Result({"logistic": "lr", "svm": "sv", "lightgbm": "lgb2"}, {}, best2, "calibrated", ["a"],
                      pd.DataFrame(), {}, {}, pd.DataFrame(), pd.Series(dtype=float), np.zeros(1))
    return {"stage1": s1, "stage2": s2, "feature_cols": ["a"], "summary": {"x": 1}}


def test_hosted_bundle_keeps_only_what_the_dashboard_uses():
    from screensmart.deploy import slim_main
    b = slim_main(_stage_results())
    s1, s2 = b["stage1"], b["stage2"]
    assert s1.models == {"lightgbm": "lgb"} and s1.quantile_models == {0.8: ("q8l", "q8h")} and s1.cqr_qhat == {0.8: 0.6}
    assert s2.models == {"logistic": "lr"} and s2.calibrated == "calibrated"  # the tier model and its calibration
    assert b["summary"] == {"x": 1} and b["feature_cols"] == ["a"]
    # A chosen model that can't explain its forecasts keeps LightGBM, which the dashboard falls back on.
    assert set(slim_main(_stage_results(best1="mlp"))["stage1"].models) == {"mlp", "lightgbm"}


def test_big_best_weekend_gaps_get_a_caution():
    from screensmart.advice import weekend_gap_note
    assert weekend_gap_note(15.0e6, 10.0e6) is None  # +50% exactly: no note
    assert weekend_gap_note(15.1e6, 10.0e6) == ("Big gaps between dates mostly reflect which films usually open "
                                                "then, not the date itself.")
    assert weekend_gap_note(2.1e6, 0.43e6) is not None and weekend_gap_note(1.0, 0.0) is None


# ----------------------------------------------------------------------------- renamed TMDb collections
class _FakeTmdbRenamed(_FakeTmdb):
    """TMDb today: the film's series has a new name but the same collection id."""
    def get(self, url, params=None):
        r = super().get(url, params)
        if url.endswith("/movie/2"):
            r.payload["belongs_to_collection"] = {"id": 1701563, "name": "The Hunger Games Prequel Collection"}
        return r


def test_a_renamed_tmdb_collection_still_links_to_its_earlier_films():
    from types import SimpleNamespace
    from screensmart.acquire.sources import tmdb_lookup
    from screensmart.predict import NEW_FRANCHISE, Forecaster, match_collection
    old = "The Hunger Games – New Trilogy Collection"  # the name when the data was collected
    parts = pd.DataFrame({"collection": [old, old, "Dune Collection"], "collection_id": [1701563, 1701563, 726871],
                          "part_tmdb_id": [695721, 1300968, 438631],
                          "part_release_date": ["2023-11-15", "2026-11-18", "2021-09-15"]})
    known = [old, "Dune Collection"]
    t = tmdb_lookup("Dune: Part Two", 2024, _FakeTmdbRenamed(), {})
    assert t["collection"] == "The Hunger Games Prequel Collection" and t["collection_id"] == 1701563
    assert match_collection(t["collection"], t["collection_id"], None, known, parts) == old  # by collection id
    assert match_collection("Renamed again", None, 1300968, known, parts) == old  # the film listed as a part
    assert match_collection("Dune Collection", None, None, known, parts) == "Dune Collection"  # name unchanged
    assert match_collection("Some New Series", 999, 1, known, parts) is None
    fc = SimpleNamespace(known_collections=lambda: known, parts=parts)
    choose = lambda *a: Forecaster.franchise_choice(fc, *a)
    assert choose("The Hunger Games Prequel Collection", 1701563, 1300968) == old
    assert choose("", None, 1300968) == "(none)" and choose("Some New Series", 999, 1) == NEW_FRANCHISE


# ----------------------------------------------------------------------------- find a film (autofill)
def test_us_theatrical_date_prefers_the_us_cinema_release():
    from screensmart.acquire.sources import us_theatrical_date
    rd = lambda t, d: {"type": t, "release_date": f"{d}T00:00:00.000Z"}
    results = [{"iso_3166_1": "GB", "release_dates": [rd(3, "2026-11-19")]},
               {"iso_3166_1": "US", "release_dates": [rd(1, "2026-11-16"), rd(3, "2026-11-27"), rd(3, "2026-11-20"),
                                                     rd(4, "2027-01-05")]}]
    assert us_theatrical_date(results) == (pd.Timestamp("2026-11-20"), "US theatrical")  # not the premiere or GB
    limited = [{"iso_3166_1": "US", "release_dates": [rd(2, "2026-12-04"), rd(1, "2026-11-01")]}]
    assert us_theatrical_date(limited) == (pd.Timestamp("2026-12-04"), "US limited theatrical")
    assert us_theatrical_date([{"iso_3166_1": "US", "release_dates": [rd(4, "2027-01-05")]}]) == (None, "")
    assert us_theatrical_date([]) == (None, "")


def test_distributor_guess_from_production_companies():
    from screensmart.autofill import guess_distributor
    known = ["Universal Pictures", "Lionsgate", "Lions Gate Films", "A24", "Sony Pictures Releasing", "Neon"]
    assert guess_distributor(["Lionsgate", "Color Force"], known) == ("Lionsgate", "Lionsgate")
    assert guess_distributor(["Color Force", "Columbia Pictures"], known) == ("Sony Pictures Releasing", "Columbia Pictures")
    assert guess_distributor(["Pixar"], known) == ("Walt Disney Studios Motion Pictures", "Pixar")
    assert guess_distributor(["A24"], known) == ("A24", "A24")  # a company that is also a known distributor
    assert guess_distributor(["Tiny Producer LLC", ""], known) == (None, None)
    assert guess_distributor([], known) == (None, None)


def test_previous_opening_uses_the_models_rule_and_results_put_upcoming_first():
    from screensmart.autofill import order_results, previous_opening
    hist = pd.DataFrame({"title": ["One", "Two", "Three", "Other"], "collection": ["C", "C", "C", "D"],
                         "release_date": pd.to_datetime(["2012-03-23", "2023-11-17", "2027-05-01", "2024-01-01"]),
                         "opening_gross": [150e6, 44.7e6, 99e6, 1e6]})
    p = previous_opening(hist, "C", "2026-11-20")
    assert p["title"] == "Two" and p["opening"] == 44.7e6  # the most recent earlier entry, never a later one
    assert previous_opening(hist, "C", "2010-01-01") is None and previous_opening(hist, "", "2026-11-20") is None
    hits = [{"id": 1, "release_date": "2020-01-01", "popularity": 50}, {"id": 2, "release_date": "2026-12-25", "popularity": 1},
            {"id": 3, "release_date": "2026-11-27", "popularity": 2}, {"id": 4, "release_date": "", "popularity": 90}]
    assert [h["id"] for h in order_results(hits, "2026-11-21")] == [3, 2, 4, 1]


def _autofill(details=None, wikipedia=None, trailer=None, trends=None, collections=None):
    from screensmart.autofill import autofill_film
    from screensmart.predict import NEW_FRANCHISE, match_collection
    known_coll = ["The Hunger Games – New Trilogy Collection"]
    parts = pd.DataFrame({"collection": known_coll * 2, "collection_id": [1701563, 1701563],
                          "part_tmdb_id": [695721, 1300968]})

    def choice(name, cid, tid):
        return "(none)" if not (name or cid) else match_collection(name, cid, tid, known_coll, parts) or NEW_FRANCHISE
    hist = pd.DataFrame({"title": ["The Ballad of Songbirds & Snakes"], "collection": known_coll,
                         "release_date": pd.to_datetime(["2023-11-17"]), "opening_gross": [44658399.0]})
    d = {"tmdb_id": 1300968, "title": "Sunrise", "release_date": "2026-11-18", "us_release_date": "2026-11-20",
         "genres": "Science Fiction|Action|Adventure", "certification": "PG-13", "runtime": 158, "budget": 185e6,
         "original_language": "en", "cast": "A|B|C", "director": "Francis Lawrence", "poster_path": "/p.jpg",
         "collection": "The Hunger Games Prequel Collection", "collection_id": 1701563,
         "companies": "Lionsgate|Color Force", **(details or {})}
    ok_wiki = {"article": "Sunrise", "early": {"early_wiki_views_28d": 1.0, "early_wiki_views_7d": 2.0, "early_wiki_growth": 0.1},
               "final": {"wiki_views_28d": 3.0, "wiki_views_7d": 4.0, "wiki_growth": 0.2}}
    ok_yt = {"url": "https://www.youtube.com/watch?v=x", "title": "Sunrise Official Trailer", "channel": "Lionsgate",
             "yt_views": 10.0, "yt_likes": 1.0, "yt_comments": 1.0, "yt_days_before": 220.0}
    ok_tr = {"final": {"trends_peak": 30.0, "trends_mean": 9.0, "trends_slope": 7.0},
             "early": {"early_trends_peak": 4.0, "early_trends_mean": 3.0, "early_trends_slope": 0.5}}
    return autofill_film(d, known_distributors=["Lionsgate", "Universal Pictures"], franchise_choice=choice,
                         history=hist, stages=["facts", "early", "final"], today=pd.Timestamp("2026-11-21"),
                         stage_for=lambda rd: "final", wikipedia=wikipedia or (lambda t, rd: ok_wiki),
                         trailer=trailer or (lambda t, rd: ok_yt), trends=trends or (lambda t, rd: ok_tr))


def test_autofill_fills_every_box_from_one_pick():
    a = _autofill()
    f = a.fields
    assert f["release_date"] == pd.Timestamp("2026-11-20").date()  # the US cinema date, not TMDb's main date
    assert f["distributor"] == "Lionsgate" and f["collection"] == "The Hunger Games – New Trilogy Collection"
    assert f["prev_open_m"] == pytest.approx(44.658399) and f["budget_m"] == 185 and f["cast"] == "A, B, C"
    assert f["wiki_views_7d"] == 4.0 and f["early_wiki_views_28d"] == 1.0 and f["yt_views"] == 10.0
    assert f["trends_peak"] == 30.0 and f["early_trends_slope"] == 0.5 and f["stage"] == "final"
    assert a.extra["yt_url"].endswith("v=x")
    assert any(x.startswith("Distributor: Lionsgate is a guess") for x in a.check)  # always flagged as a guess
    assert any(x.startswith("Same weekend: counted as a typical weekend") for x in a.check)
    assert len(a.check) == 2  # nothing else to check


def test_autofill_fallbacks_become_please_check_lines():
    from screensmart.acquire.sources import YouTubeQuotaError
    from screensmart.predict import TrendsUnavailable

    def quota(t, rd):
        raise YouTubeQuotaError("quota")

    def blocked(t, rd):
        raise TrendsUnavailable("Google blocked the request from this server")
    a = _autofill(details={"us_release_date": "", "companies": "Tiny Producer", "budget": None, "tmdb_id": 999,
                           "collection": "Some New Series", "collection_id": 42},
                  wikipedia=lambda t, rd: None, trailer=quota, trends=blocked)
    f, check = a.fields, " | ".join(a.check)
    assert f["release_date"] == pd.Timestamp("2026-11-18").date() and "has no US cinema date" in check
    assert "distributor" not in f and "Distributor: couldn't tell" in check and "Tiny Producer" in check
    assert f["budget_m"] is None and "Budget: not on TMDb" in check
    assert f["collection"] == "(new franchise not in data)" and "isn't in our data" in check
    assert "Wikipedia: no matching article found" in check
    assert "YouTube's daily limit is used up; it resets at midnight Pacific time" in check
    assert "Google Trends: Google blocked the request from this server. Use Open Google Trends" in check
    assert not any(k.startswith(("wiki_", "yt_", "trends_")) for k in f)
    assert any(x.startswith("YouTube: no API key") for x in _autofill(trailer=lambda t, rd: None).check)


def test_trailer_search_reports_the_quota_and_trends_blocks_are_clear(monkeypatch):
    from screensmart.acquire.sources import YouTubeQuotaError, search_trailer
    from screensmart.predict import TrendsUnavailable, fetch_trends, redact, trends_from_daily

    class QuotaHttp:
        def get(self, url, params=None, retries=6):
            return SimpleNamespace(ok=False, status_code=403, content=b"x",
                                   json=lambda: {"error": {"errors": [{"reason": "quotaExceeded"}]}})
    with pytest.raises(YouTubeQuotaError):
        search_trailer("Sunrise", "2026-11-20", QuotaHttp(), "k")

    class Blocked:
        def build_payload(self, *a, **k):
            raise RuntimeError("The request failed: Google returned a response with code 429")
    with pytest.raises(TrendsUnavailable, match="blocked"):
        fetch_trends("Sunrise", "2026-11-20", today="2026-11-21", client=Blocked())
    with pytest.raises(TrendsUnavailable, match="start on"):
        fetch_trends("Sunrise", "2027-06-01", today="2026-11-21", client=Blocked())  # window not started yet

    days = pd.date_range("2026-09-25", "2026-11-19")
    daily = pd.DataFrame({"Sunrise movie": np.arange(len(days)) % 50, "movie tickets": 40}, index=days)

    class Works:
        def build_payload(self, kw, timeframe, geo):
            assert kw == ["Sunrise movie", "movie tickets"] and timeframe == "2026-09-25 2026-11-19" and geo == "US"

        def interest_over_time(self):
            return daily.assign(isPartial=False)
    got = fetch_trends("Sunrise", "2026-11-20", today="2026-11-21", client=Works())
    assert got == trends_from_daily(daily, "Sunrise movie", "movie tickets", "2026-11-20")
    monkeypatch.setenv("YOUTUBE_API_KEY", "secret123")
    assert redact("GET https://x/search?key=secret123&q=a") == "GET https://x/search?key=<key>&q=a"


def test_pick_trailer_gives_the_same_answer_whatever_youtubes_order():
    from screensmart.acquire.sources import pick_trailer
    one = {"title": "The Hunger Games: Sunrise on the Reaping (2026) Official Trailer – Joseph Zada", "id": "fS35YSjopjE",
           "published": "2026-04-13T13:00:02Z"}
    two = {"title": "The Hunger Games: Sunrise on the Reaping (2026) Official Trailer 2 - Joseph Zada", "id": "lYXtL5TreOE",
           "published": "2026-09-16T13:00:01Z"}
    fan = {"title": "The Hunger Games: Sunrise on the Reaping (2026) Official Fan Edit Trailer", "id": "x",
           "published": "2026-01-01T00:00:00Z"}
    title = "The Hunger Games: Sunrise on the Reaping"
    assert pick_trailer(title, [two, one, fan])["id"] == pick_trailer(title, [one, two, fan])["id"] == "fS35YSjopjE"


# ----------------------------------------------------------------------------- data-source credits
def test_credits_carry_each_sources_required_wording():
    from screensmart.credits import CLOSING, CREDITS, TRENDS_LINE, credits_text
    text = credits_text()
    assert "This product uses the TMDB API but is not endorsed or certified by TMDB." in text
    assert "Data source: Google Trends (https://www.google.com/trends)" in text and TRENDS_LINE in text
    assert "licensed under CC BY-NC 4.0 and used for non-commercial purposes." in text
    assert "Page views from the Wikimedia Analytics API (CC0)." in text
    assert any(url == "https://www.youtube.com/t/terms" for _, _, links in CREDITS for _, url in links)
    assert text.endswith(CLOSING) and "Forecasts are advice only." in CLOSING
    app = (config.ROOT / "app" / "streamlit_app.py").read_text()
    assert "trends_source()" in app and "credits_section()" in app  # shown under the upload and on the page


def test_user_agent_always_gives_wikimedia_a_contact(monkeypatch):
    from screensmart.acquire.common import user_agent
    monkeypatch.delenv("WIKI_CONTACT", raising=False)
    assert "no contact set" not in user_agent() and "https://screensmart-jeanette.streamlit.app" in user_agent()
    monkeypatch.setenv("WIKI_CONTACT", "someone@example.org")
    assert "someone@example.org" in user_agent() and "no contact set" not in user_agent()


# ----------------------------------------------------------------------------- forecast page wording and layout
def test_forecast_page_keeps_to_the_screen_plan_in_plain_words():
    """The first screen shows the screen plan in plain words; the extra panels fold away, and the 2024 films say
    what they are for."""
    app = (config.ROOT / "app" / "streamlit_app.py").read_text()
    for old in ("Central estimate", "Biggest lifts", "Biggest drags", "2024 examples:"):
        assert old not in app, old
    assert "Best guess" in app and "Pushed the forecast up" in app
    assert "Test it on real 2024 films." in app and "The models never saw these" in app
    for panel in ("Why this forecast", "Similar past films", "Try other weekends",
                  "Where this sits among the three sizes", "More details: rating, runtime, budget, cast and franchise"):
        assert f'st.expander("{panel}"' in app, panel
    assert "\u2014" not in app  # no em dashes in what people see



# ----------------------------------------------------------------------------- trust signals on the forecast page
def test_size_confidence_is_labelled_as_being_about_the_size():
    app = (config.ROOT / "app" / "streamlit_app.py").read_text()
    assert ">How sure about the size</div>" in app and ">How sure</div>" not in app
    assert "chance {r.tier} is right</span>" in app and ">{conf_text}</span>" in app
    assert "probability</span>" not in app  # the bare "97% probability" chip is gone
    assert 'title="Chance this tier is the right one, from the tier model."' in app
    assert 'title="{esc(conf_tip)}"' in app


def test_size_chip_says_the_forecasts_disagree_but_keeps_the_probability():
    from screensmart.advice import CONFIDENCE_TIP, size_confidence_chip
    ranges = {"limited": (11e3, 620e3), "standard": (210e3, 6.9e6), "wide": (5.4e6, 72e6)}
    # tier_check fires: 90% wide, but the best guess ($740K) fits a smaller release
    assert size_confidence_chip(0.9, "wide", 740e3, ranges, "Low") == (
        "Low confidence: size and money forecast disagree",
        "The size model alone gives 90%, but the best guess fits a smaller release, so treat the size as uncertain.")
    assert "larger release" in size_confidence_chip(0.6, "standard", 9e6, ranges, "Low")[1]
    # past the end of the scale there is no other size to point to, so today's chip stays (Inside Out 2: $104M)
    assert size_confidence_chip(0.99, "wide", 104e6, ranges, "High")[0] == "High confidence in the size"
    assert size_confidence_chip(0.99, "limited", 9e3, ranges, "High")[0] == "High confidence in the size"
    assert size_confidence_chip(0.6, "limited", 2e6, ranges, "Medium")[0].startswith("Low confidence: size and")
    # no warning: today's chip, unchanged (Dune: $70M, 97% wide)
    assert size_confidence_chip(0.97, "wide", 70e6, ranges, "High") == ("High confidence in the size", CONFIDENCE_TIP)
    assert size_confidence_chip(0.55, "standard", 1e6, ranges, "Medium")[0] == "Medium confidence in the size"
    app = (config.ROOT / "app" / "streamlit_app.py").read_text()
    assert "size_confidence_chip(p[r.tier], r.tier, r.point, tier_ranges(ds), r.confidence)" in app
    assert "{p[r.tier]:.0%} chance {r.tier} is right" in app  # the real probability is still shown


def test_size_and_money_disagreement_says_what_to_do():
    from screensmart.advice import size_disagreement
    ranges = {"limited": (11e3, 620e3), "standard": (210e3, 6.9e6), "wide": (5.4e6, 72e6)}
    msg = size_disagreement(740e3, "wide", ranges, "standard", 0.2)
    assert msg == ("The size model and the money forecast disagree. A wide release usually opens at $5.4M to $72M, "
                   "but this forecast is $740K. Before booking, add any missing details, open Similar past films "
                   "under More detail, and consider the next most likely size (standard, 20% likely).")
    assert size_disagreement(70e6, "wide", ranges, "standard", 0.03) is None  # Dune: inside the usual range
    app = (config.ROOT / "app" / "streamlit_app.py").read_text()
    i = app.index("warning = size_disagreement(r.point, r.tier, tier_ranges(ds), *runner_up(r))")
    assert 'r.confidence = "Low"' in app[i:i + 250]  # the confidence is still forced to Low


def test_weekend_slate_puts_the_biggest_best_guess_first_and_names_it():
    import datetime as dt
    from screensmart.advice import slate_view
    row = lambda film, point, tier: {"Poster": None, "Film": film, "Release date": dt.date(2026, 12, 4),
                                     "Distributor": "X", "Forecast made": "1 to 4 weeks before", "Tier": tier,
                                     "Probability": 0.6, "Confidence": "Medium", "Forecast": point,
                                     "Low": point / 3, "High": point * 4}
    df, show, summary = slate_view([row("Small", 0.73e6, "standard"), row("Behemoth!", 1.3e6, "standard"),
                                    row("Big", 0.9e6, "wide")])
    assert list(show.columns[:3]) == ["Film", "Best guess", "Likely range"]
    assert show["Film"].tolist() == ["Behemoth!", "Big", "Small"] and df["Film"].tolist() == show["Film"].tolist()
    assert show["Best guess"].tolist() == ["$1.3M", "$900K", "$730K"] and show["Likely range"][0] == "$430K to $5.2M"
    assert summary == ("Biggest expected opening: Behemoth! (best guess $1.3M). If screens are short, it has the "
                       "strongest case for more.")
    assert slate_view([row("Only", 1e6, "wide")])[2] is None  # no comparison with a single film
    assert "Forecast" not in show.columns and "Poster" not in show.columns


def test_find_a_film_explains_its_two_ways_and_keeps_the_search():
    app = (config.ROOT / "app" / "streamlit_app.py").read_text()
    assert 'st.caption("Search any film by title and click Use, or choose from the list of upcoming releases.")' in app
    assert 'placeholder="Type a title, then click Use"' in app
    assert 'f"Or choose from upcoming US releases (next 8 weeks, {len(up)} films)"' in app
    assert "Or pick an upcoming US release" not in app
    # the search comes back after a visit to another page (Streamlit drops widget values on a page change)
    assert 's["find_q"] = s["find_q_kept"]' in app and 's["find_q_kept"] = q or ""' in app
    assert 'if "find_q" not in s and s.get("find_q_kept"):' in app  # only when the value was dropped, not cleared


def test_timing_text_explains_the_stage_and_says_when_the_next_one_is_ready():
    from screensmart.advice import stage_availability
    from screensmart.predict import stage_for
    app = (config.ROOT / "app" / "streamlit_app.py").read_text()
    assert ('"Uses film facts plus buzz from 8 to 5 weeks before release, the latest weeks that are "\n'
            '                       "complete at this point."') in app
    assert "stage_availability(stage, rd, today)" in app
    rd = "2026-12-04"  # Behemoth!, two days out: the app picks 1 to 4 weeks before
    assert stage_for(rd, "2026-12-02") == "early"
    assert stage_availability("early", rd, "2026-12-02") == "The day-before forecast is available from 3 Dec 2026."
    assert stage_for(rd, "2026-12-03") == "final"  # ...and the day-before model from the date it names
    assert stage_availability("facts", rd, "2026-10-01") == (
        "The 1 to 4 weeks before forecast is available from 6 Nov 2026, and the day-before forecast from 3 Dec 2026.")
    assert stage_for(rd, "2026-11-05") == "facts" and stage_for(rd, "2026-11-06") == "early"
    assert stage_availability("early", rd, "2026-12-03") == "The day-before forecast is available now."
    assert stage_availability("final", rd, "2026-12-02") == "" and stage_availability("early", rd, "2026-12-05") == ""


# ----------------------------------------------------------------------------- accuracy page wording
def test_accuracy_page_puts_a_plain_line_under_each_score_and_chart():
    app = (config.ROOT / "app" / "streamlit_app.py").read_text()
    page = app[app.index("def page_performance():"):app.index("STAGE_ROWS = {")]
    for line in ('note="How much of the difference between films\' openings the forecast accounts for (100% would '
                 'be "\n                     "perfect).",',
                 'note="Release-size accuracy, with limited, standard and wide counted equally.",',
                 '"Which inputs moved the forecasts most.",',
                 'Ridge and Lasso are simpler "\n                    f"models used for comparison'):
        assert line in page, line
    # every score card and chart heading carries its plain line; the technical names move to the tooltips
    assert "st.metric(" not in page and page.count("metric_card(") == 8 and page.count("note=") == 8
    assert 'st.markdown("##### ' not in page and page.count("chart_title(") == 5
    assert 'chart_title("As release nears"' in app
    for tech in ("R² on the log scale", "macro-F1", "MdAPE", "confusion matrix", "reliability diagram", "SHAP"):
        assert f"Technical name: {tech}" in page or tech in page, tech
    assert "Feature importance, SHAP" not in app  # no jargon in the expander's title
    assert {"ridge", "lasso"} <= set(app[app.index("MODEL_PLAIN = {"):app.index("# Lucide icons")].split('"'))
    assert "—" not in app
