import numpy as np
import pandas as pd
import pytest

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
