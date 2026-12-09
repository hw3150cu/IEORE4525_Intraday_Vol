"""Tests for calendar and cross-asset features on small synthetic panels."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from intraday_vol.features.cross_asset import build_calendar_features, build_cross_asset_features

TIMEZONE = "America/New_York"


def offset(start: pd.Timestamp, minutes: int) -> pd.Timestamp:
    """Return ``start`` shifted forward by ``minutes`` minutes."""
    return start + pd.Timedelta(minutes, unit="min")


def make_panel(
    prices: np.ndarray | list[float],
    start: str = "2024-01-08 09:30",
    timestamps: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Build a one-column panel on consecutive minutes or explicit timestamps."""
    if timestamps is None:
        index = pd.date_range(start, periods=len(prices), freq="min", tz=TIMEZONE)
    else:
        index = pd.DatetimeIndex(timestamps)
        if index.tz is None:
            index = index.tz_localize(TIMEZONE)
    return pd.DataFrame({"Trade Close": np.asarray(prices, dtype=float)}, index=index)


def test_calendar_features_match_hand_computed_values() -> None:
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-08 09:30", tz=TIMEZONE),
            pd.Timestamp("2024-01-08 10:35", tz=TIMEZONE),
            pd.Timestamp("2024-01-08 16:00", tz=TIMEZONE),
            pd.Timestamp("2024-01-08 09:29", tz=TIMEZONE),
            pd.Timestamp("2024-01-08 16:01", tz=TIMEZONE),
        ]
    )
    features = build_calendar_features(index)

    assert list(features.index) == list(index)
    assert features["minutes_since_open"].iloc[0] == 0
    assert features["minutes_since_open"].iloc[1] == 65
    assert features["minutes_since_open"].iloc[2] == 390
    assert pd.isna(features["minutes_since_open"].iloc[3])
    assert pd.isna(features["minutes_since_open"].iloc[4])
    assert (features["day_of_week"] == 0).all()

    assert features["tod_sin"].iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert features["tod_cos"].iloc[0] == pytest.approx(1.0)
    assert features["tod_sin"].iloc[1] == pytest.approx(math.sqrt(3.0) / 2.0)
    assert features["tod_cos"].iloc[1] == pytest.approx(0.5)
    assert features["tod_sin"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert features["tod_cos"].iloc[2] == pytest.approx(1.0)
    assert pd.isna(features["tod_sin"].iloc[3])
    assert pd.isna(features["tod_cos"].iloc[4])


def test_cross_asset_returns_exclude_target_asset() -> None:
    minutes = np.arange(6)
    panels = {
        "A": make_panel(100.0 * np.exp(0.002 * minutes)),
        "B": make_panel(50.0 * np.exp(0.01 * minutes)),
        "C": make_panel(80.0 * np.exp(-0.005 * minutes)),
    }
    features = build_cross_asset_features(panels, rv_window=3, min_assets=2)

    assert list(features["A"].index) == list(panels["A"].index)
    assert list(features["A"].columns) == [
        "xasset_ret_mean",
        "xasset_rv_mean",
        "xasset_logrv_mean",
        "xasset_ret_dispersion",
        "xasset_logrv_dispersion",
        "xasset_rv_mean_x_session",
        "xasset_count",
    ]

    t3 = panels["A"].index[3]
    expected = np.mean([0.01, -0.005])
    assert features["A"].loc[t3, "xasset_ret_mean"] == pytest.approx(
        expected, rel=1e-12
    )
    assert features["A"].loc[t3, "xasset_count"] == 2

    changed_panels = dict(panels)
    changed_panels["A"] = make_panel(
        100.0 * np.exp(np.array([0.0, 0.5, -0.4, 0.9, 0.2, -0.7]))
    )
    changed = build_cross_asset_features(changed_panels, rv_window=3, min_assets=2)
    assert changed["A"].loc[t3, "xasset_ret_mean"] == pytest.approx(
        expected, rel=1e-12
    )


def test_cross_asset_features_use_exact_timestamps_only() -> None:
    start = pd.Timestamp("2024-01-08 10:00", tz=TIMEZONE)
    minutes_a = [0, 1, 2, 4, 5, 6, 7]
    minutes_b = list(range(8))
    times_a = [offset(start, int(minute)) for minute in minutes_a]
    times_b = [offset(start, int(minute)) for minute in minutes_b]

    prices_a = [100.0 * np.exp(0.01 * minute) for minute in minutes_a]
    prices_c = [80.0 * np.exp(0.01 * minute) for minute in minutes_a]
    prices_b = []
    for minute in minutes_b:
        price = 100.0 * np.exp(0.02 * minute)
        if minute == 3:
            price *= math.exp(1.0)
        prices_b.append(price)

    panels = {
        "A": make_panel(prices_a, timestamps=times_a),
        "B": make_panel(prices_b, timestamps=times_b),
        "C": make_panel(prices_c, timestamps=times_a),
    }
    features = build_cross_asset_features(panels, rv_window=2, min_assets=1)

    assert pd.Timestamp("2024-01-08 10:03", tz=TIMEZONE) not in features["A"].index
    assert features["A"].loc[offset(start, 2), "xasset_ret_mean"] == (
        pytest.approx(0.015, rel=1e-12)
    )
    assert features["A"].loc[offset(start, 5), "xasset_ret_mean"] == (
        pytest.approx(0.015, rel=1e-12)
    )
    # B's spike at 10:03 is only contemporaneous information at 10:04.
    assert features["A"].loc[offset(start, 4), "xasset_ret_mean"] == (
        pytest.approx(-0.98, rel=1e-12)
    )

    without_spike = dict(panels)
    without_spike["B"] = make_panel(
        [100.0 * np.exp(0.02 * minute) for minute in minutes_b], timestamps=times_b
    )
    no_spike = build_cross_asset_features(without_spike, rv_window=2, min_assets=1)
    assert no_spike["A"].loc[offset(start, 2), "xasset_ret_mean"] == (
        pytest.approx(0.015, rel=1e-12)
    )
    assert no_spike["A"].loc[offset(start, 5), "xasset_ret_mean"] == (
        pytest.approx(0.015, rel=1e-12)
    )
    assert no_spike["A"].loc[offset(start, 4), "xasset_ret_mean"] == (
        pytest.approx(0.02, rel=1e-12)
    )

    without_observation = dict(panels)
    without_observation["B"] = make_panel(
        [100.0 * np.exp(0.02 * minute) for minute in minutes_a], timestamps=times_a
    )
    no_observation = build_cross_asset_features(
        without_observation, rv_window=2, min_assets=1
    )
    assert pd.isna(
        no_observation["A"].loc[offset(start, 4), "xasset_ret_mean"]
    )


def test_min_assets_threshold_controls_means() -> None:
    minutes = np.arange(8)
    panels = {
        "A": make_panel(100.0 * np.exp(0.01 * minutes)),
        "B": make_panel(50.0 * np.exp(0.01 * minutes)),
        "C": make_panel(80.0 * np.exp(0.01 * minutes)),
    }
    strict = build_cross_asset_features(panels, rv_window=2, min_assets=3)
    relaxed = build_cross_asset_features(panels, rv_window=2, min_assets=2)

    timestamp = panels["A"].index[5]
    assert pd.isna(strict["A"].loc[timestamp, "xasset_ret_mean"])
    assert pd.isna(strict["A"].loc[timestamp, "xasset_rv_mean"])
    assert pd.isna(strict["A"].loc[timestamp, "xasset_logrv_mean"])
    assert strict["A"].loc[timestamp, "xasset_count"] == 2

    assert relaxed["A"].loc[timestamp, "xasset_ret_mean"] == pytest.approx(
        0.01, rel=1e-12
    )
    assert relaxed["A"].loc[timestamp, "xasset_rv_mean"] == pytest.approx(
        math.sqrt(2.0 * 0.01**2), rel=1e-12
    )
    assert relaxed["A"].loc[timestamp, "xasset_logrv_mean"] == pytest.approx(
        math.log(math.sqrt(2.0 * 0.01**2)), rel=1e-12
    )
    assert relaxed["A"].loc[timestamp, "xasset_count"] == 2


def test_hand_computed_cross_asset_realized_volatility() -> None:
    returns_b = np.array([0.0, 0.01, -0.02, 0.03, -0.01, 0.02])
    returns_c = np.array([0.0, -0.03, 0.01, 0.02, 0.04, -0.02])
    panels = {
        "A": make_panel(75.0 * np.exp(np.cumsum([0.0, 0.02, 0.02, 0.02, 0.02, 0.02]))),
        "B": make_panel(100.0 * np.exp(np.cumsum(returns_b))),
        "C": make_panel(50.0 * np.exp(np.cumsum(returns_c))),
    }
    features = build_cross_asset_features(panels, rv_window=3, min_assets=2)

    timestamp = panels["A"].index[5]
    rv_b = math.sqrt(0.03**2 + (-0.01) ** 2 + 0.02**2)
    rv_c = math.sqrt(0.02**2 + 0.04**2 + (-0.02) ** 2)
    assert features["A"].loc[timestamp, "xasset_rv_mean"] == pytest.approx(
        (rv_b + rv_c) / 2.0, rel=1e-12
    )
    assert features["A"].loc[timestamp, "xasset_count"] == 2


def test_rv_mean_x_session_hand_computed() -> None:
    minutes = np.arange(391)
    panels = {
        "A": make_panel(75.0 * np.exp(0.005 * minutes)),
        "B": make_panel(100.0 * np.exp(0.01 * minutes)),
        "C": make_panel(50.0 * np.exp(0.01 * minutes)),
    }
    features = build_cross_asset_features(panels, rv_window=5, min_assets=2)

    # 10:35 is 65 minutes after the open, so the session factor is 65 / 390.
    timestamp = pd.Timestamp("2024-01-08 10:35", tz=TIMEZONE)
    expected_rv = math.sqrt(5.0 * 0.01**2)
    assert features["A"].loc[timestamp, "xasset_rv_mean"] == pytest.approx(
        expected_rv, rel=1e-12
    )
    assert features["A"].loc[timestamp, "xasset_rv_mean_x_session"] == pytest.approx(
        expected_rv * 65.0 / 390.0, rel=1e-12
    )

    # 16:00 is 390 minutes after the open, so the factor is exactly one.
    close = pd.Timestamp("2024-01-08 16:00", tz=TIMEZONE)
    assert features["A"].loc[close, "xasset_rv_mean_x_session"] == pytest.approx(
        features["A"].loc[close, "xasset_rv_mean"], rel=1e-12
    )


def test_rv_mean_x_session_nan_mask_matches_rv_mean() -> None:
    minutes = np.arange(13)
    full_panels = {
        "A": make_panel(100.0 * np.exp(0.01 * minutes)),
        "B": make_panel(60.0 * np.exp(0.02 * minutes)),
        "C": make_panel(40.0 * np.exp(-0.01 * minutes)),
    }
    gappy_panels = dict(full_panels)
    gappy_panels["B"] = full_panels["B"].drop(index=full_panels["B"].index[5])
    features = build_cross_asset_features(gappy_panels, rv_window=3, min_assets=2)

    for asset in gappy_panels:
        assert (
            features[asset]["xasset_rv_mean_x_session"].isna()
            == features[asset]["xasset_rv_mean"].isna()
        ).all()


def test_rv_mean_x_session_no_lookahead_on_future_mutation() -> None:
    minutes = np.arange(20)
    panels = {
        "A": make_panel(100.0 * np.exp(0.01 * minutes)),
        "B": make_panel(60.0 * np.exp(0.02 * minutes)),
        "C": make_panel(40.0 * np.exp(-0.01 * minutes)),
    }
    base = build_cross_asset_features(panels, rv_window=3, min_assets=2)

    mutated_panels = dict(panels)
    prices = mutated_panels["B"]["Trade Close"].to_numpy().copy()
    prices[-1] *= math.exp(0.5)
    mutated_panels["B"] = pd.DataFrame(
        {"Trade Close": prices}, index=mutated_panels["B"].index
    )
    mutated = build_cross_asset_features(mutated_panels, rv_window=3, min_assets=2)

    # A future return cannot change any earlier interaction value.
    for asset in panels:
        cutoff = panels[asset].index[-2]
        pd.testing.assert_series_equal(
            base[asset].loc[:cutoff, "xasset_rv_mean_x_session"],
            mutated[asset].loc[:cutoff, "xasset_rv_mean_x_session"],
            check_exact=True,
        )

    # The last minute's own return is same-minute information, so it does
    # change A's interaction (B is one of A's other assets).
    last = panels["A"].index[-1]
    assert mutated["A"].loc[last, "xasset_rv_mean_x_session"] != base["A"].loc[
        last, "xasset_rv_mean_x_session"
    ]


def test_no_lookahead_when_future_rows_are_removed() -> None:
    minutes = np.arange(12)
    panels = {
        "A": make_panel(100.0 * np.exp(0.01 * minutes + 0.005 * (minutes % 3))),
        "B": make_panel(50.0 * np.exp(-0.02 * minutes)),
        "C": make_panel(80.0 * np.exp(0.015 * minutes)),
    }
    full = build_cross_asset_features(panels, rv_window=4, min_assets=2)

    cut = 7
    truncated_panels = {
        asset: panel.loc[: panel.index[cut]] for asset, panel in panels.items()
    }
    truncated = build_cross_asset_features(truncated_panels, rv_window=4, min_assets=2)

    for asset in panels:
        cutoff = panels[asset].index[cut]
        pd.testing.assert_frame_equal(
            full[asset].loc[:cutoff], truncated[asset].loc[:cutoff], check_exact=True
        )


def test_missing_minute_propagates_nan_without_stale_values() -> None:
    minutes = np.arange(13)
    full_panels = {
        "A": make_panel(100.0 * np.exp(0.01 * minutes)),
        "B": make_panel(60.0 * np.exp(0.02 * minutes)),
        "C": make_panel(40.0 * np.exp(-0.01 * minutes)),
    }
    drop_time = full_panels["B"].index[5]
    gappy_panels = dict(full_panels)
    gappy_panels["B"] = full_panels["B"].drop(index=drop_time)

    full = build_cross_asset_features(full_panels, rv_window=3, min_assets=2)
    gappy = build_cross_asset_features(gappy_panels, rv_window=3, min_assets=2)

    assert full["A"].loc[drop_time, "xasset_ret_mean"] == pytest.approx(
        0.005, rel=1e-12
    )
    assert pd.isna(gappy["A"].loc[drop_time, "xasset_ret_mean"])
    assert gappy["A"].loc[drop_time, "xasset_count"] == 1

    # B has no return at minute 6 because its previous observation is minute 4.
    minute6 = full_panels["A"].index[6]
    assert pd.isna(gappy["A"].loc[minute6, "xasset_ret_mean"])
    assert gappy["A"].loc[minute6, "xasset_count"] == 1

    # The next one-minute return is valid again, with no stale value carried.
    minute7 = full_panels["A"].index[7]
    assert gappy["A"].loc[minute7, "xasset_ret_mean"] == pytest.approx(
        np.mean([0.02, -0.01]), rel=1e-12
    )
    assert gappy["A"].loc[minute7, "xasset_count"] == 2

    # B's RV needs three consecutive returns, so it returns at minute 9.
    for minute in (6, 7, 8):
        timestamp = full_panels["A"].index[minute]
        assert pd.isna(gappy["A"].loc[timestamp, "xasset_rv_mean"])

    minute9 = full_panels["A"].index[9]
    rv_b = math.sqrt(3.0 * 0.02**2)
    rv_c = math.sqrt(3.0 * 0.01**2)
    assert gappy["A"].loc[minute9, "xasset_rv_mean"] == pytest.approx(
        (rv_b + rv_c) / 2.0, rel=1e-12
    )
    assert gappy["A"].loc[minute9, "xasset_count"] == 2


def test_returns_do_not_cross_sessions() -> None:
    day1 = pd.date_range("2024-01-08 15:58", periods=3, freq="min", tz=TIMEZONE)
    day2 = pd.date_range("2024-01-09 09:30", periods=3, freq="min", tz=TIMEZONE)
    index = day1.append(day2)
    prices = 100.0 * np.exp(0.01 * np.arange(len(index)))
    panels = {
        "A": pd.DataFrame({"Trade Close": prices}, index=index),
        "B": pd.DataFrame({"Trade Close": prices}, index=index),
    }
    features = build_cross_asset_features(panels, rv_window=2, min_assets=1)

    # A naive return would connect the prior close to the next open.
    assert pd.isna(features["A"].loc[day2[0], "xasset_ret_mean"])
    assert features["A"].loc[day1[1], "xasset_ret_mean"] == pytest.approx(
        0.01, rel=1e-12
    )
    assert features["A"].loc[day2[1], "xasset_ret_mean"] == pytest.approx(
        0.01, rel=1e-12
    )


def test_hand_computed_logrv_mean_excludes_self() -> None:
    returns_b = np.array([0.0, 0.01, -0.02, 0.03, -0.01, 0.02])
    returns_c = np.array([0.0, -0.03, 0.01, 0.02, 0.04, -0.02])
    panels = {
        "A": make_panel(75.0 * np.exp(np.cumsum([0.0, 0.02, 0.02, 0.02, 0.02, 0.02]))),
        "B": make_panel(100.0 * np.exp(np.cumsum(returns_b))),
        "C": make_panel(50.0 * np.exp(np.cumsum(returns_c))),
    }
    features = build_cross_asset_features(panels, rv_window=3, min_assets=2)
    timestamp = panels["A"].index[5]

    rv_a = math.sqrt(3.0 * 0.02**2)
    rv_b = math.sqrt(0.03**2 + (-0.01) ** 2 + 0.02**2)
    rv_c = math.sqrt(0.02**2 + 0.04**2 + (-0.02) ** 2)

    # Each asset averages the log RV of the other two only.
    assert features["A"].loc[timestamp, "xasset_logrv_mean"] == pytest.approx(
        (math.log(rv_b) + math.log(rv_c)) / 2.0, rel=1e-12
    )
    assert features["B"].loc[timestamp, "xasset_logrv_mean"] == pytest.approx(
        (math.log(rv_a) + math.log(rv_c)) / 2.0, rel=1e-12
    )
    assert features["C"].loc[timestamp, "xasset_logrv_mean"] == pytest.approx(
        (math.log(rv_a) + math.log(rv_b)) / 2.0, rel=1e-12
    )


def test_logrv_mean_nan_when_fewer_than_min_assets() -> None:
    minutes = np.arange(8)
    panels = {
        "A": make_panel(100.0 * np.exp(0.01 * minutes)),
        "B": make_panel(50.0 * np.exp(0.02 * minutes)),
        "C": make_panel(80.0 * np.exp(-0.01 * minutes)),
    }
    timestamp = panels["A"].index[6]

    strict = build_cross_asset_features(panels, rv_window=2, min_assets=3)
    assert pd.isna(strict["A"].loc[timestamp, "xasset_logrv_mean"])

    # A constant-price asset has zero realized volatility. Its log is
    # undefined, so it cannot contribute to the log-RV mean ...
    flat = dict(panels)
    flat["C"] = make_panel(np.full(8, 80.0))
    features = build_cross_asset_features(flat, rv_window=2, min_assets=2)
    assert pd.isna(features["A"].loc[timestamp, "xasset_logrv_mean"])
    # ... while the raw RV mean still counts it as a genuine observation.
    assert features["A"].loc[timestamp, "xasset_rv_mean"] == pytest.approx(
        math.sqrt(2.0 * 0.02**2) / 2.0, rel=1e-12
    )


def _legacy_other_means(
    panels: dict[str, pd.DataFrame], rv_window: int, min_assets: int
) -> dict[str, pd.DataFrame]:
    """Frozen copy of the pre-log-RV aggregation, for a bitwise regression."""
    from intraday_vol.features.cross_asset import (
        _backward_realized_volatility,
        _one_minute_log_returns,
    )

    returns = {}
    realized_volatilities = {}
    for asset, panel in panels.items():
        ordered = panel.sort_index()
        asset_returns = _one_minute_log_returns(ordered)
        returns[asset] = asset_returns
        realized_volatilities[asset] = _backward_realized_volatility(
            asset_returns, rv_window
        )
    wide_returns = pd.concat(returns, axis=1, sort=True)
    wide_rv = pd.concat(realized_volatilities, axis=1, sort=True)
    return_sum = wide_returns.sum(axis=1, skipna=True)
    return_count = wide_returns.notna().sum(axis=1)
    rv_sum = wide_rv.sum(axis=1, skipna=True)
    rv_count = wide_rv.notna().sum(axis=1)

    out = {}
    for asset, panel in panels.items():
        own_return = wide_returns[asset]
        own_rv = wide_rv[asset]
        other_return_count = return_count - own_return.notna().astype("int64")
        other_rv_count = rv_count - own_rv.notna().astype("int64")
        other_return_sum = return_sum - own_return.fillna(0.0)
        other_rv_sum = rv_sum - own_rv.fillna(0.0)
        return_mean = other_return_sum / other_return_count.where(
            other_return_count >= min_assets
        )
        rv_mean = other_rv_sum / other_rv_count.where(other_rv_count >= min_assets)
        out[asset] = pd.DataFrame(
            {
                "xasset_ret_mean": return_mean,
                "xasset_rv_mean": rv_mean,
                "xasset_count": other_return_count.astype("Int64"),
            },
            index=wide_returns.index,
        ).reindex(panel.index)
    return out


def test_pre_existing_columns_are_bitwise_unchanged() -> None:
    rng = np.random.default_rng(7)
    minutes = 40
    panels = {}
    for name, drift, vol in (
        ("A", 0.0, 0.002),
        ("B", 0.001, 0.005),
        ("C", -0.0005, 0.003),
        ("D", 0.0002, 0.004),
    ):
        log_returns = rng.normal(drift, vol, minutes)
        panels[name] = make_panel(100.0 * np.exp(np.cumsum(log_returns)))
    panels["B"] = panels["B"].drop(index=panels["B"].index[[7, 8]])
    panels["D"] = panels["D"].drop(index=panels["D"].index[[20]])

    features = build_cross_asset_features(panels, rv_window=5, min_assets=2)
    legacy = _legacy_other_means(panels, 5, 2)

    for asset in panels:
        for column in ("xasset_ret_mean", "xasset_rv_mean", "xasset_count"):
            pd.testing.assert_series_equal(
                features[asset][column], legacy[asset][column], check_exact=True
            )


def test_concat_does_not_emit_sorting_deprecation() -> None:
    # pandas 3 warns when concat has to sort all-DatetimeIndex inputs by
    # default; an interleaved asset index reproduces that path. The call must
    # pass sort=True explicitly, so no deprecation may escape.
    start = pd.Timestamp("2024-01-08 10:00", tz=TIMEZONE)
    minutes_a = [0, 1, 2, 4, 5, 6, 7]
    minutes_b = list(range(8))
    panels = {
        "A": make_panel(
            [100.0 * np.exp(0.01 * minute) for minute in minutes_a],
            timestamps=[offset(start, minute) for minute in minutes_a],
        ),
        "B": make_panel(
            [100.0 * np.exp(0.02 * minute) for minute in minutes_b],
            timestamps=[offset(start, minute) for minute in minutes_b],
        ),
        "C": make_panel(
            [80.0 * np.exp(0.01 * minute) for minute in minutes_a],
            timestamps=[offset(start, minute) for minute in minutes_a],
        ),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", FutureWarning)
        build_cross_asset_features(panels, rv_window=2, min_assets=1)
