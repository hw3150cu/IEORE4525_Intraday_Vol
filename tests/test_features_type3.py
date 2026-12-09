"""Tests for the optional Type-3 intraday and cross-asset feature extensions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from intraday_vol.features.cross_asset import build_calendar_features, build_cross_asset_features
from intraday_vol.features.intraday import (
    FEATURE_COLUMNS,
    build_intraday_features,
    feature_columns,
)

TZ = "America/New_York"
WINDOWS = (5, 15, 30)


def _session(day: str, minutes: int = 61, start: str = "09:30") -> pd.DatetimeIndex:
    return pd.date_range(f"{day} {start}", periods=minutes, freq="min", tz=TZ)


def _make_panel(
    index: pd.DatetimeIndex,
    close: np.ndarray | list[float],
    *,
    high: np.ndarray | list[float] | None = None,
    low: np.ndarray | list[float] | None = None,
    volume: np.ndarray | list[float] | None = None,
    value: np.ndarray | list[float] | None = None,
    ticks: np.ndarray | list[float] | None = None,
    bid_close: np.ndarray | list[float] | None = None,
    ask_close: np.ndarray | list[float] | None = None,
    bid_volume: np.ndarray | list[float] | None = None,
    ask_volume: np.ndarray | list[float] | None = None,
    bid_ticks: np.ndarray | list[float] | None = None,
    ask_ticks: np.ndarray | list[float] | None = None,
) -> pd.DataFrame:
    count = len(index)
    close = np.asarray(close, dtype=float)
    volume = np.ones(count) if volume is None else np.asarray(volume, dtype=float)
    ticks = np.ones(count) if ticks is None else np.asarray(ticks, dtype=float)
    high = close + 0.03 if high is None else np.asarray(high, dtype=float)
    low = close - 0.03 if low is None else np.asarray(low, dtype=float)
    value = close * volume if value is None else np.asarray(value, dtype=float)
    bid_close = (
        close - 0.02 if bid_close is None else np.asarray(bid_close, dtype=float)
    )
    ask_close = (
        close + 0.02 if ask_close is None else np.asarray(ask_close, dtype=float)
    )
    bid_volume = volume if bid_volume is None else np.asarray(bid_volume, dtype=float)
    ask_volume = volume if ask_volume is None else np.asarray(ask_volume, dtype=float)
    bid_ticks = ticks if bid_ticks is None else np.asarray(bid_ticks, dtype=float)
    ask_ticks = ticks if ask_ticks is None else np.asarray(ask_ticks, dtype=float)

    data = {
        "Trade Open": close,
        "Trade Close": close,
        "Trade High": high,
        "Trade Low": low,
        "Trade Value": value,
        "Trade Volume": volume,
        "Trade Number Ticks": ticks,
        "Bid Open": bid_close,
        "Bid Close": bid_close,
        "Bid High": bid_close,
        "Bid Low": bid_close,
        "Bid Value": bid_close * bid_volume,
        "Bid Volume": bid_volume,
        "Bid Number Ticks": bid_ticks,
        "Ask Open": ask_close,
        "Ask Close": ask_close,
        "Ask High": ask_close,
        "Ask Low": ask_close,
        "Ask Value": ask_close * ask_volume,
        "Ask Volume": ask_volume,
        "Ask Number Ticks": ask_ticks,
    }
    return pd.DataFrame(data, index=index)


def _random_panel(
    seed: int = 11,
    days: tuple[str, ...] = (
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ),
    minutes: int = 90,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for day in days:
        index = _session(day, minutes=minutes)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, minutes)))
        half_spread = rng.uniform(0.001, 0.01, minutes) * close
        frames.append(
            _make_panel(
                index,
                close,
                volume=rng.lognormal(5.0, 0.5, minutes),
                ticks=rng.integers(1, 50, minutes).astype(float),
                bid_close=close - half_spread,
                ask_close=close + half_spread,
                bid_volume=rng.lognormal(4.5, 0.4, minutes),
                ask_volume=rng.lognormal(4.5, 0.4, minutes),
                bid_ticks=rng.integers(1, 30, minutes).astype(float),
                ask_ticks=rng.integers(1, 30, minutes).astype(float),
            )
        )
    return pd.concat(frames)


def _gappy_panel(seed: int = 21, minutes: int = 120) -> pd.DataFrame:
    """Multi-day panel with random missing minutes inside every session."""
    rng = np.random.default_rng(seed)
    days = ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
    panel = _random_panel(seed=seed, days=days, minutes=minutes)
    keep = rng.random(len(panel)) > 0.08
    return panel.loc[keep]


def _constant_step_panel(
    days: tuple[str, ...],
    steps: tuple[float, ...],
    minutes: int = 41,
) -> pd.DataFrame:
    frames = []
    for day, step in zip(days, steps):
        index = _session(day, minutes=minutes)
        close = 100.0 * np.exp(step * np.arange(minutes))
        frames.append(_make_panel(index, close))
    return pd.concat(frames)


def _cross_panel(
    prices: np.ndarray | list[float],
    start: str = "2024-01-08 09:30",
    timestamps: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    if timestamps is None:
        index = pd.date_range(start, periods=len(prices), freq="min", tz=TZ)
    else:
        index = pd.DatetimeIndex(timestamps)
        if index.tz is None:
            index = index.tz_localize(TZ)
    return pd.DataFrame({"Trade Close": np.asarray(prices, dtype=float)}, index=index)


NEW_INTRADAY_COLUMNS = (
    ["rv_60m", "rv_day_so_far", "vol_ratio_15_30"]
    + [f"rv_tod_ratio_{window}m" for window in WINDOWS]
    + [f"rv{window}m_lag1d" for window in WINDOWS]
)


def test_rv_day_so_far_hand_computed() -> None:
    index = _session("2024-01-02", minutes=4)
    steps = np.array([0.0, 0.01, 0.02, 0.03])
    close = 100.0 * np.exp(np.cumsum(steps))
    features = build_intraday_features(_make_panel(index, close))

    expected = [
        np.nan,
        0.01,
        math.sqrt(0.01**2 + 0.02**2),
        math.sqrt(0.01**2 + 0.02**2 + 0.03**2),
    ]
    for row, value in enumerate(expected):
        observed = features["rv_day_so_far"].iloc[row]
        if np.isnan(value):
            assert np.isnan(observed)
        else:
            assert observed == pytest.approx(value, abs=1e-12)


def test_rv_day_so_far_gap_poisons_the_rest_of_the_session() -> None:
    index = _session("2024-01-02", minutes=6)
    close = 100.0 * np.exp(0.001 * np.arange(6))
    panel = _make_panel(index, close).drop(index[2])
    features = build_intraday_features(panel)

    assert features["rv_day_so_far"].iloc[0] != features["rv_day_so_far"].iloc[0]
    assert np.isfinite(features["rv_day_so_far"].iloc[1])
    for row in range(2, 5):
        assert np.isnan(features["rv_day_so_far"].iloc[row])


def test_rv_lag1d_exact_time_alignment_and_missing_minute() -> None:
    days = ("2024-01-02", "2024-01-03")
    minutes = 11
    frames = []
    for day in days:
        index = _session(day, minutes=minutes)
        close = 100.0 * np.exp(0.001 * np.arange(minutes))
        frame = _make_panel(index, close)
        if day == days[0]:
            frame = frame.drop(pd.Timestamp(f"{day} 09:36", tz=TZ))
        frames.append(frame)
    panel = pd.concat(frames)
    features = build_intraday_features(panel)

    first_day = features.loc[features.index.date == pd.Timestamp(days[0]).date()]
    assert first_day["rv5m_lag1d"].isna().all()

    prior = pd.Timestamp(f"{days[0]} 09:35", tz=TZ)
    same_time = pd.Timestamp(f"{days[1]} 09:35", tz=TZ)
    assert features.loc[same_time, "rv5m_lag1d"] == features.loc[prior, "rv_5m"]
    assert features.loc[same_time, "rv5m_lag1d"] == pytest.approx(
        0.001 * math.sqrt(5.0), abs=1e-15
    )

    # The prior-day minute 09:36 was missing, and 09:37 is poisoned by it.
    for timestamp in ("09:36", "09:37"):
        assert np.isnan(
            features.loc[pd.Timestamp(f"{days[1]} {timestamp}", tz=TZ), "rv5m_lag1d"]
        )
    assert np.isnan(
        features.loc[pd.Timestamp(f"{days[1]} 09:40", tz=TZ), "rv5m_lag1d"]
    )


def test_time_of_day_harmonics_exact_at_minute_zero() -> None:
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-08 09:30", tz=TZ),
            pd.Timestamp("2024-01-08 10:35", tz=TZ),
            pd.Timestamp("2024-01-08 16:00", tz=TZ),
            pd.Timestamp("2024-01-08 09:29", tz=TZ),
        ]
    )
    features = build_calendar_features(index)

    assert features["tod_sin2"].iloc[0] == 0.0
    assert features["tod_cos2"].iloc[0] == 1.0
    assert features["tod_sin3"].iloc[0] == 0.0
    assert features["tod_cos3"].iloc[0] == 1.0

    assert features["tod_sin2"].iloc[1] == pytest.approx(math.sqrt(3.0) / 2.0)
    assert features["tod_cos2"].iloc[1] == pytest.approx(-0.5)
    assert features["tod_sin3"].iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert features["tod_cos3"].iloc[1] == pytest.approx(-1.0)

    assert features["tod_sin2"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert features["tod_cos2"].iloc[2] == pytest.approx(1.0)
    assert features["tod_sin3"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert features["tod_cos3"].iloc[2] == pytest.approx(1.0)

    for name in ("tod_sin2", "tod_cos2", "tod_sin3", "tod_cos3"):
        assert np.isnan(features[name].iloc[3])


def test_truncation_is_bitwise_identical_for_every_column() -> None:
    panel = _gappy_panel()
    full = build_intraday_features(panel)
    assert not np.isinf(full.to_numpy()).any()
    assert set(NEW_INTRADAY_COLUMNS).issubset(full.columns)

    for cut in (len(panel) // 3, 2 * len(panel) // 3, len(panel) - 7):
        truncated = build_intraday_features(panel.iloc[:cut])
        pd.testing.assert_frame_equal(
            full.iloc[:cut], truncated, check_exact=True
        )


def test_future_mutation_does_not_change_the_past() -> None:
    panel = _gappy_panel()
    cut = int(len(panel) * 0.55)
    full = build_intraday_features(panel)

    mutated = panel.copy()
    future = mutated.index > mutated.index[cut - 1]
    for column in mutated.columns:
        mutated.loc[future, column] = mutated.loc[future, column] * 3.0

    mutated_features = build_intraday_features(mutated)
    pd.testing.assert_frame_equal(
        full.iloc[:cut], mutated_features.iloc[:cut], check_exact=True
    )


def test_rv_tod_ratio_uses_prior_days_only() -> None:
    days = ("2024-01-02", "2024-01-03", "2024-01-04")
    panel = _constant_step_panel(days, (0.001, 0.002, 0.003))
    features = build_intraday_features(panel)

    first_day = features.loc[features.index.date == pd.Timestamp(days[0]).date()]
    assert first_day["rv_tod_ratio_5m"].isna().all()

    day_one = pd.Timestamp(f"{days[0]} 09:50", tz=TZ)
    day_two = pd.Timestamp(f"{days[1]} 09:50", tz=TZ)
    day_three = pd.Timestamp(f"{days[2]} 09:50", tz=TZ)
    assert features.loc[day_two, "rv_tod_ratio_5m"] == pytest.approx(2.0, abs=1e-12)
    assert features.loc[day_three, "rv_tod_ratio_5m"] == pytest.approx(2.0, abs=1e-12)

    prior_mean = (features.loc[day_one, "rv_5m"] + features.loc[day_two, "rv_5m"]) / 2.0
    assert features.loc[day_three, "rv_tod_ratio_5m"] == pytest.approx(
        features.loc[day_three, "rv_5m"] / prior_mean, abs=1e-12
    )

    # Same-day rows strictly outside the numerator's 5-minute window cannot
    # change the ratio; only prior days feed the normalization.
    mutated = panel.copy()
    third_day = mutated.index.date == pd.Timestamp(days[2]).date()
    early = third_day & (mutated.index.minute < 45)
    mutated.loc[early, "Trade Close"] = mutated.loc[early, "Trade Close"] * 1.5
    mutated_features = build_intraday_features(mutated)
    assert mutated_features.loc[day_three, "rv_tod_ratio_5m"] == features.loc[
        day_three, "rv_tod_ratio_5m"
    ]


def test_rv_lag1d_reacts_to_prior_day_mutation() -> None:
    days = ("2024-01-02", "2024-01-03")
    panel = _constant_step_panel(days, (0.001, 0.001))
    features = build_intraday_features(panel)

    same_time = pd.Timestamp(f"{days[1]} 09:35", tz=TZ)
    before = features.loc[same_time, "rv5m_lag1d"]

    mutated = panel.copy()
    first_day = mutated.index.date == pd.Timestamp(days[0]).date()
    ramp = np.exp(0.003 * np.arange(first_day.sum()))
    mutated.loc[first_day, "Trade Close"] = (
        mutated.loc[first_day, "Trade Close"].to_numpy() * ramp
    )
    mutated_features = build_intraday_features(mutated)

    assert mutated_features.loc[same_time, "rv5m_lag1d"] != before
    assert mutated_features.loc[same_time, "rv_5m"] == features.loc[
        same_time, "rv_5m"
    ]


def test_vol_ratio_15_30_matches_its_components() -> None:
    panel = _random_panel()
    features = build_intraday_features(panel)
    mask = features[["rv_15m", "rv_30m"]].notna().all(axis=1)
    pd.testing.assert_series_equal(
        features.loc[mask, "vol_ratio_15_30"],
        features.loc[mask, "rv_15m"] / features.loc[mask, "rv_30m"],
        check_exact=True,
        check_names=False,
    )


def test_feature_columns_and_sweepable_long_rv_windows() -> None:
    panel = _random_panel(minutes=40)
    features = build_intraday_features(panel)

    assert list(features.columns) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 81
    assert all(str(dtype) == "float64" for dtype in features.dtypes)
    assert "rv_60m" in features.columns
    assert "rv_45m" not in features.columns

    long_features = build_intraday_features(panel, long_rv_windows=(45, 60))
    assert list(long_features.columns) == feature_columns(
        WINDOWS, (45, 60)
    )
    assert "rv_45m" in long_features.columns

    no_long = build_intraday_features(panel, long_rv_windows=())
    assert "rv_60m" not in no_long.columns
    assert list(no_long.columns) == feature_columns(WINDOWS, ())

    custom = build_intraday_features(panel, windows=(10, 20))
    assert "vol_ratio_15_30" not in custom.columns
    assert "rv_10m" in custom.columns
    assert list(custom.columns) == feature_columns((10, 20))


def test_dispersion_needs_two_other_assets() -> None:
    minutes = np.arange(8)
    panels = {
        "A": _cross_panel(100.0 * np.exp(0.01 * minutes)),
        "B": _cross_panel(50.0 * np.exp(0.02 * minutes)),
    }
    features = build_cross_asset_features(panels, rv_window=3, min_assets=1)

    for asset in panels:
        assert features[asset]["xasset_ret_dispersion"].isna().all()
        assert features[asset]["xasset_logrv_dispersion"].isna().all()
        assert features[asset]["xasset_count"].iloc[5] == 1


def test_dispersion_nan_when_only_one_other_asset_has_exact_time_value() -> None:
    minutes = np.arange(8)
    panels = {
        "A": _cross_panel(100.0 * np.exp(0.01 * minutes)),
        "B": _cross_panel(50.0 * np.exp(0.02 * minutes)),
        "C": _cross_panel(80.0 * np.exp(0.03 * minutes)),
    }
    timestamp = panels["A"].index[5]
    gappy = dict(panels)
    gappy["C"] = panels["C"].drop(index=timestamp)
    features = build_cross_asset_features(gappy, rv_window=3, min_assets=2)

    assert features["A"].loc[timestamp, "xasset_count"] == 1
    assert pd.isna(features["A"].loc[timestamp, "xasset_ret_dispersion"])
    assert pd.isna(features["A"].loc[timestamp, "xasset_logrv_dispersion"])


def test_dispersion_hand_computed_self_excluded_and_price_level_invariant() -> None:
    minutes = np.arange(8)
    rates = {"A": 0.01, "B": 0.02, "C": 0.03}
    panels = {
        asset: _cross_panel(100.0 * np.exp(rate * minutes))
        for asset, rate in rates.items()
    }
    features = build_cross_asset_features(panels, rv_window=3, min_assets=2)
    timestamp = panels["A"].index[5]

    expected_ret = abs(rates["B"] - rates["C"]) / math.sqrt(2.0)
    rv_b = math.sqrt(3.0) * abs(rates["B"])
    rv_c = math.sqrt(3.0) * abs(rates["C"])
    expected_logrv = abs(math.log(rv_b) - math.log(rv_c)) / math.sqrt(2.0)

    assert features["A"].loc[timestamp, "xasset_ret_dispersion"] == pytest.approx(
        expected_ret, rel=1e-12
    )
    assert features["A"].loc[timestamp, "xasset_logrv_dispersion"] == pytest.approx(
        expected_logrv, rel=1e-12
    )

    # A 1000x price level for the target asset leaves its log returns and RV
    # unchanged, so no cross-asset output may move.
    scaled_panels = dict(panels)
    scaled_panels["A"] = _cross_panel(100_000.0 * np.exp(rates["A"] * minutes))
    scaled = build_cross_asset_features(scaled_panels, rv_window=3, min_assets=2)
    for asset in panels:
        pd.testing.assert_frame_equal(features[asset], scaled[asset])

    # The target asset's own returns are strictly excluded: changing them
    # cannot change the dispersion reported for that target, but it does change
    # the dispersion reported for the other assets.
    mutated_panels = dict(panels)
    mutated_panels["A"] = _cross_panel(100.0 * np.exp(0.05 * minutes))
    mutated = build_cross_asset_features(mutated_panels, rv_window=3, min_assets=2)
    assert mutated["A"].loc[timestamp, "xasset_ret_dispersion"] == pytest.approx(
        expected_ret, rel=1e-12
    )
    assert mutated["A"].loc[timestamp, "xasset_logrv_dispersion"] == pytest.approx(
        expected_logrv, rel=1e-12
    )
    assert mutated["B"].loc[timestamp, "xasset_ret_dispersion"] != pytest.approx(
        expected_ret, rel=1e-12
    )


def test_logrv_dispersion_treats_zero_volatility_as_missing() -> None:
    minutes = np.arange(8)
    panels = {
        "A": _cross_panel(100.0 * np.exp(0.01 * minutes)),
        "B": _cross_panel(np.full(minutes.size, 50.0)),
        "C": _cross_panel(80.0 * np.exp(0.03 * minutes)),
    }
    features = build_cross_asset_features(panels, rv_window=3, min_assets=2)
    timestamp = panels["A"].index[5]

    # B's realized volatility is zero, so log(RV) is undefined and only C
    # remains: fewer than two valid other-asset values, hence NaN.
    assert features["A"].loc[timestamp, "xasset_rv_mean"] == pytest.approx(
        math.sqrt(3.0) * 0.03 / 2.0, rel=1e-12
    )
    assert pd.isna(features["A"].loc[timestamp, "xasset_logrv_dispersion"])
    # Return dispersion still uses B's zero return and C's 0.03 return.
    assert features["A"].loc[timestamp, "xasset_ret_dispersion"] == pytest.approx(
        0.03 / math.sqrt(2.0), rel=1e-12
    )
