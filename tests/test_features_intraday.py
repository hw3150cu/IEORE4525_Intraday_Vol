"""Tests for the single-asset intraday feature builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday_vol.features.intraday import (
    FEATURE_COLUMNS,
    build_intraday_features,
    feature_columns,
)

TZ = "America/New_York"

EXTENDED_COLUMNS = [
    "overnight_gap_ret",
    "avg_trade_size_mean_5m",
    "avg_trade_size_mean_15m",
    "avg_trade_size_mean_30m",
    "ret1m_autocorr_15m",
    "ret1m_autocorr_30m",
    "rskew_15m",
    "rkurt_15m",
    "rskew_30m",
    "rkurt_30m",
    "spread_zscore_15m",
    "spread_zscore_30m",
]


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


def test_hand_computed_values() -> None:
    index = _session("2024-01-02", minutes=40)
    step = 0.01
    close = 100.0 * np.exp(step * np.arange(40))
    features = build_intraday_features(_make_panel(index, close))

    for row in (10, 20, 30):
        assert features["ret_5m"].iloc[row] == pytest.approx(5.0 * step, abs=1e-12)
        assert features["rv_5m"].iloc[row] == pytest.approx(
            step * np.sqrt(5.0), abs=1e-12
        )
        assert features["spread"].iloc[row] == pytest.approx(
            0.04 / close[row], abs=1e-12
        )
        expected_range = (close[row] + 0.03 - (close[row - 4] - 0.03)) / close[row]
        assert features["range_5m"].iloc[row] == pytest.approx(
            expected_range, abs=1e-12
        )
        expected_distance = (close[row] - (close[row] + 0.03)) / (close[row] + 0.03)
        assert features["dist_from_high_5m"].iloc[row] == pytest.approx(
            expected_distance, abs=1e-12
        )

    assert np.isnan(features["ret_5m"].iloc[4])
    assert np.isnan(features["rv_5m"].iloc[4])
    assert np.isnan(features["ret_1m"].iloc[0])


def test_no_lookahead_truncation() -> None:
    panel = _random_panel()
    full = build_intraday_features(panel)
    assert not np.isinf(full.to_numpy()).any()

    for cut in (35, 140, 250):
        truncated = panel.iloc[:cut]
        truncated_features = build_intraday_features(truncated)
        pd.testing.assert_frame_equal(
            full.iloc[:cut], truncated_features, check_exact=True
        )


def test_no_lookahead_future_mutation() -> None:
    panel = _random_panel()
    cut = 140
    full = build_intraday_features(panel)

    mutated = panel.copy()
    future = mutated.index > mutated.index[cut - 1]
    for column in (
        "Trade Close",
        "Trade High",
        "Trade Low",
        "Trade Volume",
        "Bid Close",
        "Ask Close",
        "Bid Volume",
        "Ask Volume",
    ):
        mutated.loc[future, column] = mutated.loc[future, column] * 3.0

    mutated_features = build_intraday_features(mutated)
    pd.testing.assert_frame_equal(
        full.iloc[:cut],
        mutated_features.iloc[:cut],
        check_exact=True,
    )


def test_session_isolation() -> None:
    day_one = _session("2024-01-02", minutes=61)
    day_two = _session("2024-01-03", minutes=61)
    index = day_one.append(day_two)
    close = np.concatenate([np.full(61, 100.0), np.full(61, 200.0)])
    volume = np.concatenate([np.full(61, 100.0), np.full(61, 200.0)])
    features = build_intraday_features(_make_panel(index, close, volume=volume))
    second_day = features.loc[day_two]

    assert second_day["volume_mean_15m"].iloc[:14].isna().all()
    assert second_day["volume_sum_15m"].iloc[:14].isna().all()
    assert second_day["volume_mean_15m"].iloc[14] == pytest.approx(200.0)
    assert second_day["range_5m"].iloc[:4].isna().all()
    assert second_day["range_5m"].iloc[4] == pytest.approx(0.0003, abs=1e-15)
    assert np.isnan(second_day["ret_1m"].iloc[0])
    assert second_day["ret_1m"].iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert second_day["ret_5m"].iloc[5] == pytest.approx(0.0, abs=1e-12)
    assert second_day["rv_5m"].iloc[5] == pytest.approx(0.0, abs=1e-12)


def test_gap_honesty() -> None:
    index = _session("2024-01-02", minutes=61)
    close = 100.0 * np.exp(0.002 * np.arange(61))
    panel = _make_panel(index, close)
    gap = index[30]
    panel = panel.drop(gap)
    features = build_intraday_features(panel)

    assert gap not in features.index
    for offset in range(1, 6):
        timestamp = gap + pd.Timedelta(offset, unit="min")
        assert np.isnan(features.loc[timestamp, "rv_5m"])
    assert np.isnan(features.loc[gap + pd.Timedelta(5, unit="min"), "ret_5m"])
    assert np.isnan(features.loc[gap + pd.Timedelta(1, unit="min"), "ret_1m"])
    assert np.isnan(features.loc[gap + pd.Timedelta(1, unit="min"), "volume_sum_5m"])
    assert not np.isnan(features.loc[gap + pd.Timedelta(6, unit="min"), "rv_5m"])


def test_volume_tod_ratio() -> None:
    days = ("2024-01-02", "2024-01-03", "2024-01-04")
    frames = []
    for day, volume in zip(days, (100.0, 300.0, 400.0)):
        index = _session(day, minutes=61)
        frames.append(
            _make_panel(
                index,
                np.full(61, 100.0),
                volume=np.full(61, volume),
            )
        )
    panel = pd.concat(frames)
    features = build_intraday_features(panel)

    first_day = pd.Timestamp(days[0]).date()
    assert (
        features.loc[features.index.date == first_day, "volume_tod_ratio"].isna().all()
    )

    day_two_ten = pd.Timestamp(f"{days[1]} 10:00", tz=TZ)
    day_three_ten = pd.Timestamp(f"{days[2]} 10:00", tz=TZ)
    assert features.loc[day_two_ten, "volume_tod_ratio"] == (
        pytest.approx(3.0, abs=1e-12)
    )
    assert features.loc[day_three_ten, "volume_tod_ratio"] == (
        pytest.approx(2.0, abs=1e-12)
    )

    mutated = panel.copy()
    later = mutated.index > day_three_ten
    mutated.loc[later, "Trade Volume"] = 9999.0
    mutated_features = build_intraday_features(mutated)
    assert mutated_features.loc[day_three_ten, "volume_tod_ratio"] == (
        pytest.approx(2.0, abs=1e-12)
    )
    pd.testing.assert_series_equal(
        features.loc[:day_three_ten, "volume_tod_ratio"],
        mutated_features.loc[:day_three_ten, "volume_tod_ratio"],
        check_exact=True,
    )


def test_zero_division_safety() -> None:
    index = _session("2024-01-02", minutes=30)
    zeros = np.zeros(30)
    panel = _make_panel(
        index,
        np.full(30, 100.0),
        volume=zeros,
        bid_volume=zeros,
        ask_volume=zeros,
        bid_ticks=zeros,
        ask_ticks=zeros,
    )
    features = build_intraday_features(panel)

    assert features["qa_volume_imbalance"].isna().all()
    assert features["qa_ticks_imbalance"].isna().all()
    assert features["qa_volume_imbalance_mean_5m"].isna().all()
    assert features["qa_ticks_imbalance_mean_5m"].isna().all()
    assert features["volume_accel_5m"].isna().all()
    assert features["vol_ratio_5_15"].isna().all()
    assert not np.isinf(features.to_numpy()).any()


def test_window_imbalance_uses_window_sums() -> None:
    index = _session("2024-01-02", minutes=10)
    bid_volume = [10.0, 0.0, 0.0, 4.0, 6.0, 1.0, 0.0, 2.0, 3.0, 0.0]
    ask_volume = [2.0, 0.0, 0.0, 4.0, 1.0, 3.0, 0.0, 0.0, 1.0, 0.0]
    bid_ticks = [3.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 4.0, 1.0, 0.0]
    ask_ticks = [1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0]
    panel = _make_panel(
        index,
        np.full(10, 100.0),
        bid_volume=bid_volume,
        ask_volume=ask_volume,
        bid_ticks=bid_ticks,
        ask_ticks=ask_ticks,
    )
    features = build_intraday_features(panel, windows=(5,))

    # Minutes 1 and 2 carry no quote activity, so their per-minute imbalance is
    # the undefined ratio 0/0 ...
    assert np.isnan(features["qa_volume_imbalance"].iloc[1])
    assert np.isnan(features["qa_ticks_imbalance"].iloc[1])
    # ... but they are a zero contribution to the window sums, so the 5-minute
    # window ending at minute 4 is defined and equals the summed ratio.
    bid_sum = sum(bid_volume[:5])
    ask_sum = sum(ask_volume[:5])
    assert features["qa_volume_imbalance_mean_5m"].iloc[4] == pytest.approx(
        (bid_sum - ask_sum) / (bid_sum + ask_sum), abs=1e-15
    )
    tick_bid_sum = sum(bid_ticks[:5])
    tick_ask_sum = sum(ask_ticks[:5])
    assert features["qa_ticks_imbalance_mean_5m"].iloc[4] == pytest.approx(
        (tick_bid_sum - tick_ask_sum) / (tick_bid_sum + tick_ask_sum), abs=1e-15
    )
    # The window is still incomplete at minute 3.
    assert np.isnan(features["qa_volume_imbalance_mean_5m"].iloc[3])


def test_window_imbalance_nan_only_for_all_zero_window() -> None:
    index = _session("2024-01-02", minutes=10)
    bid_volume = [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
    ask_volume = [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0]
    panel = _make_panel(
        index,
        np.full(10, 100.0),
        bid_volume=bid_volume,
        ask_volume=ask_volume,
    )
    features = build_intraday_features(panel, windows=(5,))
    imbalance = features["qa_volume_imbalance_mean_5m"]

    assert imbalance.iloc[:4].isna().all()
    # The window ending at minute 4 has no quote activity at all: undefined.
    assert np.isnan(imbalance.iloc[4])
    # The windows ending at minutes 5 and 9 each include minute 5's activity.
    expected = (5.0 - 3.0) / (5.0 + 3.0)
    assert imbalance.iloc[5] == pytest.approx(expected, abs=1e-15)
    assert imbalance.iloc[9] == pytest.approx(expected, abs=1e-15)


def test_window_imbalance_gap_poisons_window() -> None:
    index = _session("2024-01-02", minutes=20)
    panel = _make_panel(index, np.full(20, 100.0))
    gap = index[10]
    features = build_intraday_features(panel.drop(gap), windows=(5,))

    for offset in range(1, 5):
        timestamp = gap + pd.Timedelta(offset, unit="min")
        assert np.isnan(features.loc[timestamp, "qa_volume_imbalance_mean_5m"])
        assert np.isnan(features.loc[timestamp, "qa_ticks_imbalance_mean_5m"])
    recovered = gap + pd.Timedelta(5, unit="min")
    assert not np.isnan(features.loc[recovered, "qa_volume_imbalance_mean_5m"])


def test_window_imbalance_nan_share_is_warmup_only() -> None:
    # Quote activity is zero-filled on four of every five minutes, which made
    # the old rolling mean of per-minute ratios NaN for almost every window.
    index = _session("2024-01-02", minutes=120)
    minute = np.arange(120)
    active = (minute % 5) == 0
    panel = _make_panel(
        index,
        np.full(120, 100.0),
        bid_volume=np.where(active, 10.0, 0.0),
        ask_volume=np.where(active, 4.0, 0.0),
    )
    features = build_intraday_features(panel, windows=(30,))
    imbalance = features["qa_volume_imbalance_mean_30m"]

    assert imbalance.iloc[:29].isna().all()
    assert imbalance.iloc[29:].notna().all()
    assert np.allclose(imbalance.iloc[29:], (10.0 - 4.0) / (10.0 + 4.0))



def test_feature_columns_match_builder() -> None:
    panel = _random_panel(minutes=40)
    features = build_intraday_features(panel)

    assert list(features.columns) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 81
    assert FEATURE_COLUMNS[-len(EXTENDED_COLUMNS) :] == EXTENDED_COLUMNS
    assert features.index.equals(panel.index)
    assert all(str(dtype) == "float64" for dtype in features.dtypes)


def test_custom_windows() -> None:
    panel = _random_panel(minutes=60)
    windows = (10, 20)
    features = build_intraday_features(panel, windows=windows)

    assert list(features.columns) == feature_columns(windows)
    assert "rv_10m" in features.columns
    assert "rv_20m" in features.columns
    assert "rv_5m" not in features.columns
    assert "volume_accel_10m" in features.columns
    assert "spread_chg_5m" in features.columns
    assert "avg_trade_size_mean_10m" in features.columns
    assert "avg_trade_size_mean_20m" in features.columns
    assert "avg_trade_size_mean_5m" not in features.columns
    assert "ret1m_autocorr_15m" in features.columns
    assert "spread_zscore_30m" in features.columns


def _alternating_return_panel(minutes: int = 40) -> pd.DataFrame:
    """Panel whose one-minute log returns alternate between +0.001 and -0.001."""
    step = 0.001
    returns = np.where(np.arange(minutes) % 2 == 0, step, -step)
    close = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(returns)])[:minutes])
    return _make_panel(_session("2024-01-02", minutes=minutes), close)


def test_overnight_gap_ret_uses_prior_close_and_session_open() -> None:
    days = ("2024-01-02", "2024-01-03", "2024-01-04")
    closes = (100.0, 121.0, 133.1)
    opens = (100.0, 110.0, 133.1)
    frames = [
        _make_panel(_session(day, minutes=10), np.full(10, close))
        for day, close in zip(days, closes)
    ]
    panel = pd.concat(frames)
    for day, open_price in zip(days, opens):
        panel.loc[pd.Timestamp(f"{day} 09:30", tz=TZ), "Trade Open"] = open_price

    features = build_intraday_features(panel, windows=(5,))
    sessions = [
        features.loc[features.index.date == pd.Timestamp(day).date()] for day in days
    ]

    # The first session in the panel has no prior close.
    assert sessions[0]["overnight_gap_ret"].isna().all()
    # The gap is the prior close (100) to the current first open (110) and is
    # constant inside the session.
    assert sessions[1]["overnight_gap_ret"].nunique() == 1
    assert sessions[1]["overnight_gap_ret"].iloc[0] == pytest.approx(
        np.log(110.0 / 100.0), abs=1e-12
    )
    assert sessions[2]["overnight_gap_ret"].iloc[0] == pytest.approx(
        np.log(133.1 / 121.0), abs=1e-12
    )


def test_overnight_gap_ret_ignores_later_prices_but_reacts_to_prior_close() -> None:
    days = ("2024-01-02", "2024-01-03", "2024-01-04")
    frames = [
        _make_panel(_session(day, minutes=10), np.full(10, 100.0)) for day in days
    ]
    panel = pd.concat(frames)
    panel.loc[pd.Timestamp(f"{days[1]} 09:30", tz=TZ), "Trade Open"] = 110.0
    features = build_intraday_features(panel, windows=(5,))

    # Later minutes of the middle session, but not its last close (which the
    # next session's gap legitimately uses), cannot change any gap.
    mutated = panel.copy()
    middle_later = (mutated.index > pd.Timestamp(f"{days[1]} 09:30", tz=TZ)) & (
        mutated.index < pd.Timestamp(f"{days[1]} 09:39", tz=TZ)
    )
    mutated.loc[middle_later, ["Trade Open", "Trade Close"]] = 500.0
    mutated_features = build_intraday_features(mutated, windows=(5,))
    pd.testing.assert_series_equal(
        features["overnight_gap_ret"],
        mutated_features["overnight_gap_ret"],
        check_exact=True,
    )

    # Moving the prior session's last close does move the next session's gap.
    prior = panel.copy()
    prior.loc[pd.Timestamp(f"{days[0]} 09:39", tz=TZ), "Trade Close"] = 125.0
    prior_features = build_intraday_features(prior, windows=(5,))
    assert prior_features.loc[
        pd.Timestamp(f"{days[1]} 09:30", tz=TZ), "overnight_gap_ret"
    ] == pytest.approx(np.log(110.0 / 125.0), abs=1e-12)


def test_avg_trade_size_uses_window_sums() -> None:
    index = _session("2024-01-02", minutes=6)
    panel = _make_panel(
        index,
        np.full(6, 100.0),
        volume=[10.0, 0.0, 0.0, 4.0, 6.0, 3.0],
        ticks=[2.0, 0.0, 0.0, 1.0, 3.0, 1.0],
    )
    features = build_intraday_features(panel, windows=(5,))

    assert features["avg_trade_size_mean_5m"].iloc[:4].isna().all()
    # Sum-then-divide: 20 / 6, not the mean of the per-minute 5, 4 and 2 ratios.
    assert features["avg_trade_size_mean_5m"].iloc[4] == pytest.approx(
        20.0 / 6.0, abs=1e-12
    )

    # A window whose whole trade count is zero has no average trade size.
    no_ticks = _make_panel(
        _session("2024-01-02", minutes=5),
        np.full(5, 100.0),
        volume=np.full(5, 10.0),
        ticks=np.zeros(5),
    )
    no_tick_features = build_intraday_features(no_ticks, windows=(5,))
    assert np.isnan(no_tick_features["avg_trade_size_mean_5m"].iloc[4])


def test_ret1m_autocorr_hand_computed_and_sufficiency() -> None:
    features = build_intraday_features(_alternating_return_panel())

    # Alternating returns have lag-1 correlation -1 in every window.
    assert features["ret1m_autocorr_15m"].iloc[:8].isna().all()
    assert features["ret1m_autocorr_15m"].iloc[8] == pytest.approx(-1.0, abs=1e-12)
    assert features["ret1m_autocorr_15m"].iloc[20] == pytest.approx(-1.0, abs=1e-12)

    # max(5, w // 2) valid pairs: 15 pairs for w=30.
    assert features["ret1m_autocorr_30m"].iloc[:16].isna().all()
    assert features["ret1m_autocorr_30m"].iloc[16] == pytest.approx(-1.0, abs=1e-12)

    # A constant return series has zero variance, so the correlation is NaN.
    constant = _make_panel(_session("2024-01-02", minutes=40), np.full(40, 100.0))
    constant_features = build_intraday_features(constant)
    assert constant_features["ret1m_autocorr_15m"].isna().all()
    assert constant_features["ret1m_autocorr_30m"].isna().all()


def test_realized_moments_hand_computed_and_sufficiency() -> None:
    features = build_intraday_features(_alternating_return_panel())

    # 30 returns with 15 gains and 15 losses: zero skew, excess kurtosis -2.
    assert features["rskew_30m"].iloc[30] == pytest.approx(0.0, abs=1e-10)
    assert features["rkurt_30m"].iloc[30] == pytest.approx(-2.0, abs=1e-10)

    # min_periods = max(5, w // 2): 7 returns for w=15, 15 for w=30.
    assert features["rskew_15m"].iloc[:7].isna().all()
    assert not np.isnan(features["rskew_15m"].iloc[7])
    assert features["rkurt_15m"].iloc[:7].isna().all()
    assert features["rskew_30m"].iloc[:15].isna().all()
    assert not np.isnan(features["rskew_30m"].iloc[15])
    assert features["rkurt_30m"].iloc[:15].isna().all()

    # Zero variance leaves the standardized moments undefined.
    constant = _make_panel(_session("2024-01-02", minutes=40), np.full(40, 100.0))
    constant_features = build_intraday_features(constant)
    assert constant_features["rskew_15m"].isna().all()
    assert constant_features["rkurt_15m"].isna().all()


def test_spread_zscore_matches_rolling_moments() -> None:
    features = build_intraday_features(_random_panel(minutes=40))
    spread = features["spread"]
    row = 30
    window = spread.iloc[row - 14 : row + 1]
    expected = (spread.iloc[row] - window.mean()) / window.std(ddof=1)

    assert features["spread_zscore_15m"].iloc[:14].isna().all()
    assert features["spread_zscore_15m"].iloc[row] == pytest.approx(
        expected, abs=1e-12
    )

    # A constant spread has zero standard deviation, so the z-score is NaN.
    constant = _make_panel(_session("2024-01-02", minutes=40), np.full(40, 100.0))
    constant_features = build_intraday_features(constant)
    assert constant_features["spread_zscore_15m"].isna().all()
    assert constant_features["spread_zscore_30m"].isna().all()


def test_extended_features_truncation_is_bitwise() -> None:
    panel = _random_panel()
    full = build_intraday_features(panel)

    for cut in (35, 140, 250):
        truncated = build_intraday_features(panel.iloc[:cut])
        pd.testing.assert_frame_equal(
            full.iloc[:cut][EXTENDED_COLUMNS],
            truncated[EXTENDED_COLUMNS],
            check_exact=True,
        )


def test_extended_features_ignore_future_mutation() -> None:
    panel = _random_panel()
    cut = 140
    full = build_intraday_features(panel)

    mutated = panel.copy()
    future = mutated.index > mutated.index[cut - 1]
    for column in (
        "Trade Open",
        "Trade Close",
        "Trade High",
        "Trade Low",
        "Trade Volume",
        "Trade Number Ticks",
        "Bid Close",
        "Ask Close",
        "Bid Volume",
        "Ask Volume",
        "Bid Number Ticks",
        "Ask Number Ticks",
    ):
        mutated.loc[future, column] = mutated.loc[future, column] * 3.0
    mutated_features = build_intraday_features(mutated)

    pd.testing.assert_frame_equal(
        full.iloc[:cut][EXTENDED_COLUMNS],
        mutated_features.iloc[:cut][EXTENDED_COLUMNS],
        check_exact=True,
    )


def test_extended_features_nan_warmup() -> None:
    features = build_intraday_features(_random_panel(minutes=40))
    first_session = features.iloc[:40]

    assert first_session["overnight_gap_ret"].isna().all()
    assert first_session["avg_trade_size_mean_5m"].iloc[:4].isna().all()
    assert first_session["avg_trade_size_mean_5m"].iloc[4:].notna().all()
    assert first_session["ret1m_autocorr_15m"].iloc[:8].isna().all()
    assert first_session["ret1m_autocorr_15m"].iloc[8:].notna().all()
    assert first_session["ret1m_autocorr_30m"].iloc[:16].isna().all()
    assert first_session["ret1m_autocorr_30m"].iloc[16:].notna().all()
    assert first_session["rskew_15m"].iloc[:7].isna().all()
    assert first_session["rskew_15m"].iloc[7:].notna().all()
    assert first_session["rkurt_30m"].iloc[:15].isna().all()
    assert first_session["rkurt_30m"].iloc[15:].notna().all()
    assert first_session["spread_zscore_15m"].iloc[:14].isna().all()
    assert first_session["spread_zscore_15m"].iloc[14:].notna().all()
    assert first_session["spread_zscore_30m"].iloc[:29].isna().all()
    assert first_session["spread_zscore_30m"].iloc[29:].notna().all()
    assert not np.isinf(features.to_numpy()).any()
