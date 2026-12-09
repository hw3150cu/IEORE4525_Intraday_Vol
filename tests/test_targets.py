"""Synthetic-panel tests for the forward realized-volatility targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday_vol.targets.forward_rv import (
    TARGET_EPS,
    build_targets,
    compute_session_returns,
    summarize_targets,
)

TZ = "America/New_York"


def make_panel(
    prices: np.ndarray, start: str = "2024-01-02 09:30"
) -> pd.DataFrame:
    """Build a single-session panel from a price sequence."""
    index = pd.date_range(start, periods=len(prices), freq="min", tz=TZ)
    return pd.DataFrame({"Trade Close": np.asarray(prices, dtype=float)}, index=index)


def prices_from_returns(returns: np.ndarray, start: float = 100.0) -> np.ndarray:
    """Prices whose one-minute log return at position t is returns[t]."""
    return start * np.exp(np.cumsum(np.asarray(returns, dtype=float)))


def test_hand_computed_realized_volatility() -> None:
    """RV matches a hand-computed value to 1e-12 on a known price path."""
    returns = np.arange(20) * 0.001
    panel = make_panel(prices_from_returns(returns))
    targets = build_targets(panel, horizons=(5,))

    expected = {
        0: 0.001 * np.sqrt(55.0),
        3: 0.001 * np.sqrt(190.0),
        10: 0.001 * np.sqrt(855.0),
        14: 0.001 * np.sqrt(1455.0),
    }
    for position, value in expected.items():
        np.testing.assert_allclose(
            targets["rv_h5"].iloc[position], value, rtol=0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            targets["target_h5"].iloc[position],
            np.log(value + TARGET_EPS),
            rtol=0.0,
            atol=1e-12,
        )

    one_minute = compute_session_returns(panel)
    assert np.isnan(one_minute.iloc[0])
    np.testing.assert_allclose(
        one_minute.iloc[1:], returns[1:], rtol=0.0, atol=1e-12
    )


def test_targets_do_not_overread_and_react_inside_window() -> None:
    """A target uses only minutes up to t+H and does react inside that window."""
    panel = make_panel(prices_from_returns(np.arange(30) * 0.001))
    position, horizon = 10, 5
    base = build_targets(panel, horizons=(horizon,))["rv_h5"]
    base_value = base.iloc[position]
    assert np.isfinite(base_value)

    after = panel.copy()
    after.iloc[position + horizon + 1 :, 0] *= 1.5
    after_value = build_targets(after, horizons=(horizon,))["rv_h5"]
    np.testing.assert_allclose(
        after_value.iloc[position], base_value, rtol=0.0, atol=1e-15
    )
    assert not np.isclose(after_value.iloc[position + 1], base.iloc[position + 1])

    inside = panel.copy()
    inside.iloc[position + 2, 0] *= 1.25
    inside_value = build_targets(inside, horizons=(horizon,))["rv_h5"]
    assert not np.isclose(inside_value.iloc[position], base_value)


@pytest.mark.parametrize("horizon", [5, 15, 30])
def test_session_end_invalidates_exactly_last_h_rows(horizon: int) -> None:
    """A full 09:30-16:00 session is valid except for its final H rows."""
    panel = make_panel(prices_from_returns(np.arange(391) * 1e-4))
    assert len(panel) == 391
    assert panel.index[-1].strftime("%H:%M") == "16:00"

    targets = build_targets(panel, horizons=(horizon,))
    valid = targets[f"target_valid_h{horizon}"]
    assert valid.dtype == bool
    assert valid.iloc[: 391 - horizon].all()
    assert not valid.iloc[391 - horizon :].any()
    assert targets[f"rv_h{horizon}"].iloc[391 - horizon :].isna().all()
    assert targets[f"target_h{horizon}"].iloc[391 - horizon :].isna().all()


def test_gap_invalidates_only_windows_covering_it() -> None:
    """Removing one minute invalidates exactly the H windows that span it."""
    panel = make_panel(prices_from_returns(np.arange(391) * 1e-4))
    gapped = panel.drop(pd.Timestamp("2024-01-02 12:00", tz=TZ))
    assert len(gapped) == 390
    gap = gapped.index.get_loc(pd.Timestamp("2024-01-02 12:01", tz=TZ))
    assert gap == 150

    horizon = 5
    targets = build_targets(gapped, horizons=(horizon,))
    valid = targets[f"target_valid_h{horizon}"]
    assert valid.iloc[: gap - horizon].all()
    assert not valid.iloc[gap - horizon : gap].any()
    assert valid.iloc[gap : len(gapped) - horizon].all()
    assert not valid.iloc[len(gapped) - horizon :].any()
    assert targets[f"rv_h{horizon}"].iloc[gap - horizon : gap].isna().all()
    assert np.isfinite(targets[f"rv_h{horizon}"].iloc[gap - horizon - 1])


def test_targets_never_cross_overnight() -> None:
    """Two consecutive sessions stay isolated and each target is in-session."""
    day_one = make_panel(
        prices_from_returns(np.full(20, 0.001)), start="2024-01-02 09:30"
    )
    day_two = make_panel(
        prices_from_returns(np.full(20, 0.002)), start="2024-01-03 09:30"
    )
    panel = pd.concat([day_one, day_two])
    targets = build_targets(panel, horizons=(5,))
    valid = targets["target_valid_h5"]

    assert valid.iloc[:15].all()
    assert not valid.iloc[15:20].any()
    assert valid.iloc[20:35].all()
    assert not valid.iloc[35:].any()

    np.testing.assert_allclose(
        targets["rv_h5"].iloc[14],
        np.sqrt(5 * 0.001**2),
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        targets["rv_h5"].iloc[20],
        np.sqrt(5 * 0.002**2),
        rtol=0.0,
        atol=1e-15,
    )
    returns = compute_session_returns(panel)
    assert np.isnan(returns.iloc[20])
    np.testing.assert_allclose(returns.iloc[1:20], 0.001, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(returns.iloc[21:], 0.002, rtol=0.0, atol=1e-15)


def test_constant_prices_give_zero_volatility() -> None:
    """A flat price path yields rv = 0 and a finite log(eps) target.

    With the shared default ``eps = TARGET_EPS = 1e-5`` a zero-volatility
    forward window lands at about -11.51, not the -27.63 that 1e-12 produced.
    """
    assert TARGET_EPS == 1e-5
    panel = make_panel(np.full(20, 100.0))
    targets = build_targets(panel, horizons=(5,))
    valid = targets["target_valid_h5"]

    assert valid.iloc[:15].all()
    assert not valid.iloc[15:].any()
    assert (targets["rv_h5"].iloc[:15] == 0).all()
    np.testing.assert_allclose(
        targets["target_h5"].iloc[:15], np.log(TARGET_EPS), rtol=0.0, atol=1e-15
    )
    assert targets["target_h5"].iloc[0] == pytest.approx(-11.5129, abs=1e-4)
    assert np.isfinite(targets["target_h5"].iloc[:15]).all()
    assert targets["rv_h5"].iloc[15:].isna().all()
    assert targets["target_h5"].iloc[15:].isna().all()


def test_flat_window_eps_moves_bulk_values_only_slightly() -> None:
    """eps = 1e-5 leaves ordinary positive-RV targets within ~0.1 log-units."""
    low_rv, high_rv = 1.3e-4, 7.3e-4
    for rv in (low_rv, high_rv):
        shift = np.log(rv + TARGET_EPS) - np.log(rv)
        assert shift < 0.08


def test_session_returns_are_nan_after_intraday_gap() -> None:
    """The first minute after a removed minute has no one-minute return."""
    panel = make_panel(prices_from_returns(np.arange(10) * 0.001))
    gapped = panel.drop(panel.index[4])
    returns = compute_session_returns(gapped)

    assert returns.index.equals(gapped.index)
    assert np.isnan(returns.iloc[4])
    assert np.isfinite(returns.iloc[5])
    np.testing.assert_allclose(
        returns.iloc[1:4], np.arange(1, 4) * 0.001, rtol=0.0, atol=1e-12
    )


def test_summarize_targets_counts_valid_rows() -> None:
    """The summary reports one row per horizon with matching counts."""
    panel = make_panel(prices_from_returns(np.arange(391) * 1e-4))
    targets = build_targets(panel)
    summary = summarize_targets(targets)

    assert list(summary["horizon"]) == [5, 15, 30]
    assert len(summary) == 3
    assert (summary["n_rows"] == 391).all()
    for _, row in summary.iterrows():
        horizon = int(row["horizon"])
        assert row["n_valid"] == 391 - horizon
        assert row["valid_share"] == pytest.approx((391 - horizon) / 391)


def test_microsecond_index_matches_nanosecond_panel() -> None:
    """An explicit microsecond index gives exactly the nanosecond results.

    pandas 3.x defaults datetime64 to microseconds, so ``index.asi8`` is in
    microseconds there; comparing it with the nanosecond one-minute constant
    silently invalidates every window. Converting the index to nanoseconds
    before differencing must keep valid shares and realized volatilities
    identical across units.
    """
    index = pd.date_range("2024-01-02 09:30", periods=60, freq="min", tz=TZ)
    prices = prices_from_returns(np.arange(60) * 1e-4)
    panel_ns = pd.DataFrame({"Trade Close": prices}, index=index.as_unit("ns"))
    panel_us = pd.DataFrame({"Trade Close": prices}, index=index.as_unit("us"))
    assert panel_ns.index.unit == "ns"
    assert panel_us.index.unit == "us"

    horizons = (5, 15)
    targets_ns = build_targets(panel_ns, horizons=horizons)
    targets_us = build_targets(panel_us, horizons=horizons)

    summary_ns = summarize_targets(targets_ns, horizons=horizons)
    summary_us = summarize_targets(targets_us, horizons=horizons)
    np.testing.assert_array_equal(
        summary_us["valid_share"].to_numpy(),
        summary_ns["valid_share"].to_numpy(),
    )
    assert (summary_us["n_valid"] > 0).all()

    for horizon in horizons:
        np.testing.assert_array_equal(
            targets_us[f"target_valid_h{horizon}"].to_numpy(),
            targets_ns[f"target_valid_h{horizon}"].to_numpy(),
        )
        np.testing.assert_allclose(
            targets_us[f"rv_h{horizon}"].to_numpy(),
            targets_ns[f"rv_h{horizon}"].to_numpy(),
            rtol=0.0,
            atol=1e-15,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            targets_us[f"target_h{horizon}"].to_numpy(),
            targets_ns[f"target_h{horizon}"].to_numpy(),
            rtol=0.0,
            atol=1e-15,
            equal_nan=True,
        )

    micro_returns = compute_session_returns(panel_us)
    np.testing.assert_allclose(
        micro_returns.to_numpy(),
        compute_session_returns(panel_ns).to_numpy(),
        rtol=0.0,
        atol=1e-15,
        equal_nan=True,
    )


def test_validate_rejects_non_datetime_index() -> None:
    """A plain RangeIndex is rejected instead of silently producing NaN."""
    panel = make_panel(prices_from_returns(np.arange(10) * 0.001)).reset_index(
        drop=True
    )
    with pytest.raises(ValueError, match="DatetimeIndex"):
        build_targets(panel)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        compute_session_returns(panel)


def test_validate_rejects_timezone_naive_index() -> None:
    """A timezone-naive DatetimeIndex is rejected."""
    panel = make_panel(prices_from_returns(np.arange(10) * 0.001))
    naive = panel.copy()
    naive.index = panel.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        build_targets(naive)
    with pytest.raises(ValueError, match="timezone-aware"):
        compute_session_returns(naive)


def test_validate_rejects_shuffled_index() -> None:
    """A shuffled (non-monotonic) frame is rejected."""
    panel = make_panel(prices_from_returns(np.arange(20) * 0.001))
    shuffled = panel.sample(frac=1.0, random_state=0)
    assert not shuffled.index.is_monotonic_increasing
    with pytest.raises(ValueError, match="monotonically increasing"):
        build_targets(shuffled)
    with pytest.raises(ValueError, match="monotonically increasing"):
        compute_session_returns(shuffled)


def test_validate_rejects_pooled_duplicate_timestamps() -> None:
    """A pooled cross-asset frame has duplicate timestamps and is rejected."""
    prices = prices_from_returns(np.arange(10) * 0.001)
    pooled = pd.concat([make_panel(prices), make_panel(prices)]).sort_index()
    assert pooled.index.is_monotonic_increasing
    assert pooled.index.has_duplicates
    with pytest.raises(ValueError, match="duplicate"):
        build_targets(pooled)
    with pytest.raises(ValueError, match="duplicate"):
        compute_session_returns(pooled)
