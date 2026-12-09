"""Tests for the canonical stateless log and scale-normalized transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday_vol.modeling.transforms import (
    DEFAULT_TRANSFORM_COLUMNS,
    EPS,
    LINEAR_BASIS_COLUMNS,
    LOG_DIFFERENCE_FEATURES,
    RATIO_EPS,
    SESSION_MINUTES,
    TRANSFORM_GROUPS,
    add_log_normalized_features,
    required_input_columns,
    resolve_transform_columns,
)
from intraday_vol.targets.forward_rv import TARGET_EPS

EXPECTED_GROUPS = (
    "log_rv",
    "log_range",
    "log_diurnal_ratios",
    "log_cross_asset",
    "log_activity",
    "log_liquidity",
    "leverage_magnitude",
)

EXPECTED_COLUMNS = (
    # log_rv
    "log_rv_5m",
    "log_rv_15m",
    "log_rv_30m",
    "log_rv_60m",
    "log_rv5m_lag1d",
    "log_rv15m_lag1d",
    "log_rv30m_lag1d",
    "log_rv_day_rate",
    # log_range
    "log_range_5m",
    "log_range_15m",
    "log_range_30m",
    "log_range_to_rv_5m",
    "log_range_to_rv_15m",
    "log_range_to_rv_30m",
    # log_diurnal_ratios
    "log_rv_tod_ratio_5m",
    "log_rv_tod_ratio_15m",
    "log_rv_tod_ratio_30m",
    "log_vol_ratio_5_15",
    "log_vol_ratio_5_30",
    "log_vol_ratio_15_30",
    # log_cross_asset
    "log_rv_rel_market_15m",
    "xasset_logrv_mean_x_session",
    # log_activity
    "log1p_ticks_sum_5m",
    "log1p_ticks_sum_15m",
    "log1p_ticks_sum_30m",
    "log1p_volume_sum_5m",
    "log1p_volume_sum_15m",
    "log1p_volume_sum_30m",
    "log1p_value_sum_5m",
    "log1p_value_sum_15m",
    "log1p_value_sum_30m",
    "log_volume_tod_ratio",
    "log1p_avg_trade_size_mean_5m",
    "log1p_avg_trade_size_mean_15m",
    "log1p_avg_trade_size_mean_30m",
    # log_liquidity
    "log_spread",
    "log_spread_mean_5m",
    "log_spread_mean_15m",
    "log_spread_mean_30m",
    "log_spread_std_5m",
    "log_spread_std_15m",
    "log_spread_std_30m",
    "log_realized_amihud_5m",
    "log_realized_amihud_15m",
    "log_realized_amihud_30m",
    # leverage_magnitude
    "log_abs_ret_1m",
    "log_abs_ret_5m",
    "log_abs_ret_15m",
    "log_abs_ret_30m",
    "log_abs_overnight_gap",
    "neg_ret_5m",
    "neg_ret_15m",
    "neg_ret_30m",
)

RV_5M = np.array([0.5, 1.0, 2.0, 4.0])
RV_15M = np.array([1.0, 2.0, 3.0, 5.0])
RV_30M = np.array([1.5, 2.5, 4.0, 6.0])
RV_60M = np.array([2.0, 3.0, 5.0, 7.0])
RV_5M_LAG = np.array([0.25, 0.75, 1.25, 2.25])
RV_15M_LAG = np.array([0.5, 1.5, 2.5, 3.5])
RV_30M_LAG = np.array([1.0, 2.0, 3.0, 4.0])
RV_DAY = np.array([0.5, 1.0, 1.5, 2.0])
MINUTES = np.array([1.0, 30.0, 120.0, 390.0])
RANGE_5M = np.array([0.01, 0.02, 0.03, 0.04])
RANGE_15M = np.array([0.02, 0.04, 0.06, 0.08])
RANGE_30M = np.array([0.03, 0.06, 0.09, 0.12])
TOD_5M = np.array([0.5, 1.0, 1.5, 2.0])
TOD_15M = np.array([0.6, 1.1, 1.6, 2.1])
TOD_30M = np.array([0.7, 1.2, 1.7, 2.2])
XASSET = np.array([-4.0, -3.0, -2.0, -1.0])
TICKS_5M = np.array([10.0, 20.0, 30.0, 40.0])
TICKS_15M = np.array([30.0, 60.0, 90.0, 120.0])
TICKS_30M = np.array([60.0, 120.0, 180.0, 240.0])
VOLUME_5M = np.array([100.0, 200.0, 300.0, 400.0])
VOLUME_15M = np.array([300.0, 600.0, 900.0, 1200.0])
VOLUME_30M = np.array([600.0, 1200.0, 1800.0, 2400.0])
VALUE_5M = np.array([1000.0, 2000.0, 3000.0, 4000.0])
VALUE_15M = np.array([3000.0, 6000.0, 9000.0, 12000.0])
VALUE_30M = np.array([6000.0, 12000.0, 18000.0, 24000.0])
VOLUME_TOD = np.array([0.5, 1.0, 1.5, 2.0])
AVG_SIZE_5M = np.array([2.0, 4.0, 6.0, 8.0])
AVG_SIZE_15M = np.array([3.0, 6.0, 9.0, 12.0])
AVG_SIZE_30M = np.array([4.0, 8.0, 12.0, 16.0])
SPREAD = np.array([0.01, 0.02, 0.03, 0.04])
SPREAD_MEAN_5M = np.array([0.005, 0.010, 0.015, 0.020])
SPREAD_MEAN_15M = np.array([0.006, 0.011, 0.016, 0.021])
SPREAD_MEAN_30M = np.array([0.007, 0.012, 0.017, 0.022])
SPREAD_STD_5M = np.array([0.001, 0.002, 0.003, 0.004])
SPREAD_STD_15M = np.array([0.0015, 0.0025, 0.0035, 0.0045])
SPREAD_STD_30M = np.array([0.002, 0.003, 0.004, 0.005])
RET_1M = np.array([-0.01, 0.02, -0.03, 0.04])
RET_5M = np.array([-0.02, 0.03, -0.04, 0.05])
RET_15M = np.array([-0.03, 0.04, -0.05, 0.06])
RET_30M = np.array([-0.04, 0.05, -0.06, 0.07])
GAP = np.array([0.005, -0.015, 0.025, -0.035])


def _fixture() -> pd.DataFrame:
    """Four rows whose transform values can be checked by hand."""
    index = pd.date_range(
        "2024-01-08 09:30", periods=4, freq="min", tz="America/New_York"
    )
    return pd.DataFrame(
        {
            "asset": ["A"] * 4,
            "target_valid_h5": [True, True, False, True],
            "minutes_since_open": pd.array([1, 30, 120, 390], dtype="Int64"),
            "rv_5m": RV_5M,
            "rv_15m": RV_15M,
            "rv_30m": RV_30M,
            "rv_60m": RV_60M,
            "rv5m_lag1d": RV_5M_LAG,
            "rv15m_lag1d": RV_15M_LAG,
            "rv30m_lag1d": RV_30M_LAG,
            "rv_day_so_far": RV_DAY,
            "range_5m": RANGE_5M,
            "range_15m": RANGE_15M,
            "range_30m": RANGE_30M,
            "rv_tod_ratio_5m": TOD_5M,
            "rv_tod_ratio_15m": TOD_15M,
            "rv_tod_ratio_30m": TOD_30M,
            "xasset_logrv_mean": XASSET,
            "ticks_sum_5m": TICKS_5M,
            "ticks_sum_15m": TICKS_15M,
            "ticks_sum_30m": TICKS_30M,
            "volume_sum_5m": VOLUME_5M,
            "volume_sum_15m": VOLUME_15M,
            "volume_sum_30m": VOLUME_30M,
            "value_sum_5m": VALUE_5M,
            "value_sum_15m": VALUE_15M,
            "value_sum_30m": VALUE_30M,
            "volume_tod_ratio": VOLUME_TOD,
            "avg_trade_size_mean_5m": AVG_SIZE_5M,
            "avg_trade_size_mean_15m": AVG_SIZE_15M,
            "avg_trade_size_mean_30m": AVG_SIZE_30M,
            "spread": SPREAD,
            "spread_mean_5m": SPREAD_MEAN_5M,
            "spread_mean_15m": SPREAD_MEAN_15M,
            "spread_mean_30m": SPREAD_MEAN_30M,
            "spread_std_5m": SPREAD_STD_5M,
            "spread_std_15m": SPREAD_STD_15M,
            "spread_std_30m": SPREAD_STD_30M,
            "ret_1m": RET_1M,
            "ret_5m": RET_5M,
            "ret_15m": RET_15M,
            "ret_30m": RET_30M,
            "overnight_gap_ret": GAP,
        },
        index=index,
    )


def _expected_values() -> dict[str, np.ndarray]:
    """Independent literal re-implementation of every canonical formula."""
    expected: dict[str, np.ndarray] = {}

    for window, values in ((5, RV_5M), (15, RV_15M), (30, RV_30M), (60, RV_60M)):
        expected[f"log_rv_{window}m"] = np.log(values + EPS)
    for window, values in (
        (5, RV_5M_LAG),
        (15, RV_15M_LAG),
        (30, RV_30M_LAG),
    ):
        expected[f"log_rv{window}m_lag1d"] = np.log(values + EPS)
    expected["log_rv_day_rate"] = np.log(RV_DAY + EPS) - 0.5 * np.log(MINUTES)

    for window, ranges, rv in (
        (5, RANGE_5M, RV_5M),
        (15, RANGE_15M, RV_15M),
        (30, RANGE_30M, RV_30M),
    ):
        expected[f"log_range_{window}m"] = np.log(ranges + EPS)
        expected[f"log_range_to_rv_{window}m"] = np.log(ranges + EPS) - np.log(rv + EPS)

    for window, ratios in ((5, TOD_5M), (15, TOD_15M), (30, TOD_30M)):
        expected[f"log_rv_tod_ratio_{window}m"] = np.log(ratios + RATIO_EPS)
    for short, long, short_rv, long_rv in (
        (5, 15, RV_5M, RV_15M),
        (5, 30, RV_5M, RV_30M),
        (15, 30, RV_15M, RV_30M),
    ):
        expected[f"log_vol_ratio_{short}_{long}"] = np.log(short_rv + EPS) - np.log(
            long_rv + EPS
        )

    expected["log_rv_rel_market_15m"] = np.log(RV_15M + EPS) - XASSET
    expected["xasset_logrv_mean_x_session"] = XASSET * MINUTES / SESSION_MINUTES

    for family, windows in (
        ("ticks", ((5, TICKS_5M), (15, TICKS_15M), (30, TICKS_30M))),
        ("volume", ((5, VOLUME_5M), (15, VOLUME_15M), (30, VOLUME_30M))),
        ("value", ((5, VALUE_5M), (15, VALUE_15M), (30, VALUE_30M))),
    ):
        for window, values in windows:
            expected[f"log1p_{family}_sum_{window}m"] = np.log1p(values)
    expected["log_volume_tod_ratio"] = np.log(VOLUME_TOD + RATIO_EPS)
    for window, values in (
        (5, AVG_SIZE_5M),
        (15, AVG_SIZE_15M),
        (30, AVG_SIZE_30M),
    ):
        expected[f"log1p_avg_trade_size_mean_{window}m"] = np.log1p(values)

    expected["log_spread"] = np.log(SPREAD + EPS)
    for window, mean, std in (
        (5, SPREAD_MEAN_5M, SPREAD_STD_5M),
        (15, SPREAD_MEAN_15M, SPREAD_STD_15M),
        (30, SPREAD_MEAN_30M, SPREAD_STD_30M),
    ):
        expected[f"log_spread_mean_{window}m"] = np.log(mean + EPS)
        expected[f"log_spread_std_{window}m"] = np.log(std + EPS)
    for window, rv, value in (
        (5, RV_5M, VALUE_5M),
        (15, RV_15M, VALUE_15M),
        (30, RV_30M, VALUE_30M),
    ):
        expected[f"log_realized_amihud_{window}m"] = np.log(rv + EPS) - np.log1p(value)

    for window, ret in (
        (1, RET_1M),
        (5, RET_5M),
        (15, RET_15M),
        (30, RET_30M),
    ):
        expected[f"log_abs_ret_{window}m"] = np.log(np.abs(ret) + EPS)
    expected["log_abs_overnight_gap"] = np.log(np.abs(GAP) + EPS)
    for window, ret in ((5, RET_5M), (15, RET_15M), (30, RET_30M)):
        expected[f"neg_ret_{window}m"] = np.minimum(ret, 0.0)

    return expected


def _zero_frame() -> pd.DataFrame:
    """One row with every transform input exactly zero and one elapsed minute."""
    frame = _fixture().iloc[[0]].copy()
    for column in required_input_columns():
        frame[column] = 0.0
    frame["minutes_since_open"] = pd.array([1], dtype="Int64")
    return frame


def test_constants_and_canonical_column_layout() -> None:
    """The shipped constants, groups and 53-column order are exactly specified."""
    assert EPS == 1e-5
    assert EPS == TARGET_EPS
    assert RATIO_EPS == 1e-2
    assert SESSION_MINUTES == 390.0
    assert tuple(TRANSFORM_GROUPS) == EXPECTED_GROUPS
    assert DEFAULT_TRANSFORM_COLUMNS == EXPECTED_COLUMNS
    assert len(DEFAULT_TRANSFORM_COLUMNS) == 53
    assert len(set(DEFAULT_TRANSFORM_COLUMNS)) == 53
    assert [len(TRANSFORM_GROUPS[group]) for group in EXPECTED_GROUPS] == [
        8,
        6,
        6,
        2,
        13,
        10,
        8,
    ]
    flattened = tuple(
        name for group in EXPECTED_GROUPS for name in TRANSFORM_GROUPS[group]
    )
    assert flattened == DEFAULT_TRANSFORM_COLUMNS
    # Every output belongs to exactly one family.
    membership = [name for names in TRANSFORM_GROUPS.values() for name in names]
    assert sorted(membership) == sorted(DEFAULT_TRANSFORM_COLUMNS)


def test_all_53_columns_match_hand_computed_formulas() -> None:
    """Every canonical output equals its independent literal formula."""
    frame = _fixture()
    original = frame.copy(deep=True)

    augmented, names = add_log_normalized_features(frame)
    expected = _expected_values()

    assert names == list(DEFAULT_TRANSFORM_COLUMNS)
    assert set(expected) == set(DEFAULT_TRANSFORM_COLUMNS)
    assert list(augmented.columns) == list(frame.columns) + names
    assert augmented.index.equals(frame.index)
    # The caller's frame is untouched, including its nullable Int64 clock.
    pd.testing.assert_frame_equal(frame, original)
    assert frame["minutes_since_open"].dtype == pd.Int64Dtype()
    pd.testing.assert_frame_equal(augmented[frame.columns], frame)

    for name in DEFAULT_TRANSFORM_COLUMNS:
        assert augmented[name].dtype == np.float64
        np.testing.assert_allclose(
            augmented[name].to_numpy(dtype=np.float64),
            expected[name],
            rtol=1e-12,
            atol=1e-12,
            err_msg=name,
        )


def test_zero_inputs_keep_transforms_finite_at_the_origin() -> None:
    """Zeros map to log(eps), log(ratio_eps), 0 or the structural zero."""
    augmented, _ = add_log_normalized_features(_zero_frame())
    log_eps = np.log(EPS)
    log_ratio_eps = np.log(RATIO_EPS)

    expected: dict[str, float] = {}
    for name in DEFAULT_TRANSFORM_COLUMNS:
        expected[name] = 0.0
    for name in (
        "log_rv_5m",
        "log_rv_15m",
        "log_rv_30m",
        "log_rv_60m",
        "log_rv5m_lag1d",
        "log_rv15m_lag1d",
        "log_rv30m_lag1d",
        "log_rv_day_rate",
        "log_range_5m",
        "log_range_15m",
        "log_range_30m",
        "log_rv_rel_market_15m",
        "log_spread",
        "log_spread_mean_5m",
        "log_spread_mean_15m",
        "log_spread_mean_30m",
        "log_spread_std_5m",
        "log_spread_std_15m",
        "log_spread_std_30m",
        "log_realized_amihud_5m",
        "log_realized_amihud_15m",
        "log_realized_amihud_30m",
        "log_abs_ret_1m",
        "log_abs_ret_5m",
        "log_abs_ret_15m",
        "log_abs_ret_30m",
        "log_abs_overnight_gap",
    ):
        expected[name] = log_eps
    for name in (
        "log_rv_tod_ratio_5m",
        "log_rv_tod_ratio_15m",
        "log_rv_tod_ratio_30m",
        "log_volume_tod_ratio",
    ):
        expected[name] = log_ratio_eps

    for name, value in expected.items():
        assert augmented[name].iloc[0] == pytest.approx(value), name
    assert np.isfinite(augmented[list(DEFAULT_TRANSFORM_COLUMNS)].to_numpy()).all()


def test_negative_domain_violations_become_nan_without_warnings() -> None:
    """Negative RV, range, ratio, activity and spread are NaN, never an error."""
    frame = _fixture().iloc[[0]].copy()
    negative_inputs = [
        "rv_5m",
        "rv_15m",
        "rv_30m",
        "rv_60m",
        "rv5m_lag1d",
        "rv15m_lag1d",
        "rv30m_lag1d",
        "rv_day_so_far",
        "range_5m",
        "range_15m",
        "range_30m",
        "rv_tod_ratio_5m",
        "rv_tod_ratio_15m",
        "rv_tod_ratio_30m",
        "ticks_sum_5m",
        "ticks_sum_15m",
        "ticks_sum_30m",
        "volume_sum_5m",
        "volume_sum_15m",
        "volume_sum_30m",
        "value_sum_5m",
        "value_sum_15m",
        "value_sum_30m",
        "volume_tod_ratio",
        "avg_trade_size_mean_5m",
        "avg_trade_size_mean_15m",
        "avg_trade_size_mean_30m",
        "spread",
        "spread_mean_5m",
        "spread_mean_15m",
        "spread_mean_30m",
        "spread_std_5m",
        "spread_std_15m",
        "spread_std_30m",
    ]
    for column in negative_inputs:
        frame[column] = -1.0

    with np.errstate(all="raise"):
        augmented, _ = add_log_normalized_features(frame)

    poisoned = [
        name
        for name in DEFAULT_TRANSFORM_COLUMNS
        if name
        not in {
            "xasset_logrv_mean_x_session",
            "log_abs_ret_1m",
            "log_abs_ret_5m",
            "log_abs_ret_15m",
            "log_abs_ret_30m",
            "log_abs_overnight_gap",
            "neg_ret_5m",
            "neg_ret_15m",
            "neg_ret_30m",
        }
    ]
    for name in poisoned:
        assert np.isnan(augmented[name].iloc[0]), name
    # The clock-only cross-asset term and the return-magnitude family stay
    # well defined: a negative return is a valid observation.
    assert augmented["xasset_logrv_mean_x_session"].iloc[0] == pytest.approx(
        XASSET[0] * MINUTES[0] / SESSION_MINUTES
    )
    assert np.isfinite(
        augmented[
            [
                "log_abs_ret_1m",
                "log_abs_ret_5m",
                "log_abs_ret_15m",
                "log_abs_ret_30m",
                "log_abs_overnight_gap",
                "neg_ret_5m",
                "neg_ret_15m",
                "neg_ret_30m",
            ]
        ].to_numpy()
    ).all()


def test_non_finite_inputs_become_nan_and_never_infinity() -> None:
    """+/-inf and NaN inputs never produce +/-inf outputs."""
    frame = _fixture().copy()
    first = frame.index[0]
    frame.loc[first, "rv_5m"] = np.inf
    frame.loc[first, "rv_15m"] = -np.inf
    frame.loc[first, "range_5m"] = np.inf
    frame.loc[first, "spread"] = np.inf
    frame.loc[first, "xasset_logrv_mean"] = np.inf
    frame.loc[first, "ret_5m"] = np.inf
    frame.loc[first, "ret_15m"] = -np.inf
    frame.loc[first, "overnight_gap_ret"] = np.inf

    second = frame.index[1]
    frame.loc[second, "rv_day_so_far"] = np.nan
    frame.loc[second, "ticks_sum_5m"] = np.nan
    frame.loc[second, "value_sum_5m"] = np.nan

    with np.errstate(all="raise"):
        augmented, names = add_log_normalized_features(frame)

    for name in ("log_rv_5m", "log_rv_15m", "log_range_5m", "log_spread"):
        assert np.isnan(augmented.loc[first, name]), name
    for name in (
        "log_rv_rel_market_15m",
        "xasset_logrv_mean_x_session",
        "log_abs_ret_5m",
        "log_abs_ret_15m",
        "log_abs_overnight_gap",
        "neg_ret_5m",
        "neg_ret_15m",
    ):
        assert np.isnan(augmented.loc[first, name]), name
    assert np.isnan(augmented.loc[second, "log_rv_day_rate"])
    assert np.isnan(augmented.loc[second, "log1p_ticks_sum_5m"])
    assert np.isnan(augmented.loc[second, "log_realized_amihud_5m"])

    values = augmented[names].to_numpy(dtype=np.float64)
    assert not np.isinf(values).any()


def test_minutes_since_open_zero_nullable_and_infinite() -> None:
    """The clock is nullable, zero at the open, and NaN when not finite."""
    frame = _fixture().copy()
    frame["minutes_since_open"] = pd.array([0, pd.NA, 1, 390], dtype="Int64")
    augmented, _ = add_log_normalized_features(frame)

    day_rate = augmented["log_rv_day_rate"]
    assert np.isnan(day_rate.iloc[0])  # zero elapsed minutes: no rate
    assert np.isnan(day_rate.iloc[1])  # pd.NA clock
    assert day_rate.iloc[2] == pytest.approx(np.log(RV_DAY[2] + EPS))
    assert day_rate.iloc[3] == pytest.approx(
        np.log(RV_DAY[3] + EPS) - 0.5 * np.log(390.0)
    )

    session = augmented["xasset_logrv_mean_x_session"]
    assert session.iloc[0] == 0.0
    assert np.isnan(session.iloc[1])
    assert session.iloc[2] == pytest.approx(XASSET[2] * 1.0 / 390.0)
    assert frame["minutes_since_open"].dtype == pd.Int64Dtype()

    # An explicitly infinite clock is a non-finite input, not a huge session.
    float_frame = _fixture().copy()
    float_frame["minutes_since_open"] = float_frame["minutes_since_open"].astype(
        "float64"
    )
    float_frame.loc[float_frame.index[0], "minutes_since_open"] = np.inf
    float_frame.loc[float_frame.index[1], "minutes_since_open"] = -np.inf
    float_augmented, _ = add_log_normalized_features(float_frame)
    assert np.isnan(float_augmented["log_rv_day_rate"].iloc[0])
    assert np.isnan(float_augmented["log_rv_day_rate"].iloc[1])
    assert np.isnan(float_augmented["xasset_logrv_mean_x_session"].iloc[0])
    assert np.isnan(float_augmented["xasset_logrv_mean_x_session"].iloc[1])


def test_neg_ret_preserves_nan_and_clips_positive_returns() -> None:
    """neg_ret = min(ret, 0), with NaN and non-finite returns kept as NaN."""
    frame = _fixture().copy()
    frame["ret_5m"] = [0.10, -0.10, np.nan, np.inf]
    frame["ret_15m"] = [-np.inf, 0.0, -0.0, np.nan]
    frame["ret_30m"] = [0.0, 0.20, -0.30, -np.inf]
    augmented, _ = add_log_normalized_features(frame, groups=("leverage_magnitude",))

    neg_5m = augmented["neg_ret_5m"].to_numpy()
    assert neg_5m[0] == 0.0
    assert neg_5m[1] == -0.10
    assert np.isnan(neg_5m[2])
    assert np.isnan(neg_5m[3])

    neg_15m = augmented["neg_ret_15m"].to_numpy()
    assert np.isnan(neg_15m[0])
    assert neg_15m[1] == 0.0
    assert neg_15m[2] == 0.0
    assert np.isnan(neg_15m[3])

    neg_30m = augmented["neg_ret_30m"].to_numpy()
    assert neg_30m[0] == 0.0
    assert neg_30m[1] == 0.0
    assert neg_30m[2] == -0.30
    assert np.isnan(neg_30m[3])


def test_log_abs_ret_uses_magnitude_not_sign() -> None:
    """+x and -x share the same log magnitude; non-finite values are NaN."""
    frame = _fixture().copy()
    frame["ret_1m"] = [-0.5, 0.5, np.nan, np.inf]
    augmented, _ = add_log_normalized_features(frame, columns=("log_abs_ret_1m",))
    values = augmented["log_abs_ret_1m"].to_numpy()
    assert values[0] == pytest.approx(np.log(0.5 + EPS))
    assert values[1] == pytest.approx(np.log(0.5 + EPS))
    assert np.isnan(values[2])
    assert np.isnan(values[3])


def test_rows_are_independent_of_order_and_future_rows() -> None:
    """Shuffling or truncating rows is bit-for-bit identical on kept rows."""
    frame = _fixture()
    full, _ = add_log_normalized_features(frame)

    shuffled = frame.sample(frac=1.0, random_state=42)
    shuffled_augmented, _ = add_log_normalized_features(shuffled)
    pd.testing.assert_frame_equal(
        shuffled_augmented.reindex(frame.index), full, check_exact=True
    )

    truncated, _ = add_log_normalized_features(frame.iloc[:2])
    pd.testing.assert_frame_equal(truncated, full.iloc[:2], check_exact=True)

    changed = frame.copy()
    last = changed.index[-1]
    for column in required_input_columns():
        if column == "minutes_since_open":
            changed.loc[last, column] = 390
        else:
            changed.loc[last, column] = 999.0
    changed_augmented, _ = add_log_normalized_features(changed)
    pd.testing.assert_frame_equal(
        changed_augmented.iloc[:-1], full.iloc[:-1], check_exact=True
    )


def test_input_is_not_mutated_and_repeated_calls_are_idempotent() -> None:
    """The input survives verbatim and a second call overwrites in place."""
    frame = _fixture()
    original = frame.copy(deep=True)

    first, names = add_log_normalized_features(frame)
    pd.testing.assert_frame_equal(frame, original)

    second, second_names = add_log_normalized_features(first)
    assert second_names == names
    assert list(second.columns) == list(first.columns)
    pd.testing.assert_frame_equal(second, first, check_exact=True)

    # Pre-existing same-named columns (even wrong ones) are overwritten.
    preloaded = frame.copy()
    for name in names:
        preloaded[name] = -999.0
    preloaded_augmented, _ = add_log_normalized_features(preloaded)
    assert list(preloaded_augmented.columns) == list(first.columns)
    pd.testing.assert_frame_equal(
        preloaded_augmented[names], first[names], check_exact=True
    )
    for name in names:
        assert preloaded_augmented[name].dtype == np.float64


def test_resolve_transform_columns_modes_and_order() -> None:
    """None, explicit columns and groups resolve as documented."""
    assert resolve_transform_columns() == DEFAULT_TRANSFORM_COLUMNS
    assert resolve_transform_columns(columns=("neg_ret_5m", "log_rv_5m")) == (
        "neg_ret_5m",
        "log_rv_5m",
    )
    assert resolve_transform_columns(groups=("log_range", "log_rv")) == (
        TRANSFORM_GROUPS["log_range"] + TRANSFORM_GROUPS["log_rv"]
    )
    assert resolve_transform_columns(columns=()) == ()
    assert resolve_transform_columns(groups=()) == ()
    assert (
        resolve_transform_columns(groups=("log_cross_asset",))
        == (TRANSFORM_GROUPS["log_cross_asset"])
    )


def test_required_input_columns_are_exact_and_deterministic() -> None:
    """Only selected inputs are demanded, unique, in first-use order."""
    assert required_input_columns(columns=("log_rv_day_rate",)) == (
        "rv_day_so_far",
        "minutes_since_open",
    )
    assert required_input_columns(groups=("log_cross_asset",)) == (
        "rv_15m",
        "xasset_logrv_mean",
        "minutes_since_open",
    )
    assert required_input_columns(columns=("log_rv_5m",)) == ("rv_5m",)
    assert required_input_columns(columns=()) == ()
    assert required_input_columns() == (
        "rv_5m",
        "rv_15m",
        "rv_30m",
        "rv_60m",
        "rv5m_lag1d",
        "rv15m_lag1d",
        "rv30m_lag1d",
        "rv_day_so_far",
        "minutes_since_open",
        "range_5m",
        "range_15m",
        "range_30m",
        "rv_tod_ratio_5m",
        "rv_tod_ratio_15m",
        "rv_tod_ratio_30m",
        "xasset_logrv_mean",
        "ticks_sum_5m",
        "ticks_sum_15m",
        "ticks_sum_30m",
        "volume_sum_5m",
        "volume_sum_15m",
        "volume_sum_30m",
        "value_sum_5m",
        "value_sum_15m",
        "value_sum_30m",
        "volume_tod_ratio",
        "avg_trade_size_mean_5m",
        "avg_trade_size_mean_15m",
        "avg_trade_size_mean_30m",
        "spread",
        "spread_mean_5m",
        "spread_mean_15m",
        "spread_mean_30m",
        "spread_std_5m",
        "spread_std_15m",
        "spread_std_30m",
        "ret_1m",
        "ret_5m",
        "ret_15m",
        "ret_30m",
        "overnight_gap_ret",
    )
    assert len(required_input_columns()) == 41


def test_selection_by_columns_and_groups_adds_only_what_was_asked() -> None:
    """Subset selections work on minimal frames and keep the requested order."""
    minimal = pd.DataFrame({"rv_5m": [0.5, 1.0, 2.0]})
    augmented, names = add_log_normalized_features(minimal, columns=("log_rv_5m",))
    assert names == ["log_rv_5m"]
    assert list(augmented.columns) == ["rv_5m", "log_rv_5m"]
    np.testing.assert_allclose(
        augmented["log_rv_5m"], np.log(np.array([0.5, 1.0, 2.0]) + EPS)
    )

    frame = _fixture()
    grouped, group_names = add_log_normalized_features(
        frame, groups=("log_cross_asset",)
    )
    assert group_names == list(TRANSFORM_GROUPS["log_cross_asset"])
    assert list(grouped.columns) == list(frame.columns) + group_names
    assert "log_rv_5m" not in grouped.columns

    ordered, ordered_names = add_log_normalized_features(
        frame, columns=("neg_ret_30m", "log_rv_5m")
    )
    assert ordered_names == ["neg_ret_30m", "log_rv_5m"]
    assert list(ordered.columns) == list(frame.columns) + ordered_names


def test_selection_errors_are_explicit() -> None:
    """Mutual exclusion, unknown names, duplicates and bare strings all fail."""
    with pytest.raises(ValueError, match="not both"):
        resolve_transform_columns(("log_rv_5m",), groups=("log_rv",))
    with pytest.raises(ValueError, match="not both"):
        required_input_columns(("log_rv_5m",), groups=("log_rv",))
    with pytest.raises(ValueError, match="not both"):
        add_log_normalized_features(
            _fixture(), columns=("log_rv_5m",), groups=("log_rv",)
        )

    with pytest.raises(ValueError, match="unknown transform column"):
        resolve_transform_columns(columns=("not_a_column",))
    with pytest.raises(ValueError, match="unknown transform group"):
        resolve_transform_columns(groups=("not_a_group",))
    with pytest.raises(ValueError, match="unknown transform column"):
        required_input_columns(columns=("not_a_column",))
    with pytest.raises(ValueError, match="unknown transform group"):
        required_input_columns(groups=("not_a_group",))

    with pytest.raises(ValueError, match="repeat"):
        resolve_transform_columns(columns=("log_rv_5m", "log_rv_5m"))
    with pytest.raises(ValueError, match="repeat"):
        resolve_transform_columns(groups=("log_rv", "log_rv"))
    with pytest.raises(ValueError, match="repeat"):
        add_log_normalized_features(_fixture(), columns=("log_rv_5m", "log_rv_5m"))

    with pytest.raises(TypeError, match="bare string"):
        resolve_transform_columns(columns="log_rv_5m")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bare string"):
        resolve_transform_columns(groups="log_rv")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bare string"):
        required_input_columns(columns="log_rv_5m")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bare string"):
        add_log_normalized_features(
            _fixture(),
            columns="log_rv_5m",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="non-empty string"):
        resolve_transform_columns(columns=(1,))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="non-empty string"):
        resolve_transform_columns(groups=("",))  # type: ignore[arg-type]


def test_missing_inputs_name_every_disabled_output() -> None:
    """The KeyError lists missing inputs and exactly the outputs they disable."""
    frame = _fixture().drop(columns=["minutes_since_open"])
    with pytest.raises(KeyError) as excinfo:
        add_log_normalized_features(frame)
    message = str(excinfo.value)
    assert "minutes_since_open" in message
    assert "log_rv_day_rate" in message
    assert "xasset_logrv_mean_x_session" in message
    assert "log_rv_5m" not in message
    assert "raw panels" in message
    assert "feature dataset" in message

    frame = _fixture().drop(columns=["rv_5m"])
    with pytest.raises(KeyError) as excinfo:
        add_log_normalized_features(frame)
    message = str(excinfo.value)
    for disabled in (
        "log_rv_5m",
        "log_range_to_rv_5m",
        "log_vol_ratio_5_15",
        "log_vol_ratio_5_30",
        "log_realized_amihud_5m",
    ):
        assert disabled in message
    assert "log_rv_15m" not in message


def test_subset_selection_ignores_unrelated_missing_inputs() -> None:
    """A subset only requires the inputs its own outputs read."""
    frame = _fixture().drop(columns=["rv_15m", "minutes_since_open"])
    augmented, names = add_log_normalized_features(frame, columns=("log_rv_5m",))
    assert names == ["log_rv_5m"]
    assert augmented["log_rv_5m"].notna().all()

    with pytest.raises(KeyError, match="rv_15m"):
        add_log_normalized_features(frame, columns=("log_rv_15m",))


def test_parameter_and_frame_validation() -> None:
    """Bad frames, offsets and non-numeric inputs fail with clear types."""
    with pytest.raises(TypeError, match="DataFrame"):
        add_log_normalized_features("not a frame")  # type: ignore[arg-type]

    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="eps"):
            add_log_normalized_features(_fixture(), eps=bad)
    for bad in ("0.1", True):
        with pytest.raises(TypeError, match="eps"):
            add_log_normalized_features(
                _fixture(),
                eps=bad,  # type: ignore[arg-type]
            )
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="ratio_eps"):
            add_log_normalized_features(_fixture(), ratio_eps=bad)
    for bad in ("0.1", True):
        with pytest.raises(TypeError, match="ratio_eps"):
            add_log_normalized_features(
                _fixture(),
                ratio_eps=bad,  # type: ignore[arg-type]
            )

    frame = _fixture()
    frame["rv_5m"] = "not a number"
    with pytest.raises(TypeError, match="rv_5m"):
        add_log_normalized_features(frame)

    duplicated = pd.concat([_fixture(), _fixture()[["rv_5m"]]], axis=1)
    with pytest.raises(TypeError, match="rv_5m"):
        add_log_normalized_features(duplicated)


def test_empty_frame_keeps_the_schema_stable() -> None:
    """Zero-row frames still receive every selected float64 column."""
    empty = _fixture().iloc[:0]
    augmented, names = add_log_normalized_features(empty)
    assert len(augmented) == 0
    assert names == list(DEFAULT_TRANSFORM_COLUMNS)
    assert list(augmented.columns) == list(empty.columns) + names
    for name in names:
        assert augmented[name].dtype == np.float64
        assert len(augmented[name]) == 0

    subset, subset_names = add_log_normalized_features(
        empty, groups=("log_rv", "log_cross_asset")
    )
    assert subset_names == list(
        TRANSFORM_GROUPS["log_rv"] + TRANSFORM_GROUPS["log_cross_asset"]
    )
    assert len(subset) == 0
    for name in subset_names:
        assert subset[name].dtype == np.float64


def test_custom_offsets_are_honoured() -> None:
    """eps and ratio_eps flow through to every formula that uses them."""
    augmented, _ = add_log_normalized_features(_zero_frame(), eps=1e-3, ratio_eps=1e-1)
    assert augmented["log_rv_5m"].iloc[0] == pytest.approx(np.log(1e-3))
    assert augmented["log_rv_day_rate"].iloc[0] == pytest.approx(np.log(1e-3))
    assert augmented["log_spread"].iloc[0] == pytest.approx(np.log(1e-3))
    assert augmented["log_realized_amihud_5m"].iloc[0] == pytest.approx(np.log(1e-3))
    assert augmented["log_rv_tod_ratio_5m"].iloc[0] == pytest.approx(np.log(1e-1))
    assert augmented["log_volume_tod_ratio"].iloc[0] == pytest.approx(np.log(1e-1))


def test_adversarial_frame_never_emits_infinity() -> None:
    """Huge finite values, zeros and NaNs across every family stay finite/NaN."""
    frame = _fixture()
    first = frame.index[0]
    frame.loc[first, "xasset_logrv_mean"] = 1e308
    frame.loc[first, "rv_5m"] = 1e308
    frame.loc[first, "range_5m"] = 1e308
    frame.loc[first, "value_sum_5m"] = 1e308
    second = frame.index[1]
    frame.loc[second, "xasset_logrv_mean"] = -1e308
    frame.loc[second, "rv_5m"] = np.nan
    frame.loc[second, "range_5m"] = np.inf
    third = frame.index[2]
    frame.loc[third, "spread"] = -np.inf
    frame.loc[third, "ret_5m"] = np.nan

    augmented, names = add_log_normalized_features(frame)
    values = augmented[names].to_numpy(dtype=np.float64)
    assert not np.isinf(values).any()
    assert augmented["xasset_logrv_mean_x_session"].iloc[0] == pytest.approx(
        1e308 * MINUTES[0] / SESSION_MINUTES
    )
    assert np.isnan(augmented["log_rv_5m"].iloc[1])
    assert np.isnan(augmented["log_range_5m"].iloc[1])
    assert np.isnan(augmented["log_spread"].iloc[2])
    assert np.isnan(augmented["neg_ret_5m"].iloc[2])


def test_bytes_selection_and_complex_input_rejected() -> None:
    """Bare bytes selections and complex columns raise TypeError."""
    frame = _fixture()
    with pytest.raises(TypeError, match="not a bare string"):
        resolve_transform_columns(b"log_rv_5m")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not a bare string"):
        resolve_transform_columns(groups=b"log_rv")  # type: ignore[arg-type]

    bad = frame.copy()
    bad["rv_5m"] = bad["rv_5m"].astype(np.complex128) + 1j
    with pytest.raises(TypeError, match="real numeric"):
        add_log_normalized_features(bad, columns=("log_rv_5m",))


def test_wide_frame_adds_all_53_columns_without_fragmentation_warning() -> None:
    """Appending all 53 columns to a wide frame emits no PerformanceWarning."""
    import warnings

    frame = _fixture()
    extras = pd.DataFrame(
        {f"extra_{i}": np.arange(len(frame), dtype=np.float64) for i in range(80)},
        index=frame.index,
    )
    wide = pd.concat([frame, extras], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        augmented, names = add_log_normalized_features(wide)
    assert len(names) == 53
    assert list(augmented.columns[-53:]) == names


def test_linear_basis_and_include_differences_guard() -> None:
    """include_differences=False omits the 10 exact log-difference columns."""
    assert len(LOG_DIFFERENCE_FEATURES) == 10
    assert len(LINEAR_BASIS_COLUMNS) == 43
    assert set(LOG_DIFFERENCE_FEATURES).isdisjoint(LINEAR_BASIS_COLUMNS)
    assert set(LOG_DIFFERENCE_FEATURES) | set(LINEAR_BASIS_COLUMNS) == set(
        DEFAULT_TRANSFORM_COLUMNS
    )

    assert resolve_transform_columns(include_differences=False) == LINEAR_BASIS_COLUMNS
    assert resolve_transform_columns(
        groups=("log_range", "log_cross_asset"), include_differences=False
    ) == (
        "log_range_5m",
        "log_range_15m",
        "log_range_30m",
        "xasset_logrv_mean_x_session",
    )
    assert (
        "xasset_logrv_mean"
        not in required_input_columns(
            groups=("log_rv",), include_differences=False
        )
    )

    frame = _fixture()
    ols_frame, ols_names = add_log_normalized_features(
        frame, include_differences=False
    )
    assert tuple(ols_names) == LINEAR_BASIS_COLUMNS
    for diff_col in LOG_DIFFERENCE_FEATURES:
        assert diff_col not in ols_frame.columns

    # Explicit difference column with include_differences=False raises loudly.
    with pytest.raises(ValueError, match="include_differences=False"):
        resolve_transform_columns(
            columns=("log_rv_15m", "log_range_to_rv_15m"),
            include_differences=False,
        )
    with pytest.raises(ValueError, match="include_differences=False"):
        add_log_normalized_features(
            frame,
            columns=("log_rv_15m", "log_vol_ratio_5_15"),
            include_differences=False,
        )
    with pytest.raises(TypeError, match="bool"):
        resolve_transform_columns(include_differences=1)  # type: ignore[arg-type]

    # Verify the 10 LOG_DIFFERENCE_FEATURES are exact linear combinations on complete rows.
    full, _ = add_log_normalized_features(frame)
    np.testing.assert_allclose(
        full["log_range_to_rv_15m"], full["log_range_15m"] - full["log_rv_15m"]
    )
    np.testing.assert_allclose(
        full["log_vol_ratio_5_30"], full["log_rv_5m"] - full["log_rv_30m"]
    )
    np.testing.assert_allclose(
        full["log_rv_rel_market_15m"], full["log_rv_15m"] - full["xasset_logrv_mean"]
    )
    np.testing.assert_allclose(
        full["log_realized_amihud_15m"],
        full["log_rv_15m"] - full["log1p_value_sum_15m"],
    )
