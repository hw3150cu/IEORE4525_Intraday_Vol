"""Unit tests for intraday volatility decomposition, quote volatility, and HAR memory."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from intraday_vol.features import intraday as intraday_features
from intraday_vol.features.volatility_decomp import (
    DECOMP_DIFFERENCE_FEATURES,
    DECOMP_GROUPS,
    DECOMP_LINEAR_BASIS_COLUMNS,
    DEFAULT_DECOMP_COLUMNS,
    DEFAULT_HAR_MIN_PERIODS_5D,
    DEFAULT_HAR_MIN_PERIODS_20D,
    EPS,
    SESSION_MINUTES,
    _reindex_sessions,
    add_volatility_decomposition_features,
    build_quote_intensity_features,
    build_volatility_decomposition,
    resolve_decomp_columns,
)


def _make_single_asset_panel(
    n_days: int = 7,
    minutes_per_day: int = 45,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a multi-day tz-aware minute panel with ret_1m, mid_ret_1m, rv_*."""
    rng = np.random.default_rng(seed)
    frames = []
    start_date = pd.Timestamp("2021-01-04 09:30", tz="America/New_York")
    for day in range(n_days):
        day_start = start_date + pd.Timedelta(days=day)
        idx = pd.date_range(day_start, periods=minutes_per_day, freq="min")
        # Day-varying volatility scale so multi-day HAR lags are distinct.
        vol_scale = 0.001 * (1.0 + 0.4 * day)
        ret_1m = rng.normal(0.0, vol_scale, size=minutes_per_day)
        mid_ret_1m = ret_1m * 0.8 + rng.normal(0.0, 0.2 * vol_scale, size=minutes_per_day)
        ret_1m[0] = np.nan
        mid_ret_1m[0] = np.nan
        df = pd.DataFrame({"ret_1m": ret_1m, "mid_ret_1m": mid_ret_1m}, index=idx)
        for w in (5, 15, 30):
            df[f"rv_{w}m"] = np.sqrt((df["ret_1m"] ** 2).rolling(w, min_periods=w).sum())
        frames.append(df)
    out = pd.concat(frames)
    out.index.name = "timestamp"
    return out


def test_column_constants_and_ols_guard() -> None:
    """22 canonical columns split cleanly into 18 linear basis + 4 differences."""
    assert len(DEFAULT_DECOMP_COLUMNS) == 22
    assert len(DECOMP_DIFFERENCE_FEATURES) == 4
    assert len(DECOMP_LINEAR_BASIS_COLUMNS) == 18
    assert set(DECOMP_DIFFERENCE_FEATURES).isdisjoint(DECOMP_LINEAR_BASIS_COLUMNS)
    assert set(DECOMP_DIFFERENCE_FEATURES) | set(DECOMP_LINEAR_BASIS_COLUMNS) == set(
        DEFAULT_DECOMP_COLUMNS
    )
    assert resolve_decomp_columns() == DEFAULT_DECOMP_COLUMNS
    assert resolve_decomp_columns(include_differences=False) == DECOMP_LINEAR_BASIS_COLUMNS
    assert resolve_decomp_columns(groups=("har_multiday",), include_differences=False) == (
        "log_rv_prev_day",
        "log_rv_5d_mean",
        "log_rv_20d_mean",
    )

    with pytest.raises(TypeError):
        resolve_decomp_columns(groups="har_multiday")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_decomp_columns(include_differences=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown"):
        resolve_decomp_columns(groups=("not_a_group",))
    with pytest.raises(ValueError, match="duplicate"):
        resolve_decomp_columns(groups=("har_multiday", "har_multiday"))


def test_hand_computed_semivariance_bipower_quarticity_and_midpoint_rv() -> None:
    """Verify exact closed-form formulas on a deterministic 16-minute session."""
    idx = pd.date_range("2021-01-04 09:30", periods=16, freq="min", tz="America/New_York")
    r = np.array(
        [
            np.nan,
            0.002, -0.003, 0.001, -0.004, 0.002,
            -0.001, 0.005, -0.002, 0.000, -0.003,
            0.001, -0.002, 0.004, -0.001, 0.002,
        ]
    )
    m = r * 0.5
    panel = pd.DataFrame({"ret_1m": r, "mid_ret_1m": m}, index=idx)
    panel["rv_15m"] = np.sqrt((panel["ret_1m"] ** 2).rolling(15, min_periods=15).sum())

    out = build_volatility_decomposition(
        panel, groups=("jump_semivariance", "quote_volatility")
    )
    # Row 15 (09:45) is the first minute with 15 valid returns (r[1..15]).
    assert out["log_rs_pos_15m"].iloc[:15].isna().all()
    assert out["log_bv_15m"].iloc[:15].isna().all()

    r_win = r[1:]
    m_win = m[1:]
    rv = float(np.sqrt(np.sum(r_win**2)))
    rs_pos = float(np.sqrt(np.sum(r_win[r_win > 0] ** 2)))
    rs_neg = float(np.sqrt(np.sum(r_win[r_win < 0] ** 2)))
    sv_ratio = (rs_pos**2 - rs_neg**2) / (rs_pos**2 + rs_neg**2)
    bv_var = (np.pi / 2.0) * (15.0 / 14.0) * float(np.sum(np.abs(r_win[1:]) * np.abs(r_win[:-1])))
    bv = float(np.sqrt(bv_var))
    jump_ratio = max(np.log(rv + EPS) - np.log(bv + EPS), 0.0)
    rq_vol = float(((15.0 / 3.0) * np.sum(r_win**4)) ** 0.25)
    mid_rv = float(np.sqrt(np.sum(m_win**2)))
    noise_ratio = np.log(rv + EPS) - np.log(mid_rv + EPS)

    row = out.iloc[15]
    assert row["log_rs_pos_15m"] == pytest.approx(np.log(rs_pos + EPS))
    assert row["log_rs_neg_15m"] == pytest.approx(np.log(rs_neg + EPS))
    assert row["signed_sv_ratio_15m"] == pytest.approx(sv_ratio)
    assert row["log_bv_15m"] == pytest.approx(np.log(bv + EPS))
    assert row["log_jump_ratio_15m"] == pytest.approx(jump_ratio)
    assert row["log_rq_15m"] == pytest.approx(np.log(rq_vol + EPS))
    assert row["log_mid_rv_15m"] == pytest.approx(np.log(mid_rv + EPS))
    assert row["log_noise_ratio_15m"] == pytest.approx(noise_ratio)


def test_jump_spike_produces_strictly_positive_log_jump_ratio() -> None:
    """A single isolated jump spike elevates RV far above BV, yielding jump_ratio > 0."""
    idx = pd.date_range("2021-01-04 09:30", periods=16, freq="min", tz="America/New_York")
    r = np.full(16, 1e-4)
    r[0] = np.nan
    r[8] = 0.05  # isolated 5% 1-minute jump
    panel = pd.DataFrame({"ret_1m": r, "mid_ret_1m": r}, index=idx)
    out = build_volatility_decomposition(panel, groups=("jump_semivariance",))
    assert out["log_jump_ratio_15m"].iloc[15] > 1.0
    assert out["log_bv_15m"].iloc[15] < np.log(0.05 + EPS)


def test_har_multiday_uses_strictly_prior_sessions_and_majority_min_periods() -> None:
    """Multi-day HAR features enforce strict-majority warmups and zero intraday open NaNs."""
    assert DEFAULT_HAR_MIN_PERIODS_5D == 3
    assert DEFAULT_HAR_MIN_PERIODS_20D == 10

    panel = _make_single_asset_panel(n_days=12, minutes_per_day=45, seed=7)
    out = build_volatility_decomposition(
        panel, groups=("har_multiday",), min_session_returns=30
    )

    dates = panel.index.tz_convert("America/New_York").date
    unique_dates = sorted(set(dates))
    # Compute expected daily log-RV per session by hand.
    expected_daily = []
    for d in unique_dates:
        r = panel.loc[dates == d, "ret_1m"].dropna().to_numpy()
        scaled_rv = np.sqrt((SESSION_MINUTES / len(r)) * np.sum(r**2))
        expected_daily.append(float(np.log(scaled_rv + EPS)))

    # Day 0: all NaN (no prior session).
    assert out.loc[dates == unique_dates[0]].isna().all().all()

    # Days 1..11: verify strict-majority warmup and zero opening-minute NaNs once warmed up.
    for day_idx in range(1, len(unique_dates)):
        day_block = out.loc[dates == unique_dates[day_idx]]
        exp_prev = expected_daily[day_idx - 1]
        # log_rv_prev_day is defined from day 1 onward, including 09:30 open.
        assert day_block["log_rv_prev_day"].notna().all()
        np.testing.assert_allclose(day_block["log_rv_prev_day"], exp_prev)

        if day_idx < DEFAULT_HAR_MIN_PERIODS_5D:
            assert day_block["log_rv_5d_mean"].isna().all()
            assert day_block["log_rv_day_vs_5d"].isna().all()
        else:
            exp_5d = float(np.mean(expected_daily[max(0, day_idx - 5) : day_idx]))
            assert day_block["log_rv_5d_mean"].notna().all()
            assert day_block["log_rv_day_vs_5d"].notna().all()
            np.testing.assert_allclose(day_block["log_rv_5d_mean"], exp_5d)
            np.testing.assert_allclose(day_block["log_rv_day_vs_5d"], exp_prev - exp_5d)

        if day_idx < DEFAULT_HAR_MIN_PERIODS_20D:
            assert day_block["log_rv_20d_mean"].isna().all()
        else:
            exp_20d = float(np.mean(expected_daily[:day_idx]))
            assert day_block["log_rv_20d_mean"].notna().all()
            np.testing.assert_allclose(day_block["log_rv_20d_mean"], exp_20d)

    # Sparse prior sessions: if only 2 of the prior 5 sessions have >=30 valid returns,
    # log_rv_5d_mean stays NaN instead of silently averaging 2 sessions.
    sparse = panel.copy()
    for d in unique_dates[2:5]:
        sparse.loc[dates == d, "ret_1m"] = np.nan
    out_sparse = build_volatility_decomposition(
        sparse, groups=("har_multiday",), min_session_returns=30
    )
    # On day 5, prior 5 days [0..4] have only 2 valid sessions (days 0 and 1).
    assert out_sparse.loc[dates == unique_dates[5], "log_rv_5d_mean"].isna().all()


def test_reindex_sessions_matches_intraday_module_exactly() -> None:
    """Session reindexing grid matches intraday_vol.features.intraday._reindex_sessions."""
    panel = _make_single_asset_panel(n_days=2, minutes_per_day=20, seed=99)
    # Drop an interior bar on day 0 and the first/last bars on day 1.
    drop_idx = [panel.index[5], panel.index[20], panel.index[-1]]
    gapped = panel.drop(drop_idx)
    grid_decomp = _reindex_sessions(gapped)
    grid_intraday = intraday_features._reindex_sessions(gapped)
    pd.testing.assert_frame_equal(grid_decomp, grid_intraday)


def test_strict_no_lookahead_truncation_invariance() -> None:
    """Truncating future minutes or future days never changes any earlier feature."""
    panel = _make_single_asset_panel(n_days=5, minutes_per_day=45, seed=123)
    full = build_volatility_decomposition(panel)

    # Cut mid-session on day 4 (row 160).
    cut = 160
    truncated = build_volatility_decomposition(panel.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], truncated, check_exact=False, rtol=0, atol=1e-15)

    # Perturb everything after row 160 massively; rows <= 159 must stay identical.
    perturbed = panel.copy()
    perturbed.iloc[cut:, perturbed.columns.get_loc("ret_1m")] = 0.25
    perturbed.iloc[cut:, perturbed.columns.get_loc("mid_ret_1m")] = -0.25
    perturbed.iloc[cut:, perturbed.columns.get_loc("rv_15m")] = 9.9
    after_perturb = build_volatility_decomposition(perturbed)
    pd.testing.assert_frame_equal(
        full.iloc[:cut], after_perturb.iloc[:cut], check_exact=False, rtol=0, atol=1e-15
    )


def test_session_gap_poisons_straddling_windows() -> None:
    """A missing minute inside a session poisons rolling windows straddling it to NaN."""
    panel = _make_single_asset_panel(n_days=1, minutes_per_day=40, seed=11)
    # Drop minute 20 (09:50) -> windows [20..34] for w=15 straddle the gap.
    gapped = panel.drop(panel.index[20])
    out = build_volatility_decomposition(
        gapped, groups=("jump_semivariance", "quote_volatility")
    )
    # Row immediately after the gap (09:51) must be NaN for 5m and 15m windows.
    after_gap_ts = panel.index[21]
    assert np.isnan(out.loc[after_gap_ts, "log_mid_rv_5m"])
    assert np.isnan(out.loc[after_gap_ts, "log_bv_15m"])
    assert np.isnan(out.loc[after_gap_ts, "log_rs_pos_15m"])
    # By 09:56 (5 consecutive observed minutes after gap), log_mid_rv_5m recovers.
    assert np.isfinite(out.loc[panel.index[25], "log_mid_rv_5m"])
    # Still poisoned for 15m until 15 consecutive observed minutes after gap (minute 35).
    assert np.isnan(out.loc[panel.index[34], "log_bv_15m"])
    assert np.isfinite(out.loc[panel.index[35], "log_bv_15m"])


def test_multi_asset_wrapper_preserves_order_no_mutation_no_fragmentation() -> None:
    """Multi-asset wrapper isolates assets, supports column/index layouts, and never mutates."""
    a = _make_single_asset_panel(n_days=4, minutes_per_day=40, seed=1)
    b = _make_single_asset_panel(n_days=4, minutes_per_day=40, seed=2)
    a["asset"] = "AAA"
    b["asset"] = "BBB"

    # Interleave rows and test DatetimeIndex layout.
    combined = pd.concat([a, b]).iloc[::-1]
    original = combined.copy()

    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        augmented, cols = add_volatility_decomposition_features(combined)

    pd.testing.assert_frame_equal(combined, original)
    assert cols == list(DEFAULT_DECOMP_COLUMNS)
    assert augmented.index.equals(combined.index)
    assert not np.isinf(augmented[cols].to_numpy(dtype=np.float64)).any()

    # Verify asset AAA matches standalone single-asset computation exactly.
    direct_a = build_volatility_decomposition(a.drop(columns=["asset"]))
    aug_a = augmented.loc[augmented["asset"] == "AAA", cols].sort_index()
    pd.testing.assert_frame_equal(aug_a, direct_a, check_exact=False, rtol=0, atol=1e-15)

    # Also test flat timestamp-column layout (parquet style) + include_differences=False.
    flat = combined.reset_index()
    aug_flat, ols_cols = add_volatility_decomposition_features(
        flat, include_differences=False
    )
    assert ols_cols == list(DECOMP_LINEAR_BASIS_COLUMNS)
    assert len(aug_flat) == len(flat)
    np.testing.assert_allclose(
        aug_flat["log_bv_15m"].to_numpy(),
        augmented["log_bv_15m"].to_numpy(),
        equal_nan=True,
    )


def test_quote_intensity_features_from_raw_panel() -> None:
    """Optional raw-panel quote intensity & quote range formulas + gap safety."""
    idx = pd.date_range("2021-01-04 09:30", periods=10, freq="min", tz="America/New_York")
    panel = pd.DataFrame(
        {
            "Bid Close": [100.0] * 10,
            "Ask Close": [100.2] * 10,
            "Bid Low": [99.9] * 10,
            "Ask High": [100.3] * 10,
            "Bid Number Ticks": [10.0] * 10,
            "Ask Number Ticks": [15.0] * 10,
            "Trade Number Ticks": [5.0] * 10,
        },
        index=idx,
    )
    out = build_quote_intensity_features(panel, windows=(5,))
    assert out.iloc[:4].isna().all().all()
    row = out.iloc[4]
    assert row["log1p_quote_ticks_sum_5m"] == pytest.approx(np.log1p(5.0 * 25.0))
    assert row["log_quote_to_trade_ratio_5m"] == pytest.approx(
        np.log1p(125.0) - np.log1p(25.0)
    )
    assert row["log_quote_range_5m"] == pytest.approx(np.log((100.3 - 99.9) / 100.1 + EPS))
    assert not np.isinf(out.to_numpy(dtype=np.float64)).any()


def test_flat_zero_window_inf_inputs_empty_frame_and_validation_errors() -> None:
    """Flat zero windows, +/-inf inputs, empty frames, and bad inputs behave cleanly."""
    idx = pd.date_range("2021-01-04 09:30", periods=20, freq="min", tz="America/New_York")
    flat = pd.DataFrame(
        {"ret_1m": np.zeros(20), "mid_ret_1m": np.zeros(20), "asset": "AAA"},
        index=idx,
    )
    out = build_volatility_decomposition(flat)
    # Zero total RV^2 -> signed_sv_ratio is NaN (never 0/0 inf); logs equal log(EPS).
    assert np.isnan(out["signed_sv_ratio_15m"].iloc[15])
    assert out["log_bv_15m"].iloc[15] == pytest.approx(np.log(EPS))
    assert out["log_rs_pos_15m"].iloc[15] == pytest.approx(np.log(EPS))
    assert out["log_jump_ratio_15m"].iloc[15] == pytest.approx(0.0)
    assert out["log_noise_ratio_15m"].iloc[15] == pytest.approx(0.0)

    # Idempotency of multi-asset wrapper.
    aug1, cols1 = add_volatility_decomposition_features(flat)
    aug2, cols2 = add_volatility_decomposition_features(aug1)
    assert cols1 == cols2
    pd.testing.assert_frame_equal(aug1, aug2)

    # Adversarial +/-inf inputs map cleanly to NaN, never +/-inf.
    adv = flat.copy()
    adv.iloc[5, adv.columns.get_loc("ret_1m")] = np.inf
    adv.iloc[6, adv.columns.get_loc("mid_ret_1m")] = -np.inf
    out_adv = build_volatility_decomposition(adv)
    assert not np.isinf(out_adv.to_numpy(dtype=np.float64)).any()

    # Empty DataFrame returns empty float64 schema.
    empty = flat.iloc[0:0]
    out_empty = build_volatility_decomposition(empty)
    assert len(out_empty) == 0
    assert list(out_empty.columns) == list(DEFAULT_DECOMP_COLUMNS)

    # Validation errors: naive tz, unsorted, duplicate timestamps, missing columns.
    naive = flat.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        build_volatility_decomposition(naive)
    with pytest.raises(ValueError, match="sorted"):
        build_volatility_decomposition(flat.iloc[::-1])
    with pytest.raises(ValueError, match="duplicate"):
        build_volatility_decomposition(pd.concat([flat.iloc[:1], flat.iloc[:1]]))
    with pytest.raises(KeyError, match="ret_1m"):
        build_volatility_decomposition(flat.drop(columns=["ret_1m"]))
    with pytest.raises(ValueError, match="positive"):
        build_volatility_decomposition(flat, eps=-1e-5)
    with pytest.raises(ValueError, match="at least 1"):
        build_volatility_decomposition(flat, min_session_returns=0)
    with pytest.raises(ValueError, match="min_periods_5d"):
        build_volatility_decomposition(flat, min_periods_5d=6)
    with pytest.raises(ValueError, match="min_periods_20d"):
        build_volatility_decomposition(flat, min_periods_20d=0)
    with pytest.raises(TypeError, match="min_periods_5d"):
        build_volatility_decomposition(flat, min_periods_5d=True)  # type: ignore[arg-type]
