"""Intraday volatility decomposition, quote-side volatility, and multi-day HAR features.

This module implements three literature-backed feature families that operate on
time-ordered single-asset or multi-asset feature panels while strictly obeying
the zero-lookahead invariant:

1. **Jump & semivariance decomposition** (``"jump_semivariance"``, 12 columns)
   Decomposes total realized volatility over ``w in {15, 30}`` minutes into:

   * **Realized semivariances** ``log_rs_pos_{w}m`` and ``log_rs_neg_{w}m``
     plus the bounded asymmetry ``signed_sv_ratio_{w}m in [-1, +1]``
     (Patton & Sheppard 2015, *REStat*, "Good Volatility, Bad Volatility"):
     downside minute-return variance is substantially more persistent than
     upside variance, even when the net window return is near zero.
   * **Realized bipower variation** ``log_bv_{w}m`` and truncated non-negative
     jump ratio ``log_jump_ratio_{w}m = max(log(RV + eps) - log(BV + eps), 0)``
     (Barndorff-Nielsen & Shephard 2004, *JFE*; Andersen, Bollerslev & Diebold
     2007, *REStat*, HAR-CJ): isolates persistent continuous diffusive
     volatility from rapidly mean-reverting discrete jumps.
   * **Realized quarticity (fourth-root level)** ``log_rq_{w}m`` on volatility
     scale ``log(((w / 3) * sum r^4)**0.25 + eps)`` (Bollerslev, Patton &
     Quaedvlieg 2016, *J. Econometrics*, HARQ): mechanically an L4
     **tail-weighted volatility level** dominated by the largest squared returns
     in the window (not a standalone estimation-error ratio; the BPQ 2016 HARQ
     attenuation weight uses the dimensionless contrast ``RQ^(1/2) / RV``,
     which lies in the joint span of ``log_rq`` and ``log_rv`` for linear/tree
     models).

2. **Quote-side volatility & microstructure-noise separation**
   (``"quote_volatility"``, 6 columns on ``dataset-v3``)
   Computes midpoint realized volatility ``log_mid_rv_{5,15,30}m`` from
   ``mid_ret_1m`` (free of bid-ask bounce; Roll 1984; Bandi & Russell 2008) and
   the trade-vs-midpoint microstructure noise ratio
   ``log_noise_ratio_{5,15,30}m = log(rv_{w}m + eps) - log(mid_rv_{w}m + eps)``.
   An optional helper :func:`build_quote_intensity_features` also extracts
   quote-update intensity, quote-to-trade ratio, and quote OHLC range from raw
   cleaned ``panels-v1`` frames when full quote bars are available.

3. **Multi-day HAR memory** (``"har_multiday"``, 4 columns)
   Completes the Corsi (2009) daily/weekly/monthly HAR cascade and the
   Engle & Sokalska (2012) daily component using strictly **prior** trading
   sessions (normalized to a 390-minute equivalent daily rate so short/gapped
   sessions do not bias daily RV downward): ``log_rv_prev_day``,
   ``log_rv_5d_mean``, ``log_rv_20d_mean``, and ``log_rv_day_vs_5d``. To avoid
   degenerate single-day "5-day" or "20-day" means (which would also force
   ``log_rv_day_vs_5d == 0`` on day 2), the multi-day rolling averages require
   strict majority coverage by default (``min_periods_5d=3`` of 5 prior
   sessions and ``min_periods_20d=10`` of 20 prior sessions). Once those
   initial session warmups pass, all four features carry zero intraday
   opening-minute warmup NaNs (and ``log_rv_prev_day`` is available from
   session 2 onward).

Exact linear combinations and unpenalized OLS
---------------------------------------------
Four columns listed in :data:`DECOMP_DIFFERENCE_FEATURES`
(``log_noise_ratio_{5,15,30}m`` and ``log_rv_day_vs_5d``) are exact linear
combinations of parent log columns on complete rows (``log_rv - log_mid_rv``
and ``log_rv_prev_day - log_rv_5d_mean``). Trees (XGBoost) and penalized models
(Ridge/Lasso) benefit from them directly, whereas unpenalized OLS is singular on
complete rows if both parents and differences are included. Pass
``include_differences=False`` (or select :data:`DECOMP_LINEAR_BASIS_COLUMNS`)
for unpenalized OLS.

No lookahead & gap semantics
----------------------------
Every intraday rolling statistic is computed within local ``America/New_York``
calendar sessions after reindexing each session onto the complete one-minute
grid between its first and last observed minute (matching
:func:`intraday_vol.features.intraday._reindex_sessions`, with an explicit
``America/New_York`` timezone conversion so non-ET inputs stay session-aligned),
so any interior missing minute poisons rolling windows straddling it to ``NaN``.
Multi-day HAR features shift strictly by one completed session (``.shift(1)``)
and never inspect any observation from the current session. No output ever
emits ``+/-inf``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from intraday_vol.targets.forward_rv import TARGET_EPS

#: Offset for ``log(x + eps)``, matching :data:`intraday_vol.targets.forward_rv.TARGET_EPS`.
EPS: float = TARGET_EPS

#: Regular-session length in minutes used to annualize partial/gapped sessions
#: onto a comparable daily RV scale.
SESSION_MINUTES: float = 390.0

#: Default minimum valid 1-minute returns required in a prior session to compute
#: its daily RV for multi-day HAR features.
DEFAULT_MIN_SESSION_RETURNS: int = 30

#: Default strict-majority minimum prior valid sessions for ``log_rv_5d_mean``
#: (3 of 5) and ``log_rv_20d_mean`` (10 of 20), preventing degenerate single-day
#: averages and artificial ``log_rv_day_vs_5d == 0`` on session 2.
DEFAULT_HAR_MIN_PERIODS_5D: int = 3
DEFAULT_HAR_MIN_PERIODS_20D: int = 10

#: Canonical windows for jump/semivariance decomposition (need >= 15 returns for
#: stable bipower variation and quarticity).
DECOMP_WINDOWS: tuple[int, ...] = (15, 30)

#: Canonical windows for midpoint volatility and noise ratios.
MID_RV_WINDOWS: tuple[int, ...] = (5, 15, 30)

#: Canonical windows for optional raw-panel quote-intensity features.
QUOTE_INTENSITY_WINDOWS: tuple[int, ...] = (5, 15, 30)

#: Output columns grouped by economic family (22 columns total on dataset-v3).
DECOMP_GROUPS: dict[str, tuple[str, ...]] = {
    "jump_semivariance": (
        "log_rs_pos_15m",
        "log_rs_neg_15m",
        "signed_sv_ratio_15m",
        "log_bv_15m",
        "log_jump_ratio_15m",
        "log_rq_15m",
        "log_rs_pos_30m",
        "log_rs_neg_30m",
        "signed_sv_ratio_30m",
        "log_bv_30m",
        "log_jump_ratio_30m",
        "log_rq_30m",
    ),
    "quote_volatility": (
        "log_mid_rv_5m",
        "log_mid_rv_15m",
        "log_mid_rv_30m",
        "log_noise_ratio_5m",
        "log_noise_ratio_15m",
        "log_noise_ratio_30m",
    ),
    "har_multiday": (
        "log_rv_prev_day",
        "log_rv_5d_mean",
        "log_rv_20d_mean",
        "log_rv_day_vs_5d",
    ),
}

#: All 22 canonical decomposition columns in group order.
DEFAULT_DECOMP_COLUMNS: tuple[str, ...] = tuple(
    name for names in DECOMP_GROUPS.values() for name in names
)

#: Four columns that are exact linear combinations of parent log columns on
#: complete rows. Pass ``include_differences=False`` for unpenalized OLS.
DECOMP_DIFFERENCE_FEATURES: tuple[str, ...] = (
    "log_noise_ratio_5m",
    "log_noise_ratio_15m",
    "log_noise_ratio_30m",
    "log_rv_day_vs_5d",
)

_DECOMP_DIFFERENCE_SET: frozenset[str] = frozenset(DECOMP_DIFFERENCE_FEATURES)

#: Full-rank 18-column basis for unpenalized OLS (omits :data:`DECOMP_DIFFERENCE_FEATURES`).
DECOMP_LINEAR_BASIS_COLUMNS: tuple[str, ...] = tuple(
    name for name in DEFAULT_DECOMP_COLUMNS if name not in _DECOMP_DIFFERENCE_SET
)

_GROUP_INPUTS: dict[str, tuple[str, ...]] = {
    "jump_semivariance": ("ret_1m",),
    "quote_volatility": ("mid_ret_1m", "ret_1m"),
    "har_multiday": ("ret_1m",),
}

TRADING_TIMEZONE = "America/New_York"


def resolve_decomp_columns(
    *,
    groups: Sequence[str] | None = None,
    include_differences: bool = True,
) -> tuple[str, ...]:
    """Resolve requested decomposition groups into ordered output column names.

    Args:
        groups: Subset of ``DECOMP_GROUPS`` keys, or ``None`` for all 3 groups.
        include_differences: When ``False``, omit
            :data:`DECOMP_DIFFERENCE_FEATURES` for unpenalized OLS.

    Returns:
        Tuple of output column names in deterministic group order.

    Raises:
        TypeError: If ``groups`` is a bare string/bytes or ``include_differences``
            is not a bool.
        ValueError: If any group name is unknown or duplicated.
    """
    if not isinstance(include_differences, bool):
        raise TypeError("include_differences must be a bool")
    if groups is None:
        selected_groups = tuple(DECOMP_GROUPS)
    else:
        if isinstance(groups, (str, bytes)):
            raise TypeError("groups must be a sequence of group names, not a string")
        selected_groups = tuple(groups)
        for idx, name in enumerate(selected_groups):
            if not isinstance(name, str) or not name:
                raise TypeError(f"groups entry {idx} must be a non-empty string")
        unknown = [name for name in selected_groups if name not in DECOMP_GROUPS]
        if unknown:
            raise ValueError(
                f"unknown decomposition group(s) {unknown}; known groups are "
                f"{list(DECOMP_GROUPS)}"
            )
        if len(set(selected_groups)) != len(selected_groups):
            raise ValueError("groups must not contain duplicate names")

    resolved = tuple(
        col for group in selected_groups for col in DECOMP_GROUPS[group]
    )
    if not include_differences:
        return tuple(col for col in resolved if col not in _DECOMP_DIFFERENCE_SET)
    return resolved


def _validate_positive_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a positive finite real number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite real number")
    return number


def _validate_single_asset_panel(panel: pd.DataFrame, required: Sequence[str]) -> None:
    if not isinstance(panel, pd.DataFrame):
        raise TypeError("panel must be a pandas DataFrame")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError("panel index must be a pandas DatetimeIndex")
    if panel.index.tz is None:
        raise ValueError("panel index must be timezone-aware")
    if not panel.index.is_monotonic_increasing:
        raise ValueError("panel index must be sorted in increasing order")
    if panel.index.has_duplicates:
        raise ValueError("panel index must not contain duplicate timestamps")
    missing = [col for col in required if col not in panel.columns]
    if missing:
        raise KeyError(f"panel is missing required column(s): {missing}")
    for col in required:
        if not isinstance(panel[col], pd.Series):
            raise ValueError(f"panel has duplicate column labels for {col!r}")


def _et_dates(index: pd.DatetimeIndex) -> np.ndarray:
    """Return local America/New_York calendar dates for a tz-aware index."""
    return index.tz_convert(TRADING_TIMEZONE).date


def _reindex_sessions(panel: pd.DataFrame) -> pd.DataFrame:
    """Reindex each ET session onto a complete 1-minute grid (gaps become NaN)."""
    if panel.empty:
        return panel.copy()
    dates = _et_dates(panel.index)
    sessions = []
    for _, session in panel.groupby(dates, sort=False):
        grid = pd.date_range(session.index[0], session.index[-1], freq="min")
        sessions.append(session.reindex(grid))
    gridded = pd.concat(sessions)
    gridded.index.name = panel.index.name
    return gridded


def _session_rolling_sum(
    series: pd.Series, dates: np.ndarray, window: int
) -> pd.Series:
    """Backward within-session rolling sum requiring all ``window`` finite inputs."""
    return series.groupby(dates, sort=False).transform(
        lambda group: group.rolling(window, min_periods=window).sum()
    )


def _session_rolling_max(
    series: pd.Series, dates: np.ndarray, window: int
) -> pd.Series:
    return series.groupby(dates, sort=False).transform(
        lambda group: group.rolling(window, min_periods=window).max()
    )


def _session_rolling_min(
    series: pd.Series, dates: np.ndarray, window: int
) -> pd.Series:
    return series.groupby(dates, sort=False).transform(
        lambda group: group.rolling(window, min_periods=window).min()
    )


def _sanitize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, np.nan)


def _log_nonnegative(values: np.ndarray, eps: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(arr) & (arr >= 0.0)
    safe = np.where(valid, arr, 0.0)
    return _sanitize(np.where(valid, np.log(safe + eps), np.nan))


def _finite_float_series(frame: pd.DataFrame, col: str) -> pd.Series:
    values = frame[col]
    if pd.api.types.is_complex_dtype(values.dtype):
        raise TypeError(f"column {col!r} must be real numeric")
    arr = values.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return pd.Series(arr, index=frame.index, dtype=np.float64)


def build_volatility_decomposition(
    panel: pd.DataFrame,
    *,
    groups: Sequence[str] | None = None,
    include_differences: bool = True,
    eps: float = EPS,
    min_session_returns: int = DEFAULT_MIN_SESSION_RETURNS,
    min_periods_5d: int = DEFAULT_HAR_MIN_PERIODS_5D,
    min_periods_20d: int = DEFAULT_HAR_MIN_PERIODS_20D,
) -> pd.DataFrame:
    """Build volatility decomposition features for one asset's time-ordered frame.

    Args:
        panel: Single-asset DataFrame indexed by sorted, unique, tz-aware
            timestamps. Must contain ``ret_1m`` (and ``mid_ret_1m`` when
            ``"quote_volatility"`` is selected). If ``rv_{5,15,30}m`` are
            present they are used directly for ``log_noise_ratio_*`` so values
            match :mod:`intraday_vol.modeling.transforms` to machine precision;
            otherwise backward ``rv`` is computed from ``ret_1m``.
        groups: Subset of ``DECOMP_GROUPS`` keys, or ``None`` for all 3 groups.
        include_differences: When ``False``, omit
            :data:`DECOMP_DIFFERENCE_FEATURES` (for unpenalized OLS).
        eps: Positive finite log offset (default :data:`EPS` = ``1e-5``).
        min_session_returns: Minimum valid 1-minute returns in a prior session
            to compute its daily RV for ``har_multiday`` features (default 30).
        min_periods_5d: Minimum valid prior sessions inside the 5-day trailing
            window for ``log_rv_5d_mean`` (default 3, majority of 5).
        min_periods_20d: Minimum valid prior sessions inside the 20-day trailing
            window for ``log_rv_20d_mean`` (default 10, majority of 20).

    Returns:
        DataFrame indexed identically to ``panel`` with the selected float64
        columns. Never mutates ``panel`` and never emits ``+/-inf``.
    """
    eps_val = _validate_positive_finite("eps", eps)
    if isinstance(min_session_returns, bool) or not isinstance(
        min_session_returns, (int, np.integer)
    ):
        raise TypeError("min_session_returns must be a positive integer")
    min_ret = int(min_session_returns)
    if min_ret < 1:
        raise ValueError("min_session_returns must be at least 1")
    for param_name, param_val, upper in (
        ("min_periods_5d", min_periods_5d, 5),
        ("min_periods_20d", min_periods_20d, 20),
    ):
        if isinstance(param_val, bool) or not isinstance(param_val, (int, np.integer)):
            raise TypeError(f"{param_name} must be an integer between 1 and {upper}")
        if int(param_val) < 1 or int(param_val) > upper:
            raise ValueError(f"{param_name} must be between 1 and {upper}")
    mp_5d = int(min_periods_5d)
    mp_20d = int(min_periods_20d)

    selected = resolve_decomp_columns(
        groups=groups, include_differences=include_differences
    )
    selected_set = set(selected)
    active_groups = [
        group
        for group, cols in DECOMP_GROUPS.items()
        if any(col in selected_set for col in cols)
    ]

    required: list[str] = []
    for group in active_groups:
        for col in _GROUP_INPUTS[group]:
            if col not in required:
                required.append(col)
    _validate_single_asset_panel(panel, required)

    if panel.empty or not selected:
        return pd.DataFrame(index=panel.index, columns=list(selected), dtype=np.float64)

    # Keep only columns we need before per-session reindexing to minimize memory.
    keep_cols = list(required)
    for w in MID_RV_WINDOWS:
        rv_col = f"rv_{w}m"
        if rv_col in panel.columns and rv_col not in keep_cols:
            keep_cols.append(rv_col)
    grid = _reindex_sessions(panel[keep_cols])
    grid_dates = _et_dates(grid.index)

    ret_1m = _finite_float_series(grid, "ret_1m")
    ret_sq = ret_1m * ret_1m

    computed: dict[str, pd.Series] = {}

    # 1. Jump & semivariance decomposition (Patton-Sheppard 2015, BNS 2004, ABD 2007, BPQ 2016)
    if "jump_semivariance" in active_groups:
        ret_arr = ret_1m.to_numpy(dtype=np.float64)
        finite_ret = np.isfinite(ret_arr)
        pos_sq = pd.Series(
            np.where(finite_ret, np.where(ret_arr > 0.0, ret_arr * ret_arr, 0.0), np.nan),
            index=grid.index,
            dtype=np.float64,
        )
        neg_sq = pd.Series(
            np.where(finite_ret, np.where(ret_arr < 0.0, ret_arr * ret_arr, 0.0), np.nan),
            index=grid.index,
            dtype=np.float64,
        )
        abs_ret = ret_1m.abs()
        prev_abs_ret = abs_ret.groupby(grid_dates, sort=False).shift(1)
        adj_prod = abs_ret * prev_abs_ret
        ret_fourth = ret_sq * ret_sq

        for w in DECOMP_WINDOWS:
            rv_sq_w = _session_rolling_sum(ret_sq, grid_dates, w).to_numpy(dtype=np.float64)
            rv_w = np.sqrt(np.where(np.isfinite(rv_sq_w) & (rv_sq_w >= 0.0), rv_sq_w, np.nan))
            log_rv_w = _log_nonnegative(rv_w, eps_val)

            rs_pos_sq = _session_rolling_sum(pos_sq, grid_dates, w).to_numpy(dtype=np.float64)
            rs_neg_sq = _session_rolling_sum(neg_sq, grid_dates, w).to_numpy(dtype=np.float64)
            rs_pos = np.sqrt(np.where(np.isfinite(rs_pos_sq) & (rs_pos_sq >= 0.0), rs_pos_sq, np.nan))
            rs_neg = np.sqrt(np.where(np.isfinite(rs_neg_sq) & (rs_neg_sq >= 0.0), rs_neg_sq, np.nan))

            computed[f"log_rs_pos_{w}m"] = pd.Series(
                _log_nonnegative(rs_pos, eps_val), index=grid.index
            )
            computed[f"log_rs_neg_{w}m"] = pd.Series(
                _log_nonnegative(rs_neg, eps_val), index=grid.index
            )

            denom = rs_pos_sq + rs_neg_sq
            valid_ratio = np.isfinite(rs_pos_sq) & np.isfinite(rs_neg_sq) & (denom > 0.0)
            signed_ratio = np.full(len(grid), np.nan, dtype=np.float64)
            np.divide(rs_pos_sq - rs_neg_sq, denom, out=signed_ratio, where=valid_ratio)
            computed[f"signed_sv_ratio_{w}m"] = pd.Series(
                _sanitize(signed_ratio), index=grid.index
            )

            # Bipower variation over the w - 1 adjacent pairs inside the w-minute window.
            bv_sum = _session_rolling_sum(adj_prod, grid_dates, w - 1).to_numpy(dtype=np.float64)
            bv_var = (np.pi / 2.0) * (w / float(w - 1)) * bv_sum
            bv_vol = np.sqrt(np.where(np.isfinite(bv_var) & (bv_var >= 0.0), bv_var, np.nan))
            log_bv_w = _log_nonnegative(bv_vol, eps_val)
            computed[f"log_bv_{w}m"] = pd.Series(log_bv_w, index=grid.index)

            # Non-negative truncated log jump ratio: max(log(RV+eps) - log(BV+eps), 0).
            valid_jump = np.isfinite(log_rv_w) & np.isfinite(log_bv_w)
            jump_ratio = np.where(
                valid_jump,
                np.maximum(np.where(valid_jump, log_rv_w - log_bv_w, 0.0), 0.0),
                np.nan,
            )
            computed[f"log_jump_ratio_{w}m"] = pd.Series(
                _sanitize(jump_ratio), index=grid.index
            )

            # Realized quarticity on volatility scale: ((w / 3) * sum r^4)^(1/4).
            fourth_sum = _session_rolling_sum(ret_fourth, grid_dates, w).to_numpy(dtype=np.float64)
            rq_inner = (float(w) / 3.0) * fourth_sum
            rq_vol = np.power(
                np.where(np.isfinite(rq_inner) & (rq_inner >= 0.0), rq_inner, np.nan),
                0.25,
            )
            computed[f"log_rq_{w}m"] = pd.Series(
                _log_nonnegative(rq_vol, eps_val), index=grid.index
            )

    # 2. Quote-side midpoint volatility & microstructure noise separation
    if "quote_volatility" in active_groups:
        mid_ret = _finite_float_series(grid, "mid_ret_1m")
        mid_sq = mid_ret * mid_ret
        for w in MID_RV_WINDOWS:
            mid_rv_sq = _session_rolling_sum(mid_sq, grid_dates, w).to_numpy(dtype=np.float64)
            mid_rv = np.sqrt(
                np.where(np.isfinite(mid_rv_sq) & (mid_rv_sq >= 0.0), mid_rv_sq, np.nan)
            )
            log_mid_rv = _log_nonnegative(mid_rv, eps_val)
            computed[f"log_mid_rv_{w}m"] = pd.Series(log_mid_rv, index=grid.index)

            noise_col = f"log_noise_ratio_{w}m"
            if noise_col in selected_set:
                rv_col = f"rv_{w}m"
                if rv_col in grid.columns:
                    rv_vals = _finite_float_series(grid, rv_col).to_numpy(dtype=np.float64)
                else:
                    rv_sq_w = _session_rolling_sum(ret_sq, grid_dates, w).to_numpy(
                        dtype=np.float64
                    )
                    rv_vals = np.sqrt(
                        np.where(np.isfinite(rv_sq_w) & (rv_sq_w >= 0.0), rv_sq_w, np.nan)
                    )
                log_rv = _log_nonnegative(rv_vals, eps_val)
                valid_noise = np.isfinite(log_rv) & np.isfinite(log_mid_rv)
                noise_ratio = np.where(
                    valid_noise,
                    np.where(valid_noise, log_rv - log_mid_rv, 0.0),
                    np.nan,
                )
                computed[noise_col] = pd.Series(_sanitize(noise_ratio), index=grid.index)

    # 3. Multi-day HAR memory (strictly prior completed calendar sessions)
    if "har_multiday" in active_groups:
        # Compute per-session daily RV on the original panel index (no need for grid NaNs).
        panel_dates = _et_dates(panel.index)
        panel_ret = _finite_float_series(panel, "ret_1m")
        panel_ret_sq = panel_ret * panel_ret
        session_frame = pd.DataFrame(
            {"date": panel_dates, "ret_sq": panel_ret_sq.to_numpy(dtype=np.float64)}
        )
        grouped = session_frame.groupby("date", sort=True)["ret_sq"]
        counts = grouped.count()
        sums = grouped.sum(min_count=1)
        # Scale to a 390-minute equivalent session so partial/gapped sessions stay comparable.
        counts_arr = counts.to_numpy(dtype=np.float64)
        sums_arr = sums.to_numpy(dtype=np.float64)
        valid_day = (counts_arr >= min_ret) & np.isfinite(sums_arr) & (sums_arr >= 0.0)
        safe_counts = np.where(valid_day, counts_arr, 1.0)
        safe_sums = np.where(valid_day, sums_arr, 0.0)
        scaled_var = np.where(
            valid_day, (SESSION_MINUTES / safe_counts) * safe_sums, np.nan
        )
        daily_log_rv = pd.Series(
            _log_nonnegative(np.sqrt(scaled_var), eps_val),
            index=counts.index,
            dtype=np.float64,
        )
        # Strictly shift by 1 completed session: day d only ever sees sessions < d.
        prev_day = daily_log_rv.shift(1)
        mean_5d = prev_day.rolling(5, min_periods=mp_5d).mean()
        mean_20d = prev_day.rolling(20, min_periods=mp_20d).mean()
        day_vs_5d = prev_day - mean_5d

        date_index = pd.Index(panel_dates)
        har_map = {
            "log_rv_prev_day": prev_day.reindex(date_index).to_numpy(dtype=np.float64),
            "log_rv_5d_mean": mean_5d.reindex(date_index).to_numpy(dtype=np.float64),
            "log_rv_20d_mean": mean_20d.reindex(date_index).to_numpy(dtype=np.float64),
            "log_rv_day_vs_5d": day_vs_5d.reindex(date_index).to_numpy(dtype=np.float64),
        }
        for col, arr in har_map.items():
            if col in selected_set:
                computed[col] = pd.Series(_sanitize(arr), index=panel.index)

    out_data: dict[str, np.ndarray] = {}
    for col in selected:
        series = computed[col]
        if not series.index.equals(panel.index):
            series = series.reindex(panel.index)
        out_data[col] = series.to_numpy(dtype=np.float64)
    return pd.DataFrame(out_data, index=panel.index)


def add_volatility_decomposition_features(
    frame: pd.DataFrame,
    *,
    asset_col: str = "asset",
    timestamp_col: str = "timestamp",
    groups: Sequence[str] | None = None,
    include_differences: bool = True,
    eps: float = EPS,
    min_session_returns: int = DEFAULT_MIN_SESSION_RETURNS,
    min_periods_5d: int = DEFAULT_HAR_MIN_PERIODS_5D,
    min_periods_20d: int = DEFAULT_HAR_MIN_PERIODS_20D,
) -> tuple[pd.DataFrame, list[str]]:
    """Append volatility decomposition features to a multi-asset ``dataset-v3`` frame.

    Supports both the ``load_dataset()`` layout (tz-aware ``DatetimeIndex`` +
    ``asset`` column) and the flat parquet layout (``timestamp`` + ``asset``
    columns). Each asset is processed independently in chronological order, and
    output rows are restored to the exact row order and index of ``frame``.
    The input ``frame`` is never mutated.

    Args:
        frame: Multi-asset (or single-asset) feature DataFrame.
        asset_col: Column naming the asset ticker (default ``"asset"``).
        timestamp_col: Timestamp column name used when ``frame.index`` is not
            already a tz-aware ``DatetimeIndex``.
        groups: Subset of ``DECOMP_GROUPS`` keys, or ``None`` for all 3 groups.
        include_differences: When ``False``, omit
            :data:`DECOMP_DIFFERENCE_FEATURES` (for unpenalized OLS).
        eps: Positive finite log offset (default :data:`EPS`).
        min_session_returns: Minimum valid returns per prior session for
            ``har_multiday`` features (default 30).
        min_periods_5d: Minimum valid prior sessions inside the 5-day trailing
            window for ``log_rv_5d_mean`` (default 3, majority of 5).
        min_periods_20d: Minimum valid prior sessions inside the 20-day trailing
            window for ``log_rv_20d_mean`` (default 10, majority of 20).

    Returns:
        ``(augmented_copy, added_column_names)``.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if asset_col not in frame.columns:
        raise KeyError(f"frame is missing asset column {asset_col!r}")
    if frame[asset_col].isna().any():
        raise ValueError(f"asset column {asset_col!r} must not contain missing values")

    selected = resolve_decomp_columns(
        groups=groups, include_differences=include_differences
    )
    if isinstance(frame.index, pd.DatetimeIndex):
        if frame.index.tz is None:
            raise ValueError("frame DatetimeIndex must be timezone-aware")
        ts_index = frame.index
    else:
        if timestamp_col not in frame.columns:
            raise KeyError(
                f"frame must have a tz-aware DatetimeIndex or a {timestamp_col!r} column"
            )
        ts_series = pd.to_datetime(frame[timestamp_col])
        if ts_series.dt.tz is None:
            raise ValueError(f"timestamp column {timestamp_col!r} must be timezone-aware")
        ts_index = pd.DatetimeIndex(ts_series)

    if frame.empty or not selected:
        augmented = frame.copy()
        empty_added = pd.DataFrame(
            {col: np.empty(len(frame), dtype=np.float64) for col in selected},
            index=frame.index,
        )
        new_only = [col for col in selected if col not in augmented.columns]
        for col in selected:
            if col in augmented.columns:
                augmented[col] = empty_added[col]
        if new_only:
            augmented = pd.concat([augmented, empty_added[new_only]], axis=1)
        return augmented, list(selected)

    result_matrix = np.full((len(frame), len(selected)), np.nan, dtype=np.float64)
    assets = frame[asset_col].astype(str).to_numpy()
    unique_assets = sorted(set(assets.tolist()))

    # Keep only needed input columns for each asset slice.
    needed_inputs = {"ret_1m", "mid_ret_1m", "rv_5m", "rv_15m", "rv_30m"} & set(
        frame.columns
    )
    input_cols = sorted(needed_inputs)

    for asset in unique_assets:
        positions = np.flatnonzero(assets == asset)
        asset_ts = ts_index[positions]
        order = np.argsort(asset_ts.asi8, kind="mergesort")
        ordered_pos = positions[order]
        sub = frame.iloc[ordered_pos][input_cols].copy()
        sub.index = asset_ts[order]
        built = build_volatility_decomposition(
            sub,
            groups=groups,
            include_differences=include_differences,
            eps=eps,
            min_session_returns=min_session_returns,
            min_periods_5d=min_periods_5d,
            min_periods_20d=min_periods_20d,
        )
        result_matrix[ordered_pos, :] = built[list(selected)].to_numpy(dtype=np.float64)

    augmented = frame.copy()
    overwritten = [col for col in selected if col in augmented.columns]
    new_only = [col for col in selected if col not in augmented.columns]
    col_pos = {col: idx for idx, col in enumerate(selected)}
    for col in overwritten:
        augmented[col] = result_matrix[:, col_pos[col]]
    if new_only:
        added = pd.DataFrame(
            {col: result_matrix[:, col_pos[col]] for col in new_only},
            index=frame.index,
        )
        augmented = pd.concat([augmented, added], axis=1)
    return augmented, list(selected)


def build_quote_intensity_features(
    panel: pd.DataFrame,
    *,
    windows: tuple[int, ...] = QUOTE_INTENSITY_WINDOWS,
    eps: float = EPS,
    bid_close_col: str = "Bid Close",
    ask_close_col: str = "Ask Close",
    bid_low_col: str = "Bid Low",
    ask_high_col: str = "Ask High",
    bid_ticks_col: str = "Bid Number Ticks",
    ask_ticks_col: str = "Ask Number Ticks",
    trade_ticks_col: str = "Trade Number Ticks",
) -> pd.DataFrame:
    """Build optional quote-intensity & quote-range features from raw ``panels-v1``.

    Uses raw quote OHLC and tick-count fields not stored in ``dataset-v3``:

    * ``log1p_quote_ticks_sum_{w}m``: ``log1p(sum_w (bid_ticks + ask_ticks))``
      — total quote-update intensity (market-maker repricing rate).
    * ``log_quote_to_trade_ratio_{w}m``:
      ``log1p(sum_w quote_ticks) - log1p(sum_w trade_ticks)`` — quote-to-trade
      intensity contrast (Hasbrouck & Saar 2013).
    * ``log_quote_range_{w}m``:
      ``log((max_w Ask High - min_w Bid Low) / Mid + eps)`` — quote-book
      high-low range normalized by contemporaneous midpoint.

    Strictly backward-looking within each ``America/New_York`` session after
    reindexing onto a complete one-minute grid so gaps poison windows to NaN.
    """
    eps_val = _validate_positive_finite("eps", eps)
    window_list = tuple(int(w) for w in windows)
    if not window_list or any(w < 1 for w in window_list):
        raise ValueError("windows must be a non-empty sequence of positive integers")

    required = (
        bid_close_col,
        ask_close_col,
        bid_low_col,
        ask_high_col,
        bid_ticks_col,
        ask_ticks_col,
        trade_ticks_col,
    )
    _validate_single_asset_panel(panel, required)

    out_cols: list[str] = []
    for w in window_list:
        out_cols.extend(
            [
                f"log1p_quote_ticks_sum_{w}m",
                f"log_quote_to_trade_ratio_{w}m",
                f"log_quote_range_{w}m",
            ]
        )
    if panel.empty:
        return pd.DataFrame(index=panel.index, columns=out_cols, dtype=np.float64)

    grid = _reindex_sessions(panel[list(required)])
    grid_dates = _et_dates(grid.index)

    bid_close = _finite_float_series(grid, bid_close_col)
    ask_close = _finite_float_series(grid, ask_close_col)
    bid_low = _finite_float_series(grid, bid_low_col)
    ask_high = _finite_float_series(grid, ask_high_col)
    bid_ticks = _finite_float_series(grid, bid_ticks_col)
    ask_ticks = _finite_float_series(grid, ask_ticks_col)
    trade_ticks = _finite_float_series(grid, trade_ticks_col)

    quote_ticks = bid_ticks + ask_ticks
    mid = (ask_close + bid_close) / 2.0
    mid_arr = mid.to_numpy(dtype=np.float64)

    computed: dict[str, pd.Series] = {}
    for w in window_list:
        q_sum = _session_rolling_sum(quote_ticks, grid_dates, w).to_numpy(dtype=np.float64)
        t_sum = _session_rolling_sum(trade_ticks, grid_dates, w).to_numpy(dtype=np.float64)
        valid_q = np.isfinite(q_sum) & (q_sum >= 0.0)
        valid_t = np.isfinite(t_sum) & (t_sum >= 0.0)
        log_q = np.where(valid_q, np.log1p(np.where(valid_q, q_sum, 0.0)), np.nan)
        log_t = np.where(valid_t, np.log1p(np.where(valid_t, t_sum, 0.0)), np.nan)
        computed[f"log1p_quote_ticks_sum_{w}m"] = pd.Series(
            _sanitize(log_q), index=grid.index
        )
        computed[f"log_quote_to_trade_ratio_{w}m"] = pd.Series(
            _sanitize(np.where(valid_q & valid_t, log_q - log_t, np.nan)),
            index=grid.index,
        )

        high_w = _session_rolling_max(ask_high, grid_dates, w).to_numpy(dtype=np.float64)
        low_w = _session_rolling_min(bid_low, grid_dates, w).to_numpy(dtype=np.float64)
        valid_r = (
            np.isfinite(high_w)
            & np.isfinite(low_w)
            & np.isfinite(mid_arr)
            & (mid_arr > 0.0)
            & (high_w >= low_w)
        )
        rel_range = np.full(len(grid), np.nan, dtype=np.float64)
        np.divide(high_w - low_w, mid_arr, out=rel_range, where=valid_r)
        computed[f"log_quote_range_{w}m"] = pd.Series(
            _log_nonnegative(rel_range, eps_val), index=grid.index
        )

    out_data = {
        col: computed[col].reindex(panel.index).to_numpy(dtype=np.float64)
        for col in out_cols
    }
    return pd.DataFrame(out_data, index=panel.index)
