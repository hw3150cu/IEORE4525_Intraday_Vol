"""Single-asset intraday predictor features for assignment sections 4.1-4.3.

Every feature at minute ``t`` uses only observations at or before ``t``.  Rolling
statistics are grouped by calendar session, so a window at the start of a day
never reaches into the previous day and stays NaN until it has filled inside
the current session.

Before computing, each session is reindexed onto the complete one-minute grid
between its own first and last observed minute.  Inserted minutes are left as
NaN (values are never filled), which makes any window straddling a missing
minute NaN.  This reindex is a safety net: once upstream cleaning delivers
complete session grids it becomes a no-op.

The returned frame has exactly the input panel's index.  Minutes inserted by
the per-session reindex are therefore not output rows; features at observed
minutes already account for those inserted minutes as NaNs.

Quote-activity imbalances are aggregated from activity sums, not from the mean
of per-minute ratios.  Upstream cleaning zero-fills quote activity, so a minute
without a quote update has ``bid_volume = ask_volume = 0`` and its per-minute
imbalance is the undefined ratio 0/0.  Averaging those ratios would make every
window that contains a quote-less minute NaN (98.9% of 30-minute windows for
TGP and 93.3% for USX on real panels).  Instead each windowed imbalance is
``(sum_w bid - sum_w ask) / (sum_w bid + sum_w ask)``: a quote-less minute then
contributes zero activity, the statistic is activity-weighted (the more
informative version of the imbalance), and it is NaN only when the entire
window carries no quote activity.  Gaps in the minute grid are still NaN
inputs, so a window that straddles a missing minute remains NaN.

The extended Type-3 block adds one session-level gap and four rolling
statistics.  ``overnight_gap_ret`` is the log return from the prior session's
last trade close to the current session's first trade open; both prices are
known when the session opens, so repeating the value on every row of the
session is causal, and the first session in the panel has no prior close and
stays NaN.  ``avg_trade_size_mean_{w}m`` is the window's summed trade volume
over its summed trade count: a sum-then-divide ratio, so a window without
trades is NaN rather than an undefined mean of per-minute ratios.
``ret1m_autocorr_{w}m``, ``rskew_{w}m``, ``rkurt_{w}m`` and
``spread_zscore_{w}m`` are backward rolling statistics that need at least
``max(5, w // 2)`` valid observations inside the window (the z-score needs the
full window for its standard deviation); a constant window has zero variance,
so the standardized statistics are NaN instead of infinite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RETURN_HORIZONS = (1, 5, 15, 30)
SPREAD_CHANGE_HORIZONS = (1, 5)
MID_RETURN_HORIZONS = (1, 5, 15)
ACTIVITY_NAMES = ("volume", "value", "ticks")
AUTOCORR_WINDOWS = (15, 30)
MOMENT_WINDOWS = (15, 30)
SPREAD_ZSCORE_WINDOWS = (15, 30)


def feature_columns(
    windows: tuple[int, ...] = (5, 15, 30),
    long_rv_windows: tuple[int, ...] = (60,),
) -> list[str]:
    """Return the ordered feature names produced for ``windows``.

    Args:
        windows: Rolling-window lengths in minutes.
        long_rv_windows: Additional long realized-volatility windows.

    Returns:
        Feature column names in output order.  ``vol_ratio_15_30`` is included
        only when both 15 and 30 are in ``windows``.
    """
    rv_output_windows = list(windows) + [
        window for window in long_rv_windows if window not in windows
    ]
    columns = [f"ret_{window}m" for window in RETURN_HORIZONS]
    columns += [f"rv_{window}m" for window in rv_output_windows]
    columns += ["rv_day_so_far"]
    columns += [f"rv_tod_ratio_{window}m" for window in windows]
    columns += [f"rv{window}m_lag1d" for window in windows]
    columns += [f"range_{window}m" for window in windows]
    for window in windows:
        columns += [
            f"dist_from_high_{window}m",
            f"dist_from_low_{window}m",
        ]
    columns += ["vol_ratio_5_15", "vol_ratio_5_30"]
    if 15 in windows and 30 in windows:
        columns += ["vol_ratio_15_30"]
    for window in windows:
        for name in ACTIVITY_NAMES:
            columns += [f"{name}_sum_{window}m", f"{name}_mean_{window}m"]
    columns += [f"volume_accel_{window}m" for window in windows]
    columns += ["volume_tod_ratio"]
    columns += ["spread"]
    columns += [f"spread_chg_{window}m" for window in SPREAD_CHANGE_HORIZONS]
    for window in windows:
        columns += [
            f"spread_mean_{window}m",
            f"spread_std_{window}m",
        ]
    columns += [f"mid_ret_{window}m" for window in MID_RETURN_HORIZONS]
    columns += ["qa_volume_imbalance", "qa_ticks_imbalance"]
    columns += [f"qa_volume_imbalance_mean_{window}m" for window in windows]
    columns += [f"qa_ticks_imbalance_mean_{window}m" for window in windows]
    columns += ["overnight_gap_ret"]
    columns += [f"avg_trade_size_mean_{window}m" for window in windows]
    columns += [f"ret1m_autocorr_{window}m" for window in AUTOCORR_WINDOWS]
    for window in MOMENT_WINDOWS:
        columns += [f"rskew_{window}m", f"rkurt_{window}m"]
    columns += [f"spread_zscore_{window}m" for window in SPREAD_ZSCORE_WINDOWS]
    return columns


FEATURE_COLUMNS = feature_columns()


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.where(denominator != 0)
    quotient = numerator / denominator
    return quotient.where(np.isfinite(quotient))


def _log_return(values: pd.Series, lag: int) -> pd.Series:
    shifted = values.groupby(values.index.date).shift(lag)
    ratio = _safe_divide(values, shifted)
    ratio = ratio.where(ratio > 0)
    return np.log(ratio)


def _rolling(
    values: pd.Series,
    window: int,
    method: str,
    min_periods: int | None = None,
) -> pd.Series:
    periods = window if min_periods is None else min_periods
    return values.groupby(values.index.date).transform(
        lambda group: getattr(group.rolling(window, min_periods=periods), method)()
    )


def _window_imbalance(
    bid: pd.Series,
    ask: pd.Series,
    window: int,
) -> pd.Series:
    """Return the window-sum bid-versus-ask activity imbalance.

    The imbalance is formed once per window from the summed bid and ask
    activity, ``(sum bid - sum ask) / (sum bid + sum ask)``, rather than by
    averaging per-minute ``(bid - ask) / (bid + ask)`` ratios.  A minute with
    no quote activity is then a zero contribution instead of an undefined 0/0
    ratio, and the result is NaN only when the whole window has zero quote
    activity.  Windows that straddle an inserted (missing) minute are NaN
    because the rolling sums require ``window`` non-missing inputs.
    """
    bid_sum = _rolling(bid, window, "sum")
    ask_sum = _rolling(ask, window, "sum")
    return _safe_divide(bid_sum - ask_sum, bid_sum + ask_sum)


def _overnight_gap(
    grid: pd.DataFrame,
    open_col: str,
    close_col: str,
) -> pd.Series:
    """Return the prior-session-close-to-open gap, constant within a session.

    The gap is ``log(first open of the session / last close of the previous
    session)``.  The current session's first trade open is observable when the
    session starts and the previous session's last trade close was observable
    before that, so using both prices on every minute of the session is causal;
    the value does not change inside a session and the first session in the
    panel has no prior close, so it stays NaN.  A non-positive price is also
    NaN because the log return is undefined there.
    """
    dates = grid.index.date
    grouped = grid.groupby(dates, sort=True)
    # Positional first/last keep a missing boundary price missing; the
    # NaN-skipping first()/last() would silently reach into the session.
    first_open = grouped[open_col].agg(lambda values: values.iloc[0])
    last_close = grouped[close_col].agg(lambda values: values.iloc[-1])
    prior_close = last_close.shift(1)
    ratio = _safe_divide(first_open, prior_close)
    ratio = ratio.where(ratio > 0)
    gap = np.log(ratio)
    return pd.Series(gap.reindex(pd.Index(dates)).to_numpy(), index=grid.index)


def _rolling_lag1_autocorrelation(
    returns: pd.Series,
    window: int,
    min_pairs: int,
) -> pd.Series:
    """Rolling lag-1 Pearson autocorrelation of ``window`` one-minute returns.

    A window of ``window`` consecutive returns holds ``window - 1`` adjacent
    pairs.  Pairs are aligned on the later return, so the rolling window length
    is ``window - 1`` and the first minute of a session (which has no return)
    contributes no pair.  The result is NaN when fewer than ``min_pairs`` pairs
    are valid, or when either side has zero variance, because the correlation
    is then undefined.
    """
    previous = returns.groupby(returns.index.date).shift(1)
    valid = previous.notna() & returns.notna()
    x = previous.where(valid)
    y = returns.where(valid)
    count = _rolling(valid.astype(float), window - 1, "sum", min_pairs)
    sum_x = _rolling(x, window - 1, "sum", min_pairs)
    sum_y = _rolling(y, window - 1, "sum", min_pairs)
    sum_xx = _rolling(x * x, window - 1, "sum", min_pairs)
    sum_yy = _rolling(y * y, window - 1, "sum", min_pairs)
    sum_xy = _rolling(x * y, window - 1, "sum", min_pairs)
    covariance = count * sum_xy - sum_x * sum_y
    variance_product = (count * sum_xx - sum_x * sum_x) * (
        count * sum_yy - sum_y * sum_y
    )
    variance_product = variance_product.where(variance_product > 0)
    return _safe_divide(covariance, np.sqrt(variance_product))


def _rolling_standardized_moments(
    returns: pd.Series,
    window: int,
    min_periods: int,
) -> tuple[pd.Series, pd.Series]:
    """Rolling population skewness and excess kurtosis of one-minute returns.

    The statistics are the standardized third and fourth central moments over
    the window, ``m3 / m2**1.5`` and ``m4 / m2**2 - 3`` (population moments,
    not the small-sample corrected estimators).  A window with fewer than
    ``min_periods`` valid returns or with zero variance is NaN, because both
    statistics divide by a power of the variance.
    """
    count = _rolling(returns.notna().astype(float), window, "sum", min_periods)
    sum_1 = _rolling(returns, window, "sum", min_periods)
    sum_2 = _rolling(returns**2, window, "sum", min_periods)
    sum_3 = _rolling(returns**3, window, "sum", min_periods)
    sum_4 = _rolling(returns**4, window, "sum", min_periods)
    mean = sum_1 / count
    second = sum_2 / count
    third = sum_3 / count
    fourth = sum_4 / count
    variance = second - mean**2
    variance = variance.where(variance > 0)
    skewness = _safe_divide(
        third - 3.0 * mean * second + 2.0 * mean**3,
        variance**1.5,
    )
    kurtosis = (
        _safe_divide(
            fourth
            - 4.0 * mean * third
            + 6.0 * mean**2 * second
            - 3.0 * mean**4,
            variance**2,
        )
        - 3.0
    )
    return skewness, kurtosis


def _lag_one_session(values: pd.Series) -> pd.Series:
    """Return each value at the same minute of the previous panel session.

    The lookup is exact on (session, minute-of-day): a prior-day minute that is
    missing stays NaN, and the first session in the panel is all NaN.  This is
    not a positional shift, because sessions can have different row counts.
    """
    session_codes = pd.factorize(values.index.date, sort=True)[0]
    minute_of_day = values.index.hour * 60 + values.index.minute
    by_session_minute = pd.Series(
        values.to_numpy(dtype=float),
        index=pd.MultiIndex.from_arrays([session_codes, minute_of_day]),
    )
    previous_minute = pd.MultiIndex.from_arrays(
        [session_codes - 1, minute_of_day]
    )
    lagged = by_session_minute.reindex(previous_minute)
    lagged.index = values.index
    return lagged


def _cumulative_squared_return(squared_returns: pd.Series) -> pd.Series:
    """Cumulative squared return from the first valid value of a session.

    Leading missing values (the session's first minute has no return) stay
    NaN until the first valid return; after that, any missing value poisons the
    remainder of the session instead of being skipped.
    """
    started = squared_returns.notna().cummax()
    poisoned = (squared_returns.isna() & started).cummax()
    cumulative = squared_returns.fillna(0.0).cumsum()
    return cumulative.where(started & ~poisoned)


def _reindex_sessions(panel: pd.DataFrame) -> pd.DataFrame:
    sessions = []
    for _, session in panel.groupby(panel.index.date, sort=False):
        session = session.sort_index()
        grid = pd.date_range(session.index[0], session.index[-1], freq="min")
        sessions.append(session.reindex(grid))
    gridded = pd.concat(sessions)
    gridded.index.name = panel.index.name
    return gridded


def _validate_panel(panel: pd.DataFrame, columns: tuple[str, ...]) -> None:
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
    missing = [column for column in columns if column not in panel.columns]
    if missing:
        raise KeyError(f"panel is missing required columns: {missing}")


def build_intraday_features(
    panel: pd.DataFrame,
    windows: tuple[int, ...] = (5, 15, 30),
    long_rv_windows: tuple[int, ...] = (60,),
    price_col: str = "Trade Close",
    open_col: str = "Trade Open",
    high_col: str = "Trade High",
    low_col: str = "Trade Low",
    volume_col: str = "Trade Volume",
    value_col: str = "Trade Value",
    ticks_col: str = "Trade Number Ticks",
    bid_close_col: str = "Bid Close",
    ask_close_col: str = "Ask Close",
    bid_volume_col: str = "Bid Volume",
    ask_volume_col: str = "Ask Volume",
    bid_ticks_col: str = "Bid Number Ticks",
    ask_ticks_col: str = "Ask Number Ticks",
) -> pd.DataFrame:
    """Build the section 4.1-4.3 features for one asset's cleaned panel.

    The panel index must be a sorted, unique, timezone-aware minute index.
    Sessions are split by local calendar date, so no statistic crosses a date
    boundary and every rolling window is backward looking.  Missing minutes are
    inserted per session as NaN before computing, and the output is returned on
    the original panel index (inserted minutes are not output rows).

    ``qa_volume_imbalance_mean_{w}m`` and ``qa_ticks_imbalance_mean_{w}m`` are
    formed from the window's summed bid and ask activity, not from the mean of
    per-minute ratios, so quote minutes that upstream cleaning zero-filled
    contribute zero activity instead of poisoning the window with an undefined
    0/0 ratio.  They are NaN only when the whole window has zero quote
    activity, or when the window straddles a missing (inserted) minute.

    The optional Type-3 extensions are literature-backed refinements of the
    same idea.  Periodicity-normalized RV follows the multiplicative
    decomposition of Engle and Sokalska (2012) and the periodicity-filtered HAR
    of Dumitru, Hizmeri and Izzeldin (2025); same-time-yesterday RV follows the
    HAR cascade of Corsi (2009) and the matching-time intraday predictors of
    Zhang et al. (2024); ``rv_day_so_far`` is the intraday analogue of the HAR
    daily cascade.

    ``vol_ratio_15_30`` is emitted only when both 15 and 30 are in ``windows``.

    The extended block adds ``overnight_gap_ret`` (prior session close to the
    current session open, constant within the session and causal because both
    prices are known at the open), ``avg_trade_size_mean_{w}m`` (window-summed
    trade volume over window-summed trade count), and the backward rolling
    ``ret1m_autocorr_{w}m``, ``rskew_{w}m``, ``rkurt_{w}m`` and
    ``spread_zscore_{w}m`` statistics.

    Args:
        panel: Cleaned single-asset panel with the trade, bid and ask columns.
        windows: Rolling-window lengths in minutes.
        long_rv_windows: Additional long realized-volatility windows; the
            default adds ``rv_60m`` without changing ``windows``.
        price_col: Trade close column used for returns and price features.
        open_col: Trade open column used for the overnight gap.
        high_col: Trade high column used for ranges and distances.
        low_col: Trade low column used for ranges and distances.
        volume_col: Trade volume column.
        value_col: Trade dollar-value column.
        ticks_col: Trade tick-count column.
        bid_close_col: Bid close column.
        ask_close_col: Ask close column.
        bid_volume_col: Bid volume column.
        ask_volume_col: Ask volume column.
        bid_ticks_col: Bid tick-count column.
        ask_ticks_col: Ask tick-count column.

    Returns:
        DataFrame indexed exactly like ``panel`` with ``feature_columns``
        columns.  Zero denominators produce NaN, never infinity.
    """
    columns = (
        price_col,
        open_col,
        high_col,
        low_col,
        volume_col,
        value_col,
        ticks_col,
        bid_close_col,
        ask_close_col,
        bid_volume_col,
        ask_volume_col,
        bid_ticks_col,
        ask_ticks_col,
    )
    _validate_panel(panel, columns)

    window_list = tuple(int(window) for window in windows)
    if not window_list:
        raise ValueError("windows must contain at least one window")
    if any(window < 1 for window in window_list):
        raise ValueError("windows must be positive integers")
    long_rv_window_list = tuple(int(window) for window in long_rv_windows)
    if any(window < 1 for window in long_rv_window_list):
        raise ValueError("long_rv_windows must be positive integers")

    feature_names = feature_columns(window_list, long_rv_window_list)
    if panel.empty:
        return pd.DataFrame(index=panel.index, columns=feature_names, dtype=float)

    grid = _reindex_sessions(panel)
    features = pd.DataFrame(index=grid.index)

    price = grid[price_col].astype(float)
    high = grid[high_col].astype(float)
    low = grid[low_col].astype(float)
    volume = grid[volume_col].astype(float)
    value = grid[value_col].astype(float)
    ticks = grid[ticks_col].astype(float)
    bid_close = grid[bid_close_col].astype(float)
    ask_close = grid[ask_close_col].astype(float)
    bid_volume = grid[bid_volume_col].astype(float)
    ask_volume = grid[ask_volume_col].astype(float)
    bid_ticks = grid[bid_ticks_col].astype(float)
    ask_ticks = grid[ask_ticks_col].astype(float)

    for window in RETURN_HORIZONS:
        features[f"ret_{window}m"] = _log_return(price, window)

    one_minute_return = _log_return(price, 1)
    rv_output_windows = list(window_list) + [
        window for window in long_rv_window_list if window not in window_list
    ]
    rv_windows = sorted(set(window_list) | set(long_rv_window_list) | {5, 15, 30})
    realized_volatility = {
        window: np.sqrt(_rolling(one_minute_return**2, window, "sum"))
        for window in rv_windows
    }
    for window in rv_output_windows:
        features[f"rv_{window}m"] = realized_volatility[window]

    # HAR daily-cascade analogue: cumulative realized variance from the open.
    # Leading missing values stay NaN until the first valid return; a later
    # missing return poisons the rest of the session rather than being skipped.
    squared_returns = one_minute_return**2
    cumulative_variance = squared_returns.groupby(
        squared_returns.index.date
    ).transform(_cumulative_squared_return)
    features["rv_day_so_far"] = np.sqrt(cumulative_variance)

    minute_of_day = grid.index.hour * 60 + grid.index.minute
    for window in window_list:
        rv = realized_volatility[window]
        # Periodicity-normalized RV: expanding mean over prior days only, at
        # the same minute of day (Engle-Sokalska 2012; Dumitru et al. 2025).
        prior_day_mean = rv.groupby(minute_of_day).transform(
            lambda group: group.expanding().mean().shift(1)
        )
        features[f"rv_tod_ratio_{window}m"] = _safe_divide(rv, prior_day_mean)
        # Same-time-yesterday RV via an exact (date, minute-of-day) lookup.
        features[f"rv{window}m_lag1d"] = _lag_one_session(rv)

    for window in window_list:
        rolling_high = _rolling(high, window, "max")
        rolling_low = _rolling(low, window, "min")
        features[f"range_{window}m"] = _safe_divide(rolling_high - rolling_low, price)
        features[f"dist_from_high_{window}m"] = _safe_divide(
            price - rolling_high, rolling_high
        )
        features[f"dist_from_low_{window}m"] = _safe_divide(
            price - rolling_low, rolling_low
        )

    features["vol_ratio_5_15"] = _safe_divide(
        realized_volatility[5], realized_volatility[15]
    )
    features["vol_ratio_5_30"] = _safe_divide(
        realized_volatility[5], realized_volatility[30]
    )
    if 15 in window_list and 30 in window_list:
        features["vol_ratio_15_30"] = _safe_divide(
            realized_volatility[15], realized_volatility[30]
        )

    activity_series = {
        "volume": volume,
        "value": value,
        "ticks": ticks,
    }
    for window in window_list:
        for name in ACTIVITY_NAMES:
            series = activity_series[name]
            features[f"{name}_sum_{window}m"] = _rolling(series, window, "sum")
            features[f"{name}_mean_{window}m"] = _rolling(series, window, "mean")

    for window in window_list:
        short_window = max(1, window // 2)
        features[f"volume_accel_{window}m"] = (
            _safe_divide(
                _rolling(volume, short_window, "mean"),
                _rolling(volume, window, "mean"),
            )
            - 1.0
        )

    prior_day_mean = volume.groupby(minute_of_day).transform(
        lambda group: group.expanding().mean().shift(1)
    )
    features["volume_tod_ratio"] = _safe_divide(volume, prior_day_mean)

    mid = (ask_close + bid_close) / 2.0
    spread = _safe_divide(ask_close - bid_close, mid)
    features["spread"] = spread
    for window in SPREAD_CHANGE_HORIZONS:
        shifted_spread = spread.groupby(spread.index.date).shift(window)
        features[f"spread_chg_{window}m"] = spread - shifted_spread
    for window in window_list:
        features[f"spread_mean_{window}m"] = _rolling(spread, window, "mean")
        features[f"spread_std_{window}m"] = _rolling(spread, window, "std")
    for window in MID_RETURN_HORIZONS:
        features[f"mid_ret_{window}m"] = _log_return(mid, window)

    volume_imbalance = _safe_divide(bid_volume - ask_volume, bid_volume + ask_volume)
    ticks_imbalance = _safe_divide(bid_ticks - ask_ticks, bid_ticks + ask_ticks)
    features["qa_volume_imbalance"] = volume_imbalance
    features["qa_ticks_imbalance"] = ticks_imbalance
    for window in window_list:
        features[f"qa_volume_imbalance_mean_{window}m"] = _window_imbalance(
            bid_volume, ask_volume, window
        )
        features[f"qa_ticks_imbalance_mean_{window}m"] = _window_imbalance(
            bid_ticks, ask_ticks, window
        )

    # Extended Type-3 block: one session-level gap and four backward rolling
    # statistics.  The gap uses only prices known at the session open; every
    # other statistic is a windowed sum-then-divide ratio or a rolling moment
    # over the current session, so nothing reaches into the future.
    features["overnight_gap_ret"] = _overnight_gap(grid, open_col, price_col)
    for window in window_list:
        features[f"avg_trade_size_mean_{window}m"] = _safe_divide(
            _rolling(volume, window, "sum"),
            _rolling(ticks, window, "sum"),
        )
    for window in AUTOCORR_WINDOWS:
        features[f"ret1m_autocorr_{window}m"] = _rolling_lag1_autocorrelation(
            one_minute_return, window, max(5, window // 2)
        )
    for window in MOMENT_WINDOWS:
        skewness, kurtosis = _rolling_standardized_moments(
            one_minute_return, window, max(5, window // 2)
        )
        features[f"rskew_{window}m"] = skewness
        features[f"rkurt_{window}m"] = kurtosis
    for window in SPREAD_ZSCORE_WINDOWS:
        spread_mean = _rolling(spread, window, "mean")
        spread_std = _rolling(spread, window, "std")
        features[f"spread_zscore_{window}m"] = _safe_divide(
            spread - spread_mean, spread_std
        )

    features = features[feature_names]
    return features.reindex(panel.index)
