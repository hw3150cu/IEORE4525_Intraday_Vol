"""Calendar and cross-asset features for intraday volatility forecasting.

This module implements assignment section 4.4: time-of-day encodings and
contemporaneous market-wide return and realized-volatility features. A feature
at time ``t`` uses only observations at or before ``t``; cross-asset averages
use the same timestamp only, exclude the target asset, and rolling statistics
never mix calendar dates.


    Note: ``day_of_week`` is a single 0-4 integer, suitable for trees.
    One-hot encode it at design-matrix time for linear models (Ridge/Lasso),
    which would otherwise read it as a linear trend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSION_OPEN_MINUTES = 9 * 60 + 30
SESSION_MINUTES = 390
TRADING_TIMEZONE = "America/New_York"
ONE_MINUTE = pd.Timedelta(1, unit="min")


def build_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Build calendar and time-of-day features for a minute-resolution index.

    ``minutes_since_open`` counts minutes from 09:30 ET on the same calendar
    day and is missing outside 09:30-16:00 ET. ``tod_sin`` and ``tod_cos``
    encode those minutes as the first harmonic of the 390-minute trading day;
    ``tod_sin2``/``tod_cos2`` and ``tod_sin3``/``tod_cos3`` add the second and
    third harmonics.  Andersen and Bollerslev's Fourier flexible form shows
    that one harmonic cannot capture the asymmetric intraday U-shape.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a pandas DatetimeIndex")
    if index.tz is None:
        raise ValueError("index must be timezone-aware")

    et_index = index.tz_convert(TRADING_TIMEZONE)
    minutes = (et_index.hour * 60 + et_index.minute - SESSION_OPEN_MINUTES).astype(
        "float64"
    )
    minutes = minutes.where((minutes >= 0) & (minutes <= SESSION_MINUTES))
    angle = 2.0 * np.pi * minutes / SESSION_MINUTES
    return pd.DataFrame(
        {
            "minutes_since_open": minutes.astype("Int64"),
            "day_of_week": et_index.dayofweek.astype("int64"),
            "tod_sin": np.sin(angle),
            "tod_cos": np.cos(angle),
            "tod_sin2": np.sin(2.0 * angle),
            "tod_cos2": np.cos(2.0 * angle),
            "tod_sin3": np.sin(3.0 * angle),
            "tod_cos3": np.cos(3.0 * angle),
        },
        index=index,
    )


def build_cross_asset_features(
    panels: dict[str, pd.DataFrame],
    rv_window: int = 15,
    min_assets: int = 5,
) -> dict[str, pd.DataFrame]:
    """Build same-time other-asset return and realized-volatility features.

    Each output frame is indexed like its input panel and contains
    ``xasset_ret_mean``, ``xasset_rv_mean``, ``xasset_logrv_mean``,
    ``xasset_ret_dispersion``, ``xasset_logrv_dispersion``,
    ``xasset_rv_mean_x_session`` and ``xasset_count``. Every cross-asset
    measure uses only other assets observed at the exact same timestamp and
    strictly excludes the target asset. ``xasset_count`` is the number of
    other assets with a non-missing one-minute return. The means are missing
    when fewer than ``min_assets`` other assets are available.

    ``xasset_rv_mean`` is the raw mean of the other assets' realized
    volatilities, as assignment section 4.4 specifies. ``xasset_logrv_mean``
    is the mean of their natural-log realized volatilities (non-positive RV is
    treated as missing before logging). The raw mean moves mechanically when
    the set of covered assets changes -- coverage shifts from 10 to 15 to 16
    names across the sample, and a high-volatility name entering or leaving
    steps the average for reasons unrelated to the market -- because RV is
    positive and right-skewed. The log mean puts every member on a comparable
    scale, so it is less sensitive to a single extreme-volatility name,
    though membership changes can still shift it when an entering asset differs
    in level. Both
    are emitted: the raw mean is the assignment-defined statistic, and the
    log mean is the scale-stable alternative for a model that must not read
    coverage changes as market moves.

    ``xasset_ret_dispersion`` is the sample (ddof=1) cross-sectional standard
    deviation of the other assets' one-minute log returns. It is the standard
    same-minute co-movement measure: it is small when the other assets move
    together and large when their returns diverge. ``xasset_logrv_dispersion``
    is the sample (ddof=1) cross-sectional standard deviation of the other
    assets' log realized volatilities. Taking logs removes differences in
    volatility level, so it measures dispersion in relative volatility rather
    than in absolute volatility; non-positive realized volatilities are treated
    as missing before the log transform. Both dispersion measures require at
    least ``min_assets`` other assets with valid exact-time values, the same
    threshold as the means, so every cross-asset column is defined on the
    same rows.

    ``xasset_rv_mean_x_session`` is ``xasset_rv_mean`` multiplied by the
    normalized session progress ``minutes_since_open / 390`` (0 at 09:30 and 1
    at 16:00). Intraday cross-asset commonality strengthens toward the close
    (Zhang et al. 2024), so the explicit interaction lets a linear model scale
    the cross-asset signal with time of day. It uses only same-minute
    information and is missing exactly where ``xasset_rv_mean`` is missing.
    """
    if rv_window < 1:
        raise ValueError("rv_window must be at least 1")
    if min_assets < 1:
        raise ValueError("min_assets must be at least 1")

    returns: dict[str, pd.Series] = {}
    realized_volatilities: dict[str, pd.Series] = {}
    for asset, panel in panels.items():
        _validate_panel(asset, panel)
        ordered = panel.sort_index()
        asset_returns = _one_minute_log_returns(ordered)
        returns[asset] = asset_returns
        realized_volatilities[asset] = _backward_realized_volatility(
            asset_returns, rv_window
        )

    if not panels:
        return {}

    # Explicit sort=True keeps the historical sorted DatetimeIndex union and
    # silences pandas 3's "sorting by default ... is deprecated" warning.
    wide_returns = pd.concat(returns, axis=1, sort=True)
    wide_rv = pd.concat(realized_volatilities, axis=1, sort=True)
    log_rv = np.log(wide_rv.where(wide_rv > 0))
    return_sum = wide_returns.sum(axis=1, skipna=True)
    return_count = wide_returns.notna().sum(axis=1)
    rv_sum = wide_rv.sum(axis=1, skipna=True)
    rv_count = wide_rv.notna().sum(axis=1)
    logrv_sum = log_rv.sum(axis=1, skipna=True)
    logrv_count = log_rv.notna().sum(axis=1)

    # Normalized session progress, defined for every timestamp so the
    # interaction is missing exactly where xasset_rv_mean is missing.
    et_index = wide_returns.index.tz_convert(TRADING_TIMEZONE)
    minutes_since_open = et_index.hour * 60 + et_index.minute - SESSION_OPEN_MINUTES
    session_progress = pd.Series(
        minutes_since_open / SESSION_MINUTES, index=wide_returns.index
    )

    features: dict[str, pd.DataFrame] = {}
    for asset, panel in panels.items():
        own_return = wide_returns[asset]
        own_rv = wide_rv[asset]
        own_logrv = log_rv[asset]
        other_return_count = return_count - own_return.notna().astype("int64")
        other_rv_count = rv_count - own_rv.notna().astype("int64")
        other_logrv_count = logrv_count - own_logrv.notna().astype("int64")
        other_return_sum = return_sum - own_return.fillna(0.0)
        other_rv_sum = rv_sum - own_rv.fillna(0.0)
        other_logrv_sum = logrv_sum - own_logrv.fillna(0.0)
        other_returns = wide_returns.drop(columns=[asset])
        other_log_rv = log_rv.drop(columns=[asset])
        return_mean = other_return_sum / other_return_count.where(
            other_return_count >= min_assets
        )
        rv_mean = other_rv_sum / other_rv_count.where(other_rv_count >= min_assets)
        rv_mean_x_session = rv_mean * session_progress
        logrv_mean = other_logrv_sum / other_logrv_count.where(
            other_logrv_count >= min_assets
        )
        ret_dispersion = other_returns.std(axis=1, skipna=True, ddof=1).where(
            other_return_count >= min_assets
        )
        log_rv_dispersion = other_log_rv.std(axis=1, skipna=True, ddof=1).where(
            other_logrv_count >= min_assets
        )
        frame = pd.DataFrame(
            {
                "xasset_ret_mean": return_mean,
                "xasset_rv_mean": rv_mean,
                "xasset_logrv_mean": logrv_mean,
                "xasset_ret_dispersion": ret_dispersion,
                "xasset_logrv_dispersion": log_rv_dispersion,
                "xasset_rv_mean_x_session": rv_mean_x_session,
                "xasset_count": other_return_count.astype("Int64"),
            },
            index=wide_returns.index,
        )
        features[asset] = frame.reindex(panel.index)
    return features


def _validate_panel(asset: str, panel: pd.DataFrame) -> None:
    """Check that a panel matches the expected per-asset input contract."""
    if not isinstance(panel, pd.DataFrame):
        raise TypeError(f"panel for {asset!r} must be a pandas DataFrame")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError(f"panel for {asset!r} must have a DatetimeIndex")
    if panel.index.tz is None:
        raise ValueError(f"panel for {asset!r} must have a timezone-aware index")
    if "Trade Close" not in panel.columns:
        raise KeyError(f"panel for {asset!r} is missing the 'Trade Close' column")


def _one_minute_log_returns(panel: pd.DataFrame) -> pd.Series:
    """Compute within-session one-minute log returns of ``Trade Close``."""
    close = pd.to_numeric(panel["Trade Close"], errors="coerce")
    log_close = np.log(close.where(close > 0))
    timestamps = pd.Series(panel.index, index=panel.index)
    previous = timestamps.shift(1)
    consecutive = (timestamps - previous) == ONE_MINUTE
    et_dates = pd.Series(
        panel.index.tz_convert(TRADING_TIMEZONE).date, index=panel.index
    )
    same_session = et_dates == et_dates.shift(1)
    returns = log_close.diff().where(consecutive & same_session)
    return returns.replace([np.inf, -np.inf], np.nan)


def _backward_realized_volatility(returns: pd.Series, rv_window: int) -> pd.Series:
    """Compute backward RV over the ``rv_window`` minutes ending at each time."""
    squared = returns.pow(2)
    rolling = squared.rolling(f"{rv_window}min", min_periods=rv_window)
    return np.sqrt(rolling.sum())
