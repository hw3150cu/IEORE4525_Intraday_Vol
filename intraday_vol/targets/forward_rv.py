"""Forward realized-volatility targets for intraday volatility forecasting.

The targets are built from the cleaned per-asset panel without assuming a
contiguous minute grid: session boundaries and gaps are recovered from the
timestamps themselves, and a target is valid only when its entire forward
window lies in one session with no missing minute.

Time-difference arithmetic is always done on timestamps converted to
nanoseconds (``as_unit("ns")``). pandas 2.x datetime64 indexes default to
nanoseconds but pandas 3.x defaults to microseconds, so a raw ``.asi8``
comparison against a nanosecond constant would silently fail there; the
explicit conversion keeps the one-minute checks exact on every pandas
version, while outputs keep the caller's original index.

The target is ``log(rv + TARGET_EPS)``. ``TARGET_EPS = 1e-5`` keeps a flat
forward window (ffilled prices, exactly zero realized volatility) at about
-11.5 instead of the -27.6 produced by 1e-12. At the first percentile of
positive H=5 realized volatility (~1.3e-4 to 7.3e-4) it moves the log target
by at most about 0.07 log-units, so it does not distort the bulk of the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_NS_PER_MINUTE = 60_000_000_000

#: Shared offset for ``log(rv + eps)`` targets. The evaluation module imports
#: or mirrors this constant so targets and metrics use the same value.
TARGET_EPS = 1e-5


def _validate_panel(panel: pd.DataFrame) -> pd.DatetimeIndex:
    """Validate the panel index and return it as a ``DatetimeIndex``.

    The panel must be a single time-ordered series: every timestamp has to be
    a timezone-aware ``Timestamp`` and no timestamp may repeat. Pooled or
    shuffled frames would silently produce meaningless targets, so they are
    rejected instead.

    Raises:
        ValueError: If the index is not a ``DatetimeIndex``, is timezone-naive,
            is not monotonically increasing, or contains duplicates.
    """
    index = panel.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("panel index must be a pandas DatetimeIndex")
    if index.tz is None:
        raise ValueError("panel index must be timezone-aware")
    if not index.is_monotonic_increasing:
        raise ValueError("panel index must be monotonically increasing")
    if index.has_duplicates:
        raise ValueError("panel index must not contain duplicate timestamps")
    return index


def _date_groups(index: pd.DatetimeIndex) -> list[np.ndarray]:
    """Group row positions by calendar date, keeping the panel order."""
    frame = pd.DataFrame({"position": np.arange(len(index)), "date": index.date})
    return [
        group["position"].to_numpy()
        for _, group in frame.groupby("date", sort=False)
    ]


def compute_session_returns(
    panel: pd.DataFrame, price_col: str = "Trade Close"
) -> pd.Series:
    """Compute one-minute log returns that never cross a session or a gap.

    A return is computed only when the current and previous rows fall on the
    same calendar date and are exactly one minute apart; every other row is
    NaN, so the first minute of a session and the first minute after a gap
    are always NaN.
    """
    index = _validate_panel(panel)
    minute_ns = index.as_unit("ns").asi8
    prices = panel[price_col].to_numpy(dtype=float)
    returns = np.full(len(index), np.nan, dtype=float)
    if len(index) > 1:
        previous = prices[:-1]
        current = prices[1:]
        valid = (
            (index.date[1:] == index.date[:-1])
            & (np.diff(minute_ns) == _NS_PER_MINUTE)
            & (previous > 0)
            & (current > 0)
        )
        returns[np.flatnonzero(valid) + 1] = np.log(current[valid] / previous[valid])
    return pd.Series(returns, index=index)


def build_targets(
    panel: pd.DataFrame,
    horizons: tuple[int, ...] = (5, 15, 30),
    price_col: str = "Trade Close",
    eps: float = TARGET_EPS,
) -> pd.DataFrame:
    """Build forward realized-volatility targets for each horizon.

    For horizon H, ``rv_h{H}`` is the square root of the sum of squared
    one-minute returns over the H minutes after each timestamp and
    ``target_h{H}`` is ``log(rv_h{H} + eps)``. ``target_valid_h{H}`` is True
    only when those H minutes all exist, are one minute apart, stay on the
    same calendar date, and give non-NaN returns; invalid rows are NaN.

    ``eps`` defaults to :data:`TARGET_EPS`. A flat forward window has exactly
    zero realized volatility, so with the default it maps to about -11.5
    rather than the -27.6 that ``1e-12`` produces.
    """
    index = _validate_panel(panel)
    minute_ns = index.as_unit("ns").asi8
    squared = compute_session_returns(panel, price_col).to_numpy() ** 2
    groups = _date_groups(index)
    built = pd.DataFrame(index=index)
    for horizon in horizons:
        rv = np.full(len(index), np.nan, dtype=float)
        valid = np.zeros(len(index), dtype=bool)
        for positions in groups:
            if len(positions) <= horizon:
                continue
            minute_gaps = np.diff(minute_ns[positions]) == _NS_PER_MINUTE
            contiguous = np.concatenate(([0], np.cumsum(minute_gaps)))
            window = squared[positions]
            available = ~np.isnan(window)
            counts = np.concatenate(([0], np.cumsum(available)))
            sums = np.concatenate(
                ([0.0], np.cumsum(np.where(available, window, 0.0)))
            )
            starts = np.arange(len(positions) - horizon)
            complete = (
                contiguous[starts + horizon] - contiguous[starts] == horizon
            ) & (counts[starts + horizon + 1] - counts[starts + 1] == horizon)
            realized = np.sqrt(sums[starts + horizon + 1] - sums[starts + 1])
            rv[positions[starts[complete]]] = realized[complete]
            valid[positions[starts[complete]]] = True
        rv_series = pd.Series(rv, index=index)
        built[f"rv_h{horizon}"] = rv_series
        built[f"target_h{horizon}"] = np.log(rv_series + eps)
        built[f"target_valid_h{horizon}"] = pd.Series(valid, index=index)
    return built


def summarize_targets(
    targets: pd.DataFrame, horizons: tuple[int, ...] = (5, 15, 30)
) -> pd.DataFrame:
    """Count target rows, valid targets, and the valid share per horizon."""
    rows = []
    for horizon in horizons:
        valid = targets[f"target_valid_h{horizon}"].fillna(False).astype(bool)
        rows.append(
            {
                "horizon": horizon,
                "n_rows": int(len(valid)),
                "n_valid": int(valid.sum()),
                "valid_share": float(valid.mean()) if len(valid) else 0.0,
            }
        )
    return pd.DataFrame(rows, columns=["horizon", "n_rows", "n_valid", "valid_share"])
