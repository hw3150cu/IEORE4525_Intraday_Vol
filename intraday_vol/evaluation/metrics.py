"""Evaluation metrics for intraday volatility forecasts.

Predictions and targets are in log-RV space, ``y = log(RV + eps)``, where RV is
the H-minute forward realized volatility defined by the assignment. The
historical-volatility baseline predicts ``y`` from the backward realized
volatility over the H minutes ending at each observation.

Regression metrics operate on aligned one-dimensional series and raise
``ValueError`` on length mismatch, empty input, or non-finite values unless a
function documents otherwise. The grouped reporting helper supports the
assignment's requirement to break results out by asset, horizon, time of day,
and volatility regime.

The historical-volatility baseline is NaN for the first H minutes of every
session, so metrics that do not need it are computed on all rows with a
realized target and a forecast, and only the baseline-relative R2 uses the
subset that has a baseline. A group with no complete rows still reports a row,
with ``n = 0`` and NaN metrics, so grouped reports never fail on sparse
buckets.


Usage notes for model comparison
--------------------------------
- **Compare models on aligned rows.** Metrics are computed wherever a model's
  own predictions and targets are present, so two models with different NaN
  patterns are scored on different row sets and their summary metrics are not
  directly comparable. Before ranking models, intersect the rows valid for
  all models being compared and score each on that common set.
- **Mean QLIKE is dominated by flat backward windows.** Illiquid assets have
  stretches of exactly zero realized volatility; even with eps = 1e-5 the
  resulting log-errors are extreme, and a small share of rows can contribute
  nearly all of the mean loss. Report median or trimmed QLIKE alongside the
  mean, and inspect the distribution before comparing models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

METRIC_COLUMNS = ["mae", "rmse", "oos_r2", "qlike", "rank_corr", "n", "n_baseline"]

#: Offset added to realized variance before the log transform in
#: :func:`historical_vol_baseline`. It mirrors ``targets.TARGET_EPS`` (1e-5),
#: the offset used by the forward target: the baseline and the target must sit
#: on the same log-RV scale, so the two constants have to agree. Keep this
#: value in sync with ``targets.py``.
from intraday_vol.targets.forward_rv import TARGET_EPS

# Kept in sync with the forward-target transform by construction: the
# baseline must live on the same log(RV + eps) scale as the target.
BASELINE_EPS = TARGET_EPS


def _validate_series(**series: ArrayLike) -> tuple[np.ndarray, ...]:
    """Return equally shaped, non-empty, finite float arrays."""
    arrays = [np.asarray(values, dtype=float) for values in series.values()]
    shapes = {array.shape for array in arrays}
    if len(shapes) != 1:
        named_shapes = ", ".join(
            f"{name}{array.shape}" for name, array in zip(series, arrays)
        )
        raise ValueError(f"length mismatch: {named_shapes}")
    if arrays[0].size == 0:
        raise ValueError("inputs must contain at least one observation")
    if arrays[0].ndim != 1:
        raise ValueError("inputs must be one-dimensional")
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("inputs must contain only finite values")
    return tuple(arrays)


def _validate_binary(
    y_true_binary: ArrayLike, y_score: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Return validated binary labels and scores."""
    true, score = _validate_series(
        y_true_binary=y_true_binary,
        y_score=y_score,
    )
    if not np.all((true == 0.0) | (true == 1.0)):
        raise ValueError("y_true_binary must contain only 0 and 1")
    return true, score


def _precision_at_threshold(
    true: np.ndarray, score: np.ndarray, threshold: float
) -> float:
    """Precision among observations scored at or above the threshold."""
    flagged = score >= threshold
    if not flagged.any():
        return 0.0
    return float(np.sum(flagged & (true == 1.0)) / np.sum(flagged))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error in log-RV space."""
    true, pred = _validate_series(y_true=y_true, y_pred=y_pred)
    return float(np.mean(np.abs(true - pred)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error in log-RV space."""
    true, pred = _validate_series(y_true=y_true, y_pred=y_pred)
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def oos_r2_vs_baseline(
    y_true: ArrayLike, y_pred: ArrayLike, y_baseline: ArrayLike
) -> float:
    """Out-of-sample R2 relative to a baseline, ``1 - SSE_model / SSE_baseline``.

    SSE is the sum of squared errors in log-RV space, so a positive value means
    the model beats the baseline and an identical forecast scores zero. A
    baseline with zero SSE makes the ratio undefined and raises ``ValueError``.
    """
    true, pred, baseline = _validate_series(
        y_true=y_true,
        y_pred=y_pred,
        y_baseline=y_baseline,
    )
    sse_model = float(np.sum((true - pred) ** 2))
    sse_baseline = float(np.sum((true - baseline) ** 2))
    if sse_baseline == 0.0:
        raise ValueError("baseline SSE is zero; relative R2 is undefined")
    return 1.0 - sse_model / sse_baseline


def qlike(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean normalized QLIKE loss for log-volatility forecasts.

    RV is treated as a volatility (standard-deviation scale), so the realized
    and forecast variances are ``exp(2 * y_true)`` and ``exp(2 * y_pred)``.
    With ``d = y_true - y_pred`` the per-observation loss is

        ``exp(2 * d) - 2 * d - 1``,

    which is Patton's QLIKE for log-volatility,
    ``(RV_true / RV_pred)**2 - log((RV_true / RV_pred)**2) - 1``, written in
    the log forecast error. The loss is non-negative, exactly zero at a
    perfect forecast, and invariant to the level of the two series: adding a
    constant to both ``y_true`` and ``y_pred`` leaves it unchanged. That makes
    it comparable across assets, horizons, and volatility regimes. The
    unnormalized form ``2 * y_pred + exp(2 * d)`` differs from it by the
    level term ``2 * y_true + 1`` and must not be used for such comparisons.
    Lower is better.

    References:
        Patton, A. J. (2011). Volatility forecast comparison using imperfect
        volatility proxies. Journal of Econometrics, 160(1), 246-256.
    """
    true, pred = _validate_series(y_true=y_true, y_pred=y_pred)
    difference = true - pred
    losses = np.exp(2.0 * difference) - 2.0 * difference - 1.0
    return float(np.mean(losses))


def spearman_rank_corr(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Spearman rank correlation between realized and predicted log RV."""
    true, pred = _validate_series(y_true=y_true, y_pred=y_pred)
    return float(spearmanr(true, pred).statistic)


def _oos_r2_or_nan(
    y_true: np.ndarray, y_pred: np.ndarray, y_baseline: np.ndarray
) -> float:
    """Relative R2, or NaN when the baseline sum of squared errors is zero."""
    sse_baseline = float(np.sum((y_true - y_baseline) ** 2))
    if sse_baseline == 0.0:
        return float("nan")
    sse_model = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - sse_model / sse_baseline


def regression_metrics(
    y_true: ArrayLike, y_pred: ArrayLike, y_baseline: ArrayLike
) -> dict[str, float | int]:
    """Compute the regression metric suite for log-RV forecasts.

    ``mae``, ``rmse``, ``qlike`` and ``rank_corr`` depend only on ``y_true``
    and ``y_pred``, so they are computed on every row where both are non-NaN.
    The historical-volatility baseline is NaN for the first H minutes of each
    session; dropping those rows for every metric would discard the start of
    every trading day and can empty a whole time-of-day bucket. Only
    ``oos_r2`` needs the baseline, so it alone uses the subset of those rows
    that also has a non-NaN baseline. The baseline definition is unchanged.

    ``n`` counts the rows behind the first four metrics and ``n_baseline``
    counts the rows behind ``oos_r2``. ``oos_r2`` is NaN when no row has a
    baseline (for example the 09:30-09:59 time-of-day bucket at horizon 30) or
    when the baseline sum of squared errors is zero, because the ratio is then
    undefined.

    Returns:
        A dict with ``mae``, ``rmse``, ``oos_r2``, ``qlike``, ``rank_corr``,
        ``n``, and ``n_baseline``.

    Raises:
        ValueError: If the inputs have mismatched shapes, are not
            one-dimensional, are empty, contain a non-finite value in a row
            used by a metric, or have no row with both ``y_true`` and
            ``y_pred`` non-NaN.
    """
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    baseline = np.asarray(y_baseline, dtype=float)
    shapes = {true.shape, pred.shape, baseline.shape}
    if len(shapes) != 1:
        raise ValueError("length mismatch between y_true, y_pred, and y_baseline")
    if true.size == 0:
        raise ValueError("inputs must contain at least one observation")
    if true.ndim != 1:
        raise ValueError("inputs must be one-dimensional")
    complete = ~np.isnan(true) & ~np.isnan(pred)
    if not complete.any():
        raise ValueError("no observations with both y_true and y_pred")
    has_baseline = complete & ~np.isnan(baseline)
    baseline_rows = has_baseline.any()
    metrics: dict[str, float | int] = {
        "mae": mae(true[complete], pred[complete]),
        "rmse": rmse(true[complete], pred[complete]),
        "oos_r2": (
            _oos_r2_or_nan(
                true[has_baseline],
                pred[has_baseline],
                baseline[has_baseline],
            )
            if baseline_rows
            else float("nan")
        ),
        "qlike": qlike(true[complete], pred[complete]),
        "rank_corr": spearman_rank_corr(true[complete], pred[complete]),
        "n": int(np.count_nonzero(complete)),
        "n_baseline": int(np.count_nonzero(has_baseline)),
    }
    return metrics


def historical_vol_baseline(
    panel: pd.DataFrame,
    horizon: int,
    price_col: str = "Trade Close",
    eps: float = BASELINE_EPS,
) -> pd.Series:
    """Backward realized-volatility baseline in log-RV space.

    At time t the prediction is the realized volatility over the H minutes
    ending at t, ``sqrt(sum(r[t-H+1]**2, ..., r[t]**2))``, mapped to
    ``log(rv + eps)`` so it matches the forward target's scale. One-minute log
    returns are only defined when consecutive observations share a calendar
    date and are exactly one minute apart, so the first H minutes of each
    session and any gap produce NaN. The returned series is aligned to
    ``panel.index``.

    The baseline is defined for a single asset: it pools the returns of the
    frame it is given and cannot tell two assets apart. ``panel`` must
    therefore be a DataFrame whose index is a timezone-aware, strictly
    increasing ``DatetimeIndex`` without duplicate timestamps; a pooled or
    malformed panel raises instead of silently mixing assets.

    ``eps`` is the same offset the forward target adds before taking the log
    (``targets.TARGET_EPS`` in ``targets.py``). The two values must agree so
    the baseline and the target live on one log-RV scale; the default mirrors
    that constant.

    Args:
        panel: Single-asset minute panel indexed by timestamp.
        horizon: Backward window length H in minutes.
        price_col: Column holding the trade price.
        eps: Offset added to realized volatility before the log transform;
            must equal ``targets.TARGET_EPS``.

    Returns:
        A float Series aligned to ``panel.index``.

    Raises:
        TypeError: If ``panel`` is not a DataFrame or lacks a DatetimeIndex.
        ValueError: If the index is tz-naive, unsorted, duplicated, or if
            ``horizon`` is not positive.
    """
    if not isinstance(panel, pd.DataFrame):
        raise TypeError("panel must be a pandas DataFrame")
    if horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError("panel index must be a pandas DatetimeIndex")
    if panel.index.tz is None:
        raise ValueError("panel index must be timezone-aware")
    if not panel.index.is_monotonic_increasing:
        raise ValueError("panel index must be sorted in increasing order")
    if panel.index.has_duplicates:
        raise ValueError("panel index must not contain duplicate timestamps")
    price = panel[price_col].astype(float)
    previous = price.shift(1)
    index = panel.index.to_series()
    previous_index = index.shift(1)
    one_minute = np.timedelta64(1, "m")
    same_session = ((index - previous_index) == one_minute) & (
        index.dt.normalize() == previous_index.dt.normalize()
    )
    ratio = price.div(previous.where(previous > 0))
    log_return = np.log(ratio.where(same_session & (price > 0)))
    squared = log_return.pow(2)
    realized_variance = squared.rolling(horizon, min_periods=horizon).sum()
    baseline = np.log(np.sqrt(realized_variance) + eps)
    return baseline.reindex(panel.index)


def pr_auc(y_true_binary: ArrayLike, y_score: ArrayLike) -> float:
    """Area under the precision-recall curve via average precision."""
    true, score = _validate_binary(
        y_true_binary=y_true_binary,
        y_score=y_score,
    )
    return float(average_precision_score(true, score))


def recall_at_threshold(
    y_true_binary: ArrayLike, y_score: ArrayLike, threshold: float
) -> float:
    """Recall of the positive class among observations scored at or above threshold."""
    true, score = _validate_binary(
        y_true_binary=y_true_binary,
        y_score=y_score,
    )
    positives = true == 1.0
    if not positives.any():
        raise ValueError("y_true_binary contains no positive observations")
    flagged = score >= threshold
    return float(np.sum(flagged & positives) / np.sum(positives))


def calibration_table(
    y_true_binary: ArrayLike, y_score: ArrayLike, n_bins: int = 10
) -> pd.DataFrame:
    """Equal-width calibration table for high-volatility scores.

    Observations are assigned to ``n_bins`` equal-width bins over [0, 1], with
    the left edge inclusive, the right edge exclusive, and the final bin closed
    on the right. Empty bins are skipped. Columns are ``bin_left``,
    ``bin_right``, ``count``, ``mean_predicted``, and ``empirical_rate``.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    true, score = _validate_binary(
        y_true_binary=y_true_binary,
        y_score=y_score,
    )
    if np.any((score < 0.0) | (score > 1.0)):
        raise ValueError("y_score must lie in [0, 1] for calibration")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(
        np.digitize(score, edges[1:-1], right=False),
        0,
        n_bins - 1,
    )
    rows: list[dict[str, float | int]] = []
    for index in range(n_bins):
        in_bin = bin_index == index
        count = int(in_bin.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin_left": float(edges[index]),
                "bin_right": float(edges[index + 1]),
                "count": count,
                "mean_predicted": float(score[in_bin].mean()),
                "empirical_rate": float(true[in_bin].mean()),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "bin_left",
            "bin_right",
            "count",
            "mean_predicted",
            "empirical_rate",
        ],
    )


def classification_metrics(
    y_true_binary: ArrayLike, y_score: ArrayLike, threshold: float = 0.5
) -> dict[str, float | int]:
    """Summarize the high-volatility classifier at a fixed score threshold.

    Returns ``pr_auc``, ``recall``, ``precision``, ``n``, and ``base_rate``.
    Precision is zero when no observation reaches the threshold.
    """
    true, score = _validate_binary(
        y_true_binary=y_true_binary,
        y_score=y_score,
    )
    return {
        "pr_auc": pr_auc(true, score),
        "recall": recall_at_threshold(true, score, threshold),
        "precision": _precision_at_threshold(true, score, threshold),
        "n": int(true.size),
        "base_rate": float(true.mean()),
    }


def metrics_by_group(
    frame: pd.DataFrame,
    group_cols: str | list[str],
    y_true_col: str,
    y_pred_col: str,
    y_baseline_col: str,
) -> pd.DataFrame:
    """Apply :func:`regression_metrics` separately to each group.

    Returns a tidy frame with one row per group: the grouping columns followed
    by ``mae``, ``rmse``, ``oos_r2``, ``qlike``, ``rank_corr``, ``n``, and
    ``n_baseline``. Every group present in ``frame`` produces a row. A group
    with no row where ``y_true`` and ``y_pred`` are both non-NaN reports
    ``n = 0``, ``n_baseline = 0``, and NaN metrics instead of raising, so a
    grouped report keeps one row per requested bucket even when a bucket is
    empty. Groups whose rows have a target and forecast but no baseline (the
    first H minutes of a session) keep their other metrics and report NaN
    ``oos_r2``.
    """
    if isinstance(group_cols, str):
        group_cols = [group_cols]
    records: list[dict[str, object]] = []
    for keys, group in frame.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        complete = group[y_true_col].notna() & group[y_pred_col].notna()
        if complete.any():
            metrics: dict[str, object] = regression_metrics(
                group[y_true_col],
                group[y_pred_col],
                group[y_baseline_col],
            )
        else:
            metrics = {column: float("nan") for column in METRIC_COLUMNS}
            metrics["n"] = 0
            metrics["n_baseline"] = 0
        records.append({**dict(zip(group_cols, keys)), **metrics})
    return pd.DataFrame(records, columns=[*group_cols, *METRIC_COLUMNS])
