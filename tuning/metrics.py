"""Aligned 5-metric evaluation, turbulent-day bias, and Diebold-Mariano tests.

Matches both:
- ``intraday_vol.evaluation.metrics.regression_metrics`` (mae, rmse, oos_r2,
  qlike_mean, rank_corr)
- ``regression/OLS/ols_lib.py`` (qlike_median, bias, mz_slope, diebold_mariano
  with Newey-West HAC SEs and finite-sample Student-t p-value).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from intraday_vol.evaluation.metrics import regression_metrics
from intraday_vol.targets.forward_rv import TARGET_EPS
from tuning.splits import liquid_mask


def baseline_log_rv(trailing_rv: np.ndarray | pd.Series) -> np.ndarray:
    """Historical-volatility baseline on the log(RV + TARGET_EPS) scale."""
    return np.log(np.asarray(trailing_rv, dtype=np.float64) + TARGET_EPS)


def compute_metrics_slice(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
) -> dict[str, float | int]:
    """Compute all 5 assignment §7 metrics + qlike_median, bias, and MZ slope."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    y_b = np.asarray(y_base, dtype=np.float64)
    core = regression_metrics(y_t, y_p, y_b)
    d = y_t - y_p
    q = np.exp(2.0 * d) - 2.0 * d - 1.0
    slope = float(np.polyfit(y_p, y_t, 1)[0]) if np.std(y_p) > 0 else float("nan")
    return {
        "n": int(core["n"]),
        "mae": float(core["mae"]),
        "rmse": float(core["rmse"]),
        "oos_r2": float(core["oos_r2"]),
        "qlike_mean": float(core["qlike"]),
        "qlike_median": float(np.median(q)),
        "spearman": float(core["rank_corr"]),
        "bias": float(np.mean(y_p - y_t)),
        "mz_slope": slope,
    }


def compute_equal_asset_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
    assets: np.ndarray | pd.Series,
) -> dict[str, float | int]:
    """Unweighted mean across all assets present (1/N_assets weight each, e.g. 1/17)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    y_b = np.asarray(y_base, dtype=np.float64)
    a = np.asarray(assets)
    unique_assets = np.unique(a)
    per_asset = [
        compute_metrics_slice(y_t[a == ticker], y_p[a == ticker], y_b[a == ticker])
        for ticker in unique_assets
    ]
    keys = ("mae", "rmse", "oos_r2", "qlike_mean", "qlike_median", "spearman", "bias", "mz_slope")
    return {
        "n_assets": int(len(unique_assets)),
        "n": int(len(y_t)),
        **{k: float(np.nanmean([m[k] for m in per_asset])) for k in keys},
    }


def evaluate_all_and_liquid(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
    assets: np.ndarray | pd.Series,
) -> dict[str, dict[str, float | int]]:
    """Evaluate liquid-15, all-17 pooled, and all-17 equal-asset-weighted slices on aligned rows."""
    liq = liquid_mask(assets)
    return {
        "liquid_15": compute_metrics_slice(y_true[liq], y_pred[liq], y_base[liq]),
        "all_17": compute_metrics_slice(y_true, y_pred, y_base),
        "equal_17": compute_equal_asset_metrics(y_true, y_pred, y_base, assets),
    }


def equal_asset_oos_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
    assets: np.ndarray | pd.Series,
) -> float:
    """Unweighted mean of per-asset OOS R^2 vs baseline (1/N_assets weight each, scale-free)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    y_b = np.asarray(y_base, dtype=np.float64)
    a = np.asarray(assets)
    r2s = []
    for ticker in np.unique(a):
        m = a == ticker
        sse_base = float(np.sum((y_t[m] - y_b[m]) ** 2))
        if sse_base > 0.0:
            sse_mod = float(np.sum((y_t[m] - y_p[m]) ** 2))
            r2s.append(1.0 - sse_mod / sse_base)
    return float(np.mean(r2s))


def equal_asset_r2_weights(
    y_true: np.ndarray,
    y_base: np.ndarray,
    assets: np.ndarray | pd.Series,
) -> np.ndarray:
    """Per-row weights proportional to 1 / SSE_base(asset), matching Equal-17 OOS R^2 exactly."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_b = np.asarray(y_base, dtype=np.float64)
    a = np.asarray(assets)
    w = np.zeros(len(a), dtype=np.float64)
    for ticker in np.unique(a):
        m = a == ticker
        sse_base = float(np.sum((y_t[m] - y_b[m]) ** 2))
        if sse_base > 0.0:
            w[m] = 1.0 / sse_base
    mean_w = float(np.mean(w))
    return w / mean_w if mean_w > 0.0 else np.ones(len(a), dtype=np.float64)


def equal_asset_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    assets: np.ndarray | pd.Series,
) -> float:
    """Fast unweighted mean of per-asset RMSEs across all assets present."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    a = np.asarray(assets)
    rmses = []
    for ticker in np.unique(a):
        m = a == ticker
        d = y_t[m] - y_p[m]
        rmses.append(float(np.sqrt(np.mean(d * d))))
    return float(np.mean(rmses))


def equal_asset_weights(assets: np.ndarray | pd.Series) -> np.ndarray:
    """Per-row weights so every asset present has equal total weight (mean weight = 1.0)."""
    a = np.asarray(assets)
    unique, counts = np.unique(a, return_counts=True)
    n_total = len(a)
    n_assets = len(unique)
    w_map = {t: n_total / (n_assets * c) for t, c in zip(unique, counts)}
    return np.fromiter((w_map[t] for t in a), dtype=np.float64, count=n_total)


def turbulent_day_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray | pd.Series,
    assets: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Mean out-of-sample residual (y_true - y_pred) by session volatility tercile (liquid-15).

    Positive residual on turbulent days = under-prediction (the 0.04-0.06 linear bias
    documented in Report Section 5.4.1).
    """
    liq = liquid_mask(assets)
    frame = pd.DataFrame(
        {
            "date": np.asarray(dates)[liq],
            "y": np.asarray(y_true, dtype=np.float64)[liq],
            "resid": np.asarray(y_true, dtype=np.float64)[liq] - np.asarray(y_pred, dtype=np.float64)[liq],
        }
    )
    sess = frame.groupby("date", sort=True).agg(mean_y=("y", "mean"), mean_resid=("resid", "mean"))
    if len(sess) < 3:
        return {"calm_resid": float("nan"), "normal_resid": float("nan"), "turbulent_resid": float("nan")}
    q1, q2 = np.quantile(sess["mean_y"].to_numpy(), [1.0 / 3.0, 2.0 / 3.0])
    calm = sess.loc[sess["mean_y"] <= q1, "mean_resid"].mean()
    normal = sess.loc[(sess["mean_y"] > q1) & (sess["mean_y"] <= q2), "mean_resid"].mean()
    turb = sess.loc[sess["mean_y"] > q2, "mean_resid"].mean()
    return {
        "calm_resid": float(calm),
        "normal_resid": float(normal),
        "turbulent_resid": float(turb),
    }


def diebold_mariano(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_bench: np.ndarray,
    dates: np.ndarray | pd.Series,
    *,
    lags: int = 5,
) -> dict[str, float | int]:
    """Session-averaged MSE Diebold-Mariano test (positive t favors ``y_pred`` over ``y_bench``)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    y_b = np.asarray(y_bench, dtype=np.float64)
    diff = pd.Series((y_t - y_b) ** 2 - (y_t - y_p) ** 2).groupby(np.asarray(dates)).mean().to_numpy()
    n = len(diff)
    mu = float(diff.mean())
    if n < 2:
        return {"days": n, "mean_gain": mu, "t_stat": float("nan"), "p_value": float("nan"), "p_value_t": float("nan")}
    u = diff - mu
    var = float(u @ u) / n
    max_lag = min(lags, n - 1)
    for lag in range(1, max_lag + 1):
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * float(u[lag:] @ u[:-lag]) / n
    if var <= 0.0:
        return {"days": n, "mean_gain": mu, "t_stat": float("nan"), "p_value": float("nan"), "p_value_t": float("nan")}
    t_stat = mu / np.sqrt(var / n)
    return {
        "days": n,
        "mean_gain": mu,
        "t_stat": float(t_stat),
        "p_value": float(2.0 * stats.norm.sf(abs(t_stat))),
        "p_value_t": float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)),
    }
