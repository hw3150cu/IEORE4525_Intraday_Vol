"""Signal decay: where, and for how long, is each feature predictive?

Spec 8.4 asks how forecast accuracy changes across assets, horizons and times
of day. A single feature has no "accuracy" of its own, so this module gives
three model-free views of it, plus a model-level view.

The unit of measurement is the cell
-----------------------------------
A cell is one (asset, 30-minute time-of-day bucket), pooled over *all
sessions*. Inside a cell, the Spearman rank IC between the feature at t and
the target y_{t,H} measures how well the feature ranks this asset's
volatility at this time of day.

- **Asset fixed**: cross-asset level differences (COIN vs AMZN) cannot
  inflate the IC.
- **Time of day fixed, and deseasonalized**: x and y have each asset's mean
  at that minute of day subtracted (``deseasonalize``). The shared intraday
  U-shape, including the slope *inside* the opening and closing buckets,
  cannot inflate the IC either.
- **All sessions pooled**: day-to-day variation, where most of the
  volatility signal lives, is kept.

Rejected alternative: IC *within* a single session's 30-minute bucket. It is
mechanically biased for window features. A burst at minute s sits in the
forward target window for t < s and in the backward feature window for
t >= s, so ranking minutes inside one half hour measures *where the shock
fell*: a backward RV window such as ``rv_15m`` gets a clearly *negative*
IC with its own future RV. Do not use it.

Views
-----
1. ``signal_map``: a feature x horizon x slice IC table.
   - ``level="pooled"``: the cells above, summarized by asset,
     time-of-day bucket, horizon, or both.
   - ``level="daily"``: each session's bucket *average* of x vs that of y,
     across sessions. Asks whether the feature ranks *days* correctly at
     this time of day. It is the right view for day-constant features
     (previous-day vol, pre-market, events).
   Uncertainty: rows within a session are dependent, so each cell's t-stat
   treats the session as the unit,
   t ~ IC * sqrt((S - 2) / (1 - IC^2)) with S = sessions in the cell. This
   is conservative.

   Missing values: each feature is scored on its own complete (x, y) pairs
   in the cell, and y is re-ranked on those rows. Features with warm-up
   NaNs (``rv_tod_ratio_*`` and ``rv*_lag1d`` need prior sessions;
   ``rv_60m`` needs 60 minutes; the first bucket of the day is thin for
   every window feature) are therefore scored on *fewer and different*
   rows than complete features. Read ``n``/``coverage`` per cell and
   ``coverage_mean`` per slice before comparing two features' ICs. A cell
   with fewer than ``min_obs`` valid pairs gives NaN and does not count in
   ``n_cells``.

2. **Residual view**: pass ``y - model_prediction`` as the target. A
   feature with clear IC against the residual holds signal the model is not
   using, and the slices show *where*.

3. ``staleness_decay``: the cell IC of the feature lagged by k minutes,
   corr(x_{t-k}, y_{t,H}), for k = 0, 1, 5, 15, 30, 60. Also gives the
   half-life (the lag at which |IC| halves). This is the classic
   signal-decay curve: how perishable the information is. Every lag is
   scored on the same rows.

4. ``model_slices``: the fitted model's accuracy by asset / time-of-day
   bucket (``intraday_vol.evaluation.metrics.metrics_by_group``).
   For attribution by slice, use
   ``ablation.cross_fold_permutation_ablation(..., by=["tod_bucket"])``.

Use on training or validation rows only, never on the July test month
before the modeling decisions are final (spec 6). Deseasonalizing uses means
over the rows passed in. That is fine for a diagnostic, but it is not a
predictor.

Typical use::

    meta = make_meta(index, assets)              # from intraday_vol.evaluation.ablation
    smap = signal_map(X, {5: y5, 15: y15, 30: y30}, meta)
    pivot(smap, "pooled", 15, "tod_bucket")      # feature x bucket
    decay = staleness_decay(X[top_features], y15, meta)
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from intraday_vol.evaluation.ablation import make_meta, qlike_loss  # noqa: F401  (re-exported for convenience)

CELL_KEYS = ("asset", "tod_bucket")
DEFAULT_BYS: tuple[tuple[str, ...], ...] = ((), ("asset",), ("tod_bucket",), ("asset", "tod_bucket"))


# --------------------------------------------------------------------------
# grouped Spearman correlation (vectorized with bincount)
# --------------------------------------------------------------------------
def _codes(meta: pd.DataFrame, keys: Sequence[str]) -> tuple[np.ndarray, pd.DataFrame]:
    index = pd.MultiIndex.from_frame(meta[list(keys)])
    codes, uniques = pd.factorize(index)
    return codes, pd.DataFrame(list(uniques), columns=list(keys))


def _grouped_spearman(X: pd.DataFrame, y: np.ndarray, codes: np.ndarray, n_groups: int,
                      min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Spearman IC of every column of X with y inside each group, on complete pairs.

    Rows where a feature is NaN are dropped for that feature only. The target
    is re-ranked on that feature's valid rows, so every IC is a proper
    Spearman. Returns (ic, n) with shape (n_groups, n_features).
    """
    X = X.reset_index(drop=True)
    y_series = pd.Series(y)
    full_ry = y_series.groupby(codes).rank().to_numpy()
    ranks = X.groupby(codes).rank()
    ic = np.full((n_groups, X.shape[1]), np.nan)
    count = np.zeros((n_groups, X.shape[1]))
    for j, column in enumerate(X.columns):
        x = ranks[column].to_numpy()
        valid = ~np.isnan(x)
        if not valid.any():
            continue
        if valid.all():
            ry = full_ry
        else:  # re-rank y on this feature's valid rows
            ry = np.full(len(y), np.nan)
            ry[valid] = y_series[valid].groupby(codes[valid]).rank().to_numpy()
        w = valid.astype(float)
        xv, yv = np.where(valid, x, 0.0), np.where(valid, ry, 0.0)
        n = np.bincount(codes, w, n_groups)
        sx, sy = np.bincount(codes, xv, n_groups), np.bincount(codes, yv, n_groups)
        sxx, syy = np.bincount(codes, xv * xv, n_groups), np.bincount(codes, yv * yv, n_groups)
        sxy = np.bincount(codes, xv * yv, n_groups)
        with np.errstate(invalid="ignore", divide="ignore"):
            vx, vy = sxx - sx ** 2 / n, syy - sy ** 2 / n
            r = (sxy - sx * sy / n) / np.sqrt(vx * vy)
        ok = (n >= min_obs) & (vx > 1e-9) & (vy > 1e-9)
        ic[:, j] = np.where(ok, r, np.nan)
        count[:, j] = n
    return ic, count


def deseasonalize(values: pd.DataFrame | np.ndarray, meta: pd.DataFrame):
    """Subtract each asset's mean at the same minute of day (diagnostic use only)."""
    keys = [meta["asset"].to_numpy(), meta["minute"].to_numpy()]
    if isinstance(values, pd.DataFrame):
        frame = values.reset_index(drop=True)
        return frame - frame.groupby(keys).transform("mean")
    series = pd.Series(np.asarray(values, dtype=float))
    return (series - series.groupby(keys).transform("mean")).to_numpy()


def _sessions_per_cell(meta: pd.DataFrame, codes: np.ndarray, n_groups: int) -> np.ndarray:
    session_codes = pd.factorize(meta["session"])[0]
    pairs = pd.DataFrame({"cell": codes, "session": session_codes}).drop_duplicates()
    return np.bincount(pairs["cell"].to_numpy(), minlength=n_groups)


def pooled_ic(X: pd.DataFrame, y, meta: pd.DataFrame, min_obs: int = 100,
              deseason: bool = True) -> pd.DataFrame:
    """IC per (asset, tod_bucket) cell over all sessions.

    Long output with columns: asset, tod_bucket, feature, ic, n (valid
    pairs), coverage (n / rows in the cell), n_sessions, t_stat.
    """
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(y)
    m = meta.loc[keep].reset_index(drop=True)
    Xk = X.loc[keep].reset_index(drop=True)
    yk = y[keep]
    if deseason:
        Xk, yk = deseasonalize(Xk, m), deseasonalize(yk, m)
        ok = np.isfinite(yk)
        Xk, yk, m = Xk.loc[ok].reset_index(drop=True), yk[ok], m.loc[ok].reset_index(drop=True)
    codes, cells = _codes(m, CELL_KEYS)
    ic, n = _grouped_spearman(Xk, yk, codes, len(cells), min_obs)
    sessions = _sessions_per_cell(m, codes, len(cells))
    cell_rows = np.bincount(codes, minlength=len(cells))
    long = pd.DataFrame({
        "asset": np.repeat(cells["asset"].to_numpy(), X.shape[1]),
        "tod_bucket": np.repeat(cells["tod_bucket"].to_numpy(), X.shape[1]),
        "feature": np.tile(np.asarray(X.columns), len(cells)),
        "ic": ic.ravel(), "n": n.ravel(),
        "coverage": (n / cell_rows[:, None]).ravel(),  # share of the cell's rows with this feature present
        "n_sessions": np.repeat(sessions, X.shape[1]),
    })
    with np.errstate(invalid="ignore", divide="ignore"):
        long["t_stat"] = long["ic"] * np.sqrt((long["n_sessions"] - 2) / (1 - long["ic"] ** 2))
    return long


def daily_ic(X: pd.DataFrame, y, meta: pd.DataFrame, min_minutes: int = 10,
             min_sessions: int = 20) -> pd.DataFrame:
    """Across-session IC per (asset, tod_bucket) on session bucket averages (long format)."""
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(y)
    m = meta.loc[keep].reset_index(drop=True)
    codes, labels = _codes(m, ["asset", "session", "tod_bucket"])
    count = np.bincount(codes, minlength=len(labels))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Xb = X.loc[keep].reset_index(drop=True).groupby(codes).mean()
        yb = np.bincount(codes, y[keep], len(labels)) / np.where(count > 0, count, np.nan)
    enough = count >= min_minutes
    Xb, yb, labels = Xb[enough].reset_index(drop=True), yb[enough], labels[enough].reset_index(drop=True)
    codes2, cells = _codes(labels, CELL_KEYS)
    ic, n = _grouped_spearman(Xb, yb, codes2, len(cells), min_sessions)
    long = pd.DataFrame({
        "asset": np.repeat(cells["asset"].to_numpy(), X.shape[1]),
        "tod_bucket": np.repeat(cells["tod_bucket"].to_numpy(), X.shape[1]),
        "feature": np.tile(np.asarray(X.columns), len(cells)),
        "ic": ic.ravel(), "n_sessions": n.ravel(),
    })
    with np.errstate(invalid="ignore", divide="ignore"):
        long["t_stat"] = long["ic"] * np.sqrt((long["n_sessions"] - 2) / (1 - long["ic"] ** 2))
    return long


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------
def summarize_cells(cells: pd.DataFrame, by: Sequence[str] = ()) -> pd.DataFrame:
    """Average cell ICs within each slice.

    Columns: ``ic_mean``, ``ic_min``, ``ic_max``, ``share_same_sign`` (share
    of cells whose IC has the slice-mean sign), ``n_cells``, and for pooled
    cells ``coverage_mean`` (mean share of rows where the feature is present,
    over all cells of the slice, including those below ``min_obs``). When ``by`` is
    a single cell (asset + bucket), ``t_stat`` and ``p_value`` are kept.
    """
    by = list(by)
    keys = by + ["feature"]
    g = cells.dropna(subset=["ic"]).groupby(keys)["ic"]
    out = pd.DataFrame({"ic_mean": g.mean(), "ic_min": g.min(), "ic_max": g.max(), "n_cells": g.count()})
    if "coverage" in cells:
        out["coverage_mean"] = cells.groupby(keys)["coverage"].mean()
    sign = np.sign(out["ic_mean"])
    merged = cells.dropna(subset=["ic"]).join(sign.rename("sign"), on=keys)
    out["share_same_sign"] = (np.sign(merged["ic"]) == merged["sign"]).groupby([merged[k] for k in keys]).mean()
    out = out.reset_index()
    if set(by) == set(CELL_KEYS):
        out = out.merge(cells[keys + ["t_stat", "n_sessions"]], on=keys, how="left")
        out["p_value"] = 2 * stats.t.sf(out["t_stat"].abs(), (out["n_sessions"] - 2).clip(lower=1))
    return out


def signal_map(X: pd.DataFrame, targets: dict, meta: pd.DataFrame,
               bys: Sequence[Sequence[str]] = DEFAULT_BYS, levels: Sequence[str] = ("pooled", "daily"),
               min_obs: int = 100) -> pd.DataFrame:
    """Feature x horizon x slice table of rank ICs.

    Args:
        X: Features, rows aligned with ``meta``.
        targets: label -> target array. Usually horizon -> log RV; pass a
            residual ``y - prediction`` for the residual view.
        meta: ``ablation.make_meta`` output.
        bys: Slices to report; () means all cells averaged.
        levels: "pooled" and/or "daily" (see the module docstring).

    Returns:
        A long table with columns ``level``, ``horizon``, ``by``, the slice
        keys, ``feature``, ``ic_mean``, ``ic_min``, ``ic_max``,
        ``share_same_sign``, ``n_cells`` (plus ``t_stat`` and ``p_value``
        for single cells).
    """
    tables = []
    for horizon, y in targets.items():
        for level in levels:
            cells = pooled_ic(X, y, meta, min_obs) if level == "pooled" else daily_ic(X, y, meta)
            for by in bys:
                tables.append(summarize_cells(cells, by).assign(level=level, horizon=horizon,
                                                                by="+".join(by) or "all"))
    table = pd.concat(tables, ignore_index=True)
    first = ["level", "horizon", "by", "asset", "tod_bucket", "feature"]
    return table[[c for c in first if c in table] + [c for c in table if c not in first]]


def pivot(signal: pd.DataFrame, level: str, horizon, by: str, value: str = "ic_mean") -> pd.DataFrame:
    """Feature x slice matrix (e.g. by='tod_bucket') for heatmaps and reports."""
    rows = signal[(signal["level"] == level) & (signal["horizon"] == horizon) & (signal["by"] == by)]
    return rows.pivot_table(index="feature", columns=by.split("+"), values=value)


def horizon_profile(signal: pd.DataFrame, level: str = "pooled") -> pd.DataFrame:
    """Mean cell IC of each feature at each horizon (does the signal fade with H?)."""
    rows = signal[(signal["level"] == level) & (signal["by"] == "all")]
    return rows.pivot_table(index="feature", columns="horizon", values="ic_mean")


# --------------------------------------------------------------------------
# staleness decay
# --------------------------------------------------------------------------
def _lag_within_session(X: pd.DataFrame, meta: pd.DataFrame, k: int) -> pd.DataFrame:
    """x_{t-k} within (asset, session). NaN unless the row k back is exactly k minutes earlier."""
    X = X.reset_index(drop=True)
    if k == 0:
        return X
    codes = pd.factorize(pd.MultiIndex.from_arrays([meta["asset"], meta["session"]]))[0]
    lagged = X.groupby(codes).shift(k)
    minute_back = pd.Series(meta["minute"].to_numpy()).groupby(codes).shift(k).to_numpy()
    lagged.loc[(meta["minute"].to_numpy() - minute_back) != k] = np.nan
    return lagged


def staleness_decay(X: pd.DataFrame, y, meta: pd.DataFrame, lags: Sequence[int] = (0, 1, 5, 15, 30, 60),
                    by: Sequence[str] = (), min_obs: int = 100) -> pd.DataFrame:
    """Cell IC of x_{t-k} with y_{t,H} for each lag k, plus the half-life per feature.

    Every lag is scored on the same rows (each session's first ``max(lags)``
    minutes are dropped), on deseasonalized x and y, in (asset, tod_bucket)
    cells over all sessions.

    Returns:
        A long table with columns (slice keys), ``feature``, ``lag``,
        ``ic_mean`` (mean over cells), and ``half_life_min``, the smallest
        lag where |IC| <= |IC(0)| / 2, linearly interpolated. NaN means the
        IC does not halve within the lags tried, i.e. the information is
        slow (typically day-level).
    """
    meta = meta.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    X_ds = deseasonalize(X, meta)
    y_ds = deseasonalize(y, meta)
    rows = (meta["minute"] >= max(lags)).to_numpy()
    tables = []
    for k in lags:
        lagged = _lag_within_session(X_ds, meta, k).loc[rows].reset_index(drop=True)
        cells = pooled_ic(lagged, y_ds[rows], meta.loc[rows].reset_index(drop=True), min_obs, deseason=False)
        tables.append(summarize_cells(cells, by)[list(by) + ["feature", "ic_mean"]].assign(lag=k))
    table = pd.concat(tables, ignore_index=True)
    keys = list(by) + ["feature"]

    def half_life(group: pd.DataFrame) -> float:
        g = group.sort_values("lag")
        ic0 = abs(g["ic_mean"].iloc[0])
        if not np.isfinite(ic0) or ic0 == 0:
            return np.nan
        lag, ic = g["lag"].to_numpy(float), g["ic_mean"].abs().to_numpy()
        below = np.flatnonzero(ic <= ic0 / 2)
        if not len(below):
            return np.nan
        i = below[0]
        return float(np.interp(ic0 / 2, [ic[i], ic[i - 1]], [lag[i], lag[i - 1]]))

    halves = table.groupby(keys)[["lag", "ic_mean"]].apply(half_life).rename("half_life_min").reset_index()
    return table.merge(halves, on=keys)


# --------------------------------------------------------------------------
# model-level accuracy by slice
# --------------------------------------------------------------------------
def model_slices(y, pred, baseline, meta: pd.DataFrame,
                 bys: Sequence[Sequence[str]] = (("asset",), ("tod_bucket",))) -> dict[str, pd.DataFrame]:
    """The model's regression metrics by slice.

    Uses ``intraday_vol.evaluation.metrics.metrics_by_group`` when it can be
    imported, so the numbers match the report. Otherwise it falls back to
    RMSE / QLIKE / Spearman / R² relative to the baseline.
    """
    frame = meta.copy()
    frame["y"], frame["pred"], frame["baseline"] = np.asarray(y, float), np.asarray(pred, float), np.asarray(baseline, float)
    try:
        from intraday_vol.evaluation.metrics import metrics_by_group
    except ImportError:
        metrics_by_group = None
    out = {}
    for by in bys:
        if metrics_by_group is not None:
            out["+".join(by)] = metrics_by_group(frame, list(by), "y", "pred", "baseline")
            continue
        rows = []
        for key, g in frame.dropna(subset=["y", "pred"]).groupby(list(by)):
            b = g.dropna(subset=["baseline"])
            rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))),
                         "rmse": float(np.sqrt(np.mean((g.y - g.pred) ** 2))),
                         "qlike": float(np.mean(qlike_loss(g.y.to_numpy(), g.pred.to_numpy()))),
                         "rank_corr": float(stats.spearmanr(g.y, g.pred).correlation),
                         "oos_r2": float(1 - np.sum((b.y - b.pred) ** 2) / np.sum((b.y - b.baseline) ** 2)) if len(b) else np.nan,
                         "n": len(g)})
        out["+".join(by)] = pd.DataFrame(rows)
    return out
