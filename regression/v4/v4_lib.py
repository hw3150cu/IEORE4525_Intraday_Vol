"""Regression on dataset-v4: three pipelines, leave-one-asset-out, high-volatility task.

Implements ``regression/v4/PROTOCOL_v4.md``. The building blocks are the same
as in PR #23 (Gram-matrix solvers, nested walk-forward penalty choice, the
team's walk-forward splitter); what changes is the data (``dataset-v4``), the
features (the team's 109-column linear basis, used as published), the
missing-value indicators (de-duplicated across all columns) and the three
training pipelines:

* ``per_asset`` -- one model per asset (pipeline i);
* ``pooled``    -- one model, common intercept, no asset information (ii);
* ``within``    -- one model with asset effects, the within estimator (iii).

July is not used in the protocol's runs: :func:`load_v4` keeps months up to June by default and
checks it. The one exception is the single July pass fixed in the ``PROTOCOL_v4.md`` addendum,
which ``july_v4.py`` runs through the same loader with ``last_month="2021-07"``.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO, REPO / "regression", REPO / "regression" / "OLS"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ols_lib as L  # noqa: E402
import penalized_lib as P  # noqa: E402

RELEASE = "dataset-v4"
LOCAL_PARQUET = "build/dataset-v4/feature_dataset_all.parquet"
LAST_MONTH = "2021-06"            # default cut-off; only july_v4.py (PROTOCOL_v4.md addendum) asks for July
ALLOWED_LAST_MONTHS = ("2021-06", "2021-07")   # never August or later
PIPELINES = ("per_asset", "pooled", "within")
MODELS = ("ols", "lasso", "ridge")
SWEEP_CAP = 200_000
GAP_TOL = 1e-10

#: Frozen copy of the team's ``intraday_vol.api.LINEAR_BASIS_FEATURE_COLUMNS``
#: (PR #36, dataset-v4). :func:`check_feature_list` asserts it is unchanged.
LINEAR_BASIS = (
    "minutes_since_open", "day_of_week", "tod_sin", "tod_cos", "tod_sin2", "tod_cos2",
    "tod_sin3", "tod_cos3", "Trade Stale Indicator", "Bid-Ask Stale Indicator",
    "ret_1m", "ret_5m", "ret_15m", "ret_30m", "mid_ret_1m", "mid_ret_5m", "mid_ret_15m",
    "dist_from_high_5m", "dist_from_low_5m", "dist_from_high_15m", "dist_from_low_15m",
    "dist_from_high_30m", "dist_from_low_30m", "volume_accel_5m", "volume_accel_15m",
    "volume_accel_30m", "spread_chg_1m", "spread_chg_5m", "qa_volume_imbalance",
    "qa_ticks_imbalance", "qa_volume_imbalance_mean_5m", "qa_volume_imbalance_mean_15m",
    "qa_volume_imbalance_mean_30m", "qa_ticks_imbalance_mean_5m",
    "qa_ticks_imbalance_mean_15m", "qa_ticks_imbalance_mean_30m", "ret1m_autocorr_15m",
    "ret1m_autocorr_30m", "rskew_15m", "rkurt_15m", "rskew_30m", "rkurt_30m",
    "spread_zscore_15m", "spread_zscore_30m", "xasset_ret_mean", "xasset_logrv_mean",
    "xasset_ret_dispersion", "xasset_logrv_dispersion", "log_rv_5m", "log_rv_15m",
    "log_rv_30m", "log_rv_60m", "log_rv5m_lag1d", "log_rv15m_lag1d", "log_rv30m_lag1d",
    "log_rv_day_rate", "log_range_5m", "log_range_15m", "log_range_30m",
    "log_rv_tod_ratio_5m", "log_rv_tod_ratio_15m", "log_rv_tod_ratio_30m",
    "xasset_logrv_mean_x_session", "log1p_ticks_sum_5m", "log1p_ticks_sum_15m",
    "log1p_ticks_sum_30m", "log1p_volume_sum_5m", "log1p_volume_sum_15m",
    "log1p_volume_sum_30m", "log1p_value_sum_5m", "log1p_value_sum_15m",
    "log1p_value_sum_30m", "log_volume_tod_ratio", "log1p_avg_trade_size_mean_5m",
    "log1p_avg_trade_size_mean_15m", "log1p_avg_trade_size_mean_30m", "log_spread",
    "log_spread_mean_5m", "log_spread_mean_15m", "log_spread_mean_30m",
    "log_spread_std_5m", "log_spread_std_15m", "log_spread_std_30m", "log_abs_ret_1m",
    "log_abs_ret_5m", "log_abs_ret_15m", "log_abs_ret_30m", "log_abs_overnight_gap",
    "neg_ret_5m", "neg_ret_15m", "neg_ret_30m", "log_rs_pos_15m", "log_rs_neg_15m",
    "signed_sv_ratio_15m", "log_bv_15m", "log_jump_ratio_15m", "log_rq_15m",
    "log_rs_pos_30m", "log_rs_neg_30m", "signed_sv_ratio_30m", "log_bv_30m",
    "log_jump_ratio_30m", "log_rq_30m", "log_mid_rv_5m", "log_mid_rv_15m",
    "log_mid_rv_30m", "log_rv_prev_day", "log_rv_5d_mean", "log_rv_20d_mean",
)
TARGETS = tuple(f"{p}_h{H}" for H in L.HORIZONS for p in ("rv", "target", "target_valid"))
BACKWARD = tuple(f"rv_{H}m" for H in L.HORIZONS)


def check_feature_list() -> bool | None:
    """True if the team's constant is importable and equal; None if not importable."""
    try:
        from intraday_vol.api import LINEAR_BASIS_FEATURE_COLUMNS as team
    except ImportError:
        return None
    if tuple(team) != LINEAR_BASIS:
        raise AssertionError("LINEAR_BASIS differs from intraday_vol.api.LINEAR_BASIS_FEATURE_COLUMNS")
    return True


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def drop_lockbox(df: pd.DataFrame, last_month: str = LAST_MONTH) -> pd.DataFrame:
    """Keep rows up to ``last_month`` (June by default), add date/month, sort by time then asset."""
    if last_month not in ALLOWED_LAST_MONTHS:          # explicit raise: must survive python -O
        raise RuntimeError(f"last_month must be one of {ALLOWED_LAST_MONTHS}, not {last_month!r}")
    ts = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]))
    local = ts.tz_convert("America/New_York") if ts.tz is not None else ts
    end = (pd.Period(last_month, "M") + 1).strftime("%Y-%m")
    keep = np.asarray(local < pd.Timestamp(end + "-01", tz=local.tz))
    out = df.loc[keep].copy()
    out["timestamp"] = ts[keep]
    out = out.sort_values(["timestamp", "asset"], kind="stable").reset_index(drop=True)
    local = pd.DatetimeIndex(out["timestamp"])
    local = local.tz_convert("America/New_York") if local.tz is not None else local
    out["date"] = local.date
    out["month"] = local.strftime("%Y-%m")
    if not out["month"].max() <= last_month:
        raise RuntimeError(f"rows after {last_month} loaded (lockbox)")
    return out


def load_v4(repo: Path = REPO, parquet_path: str | Path | None = None,
            last_month: str = LAST_MONTH) -> pd.DataFrame:
    """dataset-v4 rows from January to ``last_month`` (June by default) with the 109 basis
    columns, targets and backward RVs."""
    cols = ["timestamp", "asset", *LINEAR_BASIS, *TARGETS, *BACKWARD]
    path = Path(parquet_path) if parquet_path is not None else Path(repo) / LOCAL_PARQUET
    if path.exists():
        try:
            from intraday_vol.api import read_parquet_robust
        except ImportError:
            read_parquet_robust = None
        df = (
            read_parquet_robust(path, columns=cols)
            if read_parquet_robust
            else pd.read_parquet(path, columns=cols)
        )
    elif parquet_path is not None:
        raise FileNotFoundError(path)
    else:
        from intraday_vol.api import load_dataset   # needs the dataset-v4 API (PR #36)
        df = load_dataset(release=RELEASE, columns=[c for c in cols if c != "timestamp"]).reset_index()
    return drop_lockbox(df, last_month)


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[list(LINEAR_BASIS)].to_numpy(np.float32, copy=True)


# --------------------------------------------------------------------------
# one fitted design: preprocessing on training rows, Gram matrix, validation design
# --------------------------------------------------------------------------
@dataclass
class Design:
    month: str
    horizon: int
    pipeline: str
    cols: list
    sd: np.ndarray
    G: np.ndarray            # Z'Z on training rows
    b: np.ndarray            # Z'y~ on training rows
    yy: float                # y~'y~ on training rows
    n_train: int
    Zv: np.ndarray           # validation design, float32
    mu_y_v: np.ndarray       # training target mean of each validation row's unit
    rows_v: np.ndarray       # positions of the validation rows in the frame
    y_v: np.ndarray
    base_v: np.ndarray
    asset_v: np.ndarray
    liquid_v: np.ndarray
    date_v: np.ndarray
    flags_dropped: int = 0   # indicators dropped as exact duplicates of another one


def _unit_means(V: np.ndarray, codes: np.ndarray, n_units: int, fallback: np.ndarray,
                min_rows: int) -> np.ndarray:
    """nan-mean of V's columns per unit; units with fewer than min_rows rows use ``fallback``."""
    out = np.tile(fallback, (n_units, 1))
    for u in range(n_units):
        m = codes == u
        if m.sum() >= min_rows:
            with np.errstate(invalid="ignore"):
                mu = np.nanmean(V[m], axis=0)
            out[u] = np.where(np.isfinite(mu), mu, fallback)
    return out


def fit_design(df: pd.DataFrame, X: np.ndarray, tr: np.ndarray, va: np.ndarray, H: int,
               mode: str, month: str = "", mean_rows: np.ndarray | None = None,
               min_unit_rows: int = L.MIN_ASSET_ROWS) -> Design:
    """Fit preprocessing on rows ``tr`` and build the design for rows ``va``.

    ``mode`` is ``"within"`` (asset means, pipeline iii) or ``"pooled"`` (one
    mean; pipelines i and ii -- pipeline i passes one asset's rows).
    ``mean_rows`` (leave-one-asset-out, within mode) are extra rows -- the
    held-out asset's own earlier rows -- used only for that asset's means.
    """
    assert mode in ("within", "pooled")
    Xt = X[tr].astype(np.float64)
    Xv = X[va].astype(np.float64)
    Xm = X[mean_rows].astype(np.float64) if mean_rows is not None else None
    p = Xt.shape[1]
    cols = list(LINEAR_BASIS)

    # 1. winsorize non-binary columns at training quantiles
    fin = np.isfinite(Xt)
    binary = np.array([np.isin(Xt[fin[:, j], j], (0.0, 1.0)).all() for j in range(p)])
    cont = ~binary
    with np.errstate(all="ignore"):
        lo, hi = np.nanquantile(Xt[:, cont], L.WINSOR, axis=0)
    for A in (Xt, Xv, Xm):
        if A is not None:
            A[:, cont] = np.clip(A[:, cont], lo, hi)

    # 2. missing-value indicators, de-duplicated across ALL columns by training pattern
    nan_t = np.isnan(Xt)
    flags, seen, dropped = [], set(), 0
    for j in np.flatnonzero(nan_t.mean(axis=0) > L.NAN_FLAG_MIN):
        key = np.packbits(nan_t[:, j]).tobytes()
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        flags.append(j)
    if flags:
        Xt = np.hstack([Xt, nan_t[:, flags].astype(np.float64)])
        Xv = np.hstack([Xv, np.isnan(Xv[:, flags]).astype(np.float64)])
        if Xm is not None:
            Xm = np.hstack([Xm, np.isnan(Xm[:, flags]).astype(np.float64)])
        cols += [cols[j] + "__nan" for j in flags]

    # 3. demeaning: per asset (within) or pooled; NaN -> unit mean -> 0
    yt = df[f"target_h{H}"].to_numpy(np.float64)[tr]
    with np.errstate(invalid="ignore"):
        pooled_x = np.nanmean(Xt, axis=0)
    pooled_x = np.where(np.isfinite(pooled_x), pooled_x, 0.0)
    pooled_y = np.array([yt.mean()])
    if mode == "within":
        assets = sorted(df["asset"].unique())
        code = {a: i for i, a in enumerate(assets)}
        ct = df["asset"].to_numpy()[tr]
        ct = np.array([code[a] for a in ct]) if len(ct) else np.zeros(0, int)
        cv = np.array([code[a] for a in df["asset"].to_numpy()[va]])
        Vx, Vy, cu = Xt, yt[:, None], ct
        if Xm is not None and len(Xm):
            cm = np.array([code[a] for a in df["asset"].to_numpy()[mean_rows]])
            Vx = np.vstack([Xt, Xm])
            Vy = np.vstack([yt[:, None], df[f"target_h{H}"].to_numpy(np.float64)[mean_rows][:, None]])
            cu = np.r_[ct, cm]
        mx = _unit_means(Vx, cu, len(assets), pooled_x, min_unit_rows)
        my = _unit_means(Vy, cu, len(assets), pooled_y, min_unit_rows)[:, 0]
    else:
        ct = np.zeros(tr.sum(), int)
        cv = np.zeros(va.sum(), int)
        mx, my = pooled_x[None, :], pooled_y
    Xt -= mx[ct]
    Xv -= mx[cv]
    Xt[np.isnan(Xt)] = 0.0
    Xv[np.isnan(Xv)] = 0.0

    # 4. standardize with the training sd
    sd = Xt.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xt /= sd
    Xv /= sd
    y_tilde = yt - my[ct]

    rows_v = np.flatnonzero(va)
    return Design(
        month=month, horizon=H, pipeline=mode, cols=cols, sd=sd,
        G=Xt.T @ Xt, b=Xt.T @ y_tilde, yy=float(y_tilde @ y_tilde), n_train=int(tr.sum()),
        Zv=Xv.astype(np.float32), mu_y_v=my[cv], rows_v=rows_v,
        y_v=df[f"target_h{H}"].to_numpy(np.float64)[va],
        base_v=np.log(df[f"rv_{H}m"].to_numpy(np.float64)[va] + L.EPS),
        asset_v=df["asset"].to_numpy()[va],
        liquid_v=~np.isin(df["asset"].to_numpy()[va], L.ILLIQUID),
        date_v=df["date"].to_numpy()[va],
        flags_dropped=dropped,
    )


# --------------------------------------------------------------------------
# solvers (objective scaled by 1/n: Q = G/n, c = b/n)
# --------------------------------------------------------------------------
try:
    from sklearn.linear_model._cd_fast import enet_coordinate_descent_gram as _cd_gram
except ImportError:          # pragma: no cover - fall back to the PR #23 Python solver
    _cd_gram = None


def lasso_cd(Q: np.ndarray, c: np.ndarray, yy_n: float, lam: float, beta0: np.ndarray):
    """Minimise b'Qb/2 - c'b + lam*|b|_1 by cyclic coordinate descent; (beta, converged).

    Uses scikit-learn's compiled Gram routine (stop: duality gap < GAP_TOL * yy_n)
    when available, otherwise the PR #23 Python solver.
    """
    if _cd_gram is None:
        return P._lasso_cd(Q, c, lam, np.array(beta0, dtype=np.float64))
    w = np.ascontiguousarray(beta0, dtype=np.float64).copy()
    y = np.array([np.sqrt(max(yy_n, 1e-300))])          # the routine only uses y'y
    with warnings.catch_warnings():                      # non-convergence is returned and logged
        warnings.simplefilter("ignore")
        w, gap, tol, n_iter = _cd_gram(w, float(lam), 0.0, np.ascontiguousarray(Q, dtype=np.float64),
                                       np.ascontiguousarray(c, dtype=np.float64), y, SWEEP_CAP, GAP_TOL,
                                       np.random.RandomState(0), False, False)
    return np.asarray(w), bool(gap <= tol)


def path(model: str, d: Design, grid: np.ndarray):
    """Coefficients for every lambda (rows follow ``grid``) and the lambdas that did not converge."""
    Q, c = d.G / max(d.n_train, 1), d.b / max(d.n_train, 1)
    p = len(c)
    out = np.empty((len(grid), p))
    bad = []
    if model == "ridge":
        for i, lam in enumerate(grid):
            out[i] = (np.linalg.lstsq(Q, c, rcond=None)[0] if lam == 0
                      else np.linalg.solve(Q + lam * np.eye(p), c))
        return out, bad
    beta = np.zeros(p)
    for i in np.argsort(grid)[::-1]:
        if grid[i] == 0:
            out[i] = np.linalg.lstsq(Q, c, rcond=None)[0]
        else:
            beta, ok = lasso_cd(Q, c, d.yy / max(d.n_train, 1), grid[i], beta)
            if not ok:
                bad.append(float(grid[i]))
            out[i] = beta
    return out, bad


def predict(d: Design, beta: np.ndarray) -> np.ndarray:
    return d.mu_y_v + d.Zv.astype(np.float64) @ beta


def train_rmse(d: Design, beta: np.ndarray) -> float:
    """In-sample RMSE on the (demeaned) training target, from the stored Gram matrix."""
    sse = d.yy - 2 * beta @ d.b + beta @ d.G @ beta
    return float(np.sqrt(max(sse, 0.0) / max(d.n_train, 1)))


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
forecast_metrics = L.forecast_metrics
diebold_mariano = L.diebold_mariano


def dm_between(y, pred_a, pred_b, dates, lags=5):
    """DM test of a against b: positive t means a has lower squared error."""
    return L.diebold_mariano(y, pred_a, pred_b, dates, lags)


def high_vol_probability(pred: np.ndarray, log_threshold: np.ndarray, sigma) -> np.ndarray:
    """P(y >= log threshold) under a Gaussian error with sd ``sigma`` around the forecast."""
    return stats.norm.sf((log_threshold - pred) / sigma)


def brier(y01: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y01) ** 2))
