"""OLS with group-wise forward selection under walk-forward validation.

Implements regression/PROTOCOL.md. The pipeline is:

1. ``load_frame`` reads the dataset and drops July onward, so the lockbox
   month is never in memory.
2. ``build_group_features`` applies the fixed row-wise transforms (no fitted
   parameters, so it is safe to run on all rows at once).
3. ``prepare_fold`` fits every statistic (winsor limits, per-asset means,
   missing-value indicators, standard deviations) on one fold's training rows
   and stores the Gram matrix ``Z'Z`` and ``Z'y``. Any subset of columns can
   then be solved exactly without touching the data again.
4. ``Evaluator`` scores feature-group subsets, caches them and logs every
   evaluation; ``forward_select`` and ``nested_selection`` implement the
   selection rule and its honest (nested) estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from intraday_vol.targets.forward_rv import TARGET_EPS
from intraday_vol.validation.walk_forward import monthly_walk_forward_splits

EPS = TARGET_EPS
HORIZONS = (5, 15, 30)
ILLIQUID = ("TGP", "USX")
SELECTION_MONTHS = ("2021-03", "2021-04", "2021-05", "2021-06")
INNER_MONTHS = ("2021-02",) + SELECTION_MONTHS
TEST_MONTH = "2021-07"
MIN_ASSET_ROWS = 2000
WINSOR = (0.005, 0.995)
NAN_FLAG_MIN = 0.001
GAIN_MIN = 0.002
CONSISTENCY = 0.75
GROUP_ORDER = ("memory", "seasonal", "market", "daily_lag", "range",
               "activity", "liquidity", "return_shape")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
DATASET_RELEASE = "dataset-v3"     # the frozen release every committed regression result uses
LOCAL_PARQUET = "build/dataset/feature_dataset_all.parquet"


def read_dataset(repo: Path, parquet_path: str | Path | None = None) -> pd.DataFrame:
    """The ``dataset-v3`` feature table with a ``timestamp`` column.

    Order of sources: an explicit ``parquet_path``; the local build at
    ``<repo>/build/dataset/feature_dataset_all.parquet``; otherwise the team's
    canonical loader (``intraday_vol.api.load_dataset``), which downloads and
    caches the release files. Parquet files are read with the loader's
    ``read_parquet_robust`` when it is available (pandas 3 timezone fix).
    """
    try:
        from intraday_vol.api import load_dataset, read_parquet_robust
    except ImportError:                       # branch without the canonical loader
        load_dataset = read_parquet_robust = None
    path = Path(parquet_path) if parquet_path is not None else Path(repo) / LOCAL_PARQUET
    if path.exists():
        return read_parquet_robust(path) if read_parquet_robust else pd.read_parquet(path)
    if parquet_path is not None:
        raise FileNotFoundError(path)
    if load_dataset is None:
        raise FileNotFoundError(
            f"{path} not found and intraday_vol.api.load_dataset is not available: "
            "build the dataset or merge main, which provides the canonical loader")
    try:
        df = load_dataset(release=DATASET_RELEASE)
    except TypeError:                         # loader version whose only release is dataset-v3
        df = load_dataset()
    return df.reset_index()


def load_frame(repo: Path, open_lockbox: bool = False,
               parquet_path: str | Path | None = None) -> pd.DataFrame:
    """Dataset rows sorted by time then asset.

    By default only rows before the lockbox month are kept. ``open_lockbox``
    is used once, by the final July test, and keeps rows through July
    (August stays excluded). The data come from :func:`read_dataset`.
    """
    df = read_dataset(repo, parquet_path)
    ts = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]))
    local = ts.tz_convert("America/New_York") if ts.tz is not None else ts
    end = (pd.Period(TEST_MONTH, "M") + 1).strftime("%Y-%m") if open_lockbox else TEST_MONTH
    keep = local < pd.Timestamp(end + "-01", tz=local.tz)
    df = df.loc[np.asarray(keep)].copy()
    df["timestamp"] = ts[np.asarray(keep)]
    df = df.sort_values(["timestamp", "asset"], kind="stable").reset_index(drop=True)
    local = pd.DatetimeIndex(df["timestamp"])
    local = local.tz_convert("America/New_York") if local.tz is not None else local
    df["date"] = local.date
    df["month"] = local.strftime("%Y-%m")
    return df


def _log(x, c):
    return np.log(np.clip(np.asarray(x, dtype=np.float64), 0, None) + c)


def build_group_features(df: pd.DataFrame):
    """Row-wise transformed features.

    Returns:
        F: float32 frame of every candidate feature.
        groups: group name -> list of column names.
        binary: set of 0/1 columns (not winsorized).
    """
    m = df["minutes_since_open"].astype(float).to_numpy()
    f, groups, binary = {}, {g: [] for g in GROUP_ORDER}, set()

    def add(group, name, values, is_binary=False):
        f[name] = np.asarray(values, dtype=np.float64)
        groups[group].append(name)
        if is_binary:
            binary.add(name)

    col = lambda c: df[c].astype(float).to_numpy()

    # memory (HAR): log RV at several windows, plus the day-so-far rate
    for w in (5, 15, 30, 60):
        add("memory", f"lrv_{w}m", _log(col(f"rv_{w}m"), EPS))
    add("memory", "day_rate", _log(col("rv_day_so_far"), EPS) - 0.5 * np.log(np.maximum(m, 1)))

    # seasonal: time-of-day harmonics and weekday dummies (Monday = reference)
    for c in ("tod_sin", "tod_cos", "tod_sin2", "tod_cos2", "tod_sin3", "tod_cos3"):
        add("seasonal", c, col(c))
    dow = df["day_of_week"].astype(int).to_numpy()
    for d in range(1, 5):
        add("seasonal", f"dow_{d}", (dow == d).astype(float), is_binary=True)

    # market: other assets at the same minute
    add("market", "xasset_logrv_mean", col("xasset_logrv_mean"))
    add("market", "xasset_logrv_dispersion", col("xasset_logrv_dispersion"))
    add("market", "l_xasset_ret_dispersion", _log(col("xasset_ret_dispersion"), EPS))
    add("market", "l_abs_xasset_ret", _log(np.abs(col("xasset_ret_mean")), EPS))
    add("market", "xlogrv_x_session", col("xasset_logrv_mean") * m / 390.0)

    # daily_lag: yesterday at this minute and the time-of-day ratio
    for w in (5, 15, 30):
        add("daily_lag", f"lrv{w}m_lag1d", _log(col(f"rv{w}m_lag1d"), EPS))
    for w in (5, 15, 30):
        add("daily_lag", f"l_rv_tod_ratio_{w}m", _log(col(f"rv_tod_ratio_{w}m"), 0.01))

    # range
    for w in (5, 15, 30):
        add("range", f"lrange_{w}m", _log(col(f"range_{w}m"), EPS))

    # activity
    for w in (5, 15, 30):
        add("activity", f"l_ticks_{w}m", np.log1p(np.clip(col(f"ticks_sum_{w}m"), 0, None)))
        add("activity", f"l_volume_{w}m", np.log1p(np.clip(col(f"volume_sum_{w}m"), 0, None)))
    add("activity", "l_trade_size_15m", np.log1p(np.clip(col("avg_trade_size_mean_15m"), 0, None)))
    for w in (5, 15, 30):
        add("activity", f"volume_accel_{w}m", col(f"volume_accel_{w}m"))
    add("activity", "l_volume_tod_ratio", _log(col("volume_tod_ratio"), 0.01))

    # liquidity
    add("liquidity", "l_spread", _log(col("spread"), EPS))
    for w in (5, 15, 30):
        add("liquidity", f"l_spread_mean_{w}m", _log(col(f"spread_mean_{w}m"), EPS))
        add("liquidity", f"l_spread_std_{w}m", _log(col(f"spread_std_{w}m"), EPS))
    for w in (15, 30):
        add("liquidity", f"spread_zscore_{w}m", col(f"spread_zscore_{w}m"))
        add("liquidity", f"qa_volume_imbalance_mean_{w}m", col(f"qa_volume_imbalance_mean_{w}m"))
        add("liquidity", f"qa_ticks_imbalance_mean_{w}m", col(f"qa_ticks_imbalance_mean_{w}m"))
    add("liquidity", "stale_trade", col("Trade Stale Indicator"), is_binary=True)
    add("liquidity", "stale_quote", col("Bid-Ask Stale Indicator"), is_binary=True)

    # return_shape
    add("return_shape", "ret_15m", col("ret_15m"))
    for w in (5, 15, 30):
        add("return_shape", f"l_absret_{w}m", _log(np.abs(col(f"ret_{w}m")), EPS))
    for c in ("rskew_15m", "rskew_30m", "rkurt_15m", "rkurt_30m",
              "ret1m_autocorr_15m", "ret1m_autocorr_30m",
              "dist_from_high_15m", "dist_from_low_15m", "dist_from_high_30m", "dist_from_low_30m"):
        add("return_shape", c, col(c))
    for c in ("vol_ratio_5_15", "vol_ratio_5_30", "vol_ratio_15_30"):
        add("return_shape", f"l_{c}", _log(col(c), 0.01))
    add("return_shape", "abs_overnight_gap", np.abs(col("overnight_gap_ret")))

    F = pd.DataFrame(f).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return F, groups, binary


# --------------------------------------------------------------------------
# one fold: fit preprocessing on train, store sufficient statistics
# --------------------------------------------------------------------------
@dataclass
class FoldData:
    month: str
    horizon: int
    cols: list            # column names, anchor first
    col_group: list       # group of each column ("anchor" for the first)
    sd: np.ndarray        # training sd of each column (coefficient units)
    G: np.ndarray         # Z'Z on training rows
    b: np.ndarray         # Z'y on training rows
    n_train: int
    Zv: np.ndarray        # validation design (float32)
    mu_y_v: np.ndarray    # per-asset training target mean, per validation row
    y_v: np.ndarray
    base_v: np.ndarray
    asset_v: np.ndarray
    liquid_v: np.ndarray
    date_v: np.ndarray
    minute_v: np.ndarray
    train: dict | None = None   # Zt, y_tilde, dates (only when keep_train)


def scored_rows(df: pd.DataFrame, H: int) -> np.ndarray:
    return (df[f"target_valid_h{H}"].fillna(False).astype(bool).to_numpy()
            & df[f"rv_{H}m"].notna().to_numpy())


def fold_masks(df: pd.DataFrame, months=INNER_MONTHS) -> dict:
    """month -> (train_mask, val_mask), from the team's walk-forward splitter."""
    index = pd.DatetimeIndex(df["timestamp"])
    folds = monthly_walk_forward_splits(index, val_months=list(months),
                                        test_month=TEST_MONTH, embargo_minutes=30)
    return {months[f.fold - 1]: (f.train_mask, f.val_mask) for f in folds}


def _asset_means(X: np.ndarray, codes: np.ndarray, n_codes: int, counts: np.ndarray):
    """Per-asset nan-mean; assets with too few rows (or none) fall back to the pooled mean."""
    means = pd.DataFrame(X).groupby(codes).mean().reindex(range(n_codes)).to_numpy(copy=True)
    pooled = np.nanmean(X, axis=0)
    pooled = np.where(np.isfinite(pooled), pooled, 0.0)
    thin = counts < MIN_ASSET_ROWS
    means[thin] = pooled
    return np.where(np.isfinite(means), means, pooled)


def prepare_fold(df, F, groups, binary, masks, month, H, keep_train=False,
                 train_filter=None, group_order=GROUP_ORDER) -> FoldData:
    ok = scored_rows(df, H)
    train_mask, val_mask = masks[month]
    tr = train_mask & ok
    if train_filter is not None:
        tr = tr & train_filter
    va = val_mask & ok

    anchor = f"lrv_{H}m"
    cols = [anchor] + [c for g in group_order for c in groups[g] if c != anchor]
    col_group = ["anchor"] + [g for g in group_order for c in groups[g] if c != anchor]
    cont = np.array([c not in binary for c in cols])

    Xt = F.loc[tr, cols].to_numpy(np.float64, copy=True)
    Xv = F.loc[va, cols].to_numpy(np.float64, copy=True)

    # 1. winsorize continuous columns at training quantiles
    lo, hi = np.nanquantile(Xt[:, cont], WINSOR, axis=0)
    Xt[:, cont] = np.clip(Xt[:, cont], lo, hi)
    Xv[:, cont] = np.clip(Xv[:, cont], lo, hi)

    # 2. missing-value indicators, decided on training rows, deduplicated within group
    nan_t, nan_v = np.isnan(Xt), np.isnan(Xv)
    flag_cols, flag_groups, ft, fv, seen = [], [], [], [], set()
    for j in np.flatnonzero(nan_t.mean(axis=0) > NAN_FLAG_MIN):
        key = (col_group[j], np.packbits(nan_t[:, j]).tobytes())
        if key in seen:
            continue
        seen.add(key)
        flag_cols.append(cols[j] + "__nan")
        flag_groups.append(col_group[j])
        ft.append(nan_t[:, j])
        fv.append(nan_v[:, j])
    if flag_cols:
        Xt = np.hstack([Xt, np.column_stack(ft).astype(np.float64)])
        Xv = np.hstack([Xv, np.column_stack(fv).astype(np.float64)])
    cols, col_group = cols + flag_cols, col_group + flag_groups

    # 3. within-asset demeaning (training means); NaN -> asset mean -> 0
    assets = sorted(df["asset"].unique())
    code_of = {a: i for i, a in enumerate(assets)}
    ct = df.loc[tr, "asset"].map(code_of).to_numpy()
    cv = df.loc[va, "asset"].map(code_of).to_numpy()
    counts = np.bincount(ct, minlength=len(assets))
    mx = _asset_means(Xt, ct, len(assets), counts)
    yt = df.loc[tr, f"target_h{H}"].to_numpy(np.float64)
    my = _asset_means(yt[:, None], ct, len(assets), counts)[:, 0]
    Xt -= mx[ct]
    Xv -= mx[cv]
    Xt[np.isnan(Xt)] = 0.0
    Xv[np.isnan(Xv)] = 0.0

    # 4. standardize with training sd
    sd = Xt.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xt /= sd
    Xv /= sd

    y_tilde = yt - my[ct]
    fd = FoldData(
        month=month, horizon=H, cols=cols, col_group=col_group, sd=sd,
        G=Xt.T @ Xt, b=Xt.T @ y_tilde, n_train=int(tr.sum()),
        Zv=Xv.astype(np.float32), mu_y_v=my[cv],
        y_v=df.loc[va, f"target_h{H}"].to_numpy(np.float64),
        base_v=np.log(df.loc[va, f"rv_{H}m"].to_numpy(np.float64) + EPS),
        asset_v=df.loc[va, "asset"].to_numpy(),
        liquid_v=~df.loc[va, "asset"].isin(ILLIQUID).to_numpy(),
        date_v=df.loc[va, "date"].to_numpy(),
        minute_v=df.loc[va, "minutes_since_open"].to_numpy(),
    )
    if keep_train:
        fd.train = {"Z": Xt, "y": y_tilde, "date": df.loc[tr, "date"].to_numpy()}
    return fd


# --------------------------------------------------------------------------
# fitting and scoring subsets
# --------------------------------------------------------------------------
def column_index(fd: FoldData, groups) -> np.ndarray:
    keep = {"anchor", *groups}
    return np.array([i for i, g in enumerate(fd.col_group) if g in keep])


def solve(fd: FoldData, groups):
    idx = column_index(fd, groups)
    beta = np.linalg.lstsq(fd.G[np.ix_(idx, idx)], fd.b[idx], rcond=None)[0]
    pred = fd.mu_y_v + fd.Zv[:, idx].astype(np.float64) @ beta
    return idx, beta, pred


class Evaluator:
    """Scores feature-group subsets on stored folds; caches and logs every evaluation."""

    def __init__(self, store: dict):
        self.store = store
        self.cache = {}
        self.log = []

    def evaluate(self, groups, month, H, purpose=""):
        key = (frozenset(groups), month, H)
        if key not in self.cache:
            fd = self.store[(month, H)]
            _, _, pred = solve(fd, groups)
            e2, b2, liq = (fd.y_v - pred) ** 2, (fd.y_v - fd.base_v) ** 2, fd.liquid_v
            self.cache[key] = dict(sse_liq=e2[liq].sum(), base_liq=b2[liq].sum(), n_liq=int(liq.sum()),
                                   sse_all=e2.sum(), base_all=b2.sum(), n_all=len(e2))
        rec = dict(groups="+".join(g for g in GROUP_ORDER if g in groups) or "anchor",
                   month=month, H=H, purpose=purpose, **self.cache[key])
        self.log.append(rec)
        return self.cache[key]

    def score(self, groups, months, purpose=""):
        """(score, per-month score): R2_oos vs baseline on liquid rows, averaged over H."""
        pooled, monthly = [], {m: [] for m in months}
        for H in HORIZONS:
            r = [self.evaluate(groups, m, H, purpose) for m in months]
            pooled.append(1 - sum(x["sse_liq"] for x in r) / sum(x["base_liq"] for x in r))
            for m, x in zip(months, r):
                monthly[m].append(1 - x["sse_liq"] / x["base_liq"])
        return float(np.mean(pooled)), {m: float(np.mean(v)) for m, v in monthly.items()}


def forward_select(ev: Evaluator, months, purpose="selection"):
    """Greedy group-wise forward selection (PROTOCOL.md section 5)."""
    chosen = []
    cur, cur_m = ev.score(chosen, months, purpose)
    need = math.ceil(CONSISTENCY * len(months))
    path = [dict(step=0, added="anchor", score=cur, gain=np.nan, months_improved=np.nan, eligible=True)]
    while True:
        cands = []
        for g in GROUP_ORDER:
            if g in chosen:
                continue
            s, s_m = ev.score(chosen + [g], months, purpose)
            improved = sum(s_m[m] > cur_m[m] for m in months)
            cands.append((g, s, s - cur, improved, (s - cur >= GAIN_MIN) and improved >= need, s_m))
        eligible = [c for c in cands if c[4]]
        for g, s, gain, imp, ok, _ in cands:
            path.append(dict(step=len(chosen) + 1, added=g, score=s, gain=gain,
                             months_improved=imp, eligible=ok, candidate=True))
        if not eligible:
            break
        g, s, gain, imp, _, s_m = max(eligible, key=lambda c: c[2])
        chosen.append(g)
        cur, cur_m = s, s_m
        path.append(dict(step=len(chosen), added=g, score=s, gain=gain,
                         months_improved=imp, eligible=True, candidate=False))
    return chosen, pd.DataFrame(path)


def nested_selection(ev: Evaluator, outer=SELECTION_MONTHS, inner_pool=INNER_MONTHS):
    """For each outer month, select on earlier months only, then score on that month."""
    rows = []
    for k in outer:
        inner = [m for m in inner_pool if m < k]
        chosen, _ = forward_select(ev, inner, purpose=f"nested<{k}")
        for H in HORIZONS:
            r = ev.evaluate(chosen, k, H, purpose=f"nested-score {k}")
            rows.append(dict(outer_month=k, inner_months=",".join(inner),
                             chosen="+".join(chosen) or "anchor", H=H, **r))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# metrics and tests
# --------------------------------------------------------------------------
def forecast_metrics(y, pred, base):
    d = y - pred
    q = np.exp(2 * d) - 2 * d - 1
    slope = np.polyfit(pred, y, 1)[0]
    return dict(n=len(y), mae=float(np.mean(np.abs(d))), rmse=float(np.sqrt(np.mean(d ** 2))),
                r2_oos=float(1 - np.sum(d ** 2) / np.sum((y - base) ** 2)),
                bias=float(np.mean(pred - y)), qlike_median=float(np.median(q)),
                spearman=float(stats.spearmanr(pred, y)[0]), mz_slope=float(slope))


def diebold_mariano(y, pred, base, dates, lags=5):
    """DM test on daily mean squared-error differentials (baseline - model), Newey-West variance.

    ``p_value`` uses the normal distribution; ``p_value_t`` uses Student's t with
    days - 1 degrees of freedom (Harvey, Leybourne and Newbold, 1997), which is
    the one to quote for short samples such as the 21 July days.
    """
    diff = pd.Series((y - base) ** 2 - (y - pred) ** 2).groupby(dates).mean().to_numpy()
    n, mu = len(diff), diff.mean()
    u = diff - mu
    var = u @ u / n
    for L in range(1, lags + 1):
        var += 2 * (1 - L / (lags + 1)) * (u[L:] @ u[:-L]) / n
    t = mu / np.sqrt(var / n)
    return dict(days=n, mean_gain=float(mu), t_stat=float(t), p_value=float(2 * stats.norm.sf(abs(t))),
                p_value_t=float(2 * stats.t.sf(abs(t), df=n - 1)))


def clustered_se(fd: FoldData, idx, beta):
    """Classical and day-clustered standard errors for a fold's training fit."""
    Z, y, dates = fd.train["Z"][:, idx], fd.train["y"], fd.train["date"]
    u = y - Z @ beta
    bread = np.linalg.pinv(Z.T @ Z)
    n, k = Z.shape
    se_ols = np.sqrt(np.diag(bread) * (u @ u) / (n - k))
    S = pd.DataFrame(Z * u[:, None]).groupby(dates).sum().to_numpy()
    g = S.shape[0]
    meat = S.T @ S * g / (g - 1)
    se_cl = np.sqrt(np.diag(bread @ meat @ bread))
    return se_ols, se_cl
