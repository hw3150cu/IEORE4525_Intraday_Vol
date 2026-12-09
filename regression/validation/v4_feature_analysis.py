"""Validation, feature importance and signal decay for the chosen dataset-v4 model.

The model is the one PR #23 / regression/v4 chose: the Lasso in pipeline (iii)
(pooled with asset effects) on the team's 109-column LINEAR_BASIS, with the
nested penalty of each validation month taken from Minhao's committed
``regression/v4/results/experiment_log.csv`` (no grid search, no selection is
redone here). Each fold is rebuilt with ``v4_lib.fit_design`` and solved with
``v4_lib.lasso_cd``; the script first checks that the rebuilt forecasts
reproduce the committed nested R^2.

Everything is out of sample on March-June 2021, scored on the 15 liquid names,
with one number per session and session-clustered t-statistics (86 sessions).
July is never loaded.

Outputs: regression/validation/results/v4_analysis/*.csv and report figures
(report/figures/reg_*.png).

Usage (from the repo root):
    python regression/validation/v4_feature_analysis.py            # everything
    python regression/validation/v4_feature_analysis.py --lookahead-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "regression" / "v4"))
import run_v4 as R  # noqa: E402
import v4_lib as V  # noqa: E402
from intraday_vol.evaluation.ablation import conditional_permutation_index, make_meta  # noqa: E402

L = V.L
OUT = HERE / "results" / "v4_analysis"
OUT.mkdir(parents=True, exist_ok=True)
SEL, INNER, HS = list(L.SELECTION_MONTHS), list(L.INNER_MONTHS), list(L.HORIZONS)
COMMITTED_R2 = {5: 0.442291, 15: 0.382521, 30: 0.399024}       # nested_summary.csv, within/lasso
N_REPEATS = 3
LAGS = (0, 1, 2, 5, 10, 15, 30, 60)
BUCKET = 30
CKPT = REPO / "build" / "v4_analysis_checkpoint.pkl"          # git-ignored

# Economic families of the 109 basis columns (step-1 inventory, short names)
FAMILY_RULES = [
    ("own vol, recent windows", ("log_rv_5m", "log_rv_15m", "log_rv_30m", "log_rv_60m", "log_range_", "log_abs_ret_",
                                 "log_bv_", "log_rq_", "log_mid_rv_")),
    ("own vol, session to date", ("log_rv_day_rate",)),
    ("multi-day vol memory", ("_lag1d", "log_rv_prev_day", "log_rv_5d_mean", "log_rv_20d_mean")),
    ("vol vs time-of-day norm", ("log_rv_tod_ratio_",)),
    ("market (other assets)", ("xasset_",)),
    ("trading activity", ("volume_accel_", "log1p_", "log_volume_tod_ratio")),
    ("liquidity / spread", ("spread", "log_spread", "Stale Indicator")),
    ("order-flow imbalance", ("qa_",)),
    ("signed returns / range position", ("ret_1m", "ret_5m", "ret_15m", "ret_30m", "mid_ret_", "dist_from_")),
    ("downside / upside variance", ("neg_ret_", "log_rs_", "signed_sv_ratio_")),
    ("higher moments", ("rskew_", "rkurt_", "ret1m_autocorr_")),
    ("jumps", ("log_jump_ratio_",)),
    ("overnight gap", ("log_abs_overnight_gap",)),
    ("calendar", ("minutes_since_open", "day_of_week", "tod_")),
]


def family_of(c: str) -> str:
    """First rule with a key that starts the name (or, for keys like '_lag1d' / 'Stale Indicator', occurs in it)."""
    for fam, keys in FAMILY_RULES:
        if any(c.startswith(k) or ((k.startswith("_") or " " in k) and k in c) for k in keys):
            return fam
    raise KeyError(c)


FAMILY = {c: family_of(c) for c in V.LINEAR_BASIS}
FAMILIES = [f for f, _ in FAMILY_RULES]
assert all(any(FAMILY[c] == f for c in V.LINEAR_BASIS) for f in FAMILIES)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def nested_lambdas():
    tab = pd.read_csv(REPO / "regression/v4/results/experiment_log.csv")
    tab = tab[(tab.pipeline == "within") & (tab.model == "lasso")]
    return {(H, k): R.nested_lambda(tab, [m for m in INNER if m < k], H) for H in HS for k in SEL}


def flag_members(X: np.ndarray, tr: np.ndarray, cols: list) -> dict:
    """flag column -> basis columns with the same training NaN pattern (fit_design's de-duplication)."""
    nan_t = np.isnan(X[tr])
    keys = {}
    for j in np.flatnonzero(nan_t.mean(axis=0) > L.NAN_FLAG_MIN):
        keys.setdefault(np.packbits(nan_t[:, j]).tobytes(), []).append(V.LINEAR_BASIS[j])
    out = {}
    for members in keys.values():
        out[members[0] + "__nan"] = set(members)
    assert set(out) == {c for c in cols if c.endswith("__nan")}, "flag bookkeeping differs from fit_design"
    return out


def drop_mask(cols, members, drop: set) -> np.ndarray:
    """Columns kept when the basis columns in ``drop`` are removed; a flag goes only with all its members."""
    keep = np.ones(len(cols), bool)
    for i, c in enumerate(cols):
        if c in drop or (c.endswith("__nan") and members[c] <= drop):
            keep[i] = False
    return keep


def solve_subset(d, keep, lam, beta0):
    Q = d.G[np.ix_(keep, keep)] / d.n_train
    c = d.b[keep] / d.n_train
    b, ok = V.lasso_cd(Q, c, d.yy / d.n_train, lam, beta0[keep])
    full = np.zeros(len(keep))
    full[keep] = b
    return full, ok


class Sessions:
    """Per-session means of row losses on the liquid rows (one number per session)."""

    def __init__(self, codes: np.ndarray, liquid: np.ndarray, n: int):
        self.c, self.liq, self.n = codes, liquid, n
        self.cnt = np.bincount(codes[liquid], minlength=n)

    def mean(self, v: np.ndarray) -> np.ndarray:
        s = np.bincount(self.c[self.liq], v[self.liq], minlength=self.n)
        with np.errstate(invalid="ignore"):
            return s / self.cnt


def clustered(delta_s: np.ndarray, base_s: np.ndarray) -> dict:
    ok = np.isfinite(delta_s) & np.isfinite(base_s)
    d, b = delta_s[ok], base_s[ok]
    S = len(d)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(S)) if S > 1 and d.std() > 0 else np.nan
    return dict(delta_pct=100 * d.mean() / b.mean(), t=t, p_two=2 * stats.t.sf(abs(t), S - 1), sessions=S)


def spearman_by_group(a: np.ndarray, b: np.ndarray, g: np.ndarray, min_n=200) -> float:
    """Mean over groups of the Spearman correlation of a and b (rows missing in either dropped)."""
    ok = np.isfinite(a) & np.isfinite(b)
    d = pd.DataFrame(dict(g=g[ok], a=a[ok], b=b[ok]))
    r = d.groupby("g")[["a", "b"]].rank()
    r["g"] = d.g.to_numpy()
    out = []
    for _, x in r.groupby("g"):
        if len(x) >= min_n and x.a.std() > 0 and x.b.std() > 0:
            out.append(np.corrcoef(x.a, x.b)[0, 1])
    return float(np.mean(out)) if out else np.nan


# --------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------
def run():
    t0 = time.time()
    df = V.load_v4()
    assert df.month.max() <= "2021-06"
    X = V.feature_matrix(df)
    lam = nested_lambdas()
    log(f"loaded {len(df):,} rows; nested lambdas {lam}")
    masks = L.fold_masks(df)
    meta_all = make_meta(pd.DatetimeIndex(df["timestamp"]), df["asset"].to_numpy())
    minute_all = meta_all["minute"].to_numpy()
    dates = np.sort(df.loc[df.month.isin(SEL), "date"].unique())
    dcode = {d: i for i, d in enumerate(dates)}
    S = len(dates)
    calendar_idx = [j for j, c in enumerate(V.LINEAR_BASIS) if FAMILY[c] == "calendar"]

    # row position of the same asset k minutes earlier in the same session (for staleness)
    key = pd.Series(np.arange(len(df)), index=pd.MultiIndex.from_arrays([df["asset"], df["timestamp"]]))
    lag_pos = {}
    for k in LAGS:
        if k == 0:
            continue
        src = pd.MultiIndex.from_arrays([df["asset"], df["timestamp"] - pd.Timedelta(minutes=k)])
        pos = key.reindex(src).to_numpy()
        pos = np.where(np.isnan(pos), -1, pos).astype(np.int64)
        same = pos >= 0
        same[same] = df["date"].to_numpy()[pos[same]] == df["date"].to_numpy()[same]
        lag_pos[k] = np.where(same, pos, -1)

    rec = dict(fit=[], perm=[], refit=[], lofo=[], coef=[], tod=[], stale=[], resid_rows=[], coll=[])
    for H in HS:
        ok = L.scored_rows(df, H)
        y_all = df[f"target_h{H}"].to_numpy(np.float64)
        for month in SEL:
            tf = time.time()
            tr, va = masks[month][0] & ok, masks[month][1] & ok
            # one design for the validation rows and every row they look back to
            extra = np.zeros(len(df), bool)
            for k, p in lag_pos.items():
                q = p[va]
                extra[q[q >= 0]] = True
            d = V.fit_design(df, X, tr, va | extra, H, "within", month)
            pos_in_d = np.full(len(df), -1)
            pos_in_d[d.rows_v] = np.arange(len(d.rows_v))
            iv = pos_in_d[np.flatnonzero(va)]
            Zall = d.Zv.astype(np.float64)
            Z = Zall[iv]
            rows = d.rows_v[iv]
            y = y_all[rows]
            mu = d.mu_y_v[iv]
            base = d.base_v[iv]
            liq = d.liquid_v[iv]
            sess = np.array([dcode[x] for x in d.date_v[iv]])
            SS = Sessions(sess, liq, S)
            cols = d.cols
            members = flag_members(X, tr, cols)
            lam_k = lam[(H, month)]
            beta, conv = V.lasso_cd(d.G / d.n_train, d.b / d.n_train, d.yy / d.n_train, lam_k, np.zeros(len(cols)))
            pred = mu + Z @ beta
            e2 = (y - pred) ** 2
            b2 = (y - base) ** 2
            full_s = SS.mean(e2)
            rec["fit"].append(dict(H=H, month=month, lam=lam_k, converged=conv, n_train=d.n_train, n_val=len(y),
                                   columns=len(cols), flags=sum(c.endswith("__nan") for c in cols),
                                   nonzero=int((beta != 0).sum()), sse_liq=e2[liq].sum(), base_liq=b2[liq].sum()))
            rec["resid_rows"].append(pd.DataFrame(dict(H=H, month=month, row=rows, y=y, pred=pred, base=base,
                                                       asset=d.asset_v[iv], liquid=liq, session=sess,
                                                       minute=minute_all[rows])))
            for j, c in enumerate(cols):
                rec["coef"].append(dict(H=H, month=month, column=c, beta=beta[j],
                                        family=FAMILY.get(c.replace("__nan", ""), "flag"), flag=c.endswith("__nan")))

            # collinearity of the June design (features only)
            if month == SEL[-1]:
                feat = np.array([not c.endswith("__nan") for c in cols])
                Rm = (d.G / d.n_train)[np.ix_(feat, feat)]
                sdv = np.sqrt(np.diag(Rm))
                Rm = Rm / np.outer(sdv, sdv)
                vif = np.diag(np.linalg.pinv(Rm))
                iu = np.triu_indices(feat.sum(), 1)
                ev = np.linalg.eigvalsh(Rm)
                rec["coll"].append(dict(H=H, columns=len(cols), features=int(feat.sum()),
                                        flags=int((~feat).sum()),
                                        rank_all=int(np.linalg.matrix_rank(d.G / d.n_train, tol=1e-10)),
                                        rank_features=int(np.linalg.matrix_rank(Rm, tol=1e-10)),
                                        cond_features=float(ev.max() / max(ev.min(), 1e-300)),
                                        pairs_09=int((np.abs(Rm[iu]) > 0.9).sum()),
                                        pairs_099=int((np.abs(Rm[iu]) > 0.99).sum()),
                                        vif_max=float(vif.max()), vif_gt10=int((vif > 10).sum()),
                                        vif_top=", ".join(f"{np.array(cols)[feat][i]} ({vif[i]:.0f})"
                                                          for i in np.argsort(-vif)[:6])))

            # 1. permutation by family (model fixed)
            meta = make_meta(pd.DatetimeIndex(df["timestamp"].to_numpy()[rows]), d.asset_v[iv])
            fam_cols = {f: [j for j, c in enumerate(cols) if not c.endswith("__nan") and FAMILY[c] == f]
                        for f in FAMILIES}
            for f in FAMILIES:
                drop = {cols[j] for j in fam_cols[f]}
                idx = np.flatnonzero(~drop_mask(cols, members, drop))
                acc = np.zeros(S)
                tod_acc = None
                for r_ in range(N_REPEATS):
                    perm = conditional_permutation_index(meta, np.random.default_rng(1000 * r_ + H))
                    dp = (Z[perm][:, idx] - Z[:, idx]) @ beta[idx]
                    e2p = (y - pred - dp) ** 2
                    acc += SS.mean(e2p) - full_s
                    if H == 15:
                        bk = meta["minute"].to_numpy() // BUCKET
                        dd = pd.DataFrame(dict(s=sess[liq], b=bk[liq], d=(e2p - e2)[liq], e=e2[liq]))
                        g = dd.groupby(["s", "b"]).agg(d=("d", "mean"), e=("e", "mean")).reset_index()
                        tod_acc = g if tod_acc is None else tod_acc.assign(d=tod_acc.d + g.d)
                rec["perm"].append(pd.DataFrame(dict(H=H, month=month, family=f, session=np.arange(S),
                                                     delta=acc / N_REPEATS, base=full_s)))
                if tod_acc is not None:
                    rec["tod"].append(tod_acc.assign(d=tod_acc.d / N_REPEATS, family=f, month=month))

            # 2. drop the family and refit at the same penalty
            for f in FAMILIES:
                keep = drop_mask(cols, members, {cols[j] for j in fam_cols[f]})
                bf, okf = solve_subset(d, keep, lam_k, beta)
                rec["refit"].append(pd.DataFrame(dict(H=H, month=month, family=f, session=np.arange(S),
                                                      delta=SS.mean((y - mu - Z @ bf) ** 2) - full_s, base=full_s,
                                                      converged=okf)))

            # 3. leave one feature out (with its flag when it is the only member)
            for c in V.LINEAR_BASIS:
                keep = drop_mask(cols, members, {c})
                bf, okf = solve_subset(d, keep, lam_k, beta)
                rec["lofo"].append(pd.DataFrame(dict(H=H, month=month, feature=c, session=np.arange(S),
                                                     delta=SS.mean((y - mu - Z @ bf) ** 2) - full_s, base=full_s,
                                                     converged=okf)))

            # 4. staleness of the whole model: features k minutes old (calendar kept current)
            for k in LAGS:
                if k == 0:
                    Zk = Z
                    have = np.ones(len(rows), bool)
                else:
                    src = lag_pos[k][rows]
                    have = src >= 0
                    Zk = Z.copy()
                    pi = pos_in_d[src[have]]
                    assert (pi >= 0).all()
                    lagged = Zall[pi]
                    keepcal = np.zeros(len(cols), bool)
                    keepcal[[cols.index(V.LINEAR_BASIS[j]) for j in calendar_idx]] = True
                    Zk[np.ix_(np.flatnonzero(have), np.flatnonzero(~keepcal))] = lagged[:, ~keepcal]
                pk = mu + Zk @ beta
                common = (minute_all[rows] >= 60) & liq
                rec["stale"].append(dict(H=H, month=month, lag=k, sse=((y - pk) ** 2)[common & have].sum(),
                                         base=b2[common & have].sum(), n=int((common & have).sum())))
            del Zall, Z, d
            log(f"H={H} {month}: lam={lam_k:.2e} converged={conv} nonzero={int((beta != 0).sum())}/{len(cols)} "
                f"({time.time() - tf:.0f}s)")

    pd.to_pickle(dict(rec=rec), CKPT)
    summarise_all(df, X, rec)
    log(f"done in {(time.time() - t0) / 60:.1f} min")


def summarise_all(df, X, rec):
    fit = pd.DataFrame(rec["fit"])
    fit.to_csv(OUT / "fold_fits.csv", index=False)
    repro = fit.groupby("H").apply(lambda g: 1 - g.sse_liq.sum() / g.base_liq.sum(), include_groups=False)
    repro = pd.DataFrame(dict(H=repro.index, rebuilt_r2=repro.values,
                              committed_r2=[COMMITTED_R2[h] for h in repro.index]))
    repro["abs_diff"] = (repro.rebuilt_r2 - repro.committed_r2).abs()
    repro.to_csv(OUT / "reproduction.csv", index=False)
    log("reproduction:\n" + repro.to_string(index=False))

    def summarise(parts, key):
        tab = pd.concat(parts)
        g = tab.groupby(["H", key, "session"]).agg(delta=("delta", "sum"), base=("base", "sum")).reset_index()
        # sessions belong to exactly one fold, so the sum over folds picks that fold's value
        rows = []
        for (H, k), x in g.groupby(["H", key]):
            r = clustered(x.delta.to_numpy(), x.base.to_numpy())
            per_fold = tab[(tab.H == H) & (tab[key] == k)].groupby("month").apply(
                lambda m: clustered(m.delta.to_numpy(), m.base.to_numpy())["t"], include_groups=False)
            rows.append(dict(H=H, **{key: k}, **r, folds_t_gt2=int((per_fold > 2).sum()),
                             folds_t_lt_m2=int((per_fold < -2).sum()),
                             converged=bool(tab.loc[(tab.H == H) & (tab[key] == k)].get("converged",
                                                                                        pd.Series([True])).all())))
        return pd.DataFrame(rows)

    perm = summarise(rec["perm"], "family")
    refit = summarise(rec["refit"], "family")
    lofo = summarise(rec["lofo"], "feature")
    perm.to_csv(OUT / "family_permutation.csv", index=False)
    refit.to_csv(OUT / "family_refit.csv", index=False)
    lofo["family"] = lofo.feature.map(FAMILY)
    lofo.to_csv(OUT / "lofo.csv", index=False)

    coef = pd.DataFrame(rec["coef"])
    coef.to_csv(OUT / "coefficients.csv", index=False)
    fc = coef[~coef.flag].assign(a=lambda x: x.beta.abs())
    share = fc.groupby(["H", "month", "family"]).a.sum() / fc.groupby(["H", "month"]).a.sum()
    share.rename("share").reset_index().to_csv(OUT / "coef_share_by_family.csv", index=False)

    tod = pd.concat(rec["tod"])
    todm = tod.groupby(["family", "b"]).agg(d=("d", "mean"), e=("e", "mean")).reset_index()
    todm["delta_pct"] = 100 * todm.d / todm.e
    todm["bucket_start"] = todm.b.map(lambda b: f"{(570 + BUCKET * b) // 60:02d}:{(570 + BUCKET * b) % 60:02d}")
    todm.to_csv(OUT / "tod_permutation_h15.csv", index=False)

    st = pd.DataFrame(rec["stale"]).groupby(["H", "lag"])[["sse", "base", "n"]].sum().reset_index()
    st["r2"] = 1 - st.sse / st.base
    st["retained"] = st.r2 / st.groupby("H").r2.transform("first")
    st.to_csv(OUT / "staleness_model.csv", index=False)

    pd.DataFrame(rec["coll"]).to_csv(OUT / "collinearity_june.csv", index=False)

    res = pd.concat(rec["resid_rows"], ignore_index=True)
    residual_diagnostics(df, X, res)
    feature_decay(df, X, res, lofo)


# --------------------------------------------------------------------------
# residuals, feature-level decay, residual IC
# --------------------------------------------------------------------------
def residual_diagnostics(df, X, res):
    rows = []
    xlog = X[:, V.LINEAR_BASIS.index("xasset_logrv_mean")]
    for H, g in res.groupby("H"):
        g = g[g.liquid].copy()
        e = g.y - g.pred
        g["e"] = e
        dec = pd.qcut(g.pred, 10, labels=False)
        cal_gap = (g.groupby(dec).y.mean() - g.groupby(dec).pred.mean()).abs().max()
        var_asset = g.groupby("asset").e.var()
        var_tod = g.groupby(g.minute // BUCKET).e.var()
        var_dec = g.groupby(dec).e.var()
        g = g.sort_values(["asset", "session", "minute"])
        ac = {}
        for k in (1, H, 60):
            prev = g.groupby(["asset", "session"]).e.shift(k)
            ac[k] = np.corrcoef(g.e[prev.notna()], prev[prev.notna()])[0, 1]
        mz = []
        for a, x in g.groupby("asset"):
            mz.append(np.polyfit(x.pred, x.y, 1)[0])
        # bias by market-volatility tercile (daily mean of the market log RV level)
        m = pd.Series(xlog[g.row.to_numpy()], index=g.index).groupby(g.session).transform("mean")
        terc = pd.qcut(m, 3, labels=["calm", "middle", "turbulent"])
        bias_model = g.groupby(terc, observed=True).e.mean()
        bias_base = (g.y - g.base).groupby(terc, observed=True).mean()
        rows.append(dict(H=H, mean=e.mean(), sd=e.std(), skew=stats.skew(e), ex_kurt=stats.kurtosis(e),
                         calib_gap_deciles=cal_gap, var_ratio_assets=var_asset.max() / var_asset.min(),
                         var_ratio_tod=var_tod.max() / var_tod.min(), var_ratio_deciles=var_dec.max() / var_dec.min(),
                         ac_lag1=ac[1], ac_lagH=ac[H], ac_lag60=ac[60], mz_slope_min=min(mz), mz_slope_max=max(mz),
                         **{f"bias_{k}": v for k, v in bias_model.items()},
                         **{f"base_bias_{k}": v for k, v in bias_base.items()}))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "residual_diagnostics.csv", index=False)
    log("residuals:\n" + out.round(3).T.to_string())


def feature_decay(df, X, res, lofo):
    """IC of each feature by horizon; IC of lagged features (H=15); IC of features with the residual."""
    ic_rows, rid_rows = [], []
    for H, g in res.groupby("H"):
        g = g[g.liquid]
        r = g.row.to_numpy()
        a = g.asset.to_numpy()
        for j, c in enumerate(V.LINEAR_BASIS):
            x = X[r, j].astype(np.float64)
            ic_rows.append(dict(H=H, feature=c, ic=spearman_by_group(x, g.y.to_numpy(), a)))
            rid_rows.append(dict(H=H, feature=c, resid_ic=spearman_by_group(x, (g.y - g.pred).to_numpy(), a)))
    ic = pd.DataFrame(ic_rows)
    ic.to_csv(OUT / "ic_by_horizon.csv", index=False)
    rid = pd.DataFrame(rid_rows)
    rid["family"] = rid.feature.map(FAMILY)
    rid.to_csv(OUT / "residual_ic.csv", index=False)

    # staleness, feature level: H = 15 target deseasonalised by (asset, minute) on the validation rows
    g = res[(res.H == 15) & res.liquid].copy()
    g["ys"] = g.y - g.groupby(["asset", "minute"]).y.transform("mean")
    # features that change within a session (calendar terms have ~0 IC with a deseasonalised target, and
    # the multi-day terms are constant within a session, so a lag ratio is meaningless for both)
    moving = lofo[(lofo.H == 15) & ~lofo.family.isin(["calendar", "multi-day vol memory", "overnight gap"])]
    top = moving.sort_values("delta_pct", ascending=False).feature.head(12).tolist()
    key = pd.Series(np.arange(len(df)), index=pd.MultiIndex.from_arrays([df["asset"], df["timestamp"]]))
    ts = df["timestamp"].to_numpy()[g.row.to_numpy()]
    rows = []
    for k in LAGS:
        src = key.reindex(pd.MultiIndex.from_arrays([g.asset.to_numpy(), pd.DatetimeIndex(ts) - pd.Timedelta(minutes=k)]))
        pos = src.to_numpy()
        have = ~np.isnan(pos)
        pos_i = np.where(have, pos, 0).astype(np.int64)
        same = have & (df["date"].to_numpy()[pos_i] == df["date"].to_numpy()[g.row.to_numpy()])
        common = same & (g.minute.to_numpy() >= 60)
        for c in top:
            x = np.where(common, X[pos_i, V.LINEAR_BASIS.index(c)], np.nan).astype(np.float64)
            rows.append(dict(feature=c, lag=k, ic=spearman_by_group(x, g.ys.to_numpy(), g.asset.to_numpy())))
    dec = pd.DataFrame(rows)
    dec["ratio"] = dec.ic / dec.groupby("feature").ic.transform("first")
    dec.to_csv(OUT / "staleness_features_h15.csv", index=False)


# --------------------------------------------------------------------------
# look-ahead: rebuild the 75 appended dataset-v4 columns from dataset-v3 cut at a date
# --------------------------------------------------------------------------
def lookahead(cuts=("2021-04-15 12:00", "2021-06-01 09:45")):
    from intraday_vol.api import read_parquet_robust
    from intraday_vol.features.volatility_decomp import add_volatility_decomposition_features
    from intraday_vol.modeling.transforms import add_log_normalized_features
    cache = Path.home() / ".cache" / "intraday_vol"
    rows = []
    for f in sorted((cache / "dataset-v4").glob("*.parquet")):
        asset = f.stem
        v4 = read_parquet_robust(f)
        v3 = read_parquet_robust(cache / "dataset-v3" / f.name)
        added = [c for c in v4.columns if c not in v3.columns]
        assert len(added) == 75, (asset, len(added))
        ts = pd.DatetimeIndex(v3["timestamp"])
        for cut in cuts:
            cut_ts = pd.Timestamp(cut, tz=ts.tz)
            sub = v3.loc[ts <= cut_ts].copy()
            aug, _ = add_log_normalized_features(sub)
            aug, _ = add_volatility_decomposition_features(aug)
            a = aug[added].to_numpy(np.float64).astype(np.float32)
            b = v4.loc[np.asarray(pd.DatetimeIndex(v4["timestamp"]) <= cut_ts), added].to_numpy(np.float32)
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            rows.append(dict(asset=asset, cut=cut, rows=len(sub), cells=same.size, differing_cells=int((~same).sum()),
                             differing_columns=", ".join(np.array(added)[(~same).any(axis=0)][:5])))
        log(f"lookahead {asset}: {[r['differing_cells'] for r in rows[-len(cuts):]]}")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "lookahead_appended_columns.csv", index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookahead-only", action="store_true")
    ap.add_argument("--skip-lookahead", action="store_true")
    ap.add_argument("--summarise-only", action="store_true", help="re-summarise from the checkpoint")
    a = ap.parse_args()
    if a.summarise_only:
        df = V.load_v4()
        summarise_all(df, V.feature_matrix(df), pd.read_pickle(CKPT)["rec"])
        sys.exit(0)
    if not a.skip_lookahead:
        la = lookahead()
        log(f"lookahead: {la.differing_cells.sum()} differing cells over {la.cells.sum():,}")
    if not a.lookahead_only:
        run()
    (OUT / "run_info.json").write_text(json.dumps(dict(release=V.RELEASE, months=SEL, lags=LAGS,
                                                       repeats=N_REPEATS), indent=2) + "\n")
