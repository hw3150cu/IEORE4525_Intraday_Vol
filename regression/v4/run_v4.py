"""Run regression/v4/PROTOCOL_v4.md end to end on January-June (July is never loaded).

Usage (from the repo root)::

    python regression/v4/run_v4.py main        # pipelines i-iii x OLS/Lasso/Ridge, nested walk-forward
    python regression/v4/run_v4.py loao 5      # leave-one-asset-out at the nested penalties (one H per process)
    python regression/v4/run_v4.py loao_score  # combine and score the leave-one-asset-out forecasts
    python regression/v4/run_v4.py classify    # top-decile task from the stored nested forecasts

Small results go to ``regression/v4/results/``; row-level forecasts (large) go to
``build/regression_v4/`` (git-ignored).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4_lib as V  # noqa: E402

L, P = V.L, V.P
OUT = HERE / "results"
BIG = V.REPO / "build" / "regression_v4"
OUT.mkdir(exist_ok=True)
BIG.mkdir(parents=True, exist_ok=True)
SEL, INNER, HS = L.SELECTION_MONTHS, L.INNER_MONTHS, L.HORIZONS
CANDIDATE_ORDER = ("ols", "lasso", "ridge")          # D1: by simplicity


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def base_grids():
    return {(pl, m): (np.array([0.0]) if m == "ols" else P.GRIDS[m].copy())
            for pl in V.PIPELINES for m in V.MODELS}


def nested_lambda(table, inner, H):
    lam, _, _ = P.choose_lambda(table, inner, H)
    return lam


# --------------------------------------------------------------------------
# main: every pipeline x model, walk-forward in time order so the nested penalty
# for month k is known (from months before k) when month k is fitted
# --------------------------------------------------------------------------
def designs_for(df, X, tr, va, H, pipeline, month):
    """[(design or None, validation rows)]; None means the per-asset baseline fallback."""
    if pipeline != "per_asset":
        return [(V.fit_design(df, X, tr, va, H, pipeline, month), None)]
    out = []
    asset = df["asset"].to_numpy()
    for a in sorted(np.unique(asset[va])):
        ta, vaa = tr & (asset == a), va & (asset == a)
        if ta.sum() < L.MIN_ASSET_ROWS:
            out.append((None, np.flatnonzero(vaa)))
        else:
            out.append((V.fit_design(df, X, ta, vaa, H, "pooled", month), None))
    return out


def run_main(df, X, grids):
    masks = L.fold_masks(df)
    asset, y_all = df["asset"].to_numpy(), None
    liquid_all = ~np.isin(asset, L.ILLIQUID)
    log_rows, info_rows, pred_parts = [], [], []
    for H in HS:
        ok = L.scored_rows(df, H)
        y_all = df[f"target_h{H}"].to_numpy(np.float64)
        base_all = np.log(df[f"rv_{H}m"].to_numpy(np.float64) + L.EPS)
        for month in INNER:
            tr, va = masks[month][0] & ok, masks[month][1] & ok
            for pl in V.PIPELINES:
                t0 = time.time()
                ds = designs_for(df, X, tr, va, H, pl, month)
                for d, fb in ds:
                    if d is not None:
                        info_rows.append(dict(pipeline=pl, month=month, H=H, asset=(d.asset_v[0] if pl == "per_asset" else "all"),
                                              columns=len(d.cols), flags=sum(c.endswith("__nan") for c in d.cols),
                                              flags_dropped_as_duplicates=d.flags_dropped,
                                              rank=int(np.linalg.matrix_rank(d.G / d.n_train, tol=1e-10)),
                                              cond=float(np.linalg.cond(d.G / d.n_train)), n_train=d.n_train))
                    else:
                        info_rows.append(dict(pipeline=pl, month=month, H=H, asset=asset[fb[0]], fallback_rows=len(fb)))
                for model in V.MODELS:
                    grid = grids[(pl, model)]
                    sse_l = np.zeros(len(grid)); sse_a = np.zeros(len(grid))
                    base_l = base_a = 0.0; n_l = n_a = 0; nonzero = np.zeros(len(grid)); bad = []
                    fits = []
                    for d, fb in ds:
                        if d is None:
                            rows = fb
                            e2 = (y_all[rows] - base_all[rows]) ** 2
                            liq = liquid_all[rows]
                            sse_l += e2[liq].sum(); sse_a += e2.sum()
                            base_l += e2[liq].sum(); base_a += e2.sum(); n_l += liq.sum(); n_a += len(rows)
                            fits.append((None, rows, None))
                            continue
                        B, b_ = V.path(model, d, grid)
                        bad += b_
                        Pm = d.mu_y_v[:, None] + d.Zv.astype(np.float64) @ B.T
                        e2 = (d.y_v[:, None] - Pm) ** 2
                        b2 = (d.y_v - d.base_v) ** 2
                        liq = d.liquid_v
                        sse_l += e2[liq].sum(axis=0); sse_a += e2.sum(axis=0)
                        base_l += b2[liq].sum(); base_a += b2.sum(); n_l += liq.sum(); n_a += len(b2)
                        nonzero += (np.abs(B) > 0).sum(axis=1)
                        fits.append((d, None, B))
                    for i, lam in enumerate(grid):
                        log_rows.append(dict(pipeline=pl, model=model, month=month, H=H, lam=lam,
                                             sse_liq=sse_l[i], base_liq=base_l, n_liq=int(n_l),
                                             sse_all=sse_a[i], base_all=base_a, n_all=int(n_a),
                                             nonzero=nonzero[i] / max(1, sum(f[0] is not None for f in fits)),
                                             unconverged=int(sum(np.isclose(lam, x) for x in bad))))
                    if month in SEL:                      # honest forecast at the nested penalty
                        tab = pd.DataFrame([r for r in log_rows if r["pipeline"] == pl and r["model"] == model])
                        inner = [m for m in INNER if m < month]
                        lam_k = 0.0 if model == "ols" else nested_lambda(tab, inner, H)
                        i = int(np.flatnonzero(np.isclose(grid, lam_k))[0])
                        for d, rows, B in fits:
                            if d is None:
                                pred_parts.append(pd.DataFrame(dict(row=rows, pred=base_all[rows], sigma=np.nan,
                                                                    fallback=True)).assign(
                                    H=H, month=month, pipeline=pl, model=model, lam=lam_k))
                            else:
                                pred_parts.append(pd.DataFrame(dict(row=d.rows_v, pred=V.predict(d, B[i]),
                                                                    sigma=V.train_rmse(d, B[i]), fallback=False)).assign(
                                    H=H, month=month, pipeline=pl, model=model, lam=lam_k))
                log(f"H={H} {month} {pl:9s} {len(ds)} design(s) {time.time() - t0:.0f}s")
    table = pd.DataFrame(log_rows)
    preds = pd.concat(pred_parts, ignore_index=True)
    return table, preds, pd.DataFrame(info_rows)


def edges(table, grids):
    """(pipeline, model) -> side, if any nested or full-period lambda sits on a grid edge."""
    out = {}
    for (pl, model), grid in grids.items():
        if model == "ols":
            continue
        tab = table[(table.pipeline == pl) & (table.model == model)]
        for H in HS:
            choices = [nested_lambda(tab, [m for m in INNER if m < k], H) for k in SEL]
            choices.append(nested_lambda(tab, list(SEL), H))
            for lam in choices:
                side = P.edge_flag(grid, lam)
                if side:
                    out[(pl, model)] = side
    return out


def summarise(df, table, preds):
    """Nested scores, metrics, D1/D2 decisions, DM tests, v3 comparison."""
    y = {H: df[f"target_h{H}"].to_numpy(np.float64) for H in HS}
    base = {H: np.log(df[f"rv_{H}m"].to_numpy(np.float64) + L.EPS) for H in HS}
    liquid = ~np.isin(df["asset"].to_numpy(), L.ILLIQUID)
    date = df["date"].to_numpy()
    month_r2, metric_rows, nested_rows = [], [], []
    for (pl, model), g in preds.groupby(["pipeline", "model"]):
        for H in HS:
            gh = g[g.H == H]
            r = gh.row.to_numpy()
            for k, gk in gh.groupby("month"):
                rk = gk.row.to_numpy()
                lq = liquid[rk]
                e = ((y[H][rk] - gk.pred.to_numpy()) ** 2)[lq].sum()
                b = ((y[H][rk] - base[H][rk]) ** 2)[lq].sum()
                month_r2.append(dict(pipeline=pl, model=model, H=H, month=k, r2=1 - e / b, lam=gk.lam.iloc[0]))
            for scope, m in (("liquid 15", liquid[r]), ("all 17", np.ones(len(r), bool))):
                metric_rows.append(dict(pipeline=pl, model=model, H=H, assets=scope,
                                        **L.forecast_metrics(y[H][r][m], gh.pred.to_numpy()[m], base[H][r][m])))
            tab = table[(table.pipeline == pl) & (table.model == model)]
            lam_star = 0.0 if model == "ols" else nested_lambda(tab, list(SEL), H)
            at = P.pooled_r2(tab, list(SEL), H).loc[lam_star]
            nested_rows.append(dict(pipeline=pl, model=model, H=H, nested_r2=next(
                m["r2_oos"] for m in metric_rows[::-1] if m["pipeline"] == pl and m["model"] == model
                and m["H"] == H and m["assets"] == "liquid 15"), r2_at_lam_star=at, lam_star=lam_star,
                nested_lambdas=", ".join(f"{x:.1e}" for x in g[g.H == H].groupby("month").lam.first())))
    month_r2 = pd.DataFrame(month_r2)
    metrics = pd.DataFrame(metric_rows)
    nested = pd.DataFrame(nested_rows)
    nested["optimism"] = nested.r2_at_lam_star - nested.nested_r2
    score = nested.groupby(["pipeline", "model"]).nested_r2.mean().rename("score")
    per_month = month_r2.groupby(["pipeline", "model", "month"]).r2.mean()

    def better(a, b):
        gain = score[a] - score[b]
        months = int((per_month[a] > per_month[b]).sum())
        return gain, months, gain >= L.GAIN_MIN and months >= 3

    decisions = []
    cur = ("within", "ols")
    for m in CANDIDATE_ORDER[1:]:
        gain, months, ok = better(("within", m), cur)
        decisions.append(dict(decision="D1", challenger=f"within/{m}", incumbent=f"{cur[0]}/{cur[1]}",
                              gain=gain, months_better=months, replaces=ok))
        if ok:
            cur = ("within", m)
    d1 = cur[1]
    inc = ("within", d1)
    for pl in ("per_asset", "pooled"):
        gain, months, ok = better((pl, d1), ("within", d1))
        decisions.append(dict(decision="D2", challenger=f"{pl}/{d1}", incumbent=f"within/{d1}",
                              gain=gain, months_better=months, replaces=ok))
        if ok and (inc == ("within", d1) or gain > score[inc] - score[("within", d1)]):
            inc = (pl, d1)
    decisions = pd.DataFrame(decisions)

    # DM tests: every pipeline/model against the chosen one, and against the baseline
    dm_rows = []
    key = preds.set_index(["pipeline", "model", "H", "row"]).pred
    for H in HS:
        ref = key.loc[(inc[0], inc[1], H)]
        rows = ref.index.to_numpy()
        lq = liquid[rows]
        for (pl, model) in sorted(set(zip(preds.pipeline, preds.model))):
            other = key.loc[(pl, model, H)].reindex(rows).to_numpy()
            r = L.diebold_mariano(y[H][rows][lq], ref.to_numpy()[lq], other[lq], date[rows][lq])
            dm_rows.append(dict(H=H, first=f"{inc[0]}/{inc[1]}", second=f"{pl}/{model}", **r))
        r = L.diebold_mariano(y[H][rows][lq], ref.to_numpy()[lq], base[H][rows][lq], date[rows][lq])
        dm_rows.append(dict(H=H, first=f"{inc[0]}/{inc[1]}", second="baseline", **r))
    dm = pd.DataFrame(dm_rows)

    # D3: chosen v4 model against the PR #23 Lasso, on identical days and rows
    v3 = pd.read_csv(V.REPO / "regression/lasso/results/daily_losses.csv")
    v3 = v3[v3.model == "lasso_nested"]
    v3_rows = []
    for H in HS:
        ref = key.loc[(inc[0], inc[1], H)]
        rows = ref.index.to_numpy()
        lq = liquid[rows]
        d4 = pd.DataFrame(dict(date=date[rows][lq], e2=(y[H][rows][lq] - ref.to_numpy()[lq]) ** 2,
                               b2=(y[H][rows][lq] - base[H][rows][lq]) ** 2)).groupby("date").agg(
            sse4=("e2", "sum"), base4=("b2", "sum"), n4=("e2", "size")).reset_index()
        d3 = v3[v3.H == H].assign(date=lambda t: pd.to_datetime(t.date).dt.date)
        m = d4.merge(d3, on="date", how="outer", indicator=True)
        assert (m._merge == "both").all() and (m.n4 == m.n).all() and np.allclose(m.base4, m.base), "rows differ from v3"
        diff = ((m.sse - m.sse4) / m.n).to_numpy()            # >0: v4 better
        t = _nw_t(diff)
        v3_rows.append(dict(H=H, days=len(diff), v3_r2=1 - m.sse.sum() / m.base.sum(),
                            v4_r2=1 - m.sse4.sum() / m.base4.sum(),
                            months_v4_better=int(sum(
                                (1 - g.sse4.sum() / g.base4.sum()) > (1 - g.sse.sum() / g.base.sum())
                                for _, g in m.groupby("month"))),
                            t_stat=t, p_value=float(2 * V.stats.norm.sf(abs(t))),
                            p_value_t=float(2 * V.stats.t.sf(abs(t), df=len(diff) - 1))))
    v3cmp = pd.DataFrame(v3_rows)
    return month_r2, metrics, nested, score.reset_index(), decisions, dm, v3cmp, inc


def _nw_t(diff, lags=5):
    n, mu = len(diff), diff.mean()
    u = diff - mu
    var = u @ u / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return float(mu / np.sqrt(var / n))


def lasso_convergence(table, info):
    """Per pipeline: single-model Lasso fits (per-asset counts each asset) that hit the sweep cap."""
    out = {}
    for pl, g in table[(table.model == "lasso") & (table.lam > 0)].groupby("pipeline"):
        fitted = info[(info.pipeline == pl) & info["rank"].notna()].groupby(["month", "H"]).size()
        per_row = g.set_index(["month", "H"]).index.map(fitted).to_numpy()
        out[pl] = dict(fits=int(per_row.sum()), hit_sweep_cap=int(g.unconverged.sum()),
                       largest_lambda_hitting_cap=float(g[g.unconverged > 0].lam.max()) if g.unconverged.any() else None)
    return out


def stage_main():
    t0 = time.time()
    df = V.load_v4()
    X = V.feature_matrix(df)
    status = dict(release=V.RELEASE, rows=len(df), first_month=df.month.min(), last_month=df.month.max(),
                  feature_list_check=V.check_feature_list(), solver="sklearn gram CD" if V._cd_gram else "python CD")
    # the scored rows and targets must be the PR #23 (dataset-v3) ones
    v3 = L.load_frame(V.REPO)
    keys = ["timestamp", "asset"] + [f"target_h{H}" for H in HS] + list(V.BACKWARD)
    same = all(v3[c].equals(df[c]) if c != "timestamp" else (v3[c].to_numpy() == df[c].to_numpy()).all() for c in keys)
    status["rows_and_targets_identical_to_v3"] = bool(same and len(v3) == len(df))
    del v3
    log(status)
    grids = base_grids()
    for attempt in range(3):
        table, preds, info = run_main(df, X, grids)
        edge = edges(table, grids)
        status[f"grid_edges_attempt_{attempt}"] = {f"{k[0]}/{k[1]}": v for k, v in edge.items()}
        if not edge:
            break
        for k, side in edge.items():
            grids[k] = P.extend_grid(grids[k], side)
        log(f"grid edge hit, extending: {edge}")
    table.to_csv(OUT / "experiment_log.csv", index=False)
    info.to_csv(OUT / "design_info.csv", index=False)
    preds.to_parquet(BIG / "nested_forecasts.parquet", index=False)
    month_r2, metrics, nested, score, decisions, dm, v3cmp, inc = summarise(df, table, preds)
    month_r2.to_csv(OUT / "nested_by_month.csv", index=False)
    metrics.to_csv(OUT / "nested_metrics.csv", index=False)
    nested.to_csv(OUT / "nested_summary.csv", index=False)
    score.to_csv(OUT / "scores.csv", index=False)
    decisions.to_csv(OUT / "decisions.csv", index=False)
    dm.to_csv(OUT / "dm_tests.csv", index=False)
    v3cmp.to_csv(OUT / "v3_vs_v4.csv", index=False)
    status.update(chosen=f"{inc[0]}/{inc[1]}", minutes=round((time.time() - t0) / 60, 1),
                  lasso_convergence=lasso_convergence(table, info))
    (OUT / "run_status_main.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
    log(status)


# --------------------------------------------------------------------------
# leave-one-asset-out at the nested penalties
# --------------------------------------------------------------------------
def stage_loao(horizons=HS):
    """Fit the leave-one-asset-out models for ``horizons``; one process per horizon can run in parallel."""
    t0 = time.time()
    df = V.load_v4()
    X = V.feature_matrix(df)
    masks = L.fold_masks(df)
    asset = df["asset"].to_numpy()
    preds = pd.read_parquet(BIG / "nested_forecasts.parquet")
    lam_of = preds.groupby(["pipeline", "model", "H", "month"]).lam.first()
    parts, info = [], []
    for variant, pl in (("loao_pooled", "pooled"), ("loao_within", "within")):
        for H in horizons:
            ok = L.scored_rows(df, H)
            for k in SEL:
                tr0, va0 = masks[k][0] & ok, masks[k][1] & ok
                for a in sorted(np.unique(asset[va0])):
                    held = asset == a
                    tr, va = tr0 & ~held, va0 & held
                    own = tr0 & held if pl == "within" else None
                    d = V.fit_design(df, X, tr, va, H, pl, k, mean_rows=own)
                    Q, c = d.G / d.n_train, d.b / d.n_train
                    for model in V.MODELS:
                        lam = float(lam_of[(pl, model, H, k)])
                        if model == "lasso" and lam > 0:
                            beta, conv = V.lasso_cd(Q, c, d.yy / d.n_train, lam, np.zeros(len(c)))
                        elif lam > 0:
                            beta, conv = np.linalg.solve(Q + lam * np.eye(len(c)), c), True
                        else:
                            beta, conv = np.linalg.lstsq(Q, c, rcond=None)[0], True
                        parts.append(pd.DataFrame(dict(row=d.rows_v, pred=V.predict(d, beta))).assign(
                            variant=variant, model=model, H=H, month=k, asset=a, lam=lam))
                        info.append(dict(variant=variant, model=model, H=H, month=k, asset=a, lam=lam,
                                         converged=conv, own_history_rows=int(own.sum()) if own is not None else 0))
                log(f"{variant} H={H} {k} done ({time.time() - t0:.0f}s)")
    tag = "_".join(str(h) for h in horizons)
    pd.concat(parts, ignore_index=True).to_parquet(BIG / f"loao_forecasts_H{tag}.parquet", index=False)
    pd.DataFrame(info).to_csv(BIG / f"loao_fits_H{tag}.csv", index=False)
    log(f"loao fits for H={tag} done in {(time.time() - t0) / 60:.1f} min")


def stage_loao_score():
    """Combine the per-horizon LOAO forecasts and score them against the in-sample pipelines."""
    df = V.load_v4()
    preds = pd.read_parquet(BIG / "nested_forecasts.parquet")
    out = pd.concat([pd.read_parquet(BIG / f"loao_forecasts_H{H}.parquet") for H in HS], ignore_index=True)
    out.to_parquet(BIG / "loao_forecasts.parquet", index=False)
    pd.concat([pd.read_csv(BIG / f"loao_fits_H{H}.csv") for H in HS], ignore_index=True).to_csv(
        OUT / "loao_fits.csv", index=False)

    # scores: LOAO vs the same pipeline trained with the asset (transfer gap), identical rows
    y = {H: df[f"target_h{H}"].to_numpy(np.float64) for H in HS}
    base = {H: np.log(df[f"rv_{H}m"].to_numpy(np.float64) + L.EPS) for H in HS}
    rows = []
    for (variant, model, H, a), g in out.groupby(["variant", "model", "H", "asset"]):
        pl = "pooled" if variant == "loao_pooled" else "within"
        r = g.row.to_numpy()
        inside = preds[(preds.pipeline == pl) & (preds.model == model) & (preds.H == H)].set_index("row").pred.reindex(r)
        b2 = ((y[H][r] - base[H][r]) ** 2).sum()
        rows.append(dict(variant=variant, model=model, H=H, asset=a, n=len(r),
                         liquid=a not in L.ILLIQUID,
                         r2_loao=1 - ((y[H][r] - g.pred.to_numpy()) ** 2).sum() / b2,
                         r2_with_asset=1 - ((y[H][r] - inside.to_numpy()) ** 2).sum() / b2,
                         mae_loao=float(np.mean(np.abs(y[H][r] - g.pred.to_numpy()))),
                         mae_with_asset=float(np.mean(np.abs(y[H][r] - inside.to_numpy()))),
                         sse_loao=((y[H][r] - g.pred.to_numpy()) ** 2).sum(),
                         sse_with=((y[H][r] - inside.to_numpy()) ** 2).sum(), sse_base=b2))
    by_asset = pd.DataFrame(rows)
    by_asset["gap"] = by_asset.r2_with_asset - by_asset.r2_loao
    by_asset.drop(columns=["sse_loao", "sse_with", "sse_base"]).to_csv(OUT / "loao_by_asset.csv", index=False)
    pooled = []
    for (variant, model, H), g in by_asset.groupby(["variant", "model", "H"]):
        for scope, m in (("liquid 15", g.liquid), ("all 17", np.ones(len(g), bool))):
            gg = g[m]
            pooled.append(dict(variant=variant, model=model, H=H, assets=scope,
                               r2_loao=1 - gg.sse_loao.sum() / gg.sse_base.sum(),
                               r2_with_asset=1 - gg.sse_with.sum() / gg.sse_base.sum(),
                               assets_loao_beats_baseline=int((gg.r2_loao > 0).sum()), n_assets=len(gg)))
    pd.DataFrame(pooled).to_csv(OUT / "loao_summary.csv", index=False)
    log("loao scored")


# --------------------------------------------------------------------------
# top-decile classification from the stored nested forecasts
# --------------------------------------------------------------------------
def stage_classify():
    from intraday_vol.evaluation.metrics import calibration_table, pr_auc
    from intraday_vol.modeling.support import fit_decile_thresholds
    df = V.load_v4()
    masks = L.fold_masks(df)
    preds = pd.read_parquet(BIG / "nested_forecasts.parquet")
    status = json.loads((OUT / "run_status_main.json").read_text())
    chosen = tuple(status["chosen"].split("/"))
    asset = df["asset"].to_numpy()
    liquid = ~np.isin(asset, L.ILLIQUID)
    labelled = []                                            # (H, month, rows, label, log threshold, baseline score)
    for H in HS:
        ok = L.scored_rows(df, H)
        for k in SEL:
            train = df[masks[k][0] & df[f"target_valid_h{H}"].fillna(False).astype(bool).to_numpy()]
            thr = fit_decile_thresholds(train, "asset", f"rv_h{H}")
            va = masks[k][1] & ok & np.isin(asset, thr.dropna().index)
            t = pd.Series(asset[va]).map(thr).to_numpy(float)
            rv = df[f"rv_h{H}"].to_numpy(np.float64)[va]
            labelled.append(pd.DataFrame(dict(H=H, month=k, row=np.flatnonzero(va), label=(rv >= t).astype(float),
                                              log_thr=np.log(t + L.EPS),
                                              base_score=df[f"rv_{H}m"].to_numpy(np.float64)[va] / t)))
    lab = pd.concat(labelled, ignore_index=True)
    combos = [(pl, "lasso") for pl in V.PIPELINES]
    if chosen not in combos:
        combos.append(chosen)
    rows, calib = [], []
    for H in HS:
        lh = lab[lab.H == H]
        for scope, m in (("all 17", np.ones(len(lh), bool)), ("liquid 15", liquid[lh.row.to_numpy()])):
            l2 = lh[m]
            yb = l2.label.to_numpy()
            s = l2.base_score.to_numpy()
            rows.append(dict(H=H, assets=scope, model="baseline", n=len(yb), base_rate=yb.mean(),
                             pr_auc=pr_auc(yb, s), recall=(s >= 1)[yb == 1].mean(), precision=yb[s >= 1].mean(),
                             flag_rate=(s >= 1).mean(), brier=np.nan))
            for pl, model in combos:
                g = preds[(preds.pipeline == pl) & (preds.model == model) & (preds.H == H)]
                g = l2[["row", "month", "label", "log_thr"]].merge(g[["row", "pred", "sigma"]], on="row", how="left")
                assert g.pred.notna().all()
                sig = g.sigma.fillna(g.sigma.median()).to_numpy()   # per-asset fallback rows: pooled median
                p = V.high_vol_probability(g.pred.to_numpy(), g.log_thr.to_numpy(), sig)
                yv = g.label.to_numpy()
                flag = p >= 0.5
                rows.append(dict(H=H, assets=scope, model=f"{pl}/{model}", n=len(yv), base_rate=yv.mean(),
                                 pr_auc=pr_auc(yv, p), recall=flag[yv == 1].mean(), precision=yv[flag].mean(),
                                 flag_rate=flag.mean(), brier=V.brier(yv, p)))
                if scope == "all 17":
                    calib.append(calibration_table(yv, p).assign(H=H, model=f"{pl}/{model}"))
    pd.DataFrame(rows).to_csv(OUT / "classification.csv", index=False)
    pd.concat(calib, ignore_index=True).to_csv(OUT / "calibration.csv", index=False)
    log("classification done")


def stage_classify_posthoc():
    """POST-HOC (not in the protocol): recall and precision when each model flags the same share of
    intervals as the baseline, per horizon and month. Written to a separate file."""
    from intraday_vol.modeling.support import fit_decile_thresholds
    df = V.load_v4()
    masks = L.fold_masks(df)
    preds = pd.read_parquet(BIG / "nested_forecasts.parquet")
    asset = df["asset"].to_numpy()
    rows = []
    for H in HS:
        ok = L.scored_rows(df, H)
        for k in SEL:
            train = df[masks[k][0] & df[f"target_valid_h{H}"].fillna(False).astype(bool).to_numpy()]
            thr = fit_decile_thresholds(train, "asset", f"rv_h{H}")
            va = masks[k][1] & ok & np.isin(asset, thr.dropna().index)
            r = np.flatnonzero(va)
            t = pd.Series(asset[va]).map(thr).to_numpy(float)
            yv = (df[f"rv_h{H}"].to_numpy(np.float64)[va] >= t).astype(float)
            base = df[f"rv_{H}m"].to_numpy(np.float64)[va] / t
            share = (base >= 1).mean()
            for pl in V.PIPELINES:
                g = preds[(preds.pipeline == pl) & (preds.model == "lasso") & (preds.H == H) & (preds.month == k)]
                margin = g.set_index("row").pred.reindex(r).to_numpy() - np.log(t + L.EPS)
                flag = margin >= np.quantile(margin, 1 - share)
                rows.append(dict(H=H, month=k, model=f"{pl}/lasso", n=len(yv), positives=int(yv.sum()),
                                 flags=int(flag.sum()), hits=int((flag & (yv == 1)).sum())))
            rows.append(dict(H=H, month=k, model="baseline", n=len(yv), positives=int(yv.sum()),
                             flags=int((base >= 1).sum()), hits=int(((base >= 1) & (yv == 1)).sum())))
    t = pd.DataFrame(rows).groupby(["H", "model"])[["n", "positives", "flags", "hits"]].sum().reset_index()
    t["flag_rate"], t["recall"], t["precision"] = t["flags"] / t["n"], t["hits"] / t["positives"], t["hits"] / t["flags"]
    t.to_csv(OUT / "classification_matched_flag_rate_POSTHOC.csv", index=False)
    log("post-hoc matched flag rate done")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "main"
    if stage == "loao":
        stage_loao(tuple(int(h) for h in sys.argv[2:]) or HS)
    else:
        {"main": stage_main, "loao_score": stage_loao_score, "classify": stage_classify,
         "classify_posthoc": stage_classify_posthoc}[stage]()
