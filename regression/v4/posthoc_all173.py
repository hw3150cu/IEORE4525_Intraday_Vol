"""Post-hoc: the chosen within-Lasso on the tree models' 173 columns instead of the 109-column basis.

Why the linear track uses the 109-column basis, and what the other 64 columns would add
(report Section 5.1 and 5.5, item 6). Every read is cut to January-June by V.drop_lockbox, so
July and August are never used; scores are on March-June. Nothing here changes the chosen model, which stays fixed by PROTOCOL_v4.md and its addendum.

1. Structure of the extra columns (dataset-v4, a 200k-row sample of January-June):
   - each of the 14 log-difference columns against the 109 basis columns (least squares on
     complete rows; an exact combination leaves a float32-sized residual);
   - each of the 50 raw columns of ALL_173_FEATURE_COLUMNS: its largest rank correlation with
     a basis column, its skewness, and the sum/mean pairs (mean = sum / window length).
2. run_v4.py's own nested walk-forward for pipeline (iii) Lasso, unchanged, on the 173 columns.
3. The same scores as the chosen 109-column Lasso, on identical rows: the pre-registered rule
   score (liquid-15 R^2 against the baseline, mean over H, months better), the three slices of
   issue #44, and Diebold-Mariano tests of 173 against 109 on daily losses.

Outputs: results/all173_structure_POSTHOC.csv, results/all173_vs_109_POSTHOC.csv,
results/all173_design_POSTHOC.csv; row-level forecasts in build/regression_v4/ (git-ignored).
Run from the repository root (about 6 minutes; --structure-only reruns step 1 in seconds):

    python regression/v4/posthoc_all173.py [--structure-only]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "regression/OLS"), str(REPO)]
import v4_lib as V  # noqa: E402
import run_v4 as R  # noqa: E402
import intraday_vol.api as api  # noqa: E402
from tuning.metrics import diebold_mariano  # noqa: E402

OUT = HERE / "results"
BIG = REPO / "build/regression_v4"
BASIS = tuple(V.LINEAR_BASIS)


def all_173_columns() -> tuple[str, ...]:
    """tuning/splits.py's ALL_173_FEATURE_COLUMNS (the trees' set)."""
    from tuning.splits import ALL_173_FEATURE_COLUMNS
    cols = tuple(ALL_173_FEATURE_COLUMNS)
    if len(cols) != 173 or set(cols) & set(api.TARGET_COLUMNS) or not set(BASIS) <= set(cols):
        raise RuntimeError("unexpected 173-column set")
    return cols


def structure(cols: tuple[str, ...]) -> pd.DataFrame:
    diffs = [c for c in api.CANDIDATE_FEATURE_COLUMNS if c not in BASIS]
    raw = [c for c in cols if c not in api.CANDIDATE_FEATURE_COLUMNS]
    feats = list(BASIS) + diffs + raw
    path = REPO / V.LOCAL_PARQUET
    if path.exists():                                   # same sources as V.load_v4
        d = api.read_parquet_robust(path, columns=["timestamp", "asset", *feats])   # pandas-3-safe timestamps
    else:
        d = api.load_dataset(release=V.RELEASE, columns=["asset", *feats]).reset_index()
    d = V.drop_lockbox(d)[feats].sample(200_000, random_state=0)   # January-June only
    rows = []
    for c in diffs:
        sub = d[list(BASIS) + [c]].dropna()
        X = np.c_[np.ones(len(sub)), sub[list(BASIS)].to_numpy(np.float64)]
        y = sub[c].to_numpy(np.float64)
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        rows.append(dict(column=c, kind="log difference", complete_rows=len(sub),
                         max_abs_residual_on_basis=float(np.abs(res).max())))
    rk = d.rank()
    for c in raw:
        s = rk[list(BASIS)].corrwith(rk[c]).abs()
        rows.append(dict(column=c, kind="raw level", closest_basis=s.idxmax(), spearman=float(s.max()),
                         skew=float(d[c].skew())))
    out = pd.DataFrame(rows)
    for k in ("volume", "value", "ticks"):
        for w, n in (("5m", 5), ("15m", 15), ("30m", 30)):
            ratio = (d[f"{k}_mean_{w}"] / d[f"{k}_sum_{w}"]).replace([np.inf, -np.inf], np.nan).dropna()
            out.loc[out.column == f"{k}_mean_{w}", "mean_over_sum_max_dev"] = float(np.abs(ratio - 1 / n).max())
    return out


def nested_lasso(cols: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """run_v4.py's run_main for pipeline (iii) Lasso only, on ``cols``."""
    saved = V.LINEAR_BASIS, V.PIPELINES, V.MODELS
    try:
        V.PIPELINES, V.MODELS = ("within",), ("lasso",)
        V.LINEAR_BASIS = tuple(c for c in cols if c not in V.BACKWARD and c not in V.TARGETS)  # load each column once
        df = V.load_v4()
        V.LINEAR_BASIS = cols
        if df.columns.duplicated().any() or not all(c in df for c in cols):
            raise RuntimeError("columns not loaded once each")
        X = V.feature_matrix(df)
        grids = R.base_grids()
        for _ in range(3):
            table, preds, info = R.run_main(df, X, grids)
            edge = R.edges(table, grids)
            if not edge:
                break
            for k, side in edge.items():
                grids[k] = V.P.extend_grid(grids[k], side)
    finally:
        V.LINEAR_BASIS, V.PIPELINES, V.MODELS = saved
    return table, preds, info


def compare(p173: pd.DataFrame) -> pd.DataFrame:
    df = V.load_v4()
    p109 = pd.read_parquet(BIG / "nested_forecasts.parquet")
    p109 = p109[(p109.pipeline == "within") & (p109.model == "lasso")]
    asset, dates, month = df.asset.to_numpy(), df.date.to_numpy(), df.month.to_numpy()
    liquid = ~np.isin(asset, V.L.ILLIQUID)

    def r2(y, p, b):
        return 1 - ((y - p) ** 2).sum() / ((y - b) ** 2).sum()

    def eq17(y, p, b, a):
        s = pd.DataFrame({"a": a, "e": (y - p) ** 2, "b": (y - b) ** 2}).groupby("a").sum()
        return float((1 - s.e / s.b).mean())

    rows = []
    for H in L_HORIZONS:
        s109 = p109[p109.H == H].set_index("row").pred
        s173 = p173[p173.H == H].set_index("row").pred
        if set(s109.index) != set(s173.index):
            raise RuntimeError(f"H={H}: rows differ")
        r = np.sort(s109.index.to_numpy())
        y = df[f"target_h{H}"].to_numpy(np.float64)[r]
        b = np.log(df[f"rv_{H}m"].to_numpy(np.float64)[r] + V.L.EPS)
        f = {"109": s109.reindex(r).to_numpy(), "173": s173.reindex(r).to_numpy()}
        a, d, m, lq = asset[r], dates[r], month[r], liquid[r]
        for k in ["all", *sorted(set(m))]:
            sel = np.ones(len(r), bool) if k == "all" else m == k
            for name, p in f.items():
                rows.append(dict(H=H, month=k, features=name,
                                 liquid15_r2=r2(y[sel & lq], p[sel & lq], b[sel & lq]),
                                 all17_r2=r2(y[sel], p[sel], b[sel]),
                                 equal17_r2=eq17(y[sel], p[sel], b[sel], a[sel])))
        dm_l = diebold_mariano(y[lq], f["173"][lq], f["109"][lq], d[lq])
        dm_a = diebold_mariano(y, f["173"], f["109"], d)
        rows.append(dict(H=H, month="all", features="173 vs 109", dm_t_liquid15=dm_l["t_stat"],
                         dm_p_liquid15=dm_l["p_value_t"], dm_t_all17=dm_a["t_stat"], dm_p_all17=dm_a["p_value_t"],
                         forecast_corr=float(np.corrcoef(f["109"], f["173"])[0, 1]),
                         lam_by_month=", ".join(f"{x:.6g}" for x in p173[p173.H == H].groupby("month").lam.first())))
    return pd.DataFrame(rows)


L_HORIZONS = (5, 15, 30)


def main() -> None:
    t0 = time.time()
    cols = all_173_columns()
    structure(cols).to_csv(OUT / "all173_structure_POSTHOC.csv", index=False)
    if "--structure-only" in sys.argv[1:]:
        return
    table, preds, info = nested_lasso(cols)
    preds.to_parquet(BIG / "nested_forecasts_all173_POSTHOC.parquet", index=False)
    info.to_csv(OUT / "all173_design_POSTHOC.csv", index=False)
    cmp = compare(preds)
    cmp.to_csv(OUT / "all173_vs_109_POSTHOC.csv", index=False)
    s = cmp[cmp.features != "173 vs 109"]
    rule = s.groupby(["features", "month"]).liquid15_r2.mean().unstack(0)   # mean over H
    diff = rule["173"] - rule["109"]
    print(f"rule score (liquid-15, mean over H): 109 {rule.loc['all', '109']:.5f}, 173 {rule.loc['all', '173']:.5f}, "
          f"difference {diff['all']:+.5f}, months better {int((diff.drop('all') > 0).sum())} of 4")
    print(s[s.month == "all"].pivot(index="H", columns="features", values="equal17_r2").round(4))
    fits = table[table.lam > 0]                                               # counted as run_v4.lasso_convergence does
    solver = pd.DataFrame([dict(path_fits=len(fits), unconverged=int(fits.unconverged.sum()),
                                largest_unconverged_lam=fits.loc[fits.unconverged > 0, "lam"].max())])
    solver.to_csv(OUT / "all173_solver_POSTHOC.csv", index=False)
    print(f"path fits hitting the sweep limit: {solver.unconverged[0]} of {solver.path_fits[0]}, "
          f"largest such penalty {solver.largest_unconverged_lam[0]:.3g}; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
