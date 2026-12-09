"""Review finding 5: do the cross-group duplicate missing-value flags matter?

The missing-value indicators in ``ols_lib.prepare_fold`` are de-duplicated within
a feature group only, so two groups can carry identical indicator columns (for
example ``lrv_30m__nan`` in memory and ``l_absret_30m__nan`` in return_shape).
The review suggested this also causes the Lasso coordinate-descent fits that hit
the sweep limit. This script tests both claims on every fold (Feb-Jun, all three
horizons) by refitting with the exact duplicates removed:

1. sweep-limit fits along the whole Lasso path, with and without duplicates;
2. sweeps needed at a range of small penalties (June, H=5), with and without;
3. the effect on forecasts: the Lasso at the nested-chosen penalty and the
   all-groups OLS (lambda = 0), with and without duplicates.

Usage (from the repo root)::

    python regression/lasso/duplicate_flags_check.py

Writes ``regression/lasso/results/duplicate_flags_*.csv``. July is not loaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "regression"))
import penalized_lib as P  # noqa: E402

L = P.L
OUT = HERE / "results"


def distinct_columns(Q):
    """Indices of the first copy of each exactly duplicated column of Q."""
    keep = []
    for j in range(Q.shape[0]):
        if not any(np.allclose(Q[j], Q[k], rtol=0, atol=1e-12) for k in keep):
            keep.append(j)
    return np.array(keep)


def sweeps_needed(Q, c, lam, cap=200_000, tol=P.LASSO_TOL):
    """Cyclic coordinate descent from zero, as in penalized_lib, returning the sweeps used."""
    d = np.diag(Q)
    active = np.flatnonzero(d > 1e-12)
    beta = np.zeros(len(c))
    g = np.zeros(len(c))
    for sweep in range(1, cap + 1):
        max_step = 0.0
        for j in active:
            old = beta[j]
            r = c[j] - g[j] + d[j] * old
            new = np.sign(r) * max(abs(r) - lam, 0.0) / d[j]
            if new != old:
                g += Q[:, j] * (new - old)
                beta[j] = new
                max_step = max(max_step, abs(new - old))
        if max_step < tol:
            return sweep
    return cap


def main() -> int:
    df = L.load_frame(REPO)
    F, groups, binary = L.build_group_features(df)
    masks = L.fold_masks(df)
    grid = P.GRIDS["lasso"]
    nested = pd.read_csv(OUT / "nested.csv")
    rows = []
    for m in L.INNER_MONTHS:
        for H in L.HORIZONS:
            fd = L.prepare_fold(df, F, groups, binary, masks, m, H)
            Q, c = fd.G / fd.n_train, fd.b / fd.n_train
            k = distinct_columns(Q)
            Qk, ck = Q[np.ix_(k, k)], c[k]
            dup_names = sorted(set(fd.cols) - {fd.cols[i] for i in k})

            # 1. sweep-limit fits along the path
            _, unc = P.lasso_path(fd, grid)
            fd_k = L.FoldData(**{**fd.__dict__})
            fd_k.G, fd_k.b, fd_k.Zv, fd_k.cols = fd.G[np.ix_(k, k)], fd.b[k], fd.Zv[:, k], [fd.cols[i] for i in k]
            _, unc_k = P.lasso_path(fd_k, grid)

            # 3. forecasts: all-groups OLS and the nested-chosen Lasso
            Zv = fd.Zv.astype(np.float64)
            liq = fd.liquid_v
            base = ((fd.y_v - fd.base_v) ** 2)[liq].sum()
            p_ols = fd.mu_y_v + Zv @ np.linalg.lstsq(Q, c, rcond=None)[0]
            p_ols_k = fd.mu_y_v + Zv[:, k] @ np.linalg.lstsq(Qk, ck, rcond=None)[0]
            row = dict(month=m, H=H, columns=len(c), duplicate_columns=len(c) - len(k),
                       duplicates=", ".join(dup_names),
                       cond_with=float(np.linalg.cond(Q)), cond_without=float(np.linalg.cond(Qk)),
                       sweep_limit_fits_with=len(unc), sweep_limit_fits_without=len(unc_k),
                       largest_lambda_hitting_limit=max(unc) if unc else np.nan,
                       ols_all_r2_with=1 - ((fd.y_v - p_ols) ** 2)[liq].sum() / base,
                       ols_all_r2_without=1 - ((fd.y_v - p_ols_k) ** 2)[liq].sum() / base,
                       ols_all_rows_moved_over_0_01=int((np.abs(p_ols - p_ols_k) > 0.01).sum()),
                       ols_all_max_forecast_change=float(np.abs(p_ols - p_ols_k).max()))
            sel = nested[(nested.outer_month == m) & (nested.H == H)]
            if len(sel):
                lam = float(sel.lam.iloc[0])
                b1, _ = P._lasso_cd(Q, c, lam, np.zeros(len(c)))
                b2, _ = P._lasso_cd(Qk, ck, lam, np.zeros(len(k)))
                row.update(lasso_chosen_lambda=lam,
                           lasso_chosen_max_forecast_change=float(np.abs(Zv @ b1 - Zv[:, k] @ b2).max()))
            rows.append(row)
            print({a: b for a, b in row.items() if a != "duplicates"}, flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "duplicate_flags_by_fold.csv", index=False)

    # 2. sweeps needed at small penalties, June fold, H = 5 (most sweep-limit fits)
    fd = L.prepare_fold(df, F, groups, binary, masks, "2021-06", 5)
    Q, c = fd.G / fd.n_train, fd.b / fd.n_train
    k = distinct_columns(Q)
    sweeps = []
    for lam in (1e-3, 3.2e-4, 1e-4, 4.6e-5, 2.2e-5, 1e-5):
        sweeps.append(dict(lam=lam, sweeps_with_duplicates=sweeps_needed(Q, c, lam),
                           sweeps_without_duplicates=sweeps_needed(Q[np.ix_(k, k)], c[k], lam)))
        print(sweeps[-1], flush=True)
    pd.DataFrame(sweeps).to_csv(OUT / "duplicate_flags_sweeps_june_h5.csv", index=False)

    s = folds.groupby("H")[["duplicate_columns", "sweep_limit_fits_with", "sweep_limit_fits_without"]].sum()
    print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
