"""Ridge and Lasso on the OLS design, with walk-forward choice of the penalty.

Implements regression/PROTOCOL_ridge_lasso.md. The design matrices come from
``OLS/ols_lib.prepare_fold`` unchanged (all 8 groups plus the anchor), so the
three models are fitted on identical rows and features. Each fold stores
Q = Z'Z/n and c = Z'y/n, so a whole penalty path is solved without touching
the data again.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "OLS"))
import ols_lib as L  # noqa: E402

GRIDS = {
    "ridge": np.r_[0.0, np.logspace(-5, 3, 33)],
    "lasso": np.r_[0.0, np.logspace(-6, 0, 37)],
}
EDGE_EXTENSION = 8
LASSO_TOL = 1e-8
LASSO_MAX_SWEEPS = 20_000


# --------------------------------------------------------------------------
# solvers
# --------------------------------------------------------------------------
def _qc(fd):
    return fd.G / fd.n_train, fd.b / fd.n_train


def ridge_path(fd, grid):
    Q, c = _qc(fd)
    p = len(c)
    out = np.empty((len(grid), p))
    for i, lam in enumerate(grid):
        if lam == 0:
            out[i] = np.linalg.lstsq(Q, c, rcond=None)[0]
        else:
            out[i] = np.linalg.solve(Q + lam * np.eye(p), c)
    return out


def _lasso_cd(Q, c, lam, beta):
    d = np.diag(Q)
    active = d > 1e-12
    g = Q @ beta
    for _ in range(LASSO_MAX_SWEEPS):
        max_step = 0.0
        for j in np.flatnonzero(active):
            old = beta[j]
            r = c[j] - g[j] + d[j] * old
            new = np.sign(r) * max(abs(r) - lam, 0.0) / d[j]
            if new != old:
                g += Q[:, j] * (new - old)
                beta[j] = new
                max_step = max(max_step, abs(new - old))
        if max_step < LASSO_TOL:
            return beta, True
    return beta, False


def lasso_path(fd, grid):
    """Coordinate descent from the largest lambda down, warm-started; lambda = 0 is OLS."""
    Q, c = _qc(fd)
    p = len(c)
    out = np.empty((len(grid), p))
    beta = np.zeros(p)
    unconverged = []
    for i in np.argsort(grid)[::-1]:
        if grid[i] == 0:
            out[i] = np.linalg.lstsq(Q, c, rcond=None)[0]
        else:
            beta, ok = _lasso_cd(Q, c, grid[i], beta.copy())
            if not ok:
                unconverged.append(float(grid[i]))
            out[i] = beta
    return out, unconverged


def fit_path(model, fd, grid):
    """(betas, list of lambdas where coordinate descent hit the sweep limit)."""
    if model == "ridge":
        return ridge_path(fd, grid), []
    return lasso_path(fd, grid)


def predict(fd, beta):
    return fd.mu_y_v + fd.Zv.astype(np.float64) @ beta


# --------------------------------------------------------------------------
# evaluation along the grid
# --------------------------------------------------------------------------
def evaluate_paths(model, store, grid):
    """Fit the path on every stored fold and score every lambda.

    Returns (betas, table, unconverged): betas[(month, H)] is (len(grid), p); table has one
    row per (month, H, lambda) with liquid and all-asset SSEs.
    """
    betas, rows, unconverged = {}, [], []
    for (month, H), fd in store.items():
        B, bad = fit_path(model, fd, grid)
        unconverged += [(month, H, lam) for lam in bad]
        betas[(month, H)] = B
        P = fd.mu_y_v[:, None] + fd.Zv.astype(np.float64) @ B.T
        e2 = (fd.y_v[:, None] - P) ** 2
        b2 = (fd.y_v - fd.base_v) ** 2
        liq = fd.liquid_v
        for i, lam in enumerate(grid):
            rows.append(dict(month=month, H=H, lam=lam,
                             sse_liq=e2[liq, i].sum(), base_liq=b2[liq].sum(), n_liq=int(liq.sum()),
                             sse_all=e2[:, i].sum(), base_all=b2.sum(), n_all=len(b2),
                             nonzero=int((np.abs(B[i]) > 0).sum())))
    return betas, pd.DataFrame(rows), unconverged


def pooled_r2(table, months, H):
    """Pooled liquid R2 vs baseline per lambda over the given months."""
    t = table[(table.H == H) & table.month.isin(months)].groupby("lam")[["sse_liq", "base_liq"]].sum()
    return 1 - t.sse_liq / t.base_liq


def monthly_r2(table, months, H):
    t = table[(table.H == H) & table.month.isin(months)]
    return (1 - t.sse_liq / t.base_liq).to_numpy().reshape(-1), t


def choose_lambda(table, months, H):
    """lambda minimising pooled liquid SSE; also the paired one-standard-error choice."""
    r2 = pooled_r2(table, months, H)
    lam_star = float(r2.idxmax())
    per = table[(table.H == H) & table.month.isin(months)].assign(r2=lambda d: 1 - d.sse_liq / d.base_liq)
    wide = per.pivot(index="month", columns="lam", values="r2")
    diff = wide[[lam_star]].to_numpy() - wide.to_numpy()          # loss of R2 vs lambda*, per month
    se = diff.std(axis=0, ddof=1) / np.sqrt(len(months)) if len(months) > 1 else np.full(diff.shape[1], 0.0)
    ok = (diff.mean(axis=0) <= se) & (wide.columns.to_numpy() >= lam_star)
    lam_1se = float(wide.columns.to_numpy()[ok].max())
    return lam_star, lam_1se, r2


def edge_flag(grid, lam_star):
    positive = np.sort(grid[grid > 0])
    if lam_star == positive[0]:
        return "lower"
    if lam_star == positive[-1]:
        return "upper"
    return None


def extend_grid(grid, side):
    positive = np.sort(grid[grid > 0])
    step = np.log10(positive[1]) - np.log10(positive[0])
    if side == "upper":
        new = 10 ** (np.log10(positive[-1]) + step * np.arange(1, EDGE_EXTENSION + 1))
    else:
        new = 10 ** (np.log10(positive[0]) - step * np.arange(1, EDGE_EXTENSION + 1))
    return np.sort(np.r_[grid, new])


def nested(table, outer=L.SELECTION_MONTHS, inner_pool=L.INNER_MONTHS):
    rows = []
    for H in L.HORIZONS:
        for k in outer:
            inner = [m for m in inner_pool if m < k]
            lam, _, _ = choose_lambda(table, inner, H)
            r = table[(table.H == H) & (table.month == k) & (table.lam == lam)].iloc[0]
            rows.append(dict(outer_month=k, H=H, inner_months=",".join(inner), lam=lam,
                             sse_liq=r.sse_liq, base_liq=r.base_liq, sse_all=r.sse_all, base_all=r.base_all))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# outputs shared by the model-choice notebook
# --------------------------------------------------------------------------
def daily_losses(store, betas, grid, lam_by_month_h, label):
    """Daily liquid squared-error sums for given lambdas per (month, H): used for DM tests."""
    out = []
    for (month, H), lam in lam_by_month_h.items():
        fd = store[(month, H)]
        i = int(np.flatnonzero(np.isclose(grid, lam))[0])
        pred = predict(fd, betas[(month, H)][i])
        liq = fd.liquid_v
        d = pd.DataFrame(dict(date=fd.date_v[liq], e2=(fd.y_v - pred)[liq] ** 2,
                              b2=(fd.y_v - fd.base_v)[liq] ** 2))
        g = d.groupby("date").agg(sse=("e2", "sum"), base=("b2", "sum"), n=("e2", "size")).reset_index()
        out.append(g.assign(month=month, H=H, lam=lam, model=label))
    return pd.concat(out, ignore_index=True)


def ridge_effective_df(fd, lam):
    eig = np.linalg.eigvalsh(fd.G / fd.n_train)
    return float(np.sum(eig / (eig + lam))) if lam > 0 else float(np.sum(eig > 1e-12))
