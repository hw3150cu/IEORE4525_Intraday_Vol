"""Feature diagnostics (ablation and signal decay) for the chosen regression model.

The model is the one in ``PROTOCOL_ridge_lasso.md``: the Lasso at λ* per
horizon (or the Ridge, with ``--model ridge``). It is fitted on the
``OLS/ols_lib.prepare_fold`` design over the four selection folds,
March-June 2021. July is never loaded.

Feature groups are the protocol's: anchor plus the 8 groups.

The diagnostics come from ``intraday_vol.evaluation``:

1. Permutation ablation (``ablation.cross_fold_permutation_ablation``):
   - each group is permuted within (asset, minute) strata across sessions,
     and the loss increase is tested with session clustering;
   - four probe columns (three Gaussian, plus a conditionally permuted copy
     of ``lrv_15m``) are added to the design, so the model is refitted with
     them, to set the noise floor;
   - results are reported overall and by 30-minute time-of-day bucket.
2. Leave-one-group-out refit (``ablation.refit_ablation``) on every fold:
   - the model is refitted at λ* without the group;
   - this tells whether a group's information is *unique*, which
     permutation cannot do when groups are correlated.
3. Signal map (``signal_decay.signal_map``): rank IC of every feature
   - against the target at H = 5, 15, 30,
   - and against the model's residual,
   - pooled in (asset, time-of-day) cells and by day.
4. Staleness (``signal_decay.staleness_decay``): how the IC of the top
   features decays as they are lagged.
5. Model slices (``signal_decay.model_slices``): accuracy by asset and by
   time-of-day bucket.

The model without probes is solved from the same Gram matrix, so it is
exactly the protocol model. Its forecasts feed parts 2-5, and the script
prints how far the probe-augmented forecasts move.

Usage (from the repo root)::

    python regression/validation/feature_diagnostics.py                 # Lasso, H = 5, 15, 30
    python regression/validation/feature_diagnostics.py --model ridge --horizons 15

Outputs go to ``regression/validation/results/diagnostics_<model>/``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "regression"))

import penalized_lib as P  # noqa: E402
from intraday_vol.evaluation import ablation as FA  # noqa: E402
from intraday_vol.evaluation import signal_decay as SD  # noqa: E402

L = P.L
SEL = list(L.SELECTION_MONTHS)
PROBE_GROUP = "probe"
N_NOISE = 3
MIMIC = "lrv_15m"


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def solve(model: str, G: np.ndarray, b: np.ndarray, n: int, lam: float, warm: np.ndarray | None = None
          ) -> np.ndarray:
    """Coefficients at ``lam`` from the Gram matrix, as ``penalized_lib`` computes them.

    The Lasso is warm-started down the protocol grid (as in the notebooks)
    or from ``warm``. The problem is strictly convex, so both reach the same
    optimum.
    """
    if model == "ridge":
        return P.ridge_path(SimpleNamespace(G=G, b=b, n_train=n), [lam])[0]
    Q, c = G / n, b / n
    if warm is not None:
        beta, _ = P._lasso_cd(Q, c, lam, warm.copy())
        return beta
    grid = P.GRIDS["lasso"]
    path = np.sort(grid[grid >= lam])[::-1]
    beta = np.zeros(len(c))
    for g in path:
        beta, _ = P._lasso_cd(Q, c, g, beta.copy())
    return beta


def lambda_star(model: str) -> dict[int, float]:
    table = pd.read_csv(REPO / "regression" / model / "results/lambda_choice.csv")
    return dict(zip(table["H"], table["lam_star"]))


# --------------------------------------------------------------------------
# data with probes
# --------------------------------------------------------------------------
def add_probes(df: pd.DataFrame, F: pd.DataFrame, groups: dict, seed: int = 0):
    """Probe columns in F, in their own group, so ``prepare_fold`` treats them like features."""
    rng = np.random.default_rng(seed)
    meta = FA.make_meta(pd.DatetimeIndex(df["timestamp"]), df["asset"].to_numpy())
    F = F.copy()
    names = []
    for i in range(N_NOISE):
        F[f"probe_noise_{i}"] = rng.standard_normal(len(F)).astype(np.float32)
        names.append(f"probe_noise_{i}")
    F[f"probe_mimic_{MIMIC}"] = F[MIMIC].to_numpy()[FA.conditional_permutation_index(meta, rng)]
    names.append(f"probe_mimic_{MIMIC}")
    return F, {**groups, PROBE_GROUP: names}


def prepare_with_probes(df, F, groups, binary, masks, month, H):
    """``prepare_fold`` with the probe group appended to the protocol's group order."""
    order = L.GROUP_ORDER
    L.GROUP_ORDER = order + (PROBE_GROUP,)
    try:
        return L.prepare_fold(df, F, groups, binary, masks, month, H)
    finally:
        L.GROUP_ORDER = order


# --------------------------------------------------------------------------
# one horizon
# --------------------------------------------------------------------------
def run_horizon(model, H, lam, df, F, groups, binary, masks, out: Path, log):
    ok = L.scored_rows(df, H)
    runs, refits, rows, ablation_groups = [], [], [], {}
    for month in SEL:
        t0 = time.time()
        fd = prepare_with_probes(df, F, groups, binary, masks, month, H)
        va = masks[month][1] & ok
        meta = FA.make_meta(pd.DatetimeIndex(df.loc[va, "timestamp"]), fd.asset_v)
        assert np.isfinite(fd.y_v).all()
        cols = np.array(fd.cols)
        for c, g in zip(fd.cols, fd.col_group):            # union over folds (missing flags can differ)
            members = ablation_groups.setdefault(c if g == PROBE_GROUP else g, [])
            if c not in members:
                members.append(c)
        is_probe = np.array([g == PROBE_GROUP for g in fd.col_group])
        real = np.flatnonzero(~is_probe)

        # model with probes (for the permutation ablation) and the exact protocol model
        beta_p = solve(model, fd.G, fd.b, fd.n_train, lam)
        beta = solve(model, fd.G[np.ix_(real, real)], fd.b[real], fd.n_train, lam)
        Zv = pd.DataFrame(fd.Zv, columns=cols)
        pred_p = fd.mu_y_v + fd.Zv.astype(np.float64) @ beta_p
        pred = fd.mu_y_v + fd.Zv[:, real].astype(np.float64) @ beta
        mu = fd.mu_y_v

        def predict(Z: pd.DataFrame, beta_p=beta_p, mu=mu) -> np.ndarray:
            return mu + Z.to_numpy(np.float64) @ beta_p
        runs.append(FA.FoldRun(predict, Zv, fd.y_v, meta))

        # leave-one-group-out refits of the exact model
        Xr = Zv.iloc[:, real]
        G, b = fd.G[np.ix_(real, real)], fd.b[real]
        pos = {c: i for i, c in enumerate(Xr.columns)}

        def fit_predict(_Xt, _yt, Xv, G=G, b=b, n=fd.n_train, beta=beta, pos=pos, mu=mu):
            idx = np.array([pos[c] for c in Xv.columns])
            warm = beta[idx] if model == "lasso" else None
            w = solve(model, G[np.ix_(idx, idx)], b[idx], n, lam, warm=warm)
            return mu + Xv.to_numpy(np.float64) @ w

        real_groups = {}
        for c, g in zip(cols[real], np.array(fd.col_group)[real]):
            real_groups.setdefault(g, []).append(c)
        empty = pd.DataFrame(columns=Xr.columns, dtype=float)
        refits.append(FA.refit_ablation(fit_predict, empty, np.array([]), Xr, fd.y_v, meta,
                                        groups=real_groups).assign(fold=month))
        rows.append(pd.DataFrame({"month": month, "y": fd.y_v, "pred": pred, "base": fd.base_v,
                                  "asset": fd.asset_v, "timestamp": df.loc[va, "timestamp"].to_numpy()}))
        probe_coefs = dict(zip(cols[is_probe], np.round(beta_p[is_probe], 5)))
        log(f"  H={H} {month}: p={len(real)} (+{int(is_probe.sum())} probes), nonzero "
            f"{int((beta != 0).sum())}, max|forecast change from probes| {np.max(np.abs(pred_p - pred)):.1e}, "
            f"probe coefs {probe_coefs} ({time.time() - t0:.0f}s)")

    # permutation ablation, pooled over the four folds
    ablation = FA.cross_fold_permutation_ablation(runs, ablation_groups, n_repeats=2)
    by_bucket = FA.cross_fold_permutation_ablation(runs, ablation_groups, n_repeats=1, by=["tod_bucket"])
    refit = pd.concat(refits, ignore_index=True)
    ablation.to_csv(out / f"ablation_h{H}.csv", index=False)
    by_bucket.to_csv(out / f"ablation_by_bucket_h{H}.csv", index=False)
    refit.to_csv(out / f"refit_ablation_h{H}.csv", index=False)
    return pd.concat(rows, ignore_index=True), ablation, refit


def summarize(H, ablation, refit, log):
    prim = ablation[ablation["loss"] == FA.PRIMARY_LOSS].copy()
    r = refit[refit["loss"] == FA.PRIMARY_LOSS]
    wide = r.pivot_table(index="group", columns="fold", values="delta_pct")
    prim = prim.set_index("group")[["n_features", "delta_pct", "t_stat", "p_bh", "noise_floor_pct", "verdict"]]
    prim = prim.rename(columns={"delta_pct": "perm_delta_pct", "t_stat": "perm_t", "verdict": "perm_verdict"})
    prim["refit_delta_pct_mean"] = wide.mean(axis=1)
    prim["refit_folds_SIGNAL"] = r.assign(s=r["verdict"].eq("SIGNAL")).groupby("group")["s"].sum()
    log(f"\nH={H}: % increase in MSE when the group is removed (permuted / refitted without it)")
    log(prim.sort_values("perm_delta_pct", ascending=False).round(4).to_string())
    log(f"probe false-positive rate (raw test): {FA.probe_false_positive_rate(ablation):.2f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="lasso", choices=("lasso", "ridge"))
    parser.add_argument("--horizons", type=int, nargs="+", default=list(L.HORIZONS), choices=L.HORIZONS)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = Path(args.out or REPO / f"regression/validation/results/diagnostics_{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    t0 = time.time()
    df = L.load_frame(REPO)                       # July and later are not loaded
    F, groups, binary = L.build_group_features(df)
    group_of = {c: g for g, cs in groups.items() for c in cs}
    Fp, groups_p = add_probes(df, F, groups)
    masks = L.fold_masks(df)
    lam = lambda_star(args.model)
    log(f"{args.model}: lambda* {lam}; rows {len(df):,}; months {sorted(df['month'].unique())}")

    preds = {}
    for H in args.horizons:
        rows, ablation, refit = run_horizon(args.model, H, lam[H], df, Fp, groups_p, binary, masks, out, log)
        liq = ~rows["asset"].isin(L.ILLIQUID)
        r2 = 1 - ((rows.y - rows.pred)[liq] ** 2).sum() / ((rows.y - rows.base)[liq] ** 2).sum()
        ref = pd.read_csv(REPO / "regression" / args.model / "results/lambda_choice.csv").set_index("H")
        log(f"H={H} replication: pooled liquid R2 {r2:.8f} vs {args.model}/results/lambda_choice.csv "
            f"{ref.loc[H, 'R2_at_lam_star']:.8f}")
        summarize(H, ablation, refit, log)
        preds[H] = rows

    # signal map and staleness on the validation rows of the four folds
    val = np.zeros(len(df), bool)
    for m in SEL:
        val |= masks[m][1]
    idx = pd.DatetimeIndex(df.loc[val, "timestamp"])
    meta = FA.make_meta(idx, df.loc[val, "asset"].to_numpy())
    X = F.loc[val].reset_index(drop=True)
    key = pd.MultiIndex.from_arrays([idx, df.loc[val, "asset"].to_numpy()])
    targets, resid = {}, {}
    for H in L.HORIZONS:
        y = df.loc[val, f"target_h{H}"].to_numpy(float)
        targets[H] = np.where(L.scored_rows(df, H)[val], y, np.nan)
        if H in preds:
            p = preds[H]
            pos = key.get_indexer(pd.MultiIndex.from_arrays([pd.DatetimeIndex(p["timestamp"]), p["asset"]]))
            r = np.full(len(X), np.nan)
            r[pos] = p["y"].to_numpy() - p["pred"].to_numpy()
            resid[f"resid_h{H}"] = r
    smap = pd.concat([SD.signal_map(X, targets, meta).assign(target="y"),
                      SD.signal_map(X, resid, meta, levels=("pooled",)).assign(target="residual")],
                     ignore_index=True)
    smap.to_csv(out / "signal_map.csv", index=False)
    pooled = smap[(smap.level == "pooled") & (smap.by == "all")]
    ic = pooled[pooled.target == "y"].pivot_table(index="feature", columns="horizon", values="ic_mean")
    ic.columns = [f"IC_h{c}" for c in ic.columns]
    for name in resid:
        ic[name.replace("resid", "resid_IC")] = pooled[pooled.horizon == name].set_index("feature")["ic_mean"]
    ic["group"] = ic.index.map(group_of)              # lrv_{H}m is the anchor at its own H
    ic = ic.reindex(ic["IC_h15"].abs().sort_values(ascending=False).index)
    ic.to_csv(out / "signal_map_summary.csv")
    log("\nRank IC with the target (pooled cells) and with the model residual, top 20 features by |IC_h15|:")
    log(ic.head(20).round(3).to_string())
    rcols = [c for c in ic.columns if c.startswith("resid_IC")]
    if rcols:
        worst = ic[rcols].abs().max(axis=1).sort_values(ascending=False)
        log("\nLargest |residual IC| (information the model leaves on the table):")
        log(ic.loc[worst.index[:10], rcols + ["group"]].round(3).to_string())

    top = list(ic.index[:12])
    stale = SD.staleness_decay(X[top], targets[15], meta)
    stale.to_csv(out / "staleness_h15.csv", index=False)
    wide = stale.pivot_table(index="feature", columns="lag", values="ic_mean")
    wide["half_life_min"] = stale.groupby("feature")["half_life_min"].first()
    log("\nStaleness, H = 15: IC of the feature lagged k minutes (deseasonalized, by cell):")
    log(wide.round(3).to_string())

    for H, p in preds.items():
        pos = key.get_indexer(pd.MultiIndex.from_arrays([pd.DatetimeIndex(p["timestamp"]), p["asset"]]))
        slices = SD.model_slices(p["y"].to_numpy(), p["pred"].to_numpy(), p["base"].to_numpy(),
                                 meta.iloc[pos].reset_index(drop=True))
        for name, table in slices.items():
            table.to_csv(out / f"model_by_{name}_h{H}.csv", index=False)
    log(f"\ndone in {time.time() - t0:.0f}s; outputs in {out}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
