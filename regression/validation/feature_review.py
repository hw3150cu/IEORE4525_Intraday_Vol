"""Feature review: the Jan-Feb feature screen against the regression evidence (Mar-Jun).

It joins, per feature of the protocol design (``OLS/ols_lib.build_group_features``):
- the train-only screen (``analysis/feature_screen_ic.csv``,
  ``analysis/feature_clusters.csv`` on main): pooled and per-asset IC, NaN
  rate, redundancy cluster;
- the out-of-sample signal map from ``feature_diagnostics.py``: rank IC
  within (asset, time-of-day) cells on March-June, and IC with the Lasso
  residual;
- the Lasso at λ*: non-zero folds, sign stability, and bootstrap selection
  frequency (``lasso/results/stability_features.csv``);
- a leave-one-feature-out refit (new here). The Lasso is refitted at λ*
  without the feature (its missing-value flag stays). ΔMSE is pooled over
  March-June on liquid assets, with a t-stat on daily sums.

It then scores feature lists on the four folds, Lasso at λ* and OLS:
- A: the protocol design (every group; the frozen model);
- B: the screen's pruned list (``screen_list``), built mechanically from its
  section 7 using Jan-Feb information only, so its March-June score is an
  honest test of the screen;
- C: the refined list (``refined_list``), written after reading this
  evidence. Its March-June score is therefore optimistic, and July is
  already spent. It is reported for interpretation, not as a new model.
  ``C_refined_plus_tod`` adds the six time-of-day harmonics back;
- B + family: each family the screen dropped, added back to B one at a
  time, to show which drops cause B's loss.

Usage (from the repo root)::

    python regression/validation/feature_review.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "regression"), str(HERE)]

import penalized_lib as P  # noqa: E402
from feature_diagnostics import lambda_star, solve  # noqa: E402

L = P.L
SEL = list(L.SELECTION_MONTHS)
OUT = HERE / "results/feature_review"


# --------------------------------------------------------------------------
# raw dataset column -> protocol design column
# --------------------------------------------------------------------------
def raw_to_protocol(raw: str) -> str | None:
    fixed = {"rv_day_so_far": "day_rate", "day_of_week": "dow", "xasset_ret_dispersion": "l_xasset_ret_dispersion",
             "xasset_ret_mean": "l_abs_xasset_ret", "xasset_rv_mean_x_session": "xlogrv_x_session",
             "avg_trade_size_mean_15m": "l_trade_size_15m", "volume_tod_ratio": "l_volume_tod_ratio",
             "spread": "l_spread", "Trade Stale Indicator": "stale_trade", "Bid-Ask Stale Indicator": "stale_quote",
             "overnight_gap_ret": "abs_overnight_gap", "ret_15m": "ret_15m"}
    if raw in fixed:
        return fixed[raw]
    for pat, rep in ((r"^rv_(\d+)m$", r"lrv_\1m"), (r"^rv(\d+)m_lag1d$", r"lrv\1m_lag1d"),
                     (r"^rv_tod_ratio_(\d+)m$", r"l_rv_tod_ratio_\1m"), (r"^range_(\d+)m$", r"lrange_\1m"),
                     (r"^ticks_sum_(\d+)m$", r"l_ticks_\1m"), (r"^volume_sum_(\d+)m$", r"l_volume_\1m"),
                     (r"^spread_(mean|std)_(\d+)m$", r"l_spread_\1_\2m"), (r"^ret_(5|30)m$", r"l_absret_\1m"),
                     (r"^vol_ratio_(.+)$", r"l_vol_ratio_\1")):
        import re
        if re.match(pat, raw):
            return re.sub(pat, rep, raw)
    passthrough = ("tod_", "xasset_logrv_", "volume_accel_", "spread_zscore_", "qa_", "rskew_", "rkurt_",
                   "ret1m_autocorr_", "dist_from_")
    return raw if raw.startswith(passthrough) else None


def read_screen() -> tuple[pd.DataFrame, pd.DataFrame]:
    def load(name):
        local = REPO / "analysis" / name
        if local.exists():
            return pd.read_csv(local)
        text = subprocess.run(["git", "-C", str(REPO), "show", f"origin/main:analysis/{name}"],
                              capture_output=True, text=True, check=True).stdout
        return pd.read_csv(StringIO(text))
    return load("feature_screen_ic.csv"), load("feature_clusters.csv")


# --------------------------------------------------------------------------
# feature lists
# --------------------------------------------------------------------------
def screen_list(H: int, cols: list[str]) -> list[str]:
    """The screen's section 7 applied to the protocol design (Jan-Feb information only).

    One representative per redundancy cluster, the near-duplicate collapses,
    one activity feature, dead/zero-signal features dropped. The protocol
    anchor lrv_{H}m is kept and stands in for its cluster's representative.
    """
    anchor = f"lrv_{H}m"
    drop = {
        # cluster 0 {rv_30m, rv_60m, rv_15m, range_30m} + range_15m collapse: keep rv_30m
        "lrv_60m", "lrv_15m", "lrange_30m", "lrange_15m",
        # cluster 2 {range_5m, rv_5m}: keep range_5m
        "lrv_5m",
        # cluster 3 + collapse: keep rv30m_lag1d
        "lrv15m_lag1d", "lrv5m_lag1d",
        # spread: one dispersion (std_15m), one level (mean_5m)
        "l_spread_std_5m", "l_spread_std_30m", "l_spread_mean_15m", "l_spread_mean_30m", "l_spread",
        # rv_tod_ratio 15m/30m: keep 30m
        "l_rv_tod_ratio_15m",
        # activity: one feature overall, ticks_sum_15m
        "l_ticks_5m", "l_ticks_30m", "l_volume_5m", "l_volume_15m", "l_volume_30m",
        # vol ratios 5_15 / 5_30: keep 5_30
        "l_vol_ratio_5_15",
        # dist_from_*: keep high_30m and low_15m (higher IC of each pair)
        "dist_from_high_15m", "dist_from_low_30m",
        # quote imbalance windows: keep one of each (30m); 15m volume is zero-signal anyway
        "qa_ticks_imbalance_mean_15m", "qa_volume_imbalance_mean_15m",
        # dead / zero-signal
        "spread_zscore_15m", "spread_zscore_30m", "rskew_15m", "dow_1", "dow_2", "dow_3", "dow_4",
    }
    keep = [c for c in cols if c.split("__")[0] not in drop]
    if anchor not in keep:                      # the anchor replaces its cluster's representative
        keep = [anchor] + keep
        rep = {"lrv_15m": "lrv_30m", "lrv_5m": "lrange_5m"}.get(anchor)
        keep = [c for c in keep if c.split("__")[0] != rep]
    return keep


REFINED = [
    # memory: HAR-style spread of windows plus the time-normalized day rate (lrv_30m is redundant given 15m + 60m)
    "lrv_5m", "lrv_15m", "lrv_60m", "day_rate",
    # range: the 5-minute range is the only window with unique information
    "lrange_5m",
    # market: level and its session interaction carry it; return dispersion adds a little at H = 5
    "xasset_logrv_mean", "xlogrv_x_session", "l_xasset_ret_dispersion",
    # daily lag: one ratio, one prior-day level (the six lag features substitute for each other)
    "l_rv_tod_ratio_5m", "lrv30m_lag1d",
    # activity: seasonally normalized volume plus two level windows
    "l_volume_tod_ratio", "l_volume_30m", "l_ticks_5m",
    # liquidity: spread level at two windows and the quote staleness flag
    "l_spread_mean_5m", "l_spread_mean_15m", "stale_quote",
    # return shape: position in the recent range and the medium/long volatility ratio
    "dist_from_high_15m", "dist_from_low_15m", "l_vol_ratio_15_30",
]
TOD_HARMONICS = ["tod_sin", "tod_cos", "tod_sin2", "tod_cos2", "tod_sin3", "tod_cos3"]


def refined_list(H: int, cols: list[str]) -> list[str]:
    """Evidence-based list (FEATURE_REVIEW.md): 19 features + the anchor + their missing flags.

    Written after reading the March-June evidence, so its March-June score is
    optimistic. No calendar terms: seasonality enters through day_rate,
    rv_tod_ratio, volume_tod_ratio and the market x session interaction.
    """
    keep = set(REFINED) | {f"lrv_{H}m"}
    return [c for c in cols if c.split("__")[0] in keep]


def refined_plus_tod(H: int, cols: list[str]) -> list[str]:
    keep = set(REFINED) | {f"lrv_{H}m"} | set(TOD_HARMONICS)
    return [c for c in cols if c.split("__")[0] in keep]


# families the screen dropped, for the add-back analysis (each is added back to list B)
SCREEN_DROP_FAMILIES = {
    "memory windows (lrv_5m/15m/60m)": ["lrv_5m", "lrv_15m", "lrv_60m"],
    "lrv_60m only": ["lrv_60m"],
    "range windows (15m/30m)": ["lrange_15m", "lrange_30m"],
    "prior-day lags (5m/15m)": ["lrv5m_lag1d", "lrv15m_lag1d"],
    "rv_tod_ratio_15m": ["l_rv_tod_ratio_15m"],
    "spread windows (level, mean 15/30, std 5/30)": ["l_spread", "l_spread_mean_15m", "l_spread_mean_30m",
                                                    "l_spread_std_5m", "l_spread_std_30m"],
    "activity windows (ticks 5/30, volume 5/15/30)": ["l_ticks_5m", "l_ticks_30m", "l_volume_5m",
                                                      "l_volume_15m", "l_volume_30m"],
    "dist_from pair partners": ["dist_from_high_15m", "dist_from_low_30m"],
    "vol_ratio_5_15": ["l_vol_ratio_5_15"],
    "quote-imbalance windows": ["qa_ticks_imbalance_mean_15m", "qa_volume_imbalance_mean_15m"],
    "dead / zero-signal (zscores, rskew_15m, weekday)": ["spread_zscore_15m", "spread_zscore_30m", "rskew_15m",
                                                         "dow_1", "dow_2", "dow_3", "dow_4"],
}


# --------------------------------------------------------------------------
# fitting on column subsets of the stored folds
# --------------------------------------------------------------------------
def fit_subset(fd, keep_idx: np.ndarray, model: str, lam: float, warm=None) -> np.ndarray:
    G, b = fd.G[np.ix_(keep_idx, keep_idx)], fd.b[keep_idx]
    if model == "ols":
        return np.linalg.lstsq(G, b, rcond=None)[0]
    return solve("lasso", G, b, fd.n_train, lam, warm=warm)


def predict(fd, keep_idx, beta):
    return fd.mu_y_v + fd.Zv[:, keep_idx].astype(np.float64) @ beta


def daily_t(diff: np.ndarray, dates: np.ndarray) -> float:
    d = pd.Series(diff).groupby(dates).sum()
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std(ddof=1) > 0 else np.nan


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    df = L.load_frame(REPO)
    F, groups, binary = L.build_group_features(df)
    masks = L.fold_masks(df)
    lam = lambda_star("lasso")
    store = {(m, H): L.prepare_fold(df, F, groups, binary, masks, m, H) for m in SEL for H in L.HORIZONS}
    print(f"folds built ({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- LOFO + coefficients
    lofo_rows, coef_rows, full_pred = [], [], {}
    for H in L.HORIZONS:
        acc: dict[str, dict] = {}
        for m in SEL:
            fd = store[(m, H)]
            allidx = np.arange(len(fd.cols))
            beta = fit_subset(fd, allidx, "lasso", lam[H])
            pred = predict(fd, allidx, beta)
            full_pred[(m, H)] = pred
            liq = fd.liquid_v
            e_full = (fd.y_v - pred) ** 2
            for c, g, w in zip(fd.cols, fd.col_group, beta):
                coef_rows.append({"H": H, "month": m, "feature": c, "group": g, "coef": w})
            for j, c in enumerate(fd.cols):
                if c.endswith("__nan"):
                    continue
                keep = np.delete(allidx, j)
                w = fit_subset(fd, keep, "lasso", lam[H], warm=beta[keep])
                diff = ((fd.y_v - predict(fd, keep, w)) ** 2 - e_full)[liq]
                a = acc.setdefault(c, {"group": fd.col_group[j], "diff": [], "dates": [], "base": 0.0, "month_pct": {}})
                a["diff"].append(diff)
                a["dates"].append(fd.date_v[liq])
                a["base"] += e_full[liq].sum()
                a["month_pct"][m] = 100 * diff.sum() / e_full[liq].sum()
        for c, a in acc.items():
            diff, dates = np.concatenate(a["diff"]), np.concatenate(a["dates"])
            lofo_rows.append({"H": H, "feature": c, "group": a["group"], "lofo_dmse_pct": 100 * diff.sum() / a["base"],
                              "lofo_t": daily_t(diff, dates),
                              "lofo_months_positive": sum(v > 0 for v in a["month_pct"].values())})
        print(f"H={H}: leave-one-feature-out done ({time.time() - t0:.0f}s)", flush=True)
    lofo = pd.DataFrame(lofo_rows)
    coefs = pd.DataFrame(coef_rows)
    cstat = coefs.groupby(["H", "feature"]).agg(
        folds_nonzero=("coef", lambda s: int((s != 0).sum())),
        sign_stable=("coef", lambda s: bool((s != 0).all() and np.sign(s).nunique() == 1)),
        mean_coef=("coef", "mean")).reset_index()

    # ---------------------------------------------------------------- feature table
    ic, clusters = read_screen()
    ic["feature_protocol"] = ic["feature"].map(raw_to_protocol)
    clusters["feature_protocol"] = clusters["feature"].map(raw_to_protocol)
    scr = ic.merge(clusters[["feature", "cluster", "seed", "cluster_size"]], on="feature", how="left")
    scr = scr.dropna(subset=["feature_protocol"]).rename(columns={"feature": "feature_raw"})
    scr = scr[scr.feature_protocol != "dow"]
    smap = pd.read_csv(HERE / "results/diagnostics_lasso/signal_map_summary.csv").rename(columns={"feature": "feature_protocol"})
    stab = pd.read_csv(REPO / "regression/lasso/results/stability_features.csv")
    tables = []
    for H in L.HORIZONS:
        t = lofo[lofo.H == H].merge(cstat[cstat.H == H].drop(columns="H"), on="feature", how="left")
        t = t.merge(stab[stab.H == H][["feature", "lasso_freq", "lasso_opposite_sign"]], on="feature", how="left")
        t = t.merge(smap[["feature_protocol", f"IC_h{H}", f"resid_IC_h{H}"]].rename(
            columns={"feature_protocol": "feature", f"IC_h{H}": "val_cell_IC", f"resid_IC_h{H}": "val_resid_IC"}),
            on="feature", how="left")
        t = t.merge(scr[["feature_protocol", "feature_raw", f"ic_h{H}", "ic_h15_asset_median", "nan_rate",
                         "cluster", "seed", "cluster_size"]].rename(
            columns={"feature_protocol": "feature", f"ic_h{H}": "screen_pooled_IC"}), on="feature", how="left")
        tables.append(t)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT / "feature_table.csv", index=False)

    # ---------------------------------------------------------------- feature lists
    rows, monthly = [], []
    for H in L.HORIZONS:
        lists = {"A_protocol": None, "B_screen": screen_list, "C_refined": refined_list,
                 "C_refined_plus_tod": refined_plus_tod}
        for fam, members in SCREEN_DROP_FAMILIES.items():
            lists[f"B + {fam}"] = (lambda fam_members: lambda h, cols: screen_list(h, cols) + [
                c for c in cols if c.split("__")[0] in fam_members and c not in screen_list(h, cols)])(set(members))
        for name, fn in lists.items():
            for model in (("lasso", "ols") if not name.startswith("B + ") else ("lasso",)):
                sse = base = 0.0
                diffs, dates, n_cols = [], [], []
                for m in SEL:
                    fd = store[(m, H)]
                    keep_names = fd.cols if fn is None else fn(H, list(fd.cols))
                    if keep_names is None:
                        break
                    idx = np.array([i for i, c in enumerate(fd.cols) if c in set(keep_names)])
                    pred = predict(fd, idx, fit_subset(fd, idx, model, lam[H]))
                    liq = fd.liquid_v
                    e = ((fd.y_v - pred) ** 2)[liq]
                    e_a = ((fd.y_v - full_pred[(m, H)]) ** 2)[liq]
                    b2 = ((fd.y_v - fd.base_v) ** 2)[liq]
                    sse, base = sse + e.sum(), base + b2.sum()
                    diffs.append(e - e_a)
                    dates.append(fd.date_v[liq])
                    n_cols.append(len(idx))
                    monthly.append({"H": H, "list": name, "model": model, "month": m, "r2": 1 - e.sum() / b2.sum()})
                else:
                    d = np.concatenate(diffs)
                    rows.append({"H": H, "list": name, "model": model, "n_columns": f"{min(n_cols)}-{max(n_cols)}",
                                 "r2_vs_base": 1 - sse / base,
                                 "dmse_pct_vs_A_lasso": 100 * d.sum() / (sse - d.sum()),
                                 "t_vs_A_lasso": daily_t(d, np.concatenate(dates))})
    lists_table = pd.DataFrame(rows)
    lists_table.to_csv(OUT / "feature_lists.csv", index=False)
    pd.DataFrame(monthly).to_csv(OUT / "feature_lists_by_month.csv", index=False)

    # ---------------------------------------------------------------- printout
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 400)
    show = ["feature", "group", "lofo_dmse_pct", "lofo_t", "lofo_months_positive", "folds_nonzero", "sign_stable",
            "lasso_freq", "val_cell_IC", "val_resid_IC", "screen_pooled_IC", "ic_h15_asset_median", "cluster"]
    for H in L.HORIZONS:
        t = table[table.H == H].sort_values("lofo_dmse_pct", ascending=False)
        print(f"\nH={H}: leave-one-feature-out (% MSE increase when the feature is removed and the Lasso refitted)")
        print(t[show].round(4).to_string(index=False))
    print("\nfeature lists (liquid 15, Mar-Jun pooled; t > 0 means worse than the protocol Lasso):")
    print(lists_table.round(4).to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s; outputs in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
