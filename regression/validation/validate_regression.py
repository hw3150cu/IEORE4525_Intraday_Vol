"""Validation of the regression results (OLS / Ridge / Lasso, selection months March-June 2021).

This complements the audit already recorded in ``PROTOCOL_ridge_lasso.md``
(sklearn refits of the nested fits, truncation at the end of March, a
shuffled-target placebo, the one-time July test). It does not repeat those
checks:

V1 reproduction       rebuild every fold from the dataset; recompute the
                      committed overall.csv rows of the baseline, the
                      selected OLS, Ridge and Lasso, and check them
V2 fold integrity     train < 30-min embargo < validation; July never
                      loaded; nested λ uses earlier months only
V3 benchmarks         the chosen Lasso against stronger references than the
                      L = H baseline:
                      - the L = 30 look-back, rescaled by sqrt(H/30) (the
                        best baseline in the baseline report; L = H in each session's first 30
                        minutes, where rv_30m is not yet defined);
                      - HAR (anchor + memory OLS);
                      - the all-groups OLS;
                      each with a Newey-West DM test
V4 robustness         Lasso vs baseline by asset (R², DM t, MZ slope), by
                      month, and by market-volatility regime (bias, the
                      baseline's turbulent over-prediction)
V5 zero-RV rows       flat-window targets (log 1e-5 = -11.5) dropped from
                      *training only*; the effect on liquid, all-17 and
                      TGP/USX scores
V6 look-ahead         reads the outputs of ``check_lookahead.py`` (raw CSV ->
                      cleaning -> features)

Usage (from the repo root)::

    python regression/validation/validate_regression.py

Writes ``regression/validation/results/validation_report.txt`` and CSVs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "regression"))
sys.path.insert(0, str(HERE))

import penalized_lib as P  # noqa: E402
from feature_diagnostics import lambda_star, solve  # noqa: E402

L = P.L
SEL = list(L.SELECTION_MONTHS)
OUT = HERE / "results"
OLS_SELECTED = ["memory", "market", "return_shape", "daily_lag"]      # OLS/PROTOCOL.md result
ZERO_RV = np.log(L.EPS) + 1e-6
pd.set_option("display.width", 220, "display.max_columns", 30)
LINES: list[str] = []


def log(msg=""):
    print(msg, flush=True)
    LINES.append(str(msg))


def section(title):
    log(f"\n{'=' * 110}\n{title}\n{'=' * 110}")


def metrics(y, pred, base):
    m = L.forecast_metrics(y, pred, base)
    d = y - pred
    m["qlike_mean"] = float(np.mean(np.exp(2 * d) - 2 * d - 1))
    return m


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    df = L.load_frame(REPO)
    F, groups, binary = L.build_group_features(df)
    masks = L.fold_masks(df)
    lam = {m: lambda_star(m) for m in ("lasso", "ridge")}
    log(f"rows {len(df):,}; months {sorted(df['month'].unique())}; lambda* {lam}")

    # ------------------------------------------------------------------ folds and forecasts
    preds = {}
    for H in L.HORIZONS:
        parts = []
        for month in SEL:
            fd = L.prepare_fold(df, F, groups, binary, masks, month, H)
            va = masks[month][1] & L.scored_rows(df, H)
            p = {"baseline": fd.base_v,
                 "ols_selected": L.solve(fd, OLS_SELECTED)[2],
                 "ols_har": L.solve(fd, ["memory"])[2],
                 "ols_all": L.solve(fd, list(L.GROUP_ORDER))[2]}
            for model in ("ridge", "lasso"):
                beta = solve(model, fd.G, fd.b, fd.n_train, lam[model][H])
                p[model] = fd.mu_y_v + fd.Zv.astype(np.float64) @ beta
            # zero-RV rows dropped from training only (V5)
            flat = df[f"target_h{H}"].to_numpy(float) > ZERO_RV
            fz = L.prepare_fold(df, F, groups, binary, masks, month, H, train_filter=flat)
            assert np.array_equal(fz.y_v, fd.y_v)
            p["lasso_no_zero_rv_train"] = fz.mu_y_v + fz.Zv.astype(np.float64) @ solve(
                "lasso", fz.G, fz.b, fz.n_train, lam["lasso"][H])
            lb30 = np.log(df.loc[va, "rv_30m"].to_numpy(float) * np.sqrt(H / 30) + L.EPS)  # as baseline notebook
            p["lookback_30"] = np.where(np.isfinite(lb30), lb30, fd.base_v)   # L=H in the first 30 minutes
            parts.append(pd.DataFrame({"H": H, "month": month, "y": fd.y_v, "asset": fd.asset_v,
                                       "liquid": fd.liquid_v, "date": fd.date_v, "minute": fd.minute_v,
                                       "timestamp": df.loc[va, "timestamp"].to_numpy(),
                                       "xlogrv": df.loc[va, "xasset_logrv_mean"].to_numpy(float),
                                       "n_train": fd.n_train, "n_train_no_zero": fz.n_train, **p}))
        preds[H] = pd.concat(parts, ignore_index=True)
        log(f"H={H}: folds rebuilt ({time.time() - t0:.0f}s)")
    allp = pd.concat(preds.values(), ignore_index=True)
    allp.to_parquet(OUT / "validation_predictions.parquet", index=False)

    # ------------------------------------------------------------------ V1
    section("V1 reproduction of the committed results (max |recomputed - committed| over every metric)")
    ref = {"lasso": pd.read_csv(REPO / "regression/lasso/results/overall.csv"),
           "ridge": pd.read_csv(REPO / "regression/ridge/results/overall.csv"),
           "ols_selected": pd.read_csv(REPO / "regression/OLS/results/overall.csv")}
    base_ref = pd.read_csv(REPO / "baseline/results/overall.csv")
    rows = []
    for H, p in preds.items():
        for label, sub in (("liquid 15", p[p.liquid]), ("all 17", p)):
            for model, table in ref.items():
                r = table[(table.H == H) & (table.assets == label)]
                r = r[r.model != "baseline"].iloc[0]
                m = metrics(sub.y.values, sub[model].values, sub.baseline.values)
                cols = [c for c in m if c in r.index and c != "n"]
                rows.append({"H": H, "assets": label, "model": model, "n": m["n"], "n_ref": int(r.n),
                             "max_abs_gap": max(abs(m[c] - r[c]) for c in cols), "r2_oos": m["r2_oos"]})
            b = base_ref[(base_ref.H == H) & (base_ref.assets == ("ex TGP/USX" if label == "liquid 15" else label))].iloc[0]
            m = metrics(sub.y.values, sub.baseline.values, sub.baseline.values)
            rows.append({"H": H, "assets": label, "model": "baseline (baseline/results)", "n": m["n"], "n_ref": int(b.n),
                         "max_abs_gap": max(abs(m["rmse"] - b.RMSE), abs(m["mz_slope"] - b.MZ_b),
                                            abs(m["qlike_median"] - b.QLIKE_median)), "r2_oos": 0.0})
    v1 = pd.DataFrame(rows)
    log(v1.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    log(f"row counts identical: {bool((v1.n == v1.n_ref).all())}; largest gap {v1.max_abs_gap.max():.2e}")

    # ------------------------------------------------------------------ V2
    section("V2 fold integrity")
    local = pd.DatetimeIndex(df["timestamp"]).tz_convert("America/New_York")
    for month in L.INNER_MONTHS:
        tr, va = masks[month]
        gap = local[va].min() - local[tr].max()
        log(f"{month}: train {local[tr].min():%Y-%m-%d} .. {local[tr].max():%Y-%m-%d %H:%M}, "
            f"val {local[va].min():%Y-%m-%d %H:%M} .. {local[va].max():%Y-%m-%d %H:%M}, gap {gap}, "
            f"overlap {int((tr & va).sum())}")
    log(f"rows from July 2021 or later loaded: {int((df['month'] >= L.TEST_MONTH).sum())}")
    nested = pd.read_csv(REPO / "regression/lasso/results/nested.csv")
    leak = [r for r in nested.itertuples() if any(m >= r.outer_month for m in r.inner_months.split(","))]
    log(f"nested lambda choices using their own or a later month: {len(leak)} of {len(nested)}")

    # ------------------------------------------------------------------ V3
    section("V3 Lasso against stronger references (liquid 15, Mar-Jun pooled; DM = Newey-West on daily means, "
            "t > 0 means the Lasso is better)")
    rows = []
    for H, p in preds.items():
        q = p[p.liquid]
        for ref_name in ("baseline", "lookback_30", "ols_har", "ols_selected", "ols_all", "ridge"):
            m = metrics(q.y.values, q[ref_name].values, q.baseline.values)
            dm = L.diebold_mariano(q.y.values, q.lasso.values, q[ref_name].values, q.date.values)
            rows.append({"H": H, "reference": ref_name, "ref_r2_vs_base": m["r2_oos"],
                         "lasso_r2_vs_ref": 1 - ((q.y - q.lasso) ** 2).sum() / ((q.y - q[ref_name]) ** 2).sum(),
                         "DM_t": dm["t_stat"], "ref_mz_slope": m["mz_slope"], "ref_qlike_med": m["qlike_median"]})
    v3 = pd.DataFrame(rows)
    v3.to_csv(OUT / "v3_benchmarks.csv", index=False)
    log(v3.round(4).to_string(index=False))

    # ------------------------------------------------------------------ V4
    section("V4 robustness of the Lasso vs the baseline")
    rows = []
    for H, p in preds.items():
        for a, q in p.groupby("asset"):
            m, b = metrics(q.y.values, q.lasso.values, q.baseline.values), metrics(q.y.values, q.baseline.values, q.baseline.values)
            dm = L.diebold_mariano(q.y.values, q.lasso.values, q.baseline.values, q.date.values)
            rows.append({"H": H, "asset": a, "n": m["n"], "r2_vs_base": m["r2_oos"], "DM_t": dm["t_stat"],
                         "mz_slope": m["mz_slope"], "mz_slope_base": b["mz_slope"], "bias": m["bias"],
                         "qlike_med": m["qlike_median"], "qlike_med_base": b["qlike_median"]})
    v4a = pd.DataFrame(rows)
    v4a.to_csv(OUT / "v4_by_asset.csv", index=False)
    for H in L.HORIZONS:
        t = v4a[v4a.H == H]
        log(f"H={H}: assets with R2>0 {int((t.r2_vs_base > 0).sum())}/17, DM t>2 {int((t.DM_t > 2).sum())}/17; "
            f"R2 range {t.r2_vs_base.min():.3f} ({t.loc[t.r2_vs_base.idxmin(), 'asset']}) .. "
            f"{t.r2_vs_base.max():.3f} ({t.loc[t.r2_vs_base.idxmax(), 'asset']}); "
            f"MZ slope range {t.mz_slope.min():.2f} .. {t.mz_slope.max():.2f} (baseline {t.mz_slope_base.min():.2f} .. {t.mz_slope_base.max():.2f})")
    log("\nby asset, H = 15:")
    log(v4a[v4a.H == 15].drop(columns="H").round(3).to_string(index=False))

    rows = []
    for H, p in preds.items():
        q = p[p.liquid & np.isfinite(p.xlogrv)].copy()
        q["regime"] = pd.qcut(q.xlogrv, 3, labels=["calm", "normal", "turbulent"])
        for (month_or_all, reg), s in [(("all", r), s) for r, s in q.groupby("regime", observed=True)] + \
                                      [((m, "all"), s) for m, s in q.groupby("month")]:
            m = metrics(s.y.values, s.lasso.values, s.baseline.values)
            rows.append({"H": H, "month": month_or_all, "regime": reg, "n": m["n"], "r2_vs_base": m["r2_oos"],
                         "bias_lasso": m["bias"], "bias_base": float(np.mean(s.baseline - s.y)),
                         "mz_slope": m["mz_slope"]})
    v4b = pd.DataFrame(rows)
    v4b.to_csv(OUT / "v4_by_regime_and_month.csv", index=False)
    log("\nby market-volatility regime (terciles of xasset_logrv_mean on the scored rows) and by month, liquid 15:")
    log(v4b.round(4).to_string(index=False))

    # ------------------------------------------------------------------ V5
    section("V5 zero-RV targets (y = log 1e-5) dropped from TRAINING only; scored rows unchanged")
    rows = []
    for H, p in preds.items():
        share_train = 1 - p.groupby("month").n_train_no_zero.first() / p.groupby("month").n_train.first()
        log(f"H={H}: zero-RV share of training rows by fold {share_train.round(4).to_dict()}; "
            f"of scored rows: all {np.mean(p.y <= ZERO_RV):.3%}, liquid {np.mean(p.y[p.liquid] <= ZERO_RV):.3%}")
        for label, keep in (("liquid 15", p.liquid), ("all 17", np.ones(len(p), bool)), ("TGP+USX", ~p.liquid),
                            ("all 17, y > floor", p.y > ZERO_RV)):
            s = p[keep]
            for model in ("lasso", "lasso_no_zero_rv_train"):
                m = metrics(s.y.values, s[model].values, s.baseline.values)
                rows.append({"H": H, "rows": label, "train": model, "n": m["n"], "rmse": m["rmse"],
                             "r2_vs_base": m["r2_oos"], "qlike_med": m["qlike_median"],
                             "qlike_mean": m["qlike_mean"], "bias": m["bias"], "mz_slope": m["mz_slope"]})
    v5 = pd.DataFrame(rows)
    v5.to_csv(OUT / "v5_zero_rv_training.csv", index=False)
    log(v5.round(4).to_string(index=False))

    # ------------------------------------------------------------------ V6
    section("V6 look-ahead on the raw data (check_lookahead.py)")
    found = sorted(OUT.glob("lookahead_*.txt"))
    for f in found:
        log(f"{f.name}: " + " | ".join(line for line in f.read_text().splitlines()
                                       if line.startswith(("cut", "PASS", "FAIL")) or "  " in line[:2]))
    if not found:
        log("not run yet: python regression/validation/check_lookahead.py > "
            "regression/validation/results/lookahead_<date>.txt")

    log(f"\ndone in {time.time() - t0:.0f}s")
    (OUT / "validation_report.txt").write_text("\n".join(LINES) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
