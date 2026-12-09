"""Is the feature matrix fit for linear regression? Design and residual checks.

Every check uses the protocol design (``OLS/ols_lib.prepare_fold``): the
standardized, asset-demeaned training matrix of each fold. So ``Q = Z'Z/n``
is the within-asset correlation matrix of the design.

1. Collinearity, per fold and horizon:
   - numerical rank, condition number, exact duplicate columns;
   - pairs with |r| > 0.9;
   - VIFs, after the exact duplicates are removed: for the full design, for
     its feature columns only (no missing-value flags), and for the refined
     list of ``feature_review.py``.
2. Missingness: NaN shares on training rows and how they are handled.
3. Distributions: skewness of each raw dataset column against the
   transformed, winsorized design column (June fold, H = 15).
4. Lasso residuals on March-June:
   - calibration by prediction decile;
   - heteroskedasticity by asset, by time of day and by predicted level;
   - autocorrelation within asset-session, at lags below and above H;
   - tails.
5. Stability: per-month R², and coefficient sign agreement across folds.

Usage (from the repo root; run validate_regression.py and feature_review.py first)::

    python regression/validation/design_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "regression"), str(HERE)]

import penalized_lib as P  # noqa: E402
from feature_review import REFINED, raw_to_protocol  # noqa: E402

L = P.L
SEL = list(L.SELECTION_MONTHS)
OUT = HERE / "results/design_checks"
DUP = 1 - 1e-9


def vif(Q: np.ndarray) -> np.ndarray:
    return np.diag(np.linalg.inv(Q))


def dedupe(Q: np.ndarray, cols: list[str]):
    """Drop the later column of every exactly collinear pair (|r| > DUP); return kept index and the pairs."""
    keep, pairs = [], []
    for j in range(len(cols)):
        twin = next((k for k in keep if abs(Q[j, k]) > DUP), None)
        if twin is None:
            keep.append(j)
        else:
            pairs.append((cols[twin], cols[j], float(Q[j, twin])))
    return np.array(keep), pairs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    df = L.load_frame(REPO)
    F, groups, binary = L.build_group_features(df)
    masks = L.fold_masks(df)

    # ------------------------------------------------------------- 1. collinearity
    rows, vif_rows, dup_rows, pair_rows = [], [], [], []
    for H in L.HORIZONS:
        for m in SEL:
            fd = L.prepare_fold(df, F, groups, binary, masks, m, H, keep_train=(m == "2021-06" and H == 15))
            if fd.train is not None:
                june15 = fd
            Q = fd.G / fd.n_train
            cols = list(fd.cols)
            ev = np.linalg.eigvalsh(Q)
            keep, pairs = dedupe(Q, cols)
            Qd = Q[np.ix_(keep, keep)]
            kc = [cols[i] for i in keep]
            v = pd.Series(vif(Qd), index=kc)
            feat = [i for i, c in enumerate(kc) if not c.endswith("__nan")]
            vf = pd.Series(vif(Qd[np.ix_(feat, feat)]), index=[kc[i] for i in feat])
            ref = [i for i, c in enumerate(kc) if c.split("__")[0] in set(REFINED) | {f"lrv_{H}m"}
                   and not c.endswith("__nan")]
            vr = pd.Series(vif(Qd[np.ix_(ref, ref)]), index=[kc[i] for i in ref])
            iu = np.triu_indices(len(kc), 1)
            r = np.abs(Qd[iu])
            rows.append({"H": H, "month": m, "n_train": fd.n_train, "columns": len(cols),
                         "flag_columns": sum(c.endswith("__nan") for c in cols),
                         "rank": int((ev > ev.max() * 1e-12).sum()), "cond_full": float(ev.max() / max(ev.min(), 1e-300)),
                         "exact_duplicate_pairs": len(pairs), "cond_deduped": float(np.linalg.cond(Qd)),
                         "pairs_r_gt_0.9": int((r > 0.9).sum()), "pairs_r_gt_0.99": int((r > 0.99).sum()),
                         "vif_max": float(v.max()), "vif_median": float(v.median()), "n_vif_gt_10": int((v > 10).sum()),
                         "features_only_vif_max": float(vf.max()), "features_only_n_vif_gt_10": int((vf > 10).sum()),
                         "refined_columns": len(vr), "refined_cond": float(np.linalg.cond(Qd[np.ix_(ref, ref)])),
                         "refined_vif_max": float(vr.max()), "refined_n_vif_gt_10": int((vr > 10).sum())})
            if m == "2021-06":
                for name, s in (("full", v), ("features_only", vf), ("refined", vr)):
                    vif_rows += [{"H": H, "design": name, "column": c, "vif": x} for c, x in s.items()]
                dup_rows += [{"H": H, "kept": a, "duplicate": b, "r": x} for a, b, x in pairs]
                hi = [(kc[i], kc[j], Qd[i, j]) for i, j in zip(*iu) if abs(Qd[i, j]) > 0.9]
                pair_rows += [{"H": H, "a": a, "b": b, "r": x} for a, b, x in hi]
    coll = pd.DataFrame(rows)
    coll.to_csv(OUT / "collinearity_by_fold.csv", index=False)
    vifs = pd.DataFrame(vif_rows)
    vifs.to_csv(OUT / "vif_june.csv", index=False)
    pd.DataFrame(dup_rows).to_csv(OUT / "exact_duplicates_june.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(OUT / "high_corr_pairs_june.csv", index=False)
    print("1. COLLINEARITY (Q = within-asset correlation of the standardized design)")
    print(coll.round(2).to_string(index=False))
    print("\nexact duplicate pairs (June fold):")
    print(pd.DataFrame(dup_rows).round(6).to_string(index=False))
    print("\nlargest VIFs, feature columns only, June fold, H = 15:")
    print(vifs.query("H == 15 and design == 'features_only'").nlargest(15, "vif").round(1).to_string(index=False))
    print("\nVIFs of the refined list, June fold, H = 15:")
    print(vifs.query("H == 15 and design == 'refined'").sort_values("vif", ascending=False).round(2).to_string(index=False))

    # ------------------------------------------------------------- 2. missingness
    tr = masks["2021-06"][0] & L.scored_rows(df, 15)
    nan = F.loc[tr].isna().mean().sort_values(ascending=False)
    miss = pd.DataFrame({"nan_share_train": nan})
    miss.to_csv(OUT / "missingness_june_train.csv")
    any_nan = F.loc[tr].isna().any(axis=1).mean()
    print(f"\n2. MISSINGNESS (June fold training rows, H = 15): {int((nan > 0).sum())} of {len(nan)} features have NaNs; "
          f"rows with any NaN {any_nan:.1%}; top: {nan.head(6).round(3).to_dict()}")

    # ------------------------------------------------------------- 3. distributions
    inverse = {}
    for c in df.columns:
        p = raw_to_protocol(c)
        if p and p != "dow":
            inverse.setdefault(p, c)
    Zt = pd.DataFrame(june15.train["Z"], columns=june15.cols)
    drows = []
    for c in june15.cols:
        if c.endswith("__nan") or c not in inverse or c in binary:
            continue
        raw = df.loc[tr, inverse[c]].astype(float)
        raw = raw[np.isfinite(raw)]
        drows.append({"feature": c, "raw_column": inverse[c], "skew_raw": float(stats.skew(raw)),
                      "kurt_raw": float(stats.kurtosis(raw)), "skew_design": float(stats.skew(Zt[c])),
                      "kurt_design": float(stats.kurtosis(Zt[c]))})
    dist = pd.DataFrame(drows)
    dist.to_csv(OUT / "distributions_june_h15.csv", index=False)
    print(f"\n3. DISTRIBUTIONS (June fold training, H = 15; {len(dist)} continuous features)")
    print(f"median |skew| raw {dist.skew_raw.abs().median():.2f} -> design {dist.skew_design.abs().median():.2f}; "
          f"|skew| > 2: raw {int((dist.skew_raw.abs() > 2).sum())} -> design {int((dist.skew_design.abs() > 2).sum())}; "
          f"median excess kurtosis raw {dist.kurt_raw.median():.1f} -> design {dist.kurt_design.median():.1f}")
    print(dist.reindex(dist.skew_design.abs().sort_values(ascending=False).index).head(8).round(2).to_string(index=False))

    # ------------------------------------------------------------- 4. residuals
    p = pd.read_parquet(HERE / "results/validation_predictions.parquet")
    p = p[p.liquid].copy()
    p["resid"] = p.y - p.lasso
    p["tod"] = (p.minute // 30).astype(int)
    rrows, crows = [], []
    for H, q in p.groupby("H"):
        q = q.sort_values(["asset", "timestamp"])
        e = q.resid.to_numpy()
        key = q.asset.astype(str) + "|" + q.date.astype(str)
        ac = {}
        for lag in (1, 5, H, 2 * H, 60):
            s = q.groupby(key.to_numpy()).resid.shift(lag)
            ok = s.notna().to_numpy()
            ac[f"acf_lag{lag}"] = float(np.corrcoef(e[ok], s.to_numpy()[ok])[0, 1])
        dec = pd.qcut(q.lasso, 10, labels=False)
        cal = q.groupby(dec).agg(pred=("lasso", "mean"), y=("y", "mean"), resid_var=("resid", "var"))
        crows += [{"H": H, "decile": d, **r} for d, r in cal.iterrows()]
        v_asset = q.groupby("asset").resid.var()
        v_tod = q.groupby("tod").resid.var()
        rrows.append({"H": H, "n": len(q), "resid_mean": float(e.mean()), "resid_sd": float(e.std()),
                      "skew": float(stats.skew(e)), "excess_kurt": float(stats.kurtosis(e)),
                      "share_abs_gt_3sd": float(np.mean(np.abs(e - e.mean()) > 3 * e.std())),
                      "calib_max_abs_gap": float((cal.y - cal.pred).abs().max()),
                      "var_ratio_asset_max_min": float(v_asset.max() / v_asset.min()),
                      "var_ratio_tod_max_min": float(v_tod.max() / v_tod.min()),
                      "var_ratio_pred_decile_max_min": float(cal.resid_var.max() / cal.resid_var.min()),
                      "corr_resid2_pred": float(np.corrcoef(e ** 2, q.lasso)[0, 1]), **ac})
    resid = pd.DataFrame(rrows)
    resid.to_csv(OUT / "residuals.csv", index=False)
    pd.DataFrame(crows).to_csv(OUT / "calibration_deciles.csv", index=False)
    print("\n4. LASSO RESIDUALS (liquid 15, Mar-Jun)")
    print(resid.round(3).T.to_string())

    # ------------------------------------------------------------- 5. stability
    lists = pd.read_csv(HERE / "results/feature_review/feature_lists_by_month.csv")
    a = lists.query("list == 'A_protocol' and model == 'lasso'").pivot_table(index="H", columns="month", values="r2")
    t = pd.read_csv(HERE / "results/feature_review/feature_table.csv")
    nz = t[t.folds_nonzero == 4]
    st = nz.groupby("H").sign_stable.mean()
    print("\n5. STABILITY: per-month R2 (Lasso, liquid)")
    print(a.round(4).to_string())
    print("share of always-selected features with the same sign in all 4 folds:", st.round(3).to_dict())
    a.to_csv(OUT / "r2_by_month.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
