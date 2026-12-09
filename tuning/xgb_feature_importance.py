"""Feature-family permutation importance of the Wave 3 XGBoost June-fold booster (models-v1).

Same method as regression/validation/v4_feature_analysis.py (Section 5.4), applied to the tree model:
each family's columns are permuted together by swapping sessions within (asset, minute) strata
(intraday_vol.evaluation.ablation.conditional_permutation_index), with the fitted model kept; the loss is
the per-session mean squared error on the liquid rows, and the t-statistic is clustered by session.
Three repeats. For H = 15 the loss change is also kept by 30-minute bucket.

Only the June (Fold 4) booster is published, so this covers the 22 June sessions; the Lasso analysis
covers all four validation months (86 sessions).

    python -m tuning.xgb_feature_importance --horizon 15 --dataset PATH --booster xgb_v1_h15_fold4_jun.ubj \
        --published xgb_v1_h15_val_mar_jun.parquet --out tuning/results/xgb_importance
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

from intraday_vol.evaluation.ablation import conditional_permutation_index, make_meta
from tuning import july_trees as T
from tuning import splits as S
from tuning.features import build_fold_design, normalize_target_mode
from tuning.final_pass import require_canonical_dataset
from tuning.optuna_xgb import feature_columns_for_set, params_from_trial_dict

REPEATS = 3
BUCKET = 30
MONTH = "2021-06"

# Section 5.4 family rules (regression/validation/v4_feature_analysis.py), unchanged ...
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
# ... plus rules for the tree-only columns. Of the 64 tree-only columns (173 - 109), 16 already match
# FAMILY_RULES (log_range_to_rv_*, rv*m_lag1d, raw spread levels, xasset_rv_*); these cover the other 48
# (raw levels and extra transforms of the same quantities).
EXTRA_RULES = [
    ("own vol, recent windows", ("rv_5m", "rv_15m", "rv_30m", "rv_60m", "range_", "log_noise_ratio_",
                                 "log_vol_ratio_", "vol_ratio_")),
    ("own vol, session to date", ("rv_day_so_far", "log_rv_day_vs_5d")),
    ("vol vs time-of-day norm", ("rv_tod_ratio_",)),
    ("market (other assets)", ("log_rv_rel_market_",)),
    ("trading activity", ("volume_", "value_", "ticks_", "avg_trade_size_")),
    ("liquidity / spread", ("log_realized_amihud_",)),
    ("overnight gap", ("overnight_gap_ret",)),
]
FAMILIES = [f for f, _ in FAMILY_RULES]


def family_of(c: str) -> str:
    for fam, keys in FAMILY_RULES:
        if any(c.startswith(k) or ((k.startswith("_") or " " in k) and k in c) for k in keys):
            return fam
    for fam, keys in EXTRA_RULES:
        if any(c.startswith(k) for k in keys):
            return fam
    raise KeyError(c)


class Sessions:
    """Per-session means of row losses on the liquid rows (as in v4_feature_analysis.py)."""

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
    n = len(d)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n)) if n > 1 and d.std() > 0 else np.nan
    return dict(delta_pct=100 * d.mean() / b.mean(), t=t, p_two=2 * stats.t.sf(abs(t), n - 1), sessions=n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, choices=[5, 15, 30], required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--booster", type=Path, required=True)
    ap.add_argument("--published", type=Path, required=True, help="models-v1 Mar-Jun forecasts (sanity check)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--accept-rebuilt", action="store_true",
                    help="accept a locally rebuilt dataset-v4 (scripts/rebuild_data.py) whose content matches the published fingerprints (docs/data_fingerprints.json) although its bytes differ")
    args = ap.parse_args()
    t0 = time.time()
    H = args.horizon
    if args.accept_rebuilt:
        from intraday_vol.data.fingerprint import check_combined_dataset
        ok, msg = check_combined_dataset(args.dataset)
        if not ok:
            raise SystemExit(f"Rebuilt dataset does not match the published dataset-v4: {msg}")
        print(f"accepted rebuilt dataset: {msg}", flush=True)
    else:
        require_canonical_dataset(args.dataset)
    cfg = T.wave_config(3, H)
    df = T.load_frame(args.dataset, MONTH)
    fold = S.make_final_fold(df, H, MONTH)
    _, feature_set = params_from_trial_dict(cfg["params"], default_feature_set=cfg["feature_set"])
    feature_cols = feature_columns_for_set(feature_set)
    tr_mask = fold.train_mask & (S.liquid_mask(df["asset"]) if cfg["train_liquid_only"] else True)
    design = build_fold_design(df, tr_mask, fold.val_mask, H, feature_cols,
                               target_mode=normalize_target_mode(cfg["target_mode"]),
                               representation=cfg["representation"], ticker_encoding=cfg["ticker_encoding"],
                               ticker_dropout=cfg["ticker_dropout"], dropout_seed=42)
    X = design.X_val
    y = np.asarray(design.y_val_raw, dtype=np.float64)
    offset = np.asarray(design.val_offset, dtype=np.float64)
    del design
    booster = xgb.Booster(model_file=str(args.booster))
    booster.set_param({"nthread": args.n_jobs})
    names = booster.feature_names
    assert list(X.columns) == list(names), "validation matrix columns differ from the booster's"

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return offset + booster.predict(xgb.DMatrix(frame, enable_categorical=True)).astype(np.float64)

    val = df.loc[fold.val_mask]
    pred = predict(X)
    pub = pd.read_parquet(args.published, columns=["timestamp", "asset", "y_pred"])
    chk = val[["timestamp", "asset"]].assign(asset=val["asset"].astype(str), mine=pred).merge(
        pub.assign(asset=pub["asset"].astype(str)), on=["timestamp", "asset"], how="inner", validate="one_to_one")
    sanity = {"rows": int(len(val)), "matched_published": int(len(chk)),
              "corr_with_published_bag": float(np.corrcoef(chk.mine, chk.y_pred)[0, 1]),
              "max_abs_diff_vs_bag": float((chk.mine - chk.y_pred).abs().max())}
    print(f"H={H}: {len(val)} June rows; sanity {sanity}", flush=True)

    meta = make_meta(pd.DatetimeIndex(val["timestamp"]), val["asset"].astype(str).to_numpy())
    sess_codes, sess_index = pd.factorize(meta["session"])
    n_sess = len(sess_index)
    liq = np.asarray(S.liquid_mask(val["asset"]), dtype=bool)
    SS = Sessions(sess_codes, liq, n_sess)
    e2 = (y - pred) ** 2
    base_s = SS.mean(e2)
    feats = [c for c in names if c in set(feature_cols)]  # the 173 features; the ticker code is not a family
    fam_cols = {f: [c for c in feats if family_of(c) == f] for f in FAMILIES}
    fam_cols = {f: c for f, c in fam_cols.items() if c}
    rows, tod = [], []
    for f, cols in fam_cols.items():
        acc = np.zeros(n_sess)
        tod_acc = None
        for r in range(REPEATS):
            perm = conditional_permutation_index(meta, np.random.default_rng(1000 * r + H))
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[perm]
            e2p = (y - predict(Xp)) ** 2
            acc += SS.mean(e2p) - base_s
            if H == 15:
                bk = meta["minute"].to_numpy() // BUCKET
                dd = pd.DataFrame(dict(s=sess_codes[liq], b=bk[liq], d=(e2p - e2)[liq], e=e2[liq]))
                g = dd.groupby(["s", "b"]).agg(d=("d", "mean"), e=("e", "mean")).reset_index()
                tod_acc = g if tod_acc is None else tod_acc.assign(d=tod_acc.d + g.d)
        r_ = clustered(acc / REPEATS, base_s)
        rows.append(dict(H=H, family=f, n_columns=len(cols), **r_))
        if tod_acc is not None:
            tod.append(tod_acc.assign(d=tod_acc.d / REPEATS, family=f))
        print(f"H={H} {f}: {r_['delta_pct']:+.2f}% (t={r_['t']:.1f}), {time.time() - t0:.0f} s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / f"xgb_family_permutation_h{H}.csv", index=False)
    if tod:
        t = pd.concat(tod).groupby(["family", "b"]).agg(d=("d", "mean"), e=("e", "mean")).reset_index()
        t["delta_pct"] = 100 * t.d / t.e
        t["bucket_start"] = t.b.map(lambda b: f"{(570 + BUCKET * b) // 60:02d}:{(570 + BUCKET * b) % 60:02d}")
        t.to_csv(args.out / f"xgb_tod_permutation_h{H}.csv", index=False)
    (args.out / f"xgb_importance_run_h{H}.json").write_text(json.dumps(
        {"H": H, "month": MONTH, "booster": args.booster.name, "repeats": REPEATS, "sessions": n_sess,
         "families": {f: len(c) for f, c in fam_cols.items()}, "sanity": sanity,
         "elapsed_s": round(time.time() - t0, 1), "lockbox_touched": False}, indent=1))
    print(f"H={H} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
