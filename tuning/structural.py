"""Wave 1 structural gate on dataset-v4: untuned anchor + target/representation/encoding matrix.

Runs cleanly on March-June 2021 walk-forward folds (strictly no July access) on exact
PR #23 scored rows, logging all 5 §7 metrics (Liquid-15 and All-17), turbulent-day
residuals, DM tests vs historical baseline, wall-clock timing, and peak RSS.

Usage:
    python -m tuning.structural --horizon 15 --n-jobs 4
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from tuning.features import build_fold_design
from tuning.metrics import (
    baseline_log_rv,
    diebold_mariano,
    evaluate_all_and_liquid,
    turbulent_day_residuals,
)
from tuning.splits import (
    FULL_FEATURE_COLUMNS,
    HORIZONS,
    PRUNED_FEATURE_COLUMNS,
    liquid_mask,
    load_trainval_dataset,
    make_inner_splits,
    make_outer_splits,
)

MAX_CORES: int = 6

# Untuned reference parameters matching xgb_baseline/training.py (dataset-v4 anchor).
ANCHOR_PARAMS: dict = {
    "objective": "reg:squarederror",
    "max_depth": 3,
    "n_estimators": 250,
    "learning_rate": 0.05,
    "min_child_weight": 20,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "random_state": 42,
    "tree_method": "hist",
    "device": "cpu",
}

# Quick higher-capacity probe with inner-fold early stopping (es=100) to gauge tuning headroom.
PROBE_PARAMS: dict = {
    "objective": "reg:squarederror",
    "max_depth": 6,
    "n_estimators": 3000,
    "learning_rate": 0.03,
    "min_child_weight": 50,
    "subsample": 0.85,
    "colsample_bytree": 0.60,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
    "random_state": 42,
    "tree_method": "hist",
    "device": "cpu",
}


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (Linux ru_maxrss is in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _inner_early_stop_rounds(
    df: pd.DataFrame,
    outer_month: str,
    horizon: int,
    feature_cols: tuple[str, ...],
    params: dict,
    *,
    target_mode: str,
    representation: str,
    ticker_encoding: str,
    train_liquid_only: bool,
    early_stopping_rounds: int,
    n_jobs: int,
) -> int:
    """Select n_estimators strictly on the latest inner fold (< outer_month)."""
    inner_folds = make_inner_splits(df, outer_month, horizon)
    _, last_inner = inner_folds[-1]
    tr_mask = last_inner.train_mask & (liquid_mask(df["asset"]) if train_liquid_only else True)
    design = build_fold_design(
        df,
        tr_mask,
        last_inner.val_mask,
        horizon,
        feature_cols,
        target_mode=target_mode,
        representation=representation,
        ticker_encoding=ticker_encoding,
    )
    va_liq = liquid_mask(df.loc[last_inner.val_mask, "asset"])
    y_val_target = (design.y_val_raw - design.val_offset).astype(np.float32)

    fit_params = dict(params)
    fit_params["n_jobs"] = n_jobs
    fit_params["enable_categorical"] = design.enable_categorical
    fit_params["early_stopping_rounds"] = early_stopping_rounds
    fit_params["eval_metric"] = "rmse"

    model = XGBRegressor(**fit_params)
    model.fit(
        design.X_train,
        design.y_train,
        eval_set=[(design.X_val.loc[va_liq], y_val_target[va_liq])],
        verbose=False,
    )
    best_iter = int(getattr(model, "best_iteration", fit_params["n_estimators"] - 1)) + 1
    del model, design
    gc.collect()
    return max(25, best_iter)


def evaluate_config(
    df: pd.DataFrame,
    horizon: int,
    *,
    name: str,
    feature_cols: tuple[str, ...],
    params: dict,
    target_mode: str = "raw",
    representation: str = "v4_raw",
    ticker_encoding: str = "none",
    train_liquid_only: bool = False,
    use_inner_es: bool = False,
    early_stopping_rounds: int = 100,
    n_jobs: int = 4,
) -> dict:
    """Evaluate one configuration across all 4 March-June outer walk-forward folds."""
    outer_folds = make_outer_splits(df, horizon)
    y_true_all, y_pred_all, y_base_all, assets_all, dates_all = [], [], [], [], []
    per_month_liq_r2: dict[str, float] = {}
    chosen_trees: list[int] = []

    t0 = perf_counter()
    for month, fold in outer_folds:
        if use_inner_es:
            n_trees = _inner_early_stop_rounds(
                df,
                month,
                horizon,
                feature_cols,
                params,
                target_mode=target_mode,
                representation=representation,
                ticker_encoding=ticker_encoding,
                train_liquid_only=train_liquid_only,
                early_stopping_rounds=early_stopping_rounds,
                n_jobs=n_jobs,
            )
        else:
            n_trees = int(params["n_estimators"])
        chosen_trees.append(n_trees)

        tr_mask = fold.train_mask & (liquid_mask(df["asset"]) if train_liquid_only else True)
        design = build_fold_design(
            df,
            tr_mask,
            fold.val_mask,
            horizon,
            feature_cols,
            target_mode=target_mode,
            representation=representation,
            ticker_encoding=ticker_encoding,
        )
        fit_params = dict(params)
        fit_params["n_estimators"] = n_trees
        fit_params["n_jobs"] = n_jobs
        fit_params["enable_categorical"] = design.enable_categorical
        fit_params.pop("early_stopping_rounds", None)

        model = XGBRegressor(**fit_params)
        model.fit(design.X_train, design.y_train, verbose=False)
        pred_raw = design.val_offset + model.predict(design.X_val).astype(np.float64)

        val_assets = df.loc[fold.val_mask, "asset"].to_numpy()
        val_dates = df.loc[fold.val_mask, "date"].to_numpy()
        val_base = baseline_log_rv(df.loc[fold.val_mask, f"rv_{horizon}m"])

        fold_metrics = evaluate_all_and_liquid(design.y_val_raw, pred_raw, val_base, val_assets)
        per_month_liq_r2[month] = float(fold_metrics["liquid_15"]["oos_r2"])

        y_true_all.append(design.y_val_raw)
        y_pred_all.append(pred_raw)
        y_base_all.append(val_base)
        assets_all.append(val_assets)
        dates_all.append(val_dates)

        del model, design
        gc.collect()

    elapsed = perf_counter() - t0
    y_t = np.concatenate(y_true_all)
    y_p = np.concatenate(y_pred_all)
    y_b = np.concatenate(y_base_all)
    a_all = np.concatenate(assets_all)
    d_all = np.concatenate(dates_all)

    summary = evaluate_all_and_liquid(y_t, y_p, y_b, a_all)
    liq = liquid_mask(a_all)
    dm_base = diebold_mariano(y_t[liq], y_p[liq], y_b[liq], d_all[liq])
    regime = turbulent_day_residuals(y_t, y_p, d_all, a_all)

    row = {
        "horizon": horizon,
        "config": name,
        "target_mode": target_mode,
        "representation": representation,
        "ticker_encoding": ticker_encoding,
        "train_liquid_only": train_liquid_only,
        "n_features": len(feature_cols),
        "use_inner_es": use_inner_es,
        "trees_by_month": ",".join(str(x) for x in chosen_trees),
        "n_jobs": n_jobs,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "dm_vs_base_t": round(float(dm_base["t_stat"]), 3),
        **{f"liq15_{k}": v for k, v in summary["liquid_15"].items()},
        **{f"all17_{k}": v for k, v in summary["all_17"].items()},
        **{f"r2_{m}": round(v, 6) for m, v in per_month_liq_r2.items()},
        **regime,
    }
    return row


def structural_grid() -> list[dict]:
    """Compact high-leverage structural matrix for Wave 1 (~10 configs per horizon)."""
    return [
        # 1. Exact untuned anchor on dataset-v4 (raw + ID off / on)
        dict(name="anchor_d3_raw_none", feature_cols=FULL_FEATURE_COLUMNS, params=ANCHOR_PARAMS,
             target_mode="raw", representation="v4_raw", ticker_encoding="none"),
        dict(name="anchor_d3_raw_z_onehot", feature_cols=FULL_FEATURE_COLUMNS, params=ANCHOR_PARAMS,
             target_mode="raw", representation="v4_raw_plus_z", ticker_encoding="onehot"),
        dict(name="anchor_d3_within_none", feature_cols=FULL_FEATURE_COLUMNS, params=ANCHOR_PARAMS,
             target_mode="within", representation="v4_raw", ticker_encoding="none"),
        # 2. Capacity probe (depth=6, lr=0.03, es=100) across target × repr × ticker encoding
        dict(name="probe_d6_raw_v4raw_none", feature_cols=FULL_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="raw", representation="v4_raw", ticker_encoding="none", use_inner_es=True),
        dict(name="probe_d6_raw_v4raw_onehot", feature_cols=FULL_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="raw", representation="v4_raw", ticker_encoding="onehot", use_inner_es=True),
        dict(name="probe_d6_raw_v4raw_nativecat", feature_cols=FULL_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="raw", representation="v4_raw", ticker_encoding="native_cat", use_inner_es=True),
        dict(name="probe_d6_raw_v4z_onehot", feature_cols=FULL_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="raw", representation="v4_raw_plus_z", ticker_encoding="onehot", use_inner_es=True),
        dict(name="probe_d6_within_v4raw_none", feature_cols=FULL_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="within", representation="v4_raw", ticker_encoding="none", use_inner_es=True),
        dict(name="probe_d6_within_v4raw_nativecat", feature_cols=FULL_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="within", representation="v4_raw", ticker_encoding="native_cat", use_inner_es=True),
        dict(name="probe_d6_within_v4z_none", feature_cols=FULL_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="within", representation="v4_raw_plus_z", ticker_encoding="none", use_inner_es=True),
        # 3. Training universe & Cheryl §5.4 pruning quick checks
        dict(name="probe_d6_within_v4raw_liqtrain", feature_cols=FULL_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="within", representation="v4_raw", ticker_encoding="none",
             train_liquid_only=True, use_inner_es=True),
        dict(name="probe_d6_within_pruned_none", feature_cols=PRUNED_FEATURE_COLUMNS, params=PROBE_PARAMS,
             target_mode="within", representation="v4_raw", ticker_encoding="none", use_inner_es=True),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, choices=HORIZONS, required=True)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--allow-high-cores", action="store_true",
                        help="Override the default 6-core fleet thermal guard")
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("tuning/results"))
    args = parser.parse_args(argv)

    if args.n_jobs > MAX_CORES and not args.allow_high_cores:
        raise SystemExit(
            f"Refusing --n-jobs {args.n_jobs} > MAX_CORES ({MAX_CORES}). "
            "Verify thermals at 4-6 cores first or pass --allow-high-cores explicitly."
        )

    df = load_trainval_dataset(args.parquet)
    print(
        f"[Wave 1 | H={args.horizon}] Loaded dataset-v4 train/val: "
        f"{len(df):,} rows (max month={df['month'].max()}), n_jobs={args.n_jobs}",
        flush=True,
    )

    rows = []
    for cfg in structural_grid():
        print(f"  Running {cfg['name']} ...", flush=True)
        row = evaluate_config(
            df,
            args.horizon,
            early_stopping_rounds=args.early_stopping_rounds,
            n_jobs=args.n_jobs,
            **cfg,
        )
        rows.append(row)
        print(
            f"    -> liq15 RMSE={row['liq15_rmse']:.5f} R2={row['liq15_oos_r2']:.5f} | "
            f"all17 R2={row['all17_oos_r2']:.5f} | turb_resid={row['turbulent_resid']:+.4f} | "
            f"{row['elapsed_sec']:.1f}s (RSS {row['peak_rss_mb']:.0f} MiB)",
            flush=True,
        )

    out_df = pd.DataFrame(rows).sort_values("liq15_rmse", ascending=True).reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"structural_h{args.horizon}.csv"
    out_df.to_csv(csv_path, index=False)

    best = out_df.iloc[0].to_dict()
    summary_path = args.output_dir / f"structural_h{args.horizon}_best.json"
    summary_path.write_text(json.dumps(best, indent=2, default=str) + "\n", encoding="utf-8")

    print(f"\nSaved {csv_path} ({len(out_df)} configs). Top 3 by Liquid-15 RMSE:")
    cols_show = ["config", "liq15_rmse", "liq15_oos_r2", "liq15_mae", "liq15_qlike_median",
                 "liq15_spearman", "all17_oos_r2", "turbulent_resid", "elapsed_sec"]
    print(out_df[cols_show].head(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
