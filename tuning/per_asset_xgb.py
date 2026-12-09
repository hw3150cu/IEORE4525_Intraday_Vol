"""Lightweight Pipeline (i) Per-Asset tuned XGBoost benchmark on frozen dataset-v4.

Evaluates 17 separate per-asset XGBoost models per outer fold (March-June 2021,
zero July lockbox) using the horizon's tuned hyperparameters from a saved Optuna
summary JSON (with per-asset chronological 80/20 early stopping -> 100% refit).

Reports both:
1. ``matched_no_apr_coin``: strictly rows where both per-asset and pooled models
   produce their own forecasts (excluding April COIN, which has 0 training rows
   before April 14, 2021).
2. ``full_panel_with_fallback``: all canonical scored rows, using the historical
   volatility baseline for any ticker with ``< min_asset_rows`` training rows
   (April COIN), explicitly quantifying per-asset's cold-start limitation.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from tuning.features import MIN_ASSET_ROWS
from tuning.metrics import (
    baseline_log_rv,
    compute_metrics_slice,
    evaluate_all_and_liquid,
)
from tuning.optuna_xgb import (
    MAX_CORES,
    _prepare_xgb_fit_kwargs,
    params_from_trial_dict,
)
from tuning.splits import (
    EMBARGO_MINUTES,
    HORIZONS,
    feature_columns_for_set,
    load_trainval_dataset,
    make_outer_splits,
)


def _fit_single_asset_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    ts_tr: pd.DatetimeIndex,
    X_va: pd.DataFrame,
    xgb_params: dict[str, Any],
    *,
    max_estimators: int,
    early_stopping_rounds: int,
    val_frac: float,
    embargo_minutes: int,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, int]:
    """Chronological 80/20 early-stopping tree selection inside one asset, then 100% refit."""
    n = len(X_tr)
    split_pos = max(1, min(n - 1, int(np.floor(n * (1.0 - val_frac)))))
    val_start = ts_tr[split_pos]
    cutoff = val_start - pd.Timedelta(minutes=embargo_minutes)
    in_tr = np.asarray(ts_tr < cutoff)
    in_va = np.asarray(ts_tr >= val_start)

    trial_n_est = min(int(max_estimators), int(xgb_params.get("n_estimators", 500)))
    # Adapt min_child_weight safely for single-asset sample size (~1/17 of pooled)
    # without altering the other tuned hyperparameters.
    asset_params = dict(xgb_params)
    asset_params["min_child_weight"] = min(float(asset_params.get("min_child_weight", 20.0)), max(10.0, n / 40.0))

    if in_tr.sum() >= 50 and in_va.sum() >= 20:
        es_kwargs = _prepare_xgb_fit_kwargs(
            asset_params,
            n_estimators=trial_n_est,
            n_jobs=n_jobs,
            seed=seed,
            enable_categorical=False,
            early_stopping_rounds=early_stopping_rounds,
        )
        m_es = XGBRegressor(**es_kwargs)
        m_es.fit(
            X_tr.iloc[in_tr],
            y_tr[in_tr],
            eval_set=[(X_tr.iloc[in_va], y_tr[in_va])],
            verbose=False,
        )
        n_trees = max(25, int(getattr(m_es, "best_iteration", trial_n_est - 1)) + 1)
        del m_es
    else:
        n_trees = min(250, trial_n_est)

    refit_kwargs = _prepare_xgb_fit_kwargs(
        asset_params,
        n_estimators=n_trees,
        n_jobs=n_jobs,
        seed=seed,
        enable_categorical=False,
    )
    m_full = XGBRegressor(**refit_kwargs)
    m_full.fit(X_tr, y_tr, verbose=False)
    pred = m_full.predict(X_va).astype(np.float64)
    del m_full
    return pred, n_trees


def run_per_asset_benchmark(
    df: pd.DataFrame,
    horizon: int,
    chosen_by_month: dict[str, dict[str, Any]],
    *,
    feature_set: str = "all_173",
    val_frac: float = 0.20,
    max_estimators: int = 1500,
    early_stopping_rounds: int = 100,
    min_asset_rows: int = MIN_ASSET_ROWS,
    seed: int = 42,
    n_jobs: int = 4,
    output_dir: Path = Path("tuning/results"),
    tag: str = "wave3_per_asset",
) -> dict[str, Any]:
    """Run Pipeline (i) Per-Asset tuned XGBoost across March-June and save CSV/JSON."""
    feature_cols = list(feature_columns_for_set(feature_set))
    outer_folds = make_outer_splits(df, horizon)
    output_dir.mkdir(parents=True, exist_ok=True)
    target_col = f"target_h{horizon}"

    y_true_all, y_pred_all, y_base_all = [], [], []
    assets_all, months_all, fallback_all = [], [], []
    per_asset_fold_rows: list[dict[str, Any]] = []
    t0 = perf_counter()

    for month, fold in outer_folds:
        params_dict = chosen_by_month[month]["params"]
        xgb_params, _ = params_from_trial_dict(params_dict, default_feature_set=feature_set)

        tr_df = df.loc[fold.train_mask]
        va_df = df.loc[fold.val_mask]
        va_assets_unique = sorted(va_df["asset"].unique().tolist())

        for asset in va_assets_unique:
            sub_tr = tr_df[tr_df["asset"] == asset]
            sub_va = va_df[va_df["asset"] == asset]
            y_va = sub_va[target_col].to_numpy(dtype=np.float64)
            b_va = baseline_log_rv(sub_va[f"rv_{horizon}m"])

            if len(sub_tr) < min_asset_rows:
                pred_va = b_va.copy()
                n_trees = 0
                is_fb = True
            else:
                X_tr = sub_tr[feature_cols].astype(np.float32).reset_index(drop=True)
                y_tr = sub_tr[target_col].to_numpy(dtype=np.float32)
                ts_tr = pd.DatetimeIndex(sub_tr["timestamp"])
                X_va = sub_va[feature_cols].astype(np.float32).reset_index(drop=True)
                pred_va, n_trees = _fit_single_asset_fold(
                    X_tr,
                    y_tr,
                    ts_tr,
                    X_va,
                    xgb_params,
                    max_estimators=max_estimators,
                    early_stopping_rounds=early_stopping_rounds,
                    val_frac=val_frac,
                    embargo_minutes=EMBARGO_MINUTES,
                    seed=seed,
                    n_jobs=n_jobs,
                )
                is_fb = False

            m_af = compute_metrics_slice(y_va, pred_va, b_va)
            per_asset_fold_rows.append(
                {
                    "horizon": horizon,
                    "month": month,
                    "asset": asset,
                    "n_train": int(len(sub_tr)),
                    "n_val": int(len(sub_va)),
                    "fallback_baseline": is_fb,
                    "chosen_trees": int(n_trees),
                    **{k: v for k, v in m_af.items() if k != "n"},
                }
            )
            y_true_all.append(y_va)
            y_pred_all.append(pred_va)
            y_base_all.append(b_va)
            assets_all.append(np.full(len(y_va), asset, dtype=object))
            months_all.append(np.full(len(y_va), month, dtype=object))
            fallback_all.append(np.full(len(y_va), is_fb, dtype=bool))
        gc.collect()

    y_t = np.concatenate(y_true_all)
    y_p = np.concatenate(y_pred_all)
    y_b = np.concatenate(y_base_all)
    a_all = np.concatenate(assets_all)
    m_all = np.concatenate(months_all)
    fb_all = np.concatenate(fallback_all)

    full_metrics = evaluate_all_and_liquid(y_t, y_p, y_b, a_all)
    matched = ~fb_all
    matched_metrics = evaluate_all_and_liquid(y_t[matched], y_p[matched], y_b[matched], a_all[matched])

    pd.DataFrame(per_asset_fold_rows).to_csv(
        output_dir / f"per_asset_folds_h{horizon}_{tag}.csv", index=False
    )
    summary = {
        "horizon": horizon,
        "tag": tag,
        "pipeline": "per_asset",
        "feature_set": feature_set,
        "target_mode": "log_rv",
        "target_scale": "log(RV + 1e-5)",
        "min_asset_rows": min_asset_rows,
        "fallback_rows": int(fb_all.sum()),
        "elapsed_sec": round(perf_counter() - t0, 2),
        "full_panel_with_fallback": {
            "equal_17": full_metrics["equal_17"],
            "all_17": full_metrics["all_17"],
        },
        "matched_no_fallback": {
            "equal_17": matched_metrics["equal_17"],
            "all_17": matched_metrics["all_17"],
        },
    }
    (output_dir / f"per_asset_summary_h{horizon}_{tag}.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE Per-Asset H={horizon} {tag}] "
        f"Full-panel Eq-17 R2={full_metrics['equal_17']['oos_r2']:.5f} All-17 R2={full_metrics['all_17']['oos_r2']:.5f} | "
        f"Matched (no Apr COIN, n={int(matched.sum())}) Eq-17 R2={matched_metrics['equal_17']['oos_r2']:.5f} "
        f"All-17 R2={matched_metrics['all_17']['oos_r2']:.5f} | {summary['elapsed_sec']:.1f}s",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, choices=HORIZONS, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--feature-set", default="all_173")
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("tuning/results"))
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="wave3_per_asset")
    args = parser.parse_args(argv)

    if args.n_jobs > MAX_CORES:
        raise SystemExit(f"Refusing --n-jobs {args.n_jobs} > MAX_CORES ({MAX_CORES}).")

    spec = json.loads(args.summary_json.read_text(encoding="utf-8"))
    df = load_trainval_dataset(args.parquet, include_all_173=(args.feature_set == "all_173"))
    run_per_asset_benchmark(
        df,
        args.horizon,
        spec["chosen_by_month"],
        feature_set=args.feature_set,
        seed=args.seed,
        n_jobs=args.n_jobs,
        output_dir=args.output_dir,
        tag=args.tag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
