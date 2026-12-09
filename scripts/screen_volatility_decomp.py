#!/usr/bin/env python3
"""Train-only (Jan-Feb 2021) screening & inner-fold Ridge ablation for volatility_decomp.

SAMPLE DISCIPLINE (binding)
---------------------------
Strictly restricted to **January-February 2021** (``[2021-01-01, 2021-03-01)``
America/New_York). March-June 2021 validation months and the July 2021 lockbox
test month are never loaded into any statistic or model.

Writes two CSVs under ``analysis/``:
1. ``analysis/vol_decomp_screen_janfeb.csv`` -- univariate NaN rate, moments,
   pooled Pearson/Spearman at H=5/15/30, and per-asset median H=15 Pearson/Spearman
   for all 22 decomposition features in :mod:`intraday_vol.features.volatility_decomp`.
2. ``analysis/vol_decomp_inner_ridge_janfeb.csv`` -- strictly inner Jan -> Feb
   2021 Ridge ablation (30-minute embargo, identical valid row mask, fixed
   alphas 10/100/1000) comparing PR #30's ``log_norm_pooled`` benchmark against
   adding each decomposition group individually and jointly (overall ``all_feb``
   and on the opening 60 minutes ``minutes_since_open < 60``, slice ``open_60m``).

Usage::

    python scripts/screen_volatility_decomp.py path/to/feature_dataset_all.parquet
"""

from __future__ import annotations

import argparse
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from intraday_vol.evaluation.metrics import regression_metrics  # noqa: E402
from intraday_vol.features.volatility_decomp import (  # noqa: E402
    DECOMP_GROUPS,
    DECOMP_LINEAR_BASIS_COLUMNS,
    DEFAULT_DECOMP_COLUMNS,
    add_volatility_decomposition_features,
)
from intraday_vol.modeling.preprocessing import fit_preprocessor  # noqa: E402
from intraday_vol.modeling.transforms import (  # noqa: E402
    DEFAULT_TRANSFORM_COLUMNS,
    LINEAR_BASIS_COLUMNS,
    add_log_normalized_features,
)
from intraday_vol.validation.walk_forward import (  # noqa: E402
    monthly_walk_forward_splits,
)
from scripts.screen_log_normalized_features import (  # noqa: E402
    ALPHAS,
    EMBARGO_MINUTES,
    FEB_START,
    HORIZONS,
    RETAINED_RAW,
    SAMPLE_END,
    SAMPLE_START,
    _add_intercept,
    _finite_or_nan,
    _fit_ridge,
    _screen_row,
    load_train_sample,
)

SCREEN_COLUMNS = [
    "feature",
    "group",
    "nan_rate",
    "skewness",
    "excess_kurtosis",
    "pearson_h5",
    "spearman_h5",
    "pearson_h15",
    "spearman_h15",
    "per_asset_median_pearson_h15",
    "per_asset_median_spearman_h15",
    "pearson_h30",
    "spearman_h30",
    "n_valid_h15",
]

RIDGE_COLUMNS = [
    "horizon",
    "slice",
    "regime",
    "alpha",
    "n_train",
    "n_val",
    "n_features",
    "rmse",
    "mae",
    "r2_vs_baseline",
    "spearman",
    "qlike_median",
]


def _feature_to_group() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group, cols in DECOMP_GROUPS.items():
        for col in cols:
            mapping[col] = group
    return mapping


def screen_decomp_features(sample: pd.DataFrame) -> pd.DataFrame:
    """Compute train-only univariate metrics for all 22 decomposition columns."""
    targets = {
        h: _finite_or_nan(sample[f"target_h{h}"].to_numpy(np.float64))
        for h in HORIZONS
    }
    valid = {
        h: sample[f"target_valid_h{h}"].fillna(False).to_numpy(dtype=bool)
        & np.isfinite(targets[h])
        for h in HORIZONS
    }
    asset_codes, assets = pd.factorize(sample["asset"], sort=True)
    asset_positions = [
        np.flatnonzero(asset_codes == code) for code in range(len(assets))
    ]
    group_map = _feature_to_group()
    records = []
    for col in DEFAULT_DECOMP_COLUMNS:
        row = _screen_row(
            col,
            "vol_decomp",
            col,
            sample[col].to_numpy(np.float64),
            targets,
            valid,
            asset_positions,
        )
        row["group"] = group_map[col]
        records.append({k: row[k] for k in SCREEN_COLUMNS})
    return pd.DataFrame(records, columns=SCREEN_COLUMNS)


def run_inner_ridge_ablation(
    sample: pd.DataFrame, sample_ts: pd.Series
) -> pd.DataFrame:
    """Compare PR #30 log_norm_pooled against adding each decomposition family."""
    base_cols = list(DEFAULT_TRANSFORM_COLUMNS) + list(RETAINED_RAW)
    regimes: list[tuple[str, list[str]]] = [
        ("log_norm_pooled", base_cols),
        ("plus_jump_semivariance", base_cols + list(DECOMP_GROUPS["jump_semivariance"])),
        ("plus_quote_volatility", base_cols + list(DECOMP_GROUPS["quote_volatility"])),
        ("plus_har_multiday", base_cols + list(DECOMP_GROUPS["har_multiday"])),
        ("plus_all_decomp", base_cols + list(DEFAULT_DECOMP_COLUMNS)),
        (
            "plus_all_decomp_ols_basis",
            list(LINEAR_BASIS_COLUMNS)
            + list(RETAINED_RAW)
            + list(DECOMP_LINEAR_BASIS_COLUMNS),
        ),
    ]

    records: list[dict[str, object]] = []
    for horizon in HORIZONS:
        target = _finite_or_nan(sample[f"target_h{horizon}"].to_numpy(np.float64))
        forward_rv = _finite_or_nan(sample[f"rv_h{horizon}"].to_numpy(np.float64))
        backward_rv = _finite_or_nan(sample[f"rv_{horizon}m"].to_numpy(np.float64))
        valid = sample[f"target_valid_h{horizon}"].fillna(False).to_numpy(dtype=bool)
        mask = (
            valid
            & np.isfinite(target)
            & np.isfinite(forward_rv)
            & np.isfinite(backward_rv)
        )
        sub = sample.loc[mask].reset_index(drop=True)
        sub_ts = sample_ts[mask].reset_index(drop=True)

        folds = monthly_walk_forward_splits(
            pd.DatetimeIndex(sub_ts),
            val_months=["2021-02"],
            embargo_minutes=EMBARGO_MINUTES,
        )
        fold = folds[0]
        train_mask = fold.train_mask
        val_mask = fold.val_mask
        assert sub_ts[train_mask].max() < FEB_START
        assert sub_ts[val_mask].min() >= FEB_START and sub_ts[val_mask].max() < SAMPLE_END

        y = target[mask]
        y_train = y[train_mask]
        y_val = y[val_mask]
        baseline_val = np.log(backward_rv[mask][val_mask] + 1e-5)
        val_minutes = pd.to_numeric(
            sub.loc[val_mask, "minutes_since_open"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        open60_mask = np.isfinite(val_minutes) & (val_minutes < 60.0)

        for regime_name, cols in regimes:
            matrix = sub[cols].to_numpy(dtype=np.float64)
            preprocessor = fit_preprocessor(
                matrix[train_mask], cols, scaler="robust"
            )
            X_train = _add_intercept(
                np.asarray(preprocessor.transform(matrix[train_mask]), dtype=np.float64)
            )
            X_val = _add_intercept(
                np.asarray(preprocessor.transform(matrix[val_mask]), dtype=np.float64)
            )

            for alpha in ALPHAS:
                beta = _fit_ridge(X_train, y_train, alpha)
                pred_val = X_val @ beta
                for slice_name, smask in (
                    ("all_feb", np.ones(len(y_val), dtype=bool)),
                    ("open_60m", open60_mask),
                ):
                    if not smask.any():
                        continue
                    yt = y_val[smask]
                    yp = pred_val[smask]
                    yb = baseline_val[smask]
                    metrics = regression_metrics(yt, yp, yb)
                    diff = yt - yp
                    with np.errstate(over="ignore", invalid="ignore"):
                        losses = np.exp(2.0 * diff) - 2.0 * diff - 1.0
                    finite_losses = losses[np.isfinite(losses)]
                    records.append(
                        {
                            "horizon": horizon,
                            "slice": slice_name,
                            "regime": regime_name,
                            "alpha": alpha,
                            "n_train": int(train_mask.sum()),
                            "n_val": int(smask.sum()),
                            "n_features": int(X_train.shape[1]),
                            "rmse": float(metrics["rmse"]),
                            "mae": float(metrics["mae"]),
                            "r2_vs_baseline": float(metrics["oos_r2"]),
                            "spearman": float(metrics["rank_corr"]),
                            "qlike_median": (
                                float(np.median(finite_losses))
                                if finite_losses.size
                                else float("nan")
                            ),
                        }
                    )
            del X_train, X_val
    return pd.DataFrame(records, columns=RIDGE_COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="dataset-v3 feature parquet")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "analysis",
        help="output directory for CSVs",
    )
    args = parser.parse_args(argv)

    sample, sample_ts = load_train_sample(args.parquet)
    assert sample_ts.min() >= SAMPLE_START
    assert sample_ts.max() < SAMPLE_END
    print(
        f"train-only sample: {len(sample):,} rows, {sample_ts.min()} -> {sample_ts.max()}, "
        f"{sample['asset'].nunique()} assets",
        flush=True,
    )

    sample, _ = add_log_normalized_features(sample)
    sample, decomp_cols = add_volatility_decomposition_features(sample)
    print(f"added {len(decomp_cols)} volatility decomposition features", flush=True)

    screen = screen_decomp_features(sample)
    ridge = run_inner_ridge_ablation(sample, sample_ts)

    for df, name in ((screen, "screen"), (ridge, "ridge")):
        num = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        if np.isinf(num).any() or df.empty:
            raise SystemExit(f"{name} validation failed (empty or +/-inf)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    screen_path = args.out_dir / "vol_decomp_screen_janfeb.csv"
    ridge_path = args.out_dir / "vol_decomp_inner_ridge_janfeb.csv"
    screen.to_csv(screen_path, index=False, float_format="%.6g")
    ridge.to_csv(ridge_path, index=False, float_format="%.6g")

    print("\n=== Univariate screen (Jan-Feb 2021, sorted by |spearman_h15|) ===")
    cols_show = [
        "feature",
        "group",
        "nan_rate",
        "skewness",
        "pearson_h15",
        "spearman_h15",
        "per_asset_median_spearman_h15",
        "pearson_h30",
    ]
    print(
        screen.reindex(screen["spearman_h15"].abs().sort_values(ascending=False).index)[
            cols_show
        ].to_string(index=False, float_format=lambda v: f"{v:+.4f}" if abs(v) < 100 else f"{v:.2f}")
    )

    print("\n=== Inner Jan->Feb Ridge ablation (alpha=1000) ===")
    sub_r = ridge[ridge["alpha"] == 1000.0]
    for sl in ("all_feb", "open_60m"):
        print(f"\n-- Slice: {sl} --")
        print(
            sub_r[sub_r["slice"] == sl][
                ["horizon", "regime", "n_features", "rmse", "r2_vs_baseline", "spearman", "qlike_median"]
            ].to_string(index=False)
        )

    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    print(f"\npeak RSS: {peak_gib:.2f} GiB\nwrote {screen_path}\nwrote {ridge_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
