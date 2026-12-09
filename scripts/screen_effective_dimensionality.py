#!/usr/bin/env python3
"""Measure effective feature counts before and after log/normalized and volatility-decomposition transforms.

Strictly train-only (**January-February 2021**): loads the dataset-v3 feature
parquet via :func:`scripts.screen_log_normalized_features.load_train_sample`,
asserts every row falls inside ``[2021-01-01, 2021-03-01)`` America/New_York,
and applies the exact same per-asset median Fisher-z redundancy clustering
(``|rho| >= 0.85``, seed-ordered by pooled H=15 Spearman ``|IC|``) used in
``docs/feature_appendix.md`` across seven feature configurations:

1. ``raw_98`` -- the 98 raw dataset-v3 feature columns.
2. ``log_replaced_101`` -- the 53 canonical log/normalized columns from
   :mod:`intraday_vol.modeling.transforms` plus the 48 retained bounded,
   calendar, and staleness columns.
3. ``log_ols_basis_91`` -- ``log_replaced_101`` minus the 10 log-difference
   columns that lie in the exact linear span of their parent log columns on
   complete rows (``log_vol_ratio_*``, ``log_range_to_rv_*``,
   ``log_rv_rel_market_15m``, ``log_realized_amihud_*``).
4. ``combined_151`` -- all 98 raw columns plus all 53 log/normalized columns
   (e.g. a full pool for tree models such as XGBoost).
5. ``log_plus_decomp_123`` -- ``log_replaced_101`` plus all 22 volatility
   decomposition columns from :mod:`intraday_vol.features.volatility_decomp`.
6. ``log_plus_decomp_ols_109`` -- ``log_ols_basis_91`` plus the 18 full-rank
   decomposition columns (``include_differences=False``, omitting the 4 exact
   linear-span differences in ``DECOMP_DIFFERENCE_FEATURES``).
7. ``combined_all_173`` -- all 98 raw + 53 log/normalized + 22 volatility
   decomposition columns.

For each configuration, reports total columns, independent cluster count,
multi-member vs singleton cluster counts, numerical matrix rank (both on the
median-imputed standardized training matrix and on complete rows with zero NaNs,
so exact linear dependencies appear directly in the CSV), and the entropy-based
effective spectral rank ``exp(H(s^2 / sum(s^2)))`` of the singular value
spectrum.

Usage::

    python scripts/screen_effective_dimensionality.py path/to/feature_dataset_all.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from intraday_vol.features.volatility_decomp import (  # noqa: E402
    DECOMP_LINEAR_BASIS_COLUMNS,
    DEFAULT_DECOMP_COLUMNS,
    add_volatility_decomposition_features,
)
from intraday_vol.modeling.transforms import (  # noqa: E402
    DEFAULT_TRANSFORM_COLUMNS,
    LINEAR_BASIS_COLUMNS,
    add_log_normalized_features,
)
from scripts.screen_log_normalized_features import (  # noqa: E402
    MIN_OBS,
    RETAINED_RAW,
    SAMPLE_END,
    SAMPLE_START,
    feature_columns,
    load_train_sample,
)

CLUSTER_THRESHOLD = 0.85

OUTPUT_COLUMNS = [
    "feature_set",
    "n_columns",
    "n_clusters",
    "n_multi_member_clusters",
    "n_singleton_clusters",
    "matrix_rank",
    "matrix_rank_complete_rows",
    "n_complete_rows",
    "effective_spectral_rank",
]


def _evaluate_feature_set(
    label: str,
    mat_df: pd.DataFrame,
    assets: np.ndarray,
    y15: np.ndarray,
    v15: np.ndarray,
) -> dict[str, object]:
    """Compute per-asset median-z clusters, matrix rank, and spectral rank."""
    cols = list(mat_df.columns)
    ics: dict[str, float] = {}
    for col in cols:
        values = pd.to_numeric(mat_df[col], errors="coerce").to_numpy(dtype=np.float64)
        mask = v15 & np.isfinite(values)
        if mask.sum() < MIN_OBS or float(np.std(values[mask])) == 0.0:
            ics[col] = 0.0
        else:
            xr = pd.Series(values[mask]).rank(method="average").to_numpy()
            yr = pd.Series(y15[mask]).rank(method="average").to_numpy()
            ics[col] = abs(float(np.corrcoef(xr, yr)[0, 1]))

    z_blocks: list[np.ndarray] = []
    for asset in sorted(np.unique(assets)):
        sub = mat_df.loc[assets == asset].apply(pd.to_numeric, errors="coerce")
        cmat = sub.corr(min_periods=MIN_OBS).to_numpy(dtype=np.float64)
        cmat = np.clip(cmat, -(1.0 - 1e-12), 1.0 - 1e-12)
        z_blocks.append(np.arctanh(cmat))
    z_stack = np.stack(z_blocks, axis=0)
    with np.errstate(all="ignore"):
        median_z = np.nanmedian(z_stack, axis=0)
    rho = np.tanh(median_z)
    np.fill_diagonal(rho, 1.0)

    col_index = {col: idx for idx, col in enumerate(cols)}
    ordered = sorted(cols, key=lambda col: (-ics[col], col))
    seeds: list[str] = []
    clusters: dict[str, list[str]] = {}
    for col in ordered:
        ci = col_index[col]
        assigned: str | None = None
        for seed in seeds:
            r = rho[ci, col_index[seed]]
            if np.isfinite(r) and abs(r) >= CLUSTER_THRESHOLD:
                assigned = seed
                break
        if assigned is None:
            seeds.append(col)
            clusters[col] = [col]
        else:
            clusters[assigned].append(col)

    n_multi = sum(1 for members in clusters.values() if len(members) > 1)
    n_single = len(seeds) - n_multi

    # Numerical and entropy-based spectral rank on median-imputed standardized matrix,
    # plus exact complete-row rank (no per-column imputation breaking linear identities).
    X_raw = mat_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    complete_mask = np.isfinite(X_raw).all(axis=1)
    n_complete = int(complete_mask.sum())
    if n_complete >= 2:
        Xc = X_raw[complete_mask].copy()
        Xc -= Xc.mean(axis=0)
        stds_c = Xc.std(axis=0)
        Xc = Xc[:, stds_c > 0.0] / stds_c[stds_c > 0.0]
        svals_c = np.linalg.svd(Xc, compute_uv=False)
        matrix_rank_complete = int((svals_c > 1e-6 * svals_c[0]).sum())
    else:
        matrix_rank_complete = 0

    X = X_raw.copy()
    medians = np.nanmedian(X, axis=0)
    missing_rows, missing_cols = np.where(~np.isfinite(X))
    X[missing_rows, missing_cols] = medians[missing_cols]
    X -= X.mean(axis=0)
    stds = X.std(axis=0)
    X = X[:, stds > 0.0] / stds[stds > 0.0]
    svals = np.linalg.svd(X, compute_uv=False)
    matrix_rank = int((svals > 1e-6 * svals[0]).sum())
    weights = (svals**2) / float(np.sum(svals**2))
    spectral_rank = float(np.exp(-np.sum(weights * np.log(weights + 1e-30))))

    return {
        "feature_set": label,
        "n_columns": len(cols),
        "n_clusters": len(seeds),
        "n_multi_member_clusters": n_multi,
        "n_singleton_clusters": n_single,
        "matrix_rank": matrix_rank,
        "matrix_rank_complete_rows": matrix_rank_complete,
        "n_complete_rows": n_complete,
        "effective_spectral_rank": round(spectral_rank, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="dataset-v3 feature parquet")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "analysis" / "log_norm_effective_dim_janfeb.csv",
        help="output CSV path",
    )
    args = parser.parse_args(argv)

    sample, sample_ts = load_train_sample(args.parquet)
    assert sample_ts.min() >= SAMPLE_START
    assert sample_ts.max() < SAMPLE_END

    raw98 = feature_columns(sample)
    augmented, added_cols = add_log_normalized_features(sample)
    if tuple(added_cols) != DEFAULT_TRANSFORM_COLUMNS:
        raise SystemExit("unexpected canonical transform columns")
    augmented, decomp_cols = add_volatility_decomposition_features(augmented)
    if tuple(decomp_cols) != DEFAULT_DECOMP_COLUMNS:
        raise SystemExit("unexpected canonical decomposition columns")

    y15 = sample["target_h15"].to_numpy(dtype=np.float64)
    v15 = sample["target_valid_h15"].fillna(False).to_numpy(dtype=bool) & np.isfinite(y15)
    assets = sample["asset"].to_numpy()

    log101_cols = list(DEFAULT_TRANSFORM_COLUMNS) + list(RETAINED_RAW)
    log91_cols = list(LINEAR_BASIS_COLUMNS) + list(RETAINED_RAW)
    all151_cols = list(raw98) + list(DEFAULT_TRANSFORM_COLUMNS)
    log_decomp_123_cols = log101_cols + list(DEFAULT_DECOMP_COLUMNS)
    log_decomp_ols_109_cols = log91_cols + list(DECOMP_LINEAR_BASIS_COLUMNS)
    combined_all_173_cols = all151_cols + list(DEFAULT_DECOMP_COLUMNS)

    rows = [
        _evaluate_feature_set("raw_98", sample[raw98], assets, y15, v15),
        _evaluate_feature_set("log_replaced_101", augmented[log101_cols], assets, y15, v15),
        _evaluate_feature_set("log_ols_basis_91", augmented[log91_cols], assets, y15, v15),
        _evaluate_feature_set("combined_151", augmented[all151_cols], assets, y15, v15),
        _evaluate_feature_set("log_plus_decomp_123", augmented[log_decomp_123_cols], assets, y15, v15),
        _evaluate_feature_set("log_plus_decomp_ols_109", augmented[log_decomp_ols_109_cols], assets, y15, v15),
        _evaluate_feature_set("combined_all_173", augmented[combined_all_173_cols], assets, y15, v15),
    ]
    out_df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(out_df.to_string(index=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
