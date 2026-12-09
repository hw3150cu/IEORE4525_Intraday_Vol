#!/usr/bin/env python3
"""Build the frozen ``dataset-v4`` release artifacts from ``dataset-v3``.

``dataset-v4`` preserves every row and all 109 columns of ``dataset-v3``
unchanged and appends the 75 deterministic, zero-lookahead, parameter-free
feature columns from:

* :mod:`intraday_vol.modeling.transforms` (53 canonical log & scale features),
* :mod:`intraday_vol.features.volatility_decomp` (22 jump/semivariance/quarticity,
  quote-midpoint RV & noise-ratio, and multi-day HAR features with strict-majority
  3/5 and 10/20 session warmups).

Total schema: **873,103 rows × 184 columns** (`timestamp`, `asset`, 9 targets/flags,
98 raw features, 53 log/normalized features, 22 volatility-decomposition features).
Fold-dependent statistics (winsorization, imputation, scaling, ``PerAssetNormalizer``)
are deliberately excluded and must still be fitted inside each training fold.

Usage (from the repo root)::

    python scripts/build_dataset_v4.py --input-parquet path/to/feature_dataset_all.parquet --output-dir build/dataset-v4
    python scripts/build_dataset_v4.py --input-dir path/to/dataset-v3 --output-dir build/dataset-v4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from intraday_vol.api import ASSETS, read_parquet_robust  # noqa: E402
from intraday_vol.features.volatility_decomp import (  # noqa: E402
    DEFAULT_DECOMP_COLUMNS,
    add_volatility_decomposition_features,
)
from intraday_vol.modeling.transforms import (  # noqa: E402
    DEFAULT_TRANSFORM_COLUMNS,
    add_log_normalized_features,
)

EXPECTED_TOTAL_ROWS = 873_103
EXPECTED_V3_COLS = 109
EXPECTED_V4_COLS = EXPECTED_V3_COLS + len(DEFAULT_TRANSFORM_COLUMNS) + len(DEFAULT_DECOMP_COLUMNS)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _augment_asset(asset: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Append the 53 + 22 canonical deterministic features for one asset."""
    if frame.shape[1] != EXPECTED_V3_COLS:
        raise SystemExit(f"{asset}: expected {EXPECTED_V3_COLS} v3 cols, got {frame.shape[1]}")
    ts = pd.DatetimeIndex(frame["timestamp"])
    if not ts.is_monotonic_increasing or ts.has_duplicates:
        raise SystemExit(f"{asset}: timestamps must be strictly increasing and unique")

    aug, log_cols = add_log_normalized_features(frame)
    if tuple(log_cols) != DEFAULT_TRANSFORM_COLUMNS:
        raise SystemExit(f"{asset}: unexpected transform columns")
    aug, decomp_cols = add_volatility_decomposition_features(aug)
    if tuple(decomp_cols) != DEFAULT_DECOMP_COLUMNS:
        raise SystemExit(f"{asset}: unexpected decomposition columns")

    if aug.shape[1] != EXPECTED_V4_COLS:
        raise SystemExit(f"{asset}: expected {EXPECTED_V4_COLS} v4 cols, got {aug.shape[1]}")

    # Verify zero +/-inf across all numeric columns.
    for col in aug.columns:
        if aug[col].dtype.kind == "f" and np.isinf(aug[col].to_numpy(dtype=np.float64)).any():
            raise SystemExit(f"{asset}: non-finite +/-inf detected in {col!r}")

    # Zero-lookahead truncation check on first asset (ABR): cutting at 2021-05-15 must
    # leave every single added feature identical for all rows <= 2021-05-15.
    if asset == ASSETS[0]:
        cut = pd.Timestamp("2021-05-15 16:00:00", tz="America/New_York")
        mask = ts <= cut
        sub = frame.loc[mask].copy()
        sub_aug, _ = add_log_normalized_features(sub)
        sub_aug, _ = add_volatility_decomposition_features(sub_aug)
        added = list(DEFAULT_TRANSFORM_COLUMNS) + list(DEFAULT_DECOMP_COLUMNS)
        pd.testing.assert_frame_equal(
            aug.loc[mask, added].reset_index(drop=True),
            sub_aug[added].reset_index(drop=True),
            check_exact=False,
            rtol=0.0,
            atol=1e-12,
        )
        print(f"  [lookahead check] {asset} <= 2021-05-15 ({int(mask.sum()):,} rows): PASS", flush=True)

    # Downcast float64 -> float32 matching dataset-v3 storage conventions.
    for col in aug.columns:
        if aug[col].dtype == np.float64:
            aug[col] = aug[col].astype(np.float32)
            if np.isinf(aug[col].to_numpy(dtype=np.float32)).any():
                raise SystemExit(f"{asset}: float32 overflow in {col!r}")
    return aug


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input-dir", type=Path, help="directory with dataset-v3 <ASSET>.parquet files")
    src.add_argument("--input-parquet", type=Path, help="combined dataset-v3 feature_dataset_all.parquet")
    parser.add_argument("--output-dir", type=Path, default=Path("build/dataset-v4"))
    parser.add_argument("--compression-level", type=int, default=19)
    args = parser.parse_args(argv)

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_asset_frames: list[pd.DataFrame] = []
    stats: dict[str, object] = {
        "release": "dataset-v4",
        "base_release": "dataset-v3",
        "n_columns": EXPECTED_V4_COLS,
        "assets": {},
        "sizes_mb": {},
        "sha256": {},
    }

    if args.input_parquet is not None:
        print(f"loading combined v3 parquet {args.input_parquet}...", flush=True)
        raw_all = read_parquet_robust(args.input_parquet)
        if len(raw_all) != EXPECTED_TOTAL_ROWS:
            raise SystemExit(f"expected {EXPECTED_TOTAL_ROWS} rows, got {len(raw_all)}")
        asset_groups = {
            asset: grp.reset_index(drop=True)
            for asset, grp in raw_all.groupby("asset", sort=True)
        }
        del raw_all
    else:
        asset_groups = {}

    total_rows = 0
    for asset in ASSETS:
        if args.input_dir is not None:
            src_frame = read_parquet_robust(args.input_dir / f"{asset}.parquet")
        else:
            src_frame = asset_groups.pop(asset)
        aug = _augment_asset(asset, src_frame)
        del src_frame

        out_path = args.output_dir / f"{asset}.parquet"
        aug.to_parquet(
            out_path,
            compression="zstd",
            compression_level=args.compression_level,
            index=False,
        )
        size_mb = round(os.path.getsize(out_path) / 1e6, 2)
        stats["assets"][asset] = {
            "rows": len(aug),
            "start": str(aug["timestamp"].iloc[0]),
            "end": str(aug["timestamp"].iloc[-1]),
        }
        stats["sizes_mb"][asset] = size_mb
        stats["sha256"][f"{asset}.parquet"] = _sha256(out_path)
        total_rows += len(aug)
        per_asset_frames.append(aug)
        print(f"{asset:4s}: {len(aug):6,d} rows x {aug.shape[1]} cols -> {size_mb:5.2f} MB ({time.time()-t0:.0f}s)", flush=True)

    if total_rows != EXPECTED_TOTAL_ROWS:
        raise SystemExit(f"row count mismatch: expected {EXPECTED_TOTAL_ROWS}, got {total_rows}")

    full = pd.concat(per_asset_frames, axis=0, ignore_index=True)
    del per_asset_frames
    dupes = int(full.duplicated(subset=["asset", "timestamp"]).sum())
    if dupes:
        raise SystemExit(f"duplicate (asset, timestamp) keys found: {dupes}")

    combined_path = args.output_dir / "feature_dataset_all.parquet"
    full.to_parquet(
        combined_path,
        compression="zstd",
        compression_level=args.compression_level,
        index=False,
    )
    del full
    stats["total_rows"] = total_rows
    stats["sizes_mb"]["ALL"] = round(os.path.getsize(combined_path) / 1e6, 2)
    stats["sha256"]["feature_dataset_all.parquet"] = _sha256(combined_path)

    stats_path = args.output_dir / "build_stats_v4.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"done in {time.time()-t0:.0f}s — total_rows={total_rows:,}, ALL={stats['sizes_mb']['ALL']} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
