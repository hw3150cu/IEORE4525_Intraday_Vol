"""Build the shared feature dataset artifact end-to-end.

Usage (from the repo root):

    python scripts/build_feature_dataset.py --output-dir build/dataset

Reads `raw_data/*.csv`, cleans each asset with `intraday_vol.data.cleaning`
(V3, synced with branch `Data-Cleaning-(Matthew)`), builds intraday +
calendar + cross-asset features and forward-RV targets, and writes one
float32/zstd parquet per asset plus a combined file into `--output-dir`.
No absolute paths; the repo root is inferred from this script's location.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from intraday_vol.data.cleaning import clean_stock
from intraday_vol.features.intraday import build_intraday_features
from intraday_vol.features.cross_asset import (
    build_calendar_features,
    build_cross_asset_features,
)
from intraday_vol.targets.forward_rv import build_targets

STOCKS = [
    "ABR", "AMZN", "ASML", "BA", "COIN", "GS", "NET", "NFLX", "NIO",
    "NKE", "NVDA", "TGP", "TSLA", "UAL", "UBS", "USX", "ZNGA",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="build/dataset",
                        help="where to write parquet files (default: build/dataset)")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "raw_data"),
                        help="directory with the raw per-asset CSVs")
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    panels = {s: clean_stock(s, data_dir=args.data_dir) for s in STOCKS}
    print(f"cleaned {len(panels)} assets in {time.time()-t0:.0f}s", flush=True)

    xasset = build_cross_asset_features(panels)
    print(f"cross-asset features done ({time.time()-t0:.0f}s)", flush=True)

    frames, stats = [], {}
    for stock in STOCKS:
        panel = panels[stock]
        features = build_intraday_features(panel)
        calendar = build_calendar_features(panel.index)
        xa = xasset[stock].drop(
            columns=[c for c in xasset[stock].columns
                     if c in features.columns or c in calendar.columns],
            errors="ignore",
        )
        targets = build_targets(panel, horizons=(5, 15, 30))
        # carry the V4 staleness indicators through as raw modeling columns —
        # they mark exactly the minutes whose prices/quotes are carried rather
        # than observed, which is itself useful illiquidity information
        stale = panel[["Trade Stale Indicator", "Bid-Ask Stale Indicator"]].astype("boolean")
        out = pd.concat([calendar, stale, features, xa, targets], axis=1)
        out.insert(0, "asset", stock)
        frames.append(out)
        stats[stock] = {
            "rows": len(out),
            "start": str(out.index.min()),
            "end": str(out.index.max()),
        }
        print(f"{stock}: {len(out)} rows x {out.shape[1]} cols", flush=True)

    full = pd.concat(frames)
    full.index.name = "timestamp"

    inf_cols = [c for c in full.columns
                if full[c].dtype.kind == "f" and np.isinf(full[c]).any()]
    dupes = int(full.reset_index().duplicated(subset=["asset", "timestamp"]).sum())
    print(f"combined: {full.shape}; inf columns: {inf_cols or 'none'}; duplicate keys: {dupes}", flush=True)
    if inf_cols or dupes:
        raise SystemExit("integrity check failed — investigate before publishing")

    for col in full.columns:
        if full[col].dtype == np.float64:
            full[col] = full[col].astype(np.float32)

    written = {}
    for asset, group in full.groupby("asset", sort=True):
        path = out_dir / f"{asset}.parquet"
        group.reset_index().to_parquet(path, compression="zstd", compression_level=19, index=False)
        written[asset] = round(os.path.getsize(path) / 1e6, 1)
    combined_path = out_dir / "feature_dataset_all.parquet"
    full.reset_index().to_parquet(combined_path, compression="zstd", compression_level=19, index=False)
    written["ALL"] = round(os.path.getsize(combined_path) / 1e6, 1)

    stats["sizes_mb"] = written
    with open(out_dir / "build_stats.json", "w") as fh:
        json.dump(stats, fh, indent=1)
    print(f"done in {time.time()-t0:.0f}s — sizes (MB): {written}", flush=True)


if __name__ == "__main__":
    main()
