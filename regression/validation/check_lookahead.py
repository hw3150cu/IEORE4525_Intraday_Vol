"""Look-ahead check on the real raw data, with cleaning included.

The check blanks every raw-CSV cell stamped after a cut-off (each of the
Trade/Bid/Ask blocks has its own date column) and rebuilds from the
truncated files. Nothing at or before the cut may change. A change means
cleaning or a feature reads future data.

Each stage is compared separately, so a leak can be traced to its source:
1. the cleaned panel of every asset (``clean_stock``), with the staleness
   flags;
2. the intraday features (``build_intraday_features``), built one asset at
   a time;
3. the cross-asset features (``build_cross_asset_features``).

Targets are forward-looking by design and are not built. The full feature
frame is never assembled, so memory stays low.

Usage (from the repo root)::

    python regression/validation/check_lookahead.py                         # cut 2021-04-15 12:00
    python regression/validation/check_lookahead.py --cut "2021-06-01 09:45"
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from intraday_vol.data.cleaning import clean_stock, discover_stocks  # noqa: E402
from intraday_vol.features.cross_asset import build_cross_asset_features  # noqa: E402
from intraday_vol.features.intraday import build_intraday_features  # noqa: E402

BLOCK_STARTS = (0, 9, 18)       # date column of the Trade, Bid and Ask blocks
BLOCK_WIDTH = 8                 # date + 7 fields
HEADER_ROWS = 4


def truncate_csv(src: Path, dst: Path, cut: pd.Timestamp) -> None:
    """Drop every block entry stamped after ``cut``.

    Each block (Trade, Bid, Ask) is its own column list, and shorter blocks
    end in blank cells. The file is rewritten in the same shape, with each
    block's kept entries at the top and blanks only at the bottom. Blanking
    entries in place would leave blank rows mid-block, which the raw files
    never contain.
    """
    with open(src, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    width = max(len(r) for r in rows)
    blocks = []
    for s in BLOCK_STARTS:
        entries = [(r + [""] * (width - len(r)))[s:s + BLOCK_WIDTH] for r in rows[HEADER_ROWS:]]
        dates = pd.to_datetime(pd.Series([e[0] for e in entries]), format="mixed", errors="coerce")
        nonblank = pd.Series([any(c.strip() for c in e) for e in entries])
        keep = ((dates.notna() & (dates <= cut)) | (dates.isna() & nonblank)).to_numpy()  # e.g. "#NAME?" kept
        blocks.append([e for e, k in zip(entries, keep) if k])
    n = max(len(b) for b in blocks)
    out = rows[:HEADER_ROWS]
    for i in range(n):
        row = [""] * width
        for s, block in zip(BLOCK_STARTS, blocks):
            if i < len(block):
                row[s:s + BLOCK_WIDTH] = block[i]
        out.append(row)
    with open(dst, "w", newline="") as f:
        csv.writer(f).writerows(out)


def compare(full: pd.DataFrame, trunc: pd.DataFrame, cut_tz) -> tuple[int, pd.Series, pd.Index]:
    """(rows compared, rows changed per column, changed timestamps) at or before the cut."""
    full, trunc = full[full.index <= cut_tz], trunc[trunc.index <= cut_tz]
    keys = full.index.intersection(trunc.index)
    cols = [c for c in full.columns if c in trunc.columns]
    a = full.loc[keys, cols].astype(float).to_numpy()
    b = trunc.loc[keys, cols].astype(float).to_numpy()
    diff = ~np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
    changed = pd.Series(diff.sum(0), index=cols)
    return len(keys), changed[changed > 0], keys[diff.any(axis=1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "raw_data"))
    parser.add_argument("--cut", default="2021-04-15 12:00", help="New York local time")
    args = parser.parse_args()
    cut = pd.Timestamp(args.cut)
    cut_tz = cut.tz_localize("America/New_York")
    stocks = discover_stocks(args.data_dir)
    failures = []

    def report(stage, asset, n, changed, stamps):
        if len(changed):
            failures.append(stage)
            print(f"  FAIL {stage} {asset}: {dict(changed)}; timestamps {stamps.min()} .. {stamps.max()}")
        return n

    with tempfile.TemporaryDirectory() as tmp:
        for s in stocks:
            truncate_csv(Path(args.data_dir) / f"{s}.csv", Path(tmp) / f"{s}.csv", cut)
        full = {s: clean_stock(s, data_dir=args.data_dir) for s in stocks}
        trunc = {s: clean_stock(s, data_dir=tmp) for s in stocks}
    print(f"cut {cut}: {len(stocks)} assets")

    n = sum(report("cleaning", s, *compare(full[s].select_dtypes(exclude="object"),
                                         trunc[s].select_dtypes(exclude="object"), cut_tz)) for s in stocks)
    print(f"  cleaned panels: {n:,} asset-minutes compared")

    n = 0
    for s in stocks:
        n += report("intraday", s, *compare(build_intraday_features(full[s]), build_intraday_features(trunc[s]), cut_tz))
        gc.collect()
    print(f"  intraday features: {n:,} asset-minutes compared")

    xf, xt = build_cross_asset_features(full), build_cross_asset_features(trunc)
    n = sum(report("cross-asset", s, *compare(xf[s], xt[s], cut_tz)) for s in stocks)
    print(f"  cross-asset features: {n:,} asset-minutes compared")

    if failures:
        print(f"FAIL: data after the cut changed values at or before it ({sorted(set(failures))})")
        return 1
    print("PASS: nothing at or before the cut changed; no look-ahead in cleaning or features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
