#!/usr/bin/env python3
"""Re-score the July 2021 lockbox from the published forecasts, for graders.

The team scored July exactly once (``python -m tuning.july_eval july --final-pass``),
behind run-once guards that refuse a second run by design (the markers are
committed in ``tuning/results/``). This script does **not** touch those guards
or ``tuning/results/``: it calls the same scoring function,
:func:`tuning.july_eval.score`, with the same committed pre-registration
(``tuning/results/july_eval_prereg.json``: blend weights and classification
noise scales), writes the seven Section 9 tables to ``build/replication/``,
and compares every number with the committed ``final_eval_july_*.csv`` tables.

Inputs:

* ``--forecasts``: folders holding the July forecast files of the
  ``linear-v1`` (``lasso_v4_h{5,15,30}_july.parquet``) and ``models-final``
  (``xgb_v{1,2}_h{5,15,30}_july.parquet``) GitHub releases;
* ``--dataset``: the rebuilt ``dataset-v4`` combined file (default
  ``~/.cache/intraday_vol/dataset-v4/feature_dataset_all.parquet``, written by
  ``scripts/rebuild_data.py``); only its targets and backward RV are read, for
  the top-decile labels and the baseline.

Usage (from the repository root)::

    gh release download linear-v1    -D build/linear-v1    -p '*.parquet' -p SHA256SUMS.txt
    gh release download models-final -D build/models-final -p '*.parquet' -p SHA256SUMS.txt
    python scripts/replicate_july_scores.py --forecasts build/linear-v1 build/models-final

Exit status 0 means every committed July number was reproduced.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from intraday_vol.api import FEATURE_RELEASE, resolve_data_dir  # noqa: E402
from tuning import july_eval as JE  # noqa: E402


def compare(ours: pd.DataFrame, committed: pd.DataFrame, rtol: float) -> tuple[int, int, list[str]]:
    """Cell-by-cell comparison; returns (cells checked, cells differing, examples)."""
    if ours.shape != committed.shape or list(ours.columns) != list(committed.columns):
        return 0, 1, [f"shape/columns differ: {ours.shape} vs {committed.shape}"]
    checked = bad = 0
    examples: list[str] = []
    for col in committed.columns:
        a, b = ours[col], committed[col]
        if pd.api.types.is_numeric_dtype(b):
            x = pd.to_numeric(a, errors="coerce").to_numpy(float)
            y = b.to_numpy(float)
            ok = np.isclose(x, y, rtol=rtol, atol=1e-12, equal_nan=True)
        else:
            ok = (a.astype(str).fillna("") == b.astype(str).fillna("")).to_numpy()
        checked += ok.size
        bad += int((~ok).sum())
        for i in np.flatnonzero(~ok)[:2]:
            examples.append(f"{col} row {i}: {a.iloc[i]!r} vs committed {b.iloc[i]!r}")
    return checked, bad, examples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", nargs="+", type=Path, required=True,
                        help="folders with the linear-v1 and models-final July forecast parquets")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="rebuilt dataset-v4 combined parquet (default: the rebuild_data.py cache)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "build" / "replication")
    parser.add_argument("--rtol", type=float, default=1e-9)
    args = parser.parse_args()

    dataset = args.dataset or resolve_data_dir() / FEATURE_RELEASE / "feature_dataset_all.parquet"
    if not dataset.exists():
        raise SystemExit(f"{dataset} not found: run `python scripts/rebuild_data.py` first")
    files = JE.resolve_forecast_files(args.forecasts, "july")  # fails clearly on a missing file
    print(f"dataset   : {dataset}\nforecasts : {len(files)} files from {[str(d) for d in args.forecasts]}")

    pre = json.loads(JE.PREREG.read_text())
    tables = JE.score(args.forecasts, "july", JE.JULY, dataset, pre["classification"]["sigma"],
                      weights=pre["blend_weights"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    total_checked = total_bad = 0
    for name, table in tables.items():
        out = args.out_dir / f"final_eval_july_{name}.csv"
        table.to_csv(out, index=False)
        committed = pd.read_csv(JE.RESULTS / f"final_eval_july_{name}.csv")
        ours = pd.read_csv(out)  # same CSV round-trip as the committed file
        checked, bad, examples = compare(ours, committed, args.rtol)
        total_checked += checked
        total_bad += bad
        status = "REPRODUCED" if bad == 0 else "DIFFERS"
        print(f"{status:10s} {name:15s} {checked:6d} cells" + ("" if bad == 0 else f", {bad} differ: {examples[:3]}"))
    print("\n" + JE.summary(tables))
    if total_bad:
        print(f"FAILED: {total_bad} of {total_checked} cells differ from tuning/results/final_eval_july_*.csv")
        return 1
    print(f"OK: all {total_checked} cells of the committed July tables reproduced (rtol {args.rtol:g}); "
          f"outputs in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
