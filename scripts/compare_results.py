#!/usr/bin/env python3
"""Compare regenerated result files with the committed versions, number by number.

Most stage scripts rewrite their tables in place (``tuning/results/``,
``regression/v4/results/``, ...). After rerunning one, ``git status`` lists the
files it wrote, but a listed file is not necessarily different: CSV/JSON writers
record the commit you ran from (provenance) and may print the last float digit
differently on another numpy/pandas build. This script reads every modified
``.csv`` / ``.json`` file against ``HEAD`` and reports, per file:

* ``SAME``        — every number within ``--rtol`` and every text cell equal;
* ``PROVENANCE``  — only run-provenance fields differ (``commit``, ``clean``,
  ``tracked_changes``, run times): expected when you rerun from your checkout;
* ``DIFFERS``     — a number outside the tolerance, a changed text cell, or a
  changed shape. Details are printed.

Usage (from the repository root, after rerunning any stage)::

    python scripts/compare_results.py                 # all modified result files
    python scripts/compare_results.py tuning/results  # restrict to a folder
    python scripts/compare_results.py --rtol 1e-10

Exit status 0 when nothing ``DIFFERS``.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys

import numpy as np
import pandas as pd

PROVENANCE_KEYS = {"commit", "clean", "tracked_changes", "elapsed_sec", "elapsed_seconds",
                   "started", "finished", "started_at", "finished_at", "machine", "created"}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def compare_csv(old: str, new: str, rtol: float) -> tuple[str, str]:
    a, b = pd.read_csv(io.StringIO(old)), pd.read_csv(io.StringIO(new))
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return "DIFFERS", f"shape/columns {a.shape} -> {b.shape}"
    worst, problems = 0.0, []
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            x, y = a[col].to_numpy(float), b[col].to_numpy(float)
            both_nan = np.isnan(x) & np.isnan(y)
            ok = np.isclose(x, y, rtol=rtol, atol=1e-12) | both_nan
            rel = np.abs(x - y)[~both_nan] / np.maximum(1.0, np.abs(x[~both_nan]))
            worst = max(worst, float(np.nanmax(rel)) if rel.size else 0.0)
            for i in np.flatnonzero(~ok)[:2]:
                problems.append(f"{col}[{i}]: {x[i]!r} -> {y[i]!r}")
        else:
            bad = np.flatnonzero((a[col].astype(str) != b[col].astype(str)).to_numpy())
            for i in bad[:2]:
                problems.append(f"{col}[{i}]: {a[col].iloc[i]!r} -> {b[col].iloc[i]!r}")
    if problems:
        return "DIFFERS", "; ".join(problems[:4])
    return "SAME", f"max relative difference {worst:.1e}"


def compare_json(old: str, new: str, rtol: float) -> tuple[str, str]:
    real, prov = [], []

    def walk(x, y, path: str, key: str) -> None:
        target = prov if key in PROVENANCE_KEYS else real
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                walk(x.get(k), y.get(k), f"{path}/{k}", key if key in PROVENANCE_KEYS else k)
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}[{i}]", key)
        elif (isinstance(x, (int, float)) and isinstance(y, (int, float))
              and not isinstance(x, bool) and not isinstance(y, bool)):
            if not np.isclose(x, y, rtol=rtol, atol=1e-12):
                target.append(f"{path}: {x!r} -> {y!r}")
        elif x != y:
            target.append(f"{path}: {str(x)[:50]!r} -> {str(y)[:50]!r}")

    walk(json.loads(old), json.loads(new), "", "")
    if real:
        return "DIFFERS", "; ".join(real[:4])
    if prov:
        fields = sorted({p.split(":")[0].lstrip("/").split("/")[0].split("[")[0] for p in prov})
        return "PROVENANCE", "only run provenance differs: " + ", ".join(fields)
    return "SAME", ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="limit to these files/folders (default: whole repository)")
    parser.add_argument("--rtol", type=float, default=1e-8, help="relative tolerance for numbers (default 1e-8)")
    args = parser.parse_args()

    files = [f for f in _git("diff", "--name-only", "HEAD", "--", *args.paths).split()
             if f.endswith((".csv", ".json"))]
    if not files:
        print("no modified .csv/.json result files: everything you reran is byte-identical to the committed results")
        return 0
    differs = 0
    for f in files:
        try:
            old = _git("show", f"HEAD:{f}")
        except subprocess.CalledProcessError:
            print(f"NEW         {f}")
            continue
        with open(f) as fh:
            new = fh.read()
        status, detail = (compare_csv if f.endswith(".csv") else compare_json)(old, new, args.rtol)
        differs += status == "DIFFERS"
        print(f"{status:11s} {f}  {detail}")
    print("OK: all regenerated numbers match the committed results" if not differs
          else f"FAILED: {differs} file(s) differ beyond rtol {args.rtol:g}")
    return 1 if differs else 0


if __name__ == "__main__":
    sys.exit(main())
