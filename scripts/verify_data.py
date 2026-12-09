#!/usr/bin/env python3
"""Check locally rebuilt data against the fingerprints of the published artifacts.

``scripts/rebuild_data.py`` regenerates ``panels-v1``, ``dataset-v3`` and
``dataset-v4`` from the raw course CSVs. This script compares each per-asset
file with ``docs/data_fingerprints.json``, which was computed from the exact
files the team's models were trained and scored on. Two levels are reported
for every ``(release, asset)``:

* ``IDENTICAL`` — same columns, same order, same row count, and a content hash
  over every value equal (float32 bit patterns, NaN canonicalised, timestamps
  as UTC nanoseconds — so it does not depend on the parquet writer, the
  compression level or the pandas timestamp resolution);
* ``EQUIVALENT`` — hash differs but every column's non-null count matches and
  its float64 sum agrees to ``--rtol`` (default 1e-6): last-bit float
  differences from another numpy/pandas build, which do not change results at
  the precision reported;
* ``MISMATCH`` — anything else (missing file, different shape or values).

Usage (from the repository root)::

    python scripts/verify_data.py                       # all releases, default cache
    python scripts/verify_data.py --releases dataset-v4 --data-dir /path/to/cache
    python scripts/verify_data.py --write --data-dir DIR  # maintainers: regenerate the reference

Exit status is 0 when nothing is ``MISMATCH``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from intraday_vol.api import (  # noqa: E402
    ASSETS,
    FEATURE_RELEASE,
    LEGACY_FEATURE_RELEASE,
    PANELS_RELEASE,
    read_parquet_robust,
    resolve_data_dir,
)

from intraday_vol.data.fingerprint import (  # noqa: E402
    FINGERPRINTS,
    compare_fingerprints as compare,
    fingerprint,
)

RELEASES = (PANELS_RELEASE, LEGACY_FEATURE_RELEASE, FEATURE_RELEASE)


def _filename(release: str, asset: str) -> str:
    return f"panel_{asset}.parquet" if release == PANELS_RELEASE else f"{asset}.parquet"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=None, help="cache root (default: INTRADAY_VOL_DATA or ~/.cache/intraday_vol)")
    parser.add_argument("--releases", nargs="+", choices=RELEASES, default=list(RELEASES))
    parser.add_argument("--assets", nargs="+", default=list(ASSETS))
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--reference", default=str(FINGERPRINTS))
    parser.add_argument("--write", action="store_true", help="write the reference from --data-dir instead of checking")
    args = parser.parse_args()

    root = resolve_data_dir(args.data_dir)
    ref_path = Path(args.reference)
    reference = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    worst = 0
    for release in args.releases:
        for asset in args.assets:
            path = root / release / _filename(release, asset)
            if not path.exists():
                print(f"MISSING     {release:10s} {asset:5s} {path}")
                worst = 2
                continue
            got = fingerprint(read_parquet_robust(path))
            if args.write:
                reference.setdefault(release, {})[asset] = got
                print(f"recorded    {release:10s} {asset:5s} {got['rows']:>6} rows x {len(got['columns'])} cols")
                continue
            ref = reference.get(release, {}).get(asset)
            if ref is None:
                print(f"NO-REF      {release:10s} {asset:5s}")
                worst = max(worst, 2)
                continue
            status, detail = compare(ref, got, args.rtol)
            worst = max(worst, {"IDENTICAL": 0, "EQUIVALENT": 0, "MISMATCH": 1}[status])
            print(f"{status:11s} {release:10s} {asset:5s} {got['rows']:>6} rows x {len(got['columns'])} cols {detail}")
    if args.write:
        ref_path.write_text(json.dumps(reference, indent=0, sort_keys=True) + "\n")
        print(f"wrote {ref_path}")
        return 0
    print("OK: every file matches the published data" if worst == 0 else "FAILED: see MISMATCH/MISSING lines above")
    return 0 if worst == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
