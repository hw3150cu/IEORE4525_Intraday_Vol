#!/usr/bin/env python3
"""Rebuild every data artifact the project uses from the raw course CSVs.

The raw Bloomberg minute-bar exports are licensed course data and are **not**
distributed with this repository, and neither are the files derived from them
(the earlier ``panels-v1`` / ``dataset-v*`` GitHub releases). This script
regenerates them locally, into exactly the cache layout that
:func:`intraday_vol.api.load_dataset` reads, so every notebook and script in
the repository then runs offline without any download::

    <data_dir>/panels-v1/panel_<ASSET>.parquet        cleaned minute bars (30 cols)
    <data_dir>/dataset-v3/<ASSET>.parquet             109-col feature release
    <data_dir>/dataset-v3/feature_dataset_all.parquet   (same rows, one file)
    <data_dir>/dataset-v4/<ASSET>.parquet             184-col final feature release
    <data_dir>/dataset-v4/feature_dataset_all.parquet   (same rows, one file)

``data_dir`` defaults to ``~/.cache/intraday_vol`` (override with
``--data-dir`` or the ``INTRADAY_VOL_DATA`` environment variable, which the
loader honours too).

Usage (from the repository root, with the 17 CSVs in ``raw_data/``)::

    python scripts/rebuild_data.py                    # all three steps
    python scripts/rebuild_data.py --steps panels     # one step
    python scripts/rebuild_data.py --steps panels --assets TGP ABR
    python scripts/verify_data.py                     # compare with the published fingerprints

Steps:

* ``panels``  — V4 cleaning (:func:`intraday_vol.data.cleaning.clean_stock`) per
  asset; independent per asset, so ``--assets`` can split it across machines.
* ``v3``      — ``scripts/build_feature_dataset.py``: cleaning + intraday,
  calendar and cross-asset features + forward-RV targets. Needs all 17 assets
  in one process (the cross-asset features use every asset).
* ``v4``      — ``scripts/build_dataset_v4.py``: appends the 53 log/scale
  transforms and 22 volatility-decomposition features to ``dataset-v3``.

Runtime on one machine: about 3 minutes in total; peak memory about 4 GB (the
``v3`` step).
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from intraday_vol.api import (  # noqa: E402
    ASSETS,
    FEATURE_RELEASE,
    LEGACY_FEATURE_RELEASE,
    PANELS_RELEASE,
    dataset_filename,
    resolve_data_dir,
)

STEPS = ("panels", "v3", "v4")

#: SHA-256 of the 17 raw CSVs the published results were computed from.
#: A mismatch means a different export of the course data: the pipeline still
#: runs, but the numbers will not match the report exactly.
RAW_SHA256 = {
    "ABR.csv": "b133711e42c577882d0a9d0862f359e29825a3374e127de54036270707be8b85",
    "AMZN.csv": "175dd9af72480b5875861fe0d3909b707628018c0a43ed98191ec7c981b6f928",
    "ASML.csv": "2aaaa9c021e2a4b03ff10c813b3be5ac101d8824018846bb51df07501bd82d41",
    "BA.csv": "d052fc4b808bbd81757e0e6052f4d8e2c47211bce384df917cb85779406d8c50",
    "COIN.csv": "26c192bdd06743697a0569c48f9001fa478a50f1250764b6c5f5d029fe829119",
    "GS.csv": "baabc207a1ea231bcef60aee6038370ac97cce0bce1e6e633dc9989af0a51557",
    "NET.csv": "7ad177499e7ff21e0c3a192a4110bc369e504f1213cc09c8121886b49f2bd8ea",
    "NFLX.csv": "52adb1008e7d1b3722f60dafee7a7d8e6a2300bb77c61b9bc3ed3591187c5403",
    "NIO.csv": "3fdd71ce908d8f94ae353218fc3335524b8e96bbe06b25a7168a3736af5f81c0",
    "NKE.csv": "c3cdad442b7747b4c21e7d5dff74c8a0cb755703207dbf9ef3d1b6e1301ebd67",
    "NVDA.csv": "ff57c28cadb91ed750297d0f730c0f6e1dd69e9117375cf689c9755f5faf3b4d",
    "TGP.csv": "92a4125f36ed2b62fb677929f70a1c11f7c05afc9fe9eb7dd8278fa1cefc922f",
    "TSLA.csv": "522c08b5068debc28280b14bdc3c7500a351c5060dcc99b40d95ed2576009a83",
    "UAL.csv": "d79d35d71914f46edee91a3fa6371567ae9578544f9c0ce3389af21b6713f230",
    "UBS.csv": "643646393a2a2111413f55d53f546690c7d796dbc720ca9d192e1c4c5027b253",
    "USX.csv": "6277607bddf4481a88a1a514696359e662f6e1e49572be7645e0fcee6a7e26ef",
    "ZNGA.csv": "3ee95da025615c5666ccfd6ef092040110cd504639e4a63d9e6d3600e082ba90",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_raw(raw_dir: Path, assets: list[str], strict: bool) -> None:
    """Fail on missing CSVs; warn (or fail with ``--strict``) on changed ones."""
    missing = [a for a in assets if not (raw_dir / f"{a}.csv").exists()]
    if missing:
        raise SystemExit(
            f"missing raw CSVs in {raw_dir}: {', '.join(f'{a}.csv' for a in missing)}\n"
            "Copy the 17 course files (ABR.csv ... ZNGA.csv) there first; see raw_data/README.md."
        )
    changed = []
    for a in assets:
        name = f"{a}.csv"
        if _sha256(raw_dir / name) != RAW_SHA256[name]:
            changed.append(name)
    if changed:
        msg = (
            f"{len(changed)} raw CSV(s) differ from the files the published results used: "
            + ", ".join(changed)
        )
        if strict:
            raise SystemExit(msg)
        print(f"WARNING: {msg}. Continuing; expect small differences from the report.", flush=True)
    else:
        print(f"raw CSVs: {len(assets)} files match the published SHA-256 checksums", flush=True)


def build_panels(raw_dir: Path, data_dir: Path, assets: list[str]) -> None:
    """Write ``panels-v1/panel_<ASSET>.parquet`` (cleaned bars, float32, zstd)."""
    from intraday_vol.data.cleaning import clean_stock

    out_dir = data_dir / PANELS_RELEASE
    out_dir.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        t0 = time.time()
        panel = clean_stock(asset, data_dir=str(raw_dir))
        panel.index.name = "timestamp"
        frame = panel.reset_index()
        frame.insert(1, "asset", asset)
        for col in frame.columns:
            if frame[col].dtype == np.float64:
                frame[col] = frame[col].astype(np.float32)
        path = out_dir / dataset_filename(asset, processed=False)
        tmp = path.with_name(path.name + ".part")
        frame.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(path)
        print(f"panels-v1 {asset}: {len(frame)} rows x {frame.shape[1]} cols ({time.time() - t0:.1f}s)", flush=True)


def _run(args: list[str]) -> None:
    print("+ " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=REPO_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=str(REPO_ROOT / "raw_data"), help="folder with the 17 raw CSVs")
    parser.add_argument("--data-dir", default=None, help="cache root (default: INTRADAY_VOL_DATA or ~/.cache/intraday_vol)")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS), help="steps to run, in order")
    parser.add_argument("--assets", nargs="+", default=None, help="panels step only: subset of tickers")
    parser.add_argument("--strict", action="store_true", help="fail if a raw CSV differs from the published checksum")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).expanduser().resolve()
    data_dir = resolve_data_dir(args.data_dir)
    assets = list(args.assets) if args.assets else list(ASSETS)
    unknown = sorted(set(assets) - set(ASSETS))
    if unknown:
        raise SystemExit(f"unknown tickers {unknown}; valid: {list(ASSETS)}")
    if args.assets and set(args.steps) - {"panels"}:
        raise SystemExit("--assets applies to the panels step only (v3/v4 need all 17 assets)")

    print(f"raw CSVs : {raw_dir}\ncache    : {data_dir}", flush=True)
    check_raw(raw_dir, assets if "v3" not in args.steps else list(ASSETS), args.strict)
    t0 = time.time()
    if "panels" in args.steps:
        build_panels(raw_dir, data_dir, assets)
    v3_dir = data_dir / LEGACY_FEATURE_RELEASE
    if "v3" in args.steps:
        _run(["scripts/build_feature_dataset.py", "--data-dir", str(raw_dir), "--output-dir", str(v3_dir)])
    if "v4" in args.steps:
        if not (v3_dir / "feature_dataset_all.parquet").exists() and not (v3_dir / "ABR.parquet").exists():
            raise SystemExit(f"{v3_dir} is empty: run the v3 step first")
        _run(["scripts/build_dataset_v4.py", "--input-dir", str(v3_dir),
              "--output-dir", str(data_dir / FEATURE_RELEASE)])
    print(f"done in {time.time() - t0:.0f}s. Next: python scripts/verify_data.py", flush=True)


if __name__ == "__main__":
    main()
