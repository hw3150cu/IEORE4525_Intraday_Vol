"""Content fingerprints of the data artifacts, independent of how the parquet was written.

The published results were computed from specific ``panels-v1`` / ``dataset-v3`` /
``dataset-v4`` files. Those files are not distributed (they derive from licensed course
data); ``scripts/rebuild_data.py`` regenerates them from the raw CSVs. A rebuilt file has
the same *content* but generally not the same *bytes*: the parquet writer version,
compression level and timestamp resolution all change the file hash. This module
fingerprints the content instead, so a rebuilt file can be checked against
``docs/data_fingerprints.json`` (computed from the exact files the team used).

Two levels:

* the content hash — every value, column names and order: float32 bit patterns with one
  canonical NaN, booleans with a distinct NA code, timestamps as UTC nanoseconds;
* per-column non-null counts and float64 sums, for the ``EQUIVALENT`` verdict when a
  different numpy/pandas build changes only the last float bits.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FINGERPRINTS = REPO_ROOT / "docs" / "data_fingerprints.json"

__all__ = [
    "FINGERPRINTS",
    "fingerprint",
    "compare_fingerprints",
    "load_reference",
    "check_combined_dataset",
]


def _is_object_bool(series: pd.Series) -> bool:
    """An ``object`` column holding only booleans and nulls (nullable booleans read back from parquet)."""
    if series.dtype != object:
        return False
    values = series.dropna()
    return len(values) > 0 and all(isinstance(v, (bool, np.bool_)) for v in values)


def _column_bytes(series: pd.Series) -> bytes:
    """Canonical bytes for one column, independent of storage details."""
    if isinstance(series.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(series):
        ts = pd.DatetimeIndex(series)
        if ts.tz is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert("UTC").as_unit("ns").asi8.astype("<i8").tobytes()
    if pd.api.types.is_bool_dtype(series) or _is_object_bool(series):
        values = series.astype("boolean")
        out = np.where(values.isna(), 2, values.fillna(False).astype(bool)).astype(np.uint8)
        return out.tobytes()
    if pd.api.types.is_numeric_dtype(series):
        arr = series.to_numpy(dtype=np.float32, na_value=np.nan).copy()
        arr[np.isnan(arr)] = np.float32("nan")  # one canonical NaN bit pattern
        return arr.astype("<f4").tobytes()
    return "\x1f".join("" if pd.isna(v) else str(v) for v in series).encode()


def fingerprint(frame: pd.DataFrame) -> dict:
    """Rows, column order, content hash and per-column (non-null count, sum) of a frame."""
    h = hashlib.sha256()
    sums: dict[str, list] = {}
    for col in frame.columns:
        h.update(str(col).encode() + b"\x00")
        h.update(_column_bytes(frame[col]))
        series = frame[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            vals = series.to_numpy(dtype=np.float64, na_value=np.nan)
            sums[str(col)] = [int(np.isfinite(vals).sum()), float(np.nansum(vals))]
        else:
            sums[str(col)] = [int(series.notna().sum()), None]
    return {"rows": int(len(frame)), "columns": [str(c) for c in frame.columns],
            "sha256": h.hexdigest(), "sums": sums}


def compare_fingerprints(ref: dict, got: dict, rtol: float = 1e-6) -> tuple[str, str]:
    """``("IDENTICAL" | "EQUIVALENT" | "MISMATCH", detail)`` for a file against its reference."""
    if got["columns"] != ref["columns"]:
        missing = sorted(set(ref["columns"]) - set(got["columns"]))
        extra = sorted(set(got["columns"]) - set(ref["columns"]))
        return "MISMATCH", f"columns differ (missing {missing[:5]}, extra {extra[:5]})"
    if got["rows"] != ref["rows"]:
        return "MISMATCH", f"rows {got['rows']} != {ref['rows']}"
    if got["sha256"] == ref["sha256"]:
        return "IDENTICAL", ""
    bad = []
    for col, (n_ref, s_ref) in ref["sums"].items():
        n_got, s_got = got["sums"][col]
        if n_got != n_ref:
            bad.append(f"{col}: non-null {n_got} != {n_ref}")
        elif s_ref is not None and not np.isclose(s_got, s_ref, rtol=rtol, atol=1e-9):
            bad.append(f"{col}: sum {s_got:.9g} != {s_ref:.9g}")
    if bad:
        return "MISMATCH", "; ".join(bad[:4]) + (f" (+{len(bad) - 4} more)" if len(bad) > 4 else "")
    return "EQUIVALENT", "hash differs, all column counts and sums agree"


def load_reference(path: str | Path = FINGERPRINTS) -> dict:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def check_combined_dataset(path: str | Path, release: str = "dataset-v4", rtol: float = 1e-6) -> tuple[bool, str]:
    """Check a combined ``feature_dataset_all.parquet`` (all assets in one file) by content.

    The file is split by ``asset`` in file order and each asset is compared with the
    per-asset reference of ``release``. Returns ``(ok, one-line summary)``; ``ok`` is true
    when every asset is ``IDENTICAL`` or ``EQUIVALENT`` and no asset is missing or extra.
    Reads the whole file once (about 1.5 GB of memory for ``dataset-v4``).
    """
    from intraday_vol.api import read_parquet_robust

    reference = load_reference().get(release)
    if not reference:
        return False, f"no {release} reference in {FINGERPRINTS}"
    frame = read_parquet_robust(path)
    assets = list(dict.fromkeys(frame["asset"].astype(str)))
    if sorted(assets) != sorted(reference):
        return False, f"assets {sorted(assets)} != reference {sorted(reference)}"
    verdicts = {}
    for asset in assets:
        part = frame[frame["asset"].astype(str) == asset].reset_index(drop=True)
        status, detail = compare_fingerprints(reference[asset], fingerprint(part), rtol)
        verdicts[asset] = status
        if status == "MISMATCH":
            return False, f"{asset}: {detail}"
    counts = {s: sum(v == s for v in verdicts.values()) for s in ("IDENTICAL", "EQUIVALENT")}
    return True, (f"content matches published {release} for all {len(assets)} assets "
                  f"({counts['IDENTICAL']} identical, {counts['EQUIVALENT']} equivalent)")
