"""Content fingerprints used to verify locally rebuilt data (intraday_vol.data.fingerprint)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intraday_vol.api import read_parquet_robust
from intraday_vol.data import fingerprint as fp


def _frame(asset: str = "ABR", n: int = 6) -> pd.DataFrame:
    ts = pd.date_range("2021-03-01 09:30", periods=n, freq="1min", tz="America/New_York")
    return pd.DataFrame({
        "timestamp": ts,
        "asset": asset,
        "x": np.linspace(0.1, 0.6, n, dtype=np.float32),
        "y": np.array([np.nan, 1.0, 2.0, np.nan, 4.0, 5.0][:n], dtype=np.float32),
        "flag": pd.array([True, False, None, True, False, True][:n], dtype="boolean"),
    })


def test_fingerprint_ignores_storage_details(tmp_path: Path) -> None:
    """Timestamp resolution, float width and a parquet round trip do not change the hash."""
    a = _frame()
    b = a.copy()
    b["timestamp"] = b["timestamp"].dt.as_unit("us")
    b["x"] = b["x"].astype(np.float64)
    path = tmp_path / "f.parquet"
    a.to_parquet(path, compression="zstd", index=False)
    c = read_parquet_robust(path)
    ref = fp.fingerprint(a)
    assert fp.fingerprint(b)["sha256"] == ref["sha256"]
    assert fp.fingerprint(c)["sha256"] == ref["sha256"]
    assert fp.compare_fingerprints(ref, fp.fingerprint(c)) == ("IDENTICAL", "")


def test_compare_levels() -> None:
    ref = fp.fingerprint(_frame())
    tiny = _frame()
    tiny.loc[2, "x"] = np.nextafter(tiny.loc[2, "x"], np.float32(1))  # last-bit change
    assert fp.compare_fingerprints(ref, fp.fingerprint(tiny))[0] == "EQUIVALENT"
    changed = _frame()
    changed.loc[2, "x"] = 9.0
    assert fp.compare_fingerprints(ref, fp.fingerprint(changed))[0] == "MISMATCH"
    nan_moved = _frame()
    nan_moved.loc[1, "y"] = np.nan
    assert fp.compare_fingerprints(ref, fp.fingerprint(nan_moved))[0] == "MISMATCH"
    assert fp.compare_fingerprints(ref, fp.fingerprint(_frame()[["timestamp", "asset", "y", "x", "flag"]]))[0] == "MISMATCH"
    assert fp.compare_fingerprints(ref, fp.fingerprint(_frame(n=5)))[0] == "MISMATCH"


def test_check_combined_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parts = {a: _frame(a) for a in ("ABR", "TSLA")}
    reference = {"dataset-v4": {a: fp.fingerprint(f) for a, f in parts.items()}}
    monkeypatch.setattr(fp, "load_reference", lambda path=None: reference)
    path = tmp_path / "all.parquet"
    pd.concat(parts.values(), ignore_index=True).to_parquet(path, index=False)
    ok, msg = fp.check_combined_dataset(path)
    assert ok, msg
    assert "2 identical" in msg

    bad = pd.concat(parts.values(), ignore_index=True)
    bad.loc[len(bad) - 1, "x"] = 7.0
    bad.to_parquet(path, index=False)
    ok, msg = fp.check_combined_dataset(path)
    assert not ok and msg.startswith("TSLA")

    parts["ABR"].to_parquet(path, index=False)  # an asset missing
    ok, _ = fp.check_combined_dataset(path)
    assert not ok
