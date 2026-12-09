"""Tests for the feature-screening script's parquet loader.

The loader exists to survive a tz-aware timestamp conversion defect on
pandas 3 + pyarrow 24, where ``to_pandas()`` raises ``AttributeError``
("'NoneType' object has no attribute 'timezone'"). These tests force that
failure and check that the fallback still returns the right instants.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_feature_screening.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_feature_screening", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_table_to_pandas_falls_back_on_attribute_error(monkeypatch):
    """The pandas 3 + pyarrow 24 AttributeError must trigger the fallback."""
    module = _load_script()
    idx = pd.date_range(
        "2021-01-04 09:30", periods=5, freq="min", tz="America/New_York"
    )
    table = pa.table({"timestamp": pa.array(idx), "x": np.arange(5.0)})

    def boom(_table):
        raise AttributeError("'NoneType' object has no attribute 'timezone'")

    monkeypatch.setattr(module, "_convert_first", boom)
    frame = module._table_to_pandas(table)

    assert str(frame["timestamp"].dt.tz) == "America/New_York"
    assert frame["timestamp"].tolist() == idx.tolist()
    assert frame["x"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_table_to_pandas_still_handles_plain_tables():
    """The normal path returns the same instants without the fallback."""
    module = _load_script()
    idx = pd.date_range(
        "2021-01-04 09:30", periods=3, freq="min", tz="America/New_York"
    )
    table = pa.table({"timestamp": pa.array(idx)})
    frame = module._table_to_pandas(table)
    assert frame["timestamp"].tolist() == idx.tolist()
