"""Lightweight tests for the standalone V8 AdaBoost runner (no release data required)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from classification.run_adaboost import run_asset_horizon


def _synthetic_fold(asset: str = "TEST"):
    n_train, n_val = 120, 30
    x_train = np.linspace(-2.0, 2.0, n_train)
    rv_train = 0.2 + 0.1 * np.sin(np.arange(n_train) / 7.0) + 0.05 * x_train
    train_features = pd.DataFrame({
        "timestamp": pd.date_range("2021-01-01 09:30", periods=n_train, freq="min", tz="America/New_York"),
        "asset": asset,
        "Month": [1] * 60 + [2] * 60,
        "rv_60m": rv_train,
        "Vol Flag": rv_train >= np.quantile(rv_train, 0.9),
        "Day-Part": np.arange(n_train) % 2 == 0,
        "x": x_train,
    })
    train_labels = pd.DataFrame({
        "timestamp": train_features["timestamp"],
        "Month": train_features["Month"],
        "asset": asset,
        "rv_h5": 0.3 + 0.15 * x_train + 0.05 * np.cos(np.arange(n_train) / 5.0),
        "rv_h15": 0.4 + 0.10 * x_train,
        "rv_h30": 0.5 + 0.08 * x_train,
    })
    x_val = np.linspace(-1.8, 1.9, n_val)
    val_features = pd.DataFrame({
        "timestamp": pd.date_range("2021-03-01 09:30", periods=n_val, freq="min", tz="America/New_York"),
        "asset": asset,
        "Month": 3,
        "rv_60m": 0.25 + 0.05 * x_val,
        "Vol Flag": (0.25 + 0.05 * x_val) >= np.quantile(rv_train, 0.9),
        "Day-Part": np.arange(n_val) % 2 == 1,
        "x": x_val,
    })
    val_labels = pd.DataFrame({
        "timestamp": val_features["timestamp"],
        "Month": 3,
        "asset": asset,
        "rv_h5": 0.3 + 0.15 * x_val + 0.03 * np.sin(np.arange(n_val)),
        "rv_h15": 0.4 + 0.10 * x_val,
        "rv_h30": 0.5 + 0.08 * x_val,
    })
    asset_features = {asset: {"Train": {2: train_features}, "Validate": {3: val_features}}}
    asset_labels = {asset: {"Train": {2: train_labels}, "Validate": {3: val_labels}}}
    return asset_features, asset_labels, val_features


def test_asset_horizon_matches_v8_schema_and_does_not_mutate_fold():
    asset_features, asset_labels, original_val = _synthetic_fold()
    rows, pooled = run_asset_horizon("TEST", 5, 2, 3, asset_features, asset_labels)

    assert len(rows) == 4  # High/Low Vol Flag and Morning/Afternoon slices
    assert pooled is not None and len(pooled) == 25  # V8's iloc[h:] on H=5
    assert list(pooled.columns) == ["timestamp", "asset", "Month", "H", "Label", "Prediction", "Probability"]
    assert pooled["H"].eq(5).all()
    assert pooled["Month"].eq(3).all()
    assert pooled["Probability"].between(0, 1).all()
    assert not {"H", "Prediction", "Probability", "Label"}.intersection(original_val.columns)

    canonical = pooled.rename(columns={"Probability": "p"}).copy()
    canonical["month"] = pd.to_datetime(canonical["timestamp"]).dt.strftime("%Y-%m")
    canonical = canonical[["timestamp", "asset", "month", "H", "p"]]
    assert set(canonical["month"]) == {"2021-03"}
    assert not canonical[["timestamp", "asset", "H"]].duplicated().any()


def test_runner_refuses_non_v4_dataset_before_reading_or_fitting(tmp_path):
    wrong = tmp_path / "wrong.parquet"
    pd.DataFrame({"timestamp": [pd.Timestamp("2021-01-01")], "asset": ["TEST"]}).to_parquet(wrong)
    output = tmp_path / "out"
    cmd = [
        sys.executable,
        str(Path(__file__).parents[1] / "classification" / "run_adaboost.py"),
        "--dataset", str(wrong),
        "--train-end", "2",
        "--validate", "3",
        "--output-dir", str(output),
        "--n-jobs", "4",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "Not official dataset-v4" in result.stderr
    assert not list(output.glob("*.parquet"))
