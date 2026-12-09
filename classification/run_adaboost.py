"""Standalone, asset-threaded March–June runner for Matthew's V8 AdaBoost.

Model/preprocessing logic mirrors IEOR 4525 Classification SubTask, V8.ipynb
at commit a4fc466. No notebook is read or executed. July/August are removed
before labels or folds are constructed, and official dataset-v4 is required.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings

EXPECTED_DATASET_SHA256 = "6614b62020703c81fd4dfd2933a1270a12866a38405398527fa072cea9b68b0e"
EXPECTED_DATASET_BYTES = 499_689_618
EXPECTED_ROWS = 873_103
EXPECTED_COLUMNS = 184
V8_COMMIT = "a4fc4661e91e0067e14a608c58295bcd3171294596538ae26b198794a729e69b"
RESULT_COLUMNS = [
    "Asset", "Horizon", "Training End Month", "Validation Month",
    "Train Accuracy", "Train AUC", "Train Recall For High Vol", "Train Calibration MSE",
    "Validation Feature", "Validation Type", "Validation Type Accuracy", "Validation Type AUC",
    "Validation Type Recall", "Validation Type Calibration MSE",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def run_asset_horizon(a, h, train_end, validate_month, asset_features, asset_labels):
    """Run one independent asset/horizon/fold, returning metric rows and pooled rows."""
    import numpy as np
    import pandas as pd
    import sklearn

    horizon_dict = {5: "rv_h5", 15: "rv_h15", 30: "rv_h30"}
    rv = horizon_dict[h]
    train_features = asset_features[a]["Train"][train_end].drop(["timestamp", "asset", "Month"], axis=1)
    train_labels_frame = asset_labels[a]["Train"][train_end]
    historical_quant_90 = train_labels_frame[rv].quantile(0.90)
    train_labels = train_labels_frame[rv] >= historical_quant_90

    validate_features_main = asset_features[a]["Validate"][validate_month].iloc[h:].copy()
    validate_pool = validate_features_main.copy()
    validate_features_main = validate_features_main.drop(["timestamp", "asset", "Month"], axis=1)
    validate_labels_frame = asset_labels[a]["Validate"][validate_month].iloc[h:].copy()
    validate_labels_main = validate_labels_frame[rv] >= historical_quant_90

    if train_labels.shape[0] == 0 or validate_labels_main.shape[0] == 0:
        return [], None

    model = sklearn.ensemble.AdaBoostClassifier(
        n_estimators=50,
        learning_rate=0.05,
        random_state=42,
        estimator=sklearn.tree.DecisionTreeClassifier(max_depth=1),
    )
    x_train = train_features.drop("Vol Flag", axis=1)
    model.fit(x_train, train_labels)
    train_p = model.predict_proba(x_train)[:, 1]
    train_accuracy = model.score(x_train, train_labels)
    train_auc = sklearn.metrics.average_precision_score(train_labels, train_p)
    high = train_features["Vol Flag"] == 1
    train_recall_high_vol = sklearn.metrics.recall_score(
        train_labels[high], model.predict(train_features[high].drop("Vol Flag", axis=1)), zero_division=0
    )
    train_calibration = sklearn.metrics.brier_score_loss(train_labels, train_p)

    rows = []
    validation_types = {"High": True, "Low": False, "Afternoon": True, "Morning": False}
    columns = ["Vol Flag", "Vol Flag", "Day-Part", "Day-Part"]
    for v_type, column in zip(validation_types, columns):
        mask = validate_features_main[column] == validation_types[v_type]
        validate_labels = validate_labels_main[mask]
        validate_features = validate_features_main[mask]
        if validate_labels.shape[0] == 0:
            continue
        x_val = validate_features.drop("Vol Flag", axis=1)
        val_p = model.predict_proba(x_val)[:, 1]
        validation_accuracy = model.score(x_val, validate_labels)
        validation_auc = sklearn.metrics.average_precision_score(validate_labels, val_p)
        validation_recall = sklearn.metrics.recall_score(validate_labels, model.predict(x_val), zero_division=0)
        validation_calibration = sklearn.metrics.brier_score_loss(validate_labels, val_p)
        rows.append([
            a, h, train_end, validate_month, train_accuracy, train_auc,
            train_recall_high_vol, train_calibration, column, v_type,
            validation_accuracy, validation_auc, validation_recall, validation_calibration,
        ])

    x_pool = validate_pool.drop(["timestamp", "asset", "Month", "Vol Flag"], axis=1)
    validate_pool["H"] = h
    validate_pool["Prediction"] = model.predict(x_pool)
    validate_pool["Probability"] = model.predict_proba(x_pool)[:, 1]
    validate_pool["Label"] = validate_labels_main
    part = validate_pool[["timestamp", "asset", "Month", "H", "Label", "Prediction", "Probability"]].copy()
    return rows, part


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--train-end", type=int, required=True)
    ap.add_argument("--validate", type=int, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=4, help="joblib asset threads per fold process (1–4)")
    ap.add_argument("--assets", nargs="+", help="Optional smoke-test asset subset")
    ap.add_argument("--horizons", type=int, nargs="+", default=[5, 15, 30])
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--accept-rebuilt", action="store_true",
                    help="accept a locally rebuilt dataset-v4 (scripts/rebuild_data.py) whose content matches the published fingerprints (docs/data_fingerprints.json) although its bytes differ")
    args = ap.parse_args()
    if (args.train_end, args.validate) not in {(2, 3), (3, 4), (4, 5), (5, 6)}:
        raise SystemExit("Fold must be 2→3, 3→4, 4→5, or 5→6; March–June only")
    if args.n_jobs not in {1, 2, 3, 4}:
        raise SystemExit("--n-jobs must be between 1 and 4")
    if not set(args.horizons) <= {5, 15, 30}:
        raise SystemExit("--horizons must be a subset of 5 15 30")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if int(os.environ.get(name, "1")) > 4:
            raise SystemExit(f"{name} must be <= 4")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset_bytes = args.dataset.stat().st_size
    dataset_sha256 = sha256_file(args.dataset)
    content_check = None
    if dataset_bytes != EXPECTED_DATASET_BYTES or dataset_sha256 != EXPECTED_DATASET_SHA256:
        if not args.accept_rebuilt:
            raise SystemExit(f"Not official dataset-v4: {dataset_bytes} bytes, sha256 {dataset_sha256} "
                             "(for a locally rebuilt copy, add --accept-rebuilt)")
        from intraday_vol.data.fingerprint import check_combined_dataset
        ok, content_check = check_combined_dataset(args.dataset)
        if not ok:
            raise SystemExit(f"Rebuilt dataset does not match the published dataset-v4: {content_check}")
        print(f"accepted rebuilt dataset: {content_check}", flush=True)
    if args.preflight_only:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(args.dataset)
        if (pf.metadata.num_rows, len(pf.schema_arrow.names)) != (EXPECTED_ROWS, EXPECTED_COLUMNS):
            raise SystemExit("Dataset-v4 metadata mismatch")
        required = {"timestamp", "asset", "rv_60m", "log_mid_rv_30m", "log_rv_5d_mean",
                    "rv_h5", "rv_h15", "rv_h30", "target_h5", "target_h15", "target_h30",
                    "target_valid_h5", "target_valid_h15", "target_valid_h30"}
        missing = sorted(required - set(pf.schema_arrow.names))
        if missing:
            raise SystemExit(f"Missing V8 columns: {missing}")
        print(json.dumps({"status": "preflight_ok", "dataset_sha256": dataset_sha256,
                          "dataset_bytes": dataset_bytes, "dataset_rows": pf.metadata.num_rows,
                          "dataset_columns": len(pf.schema_arrow.names), "v8_commit": V8_COMMIT,
                          "train_end": args.train_end, "validation_month": args.validate,
                          "n_jobs": args.n_jobs, "lockbox_touched": False}))
        return

    started = time.monotonic()
    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.exceptions import UndefinedMetricWarning
    from intraday_vol.api import read_parquet_robust

    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    dataset = read_parquet_robust(args.dataset)
    if dataset.shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
        raise SystemExit(f"Unexpected dataset-v4 shape: {dataset.shape}")
    dataset["timestamp"] = pd.to_datetime(dataset["timestamp"], unit="min", yearfirst=True)
    dataset = dataset[dataset["timestamp"].dt.month <= 6].copy()
    if set(dataset["timestamp"].dt.month.unique()) != {1, 2, 3, 4, 5, 6}:
        raise SystemExit("Unexpected months after the January–June guard")

    # V8 Cell 6: common row filtering and fold-local thresholds/slicing flags.
    dataset = dataset[dataset[["target_valid_h5", "target_valid_h15", "target_valid_h30"]].all(axis=1)]
    dataset = dataset.drop(["target_valid_h5", "target_valid_h15", "target_valid_h30"], axis=1)
    dataset["Month"] = dataset["timestamp"].dt.month
    dataset.insert(1, "Month", dataset.pop("Month"))
    dataset = dataset.dropna().copy()
    labels = dataset[["timestamp", "Month", "asset", "rv_h5", "rv_h15", "rv_h30"]]
    features = dataset.drop(["rv_h5", "target_h5", "rv_h15", "target_h15", "rv_h30", "target_h30"], axis=1)
    features["Day-Part"] = features["timestamp"].dt.hour >= 13

    all_assets = list(dataset["asset"].unique())
    assets = args.assets or all_assets
    unknown = sorted(set(assets) - set(all_assets))
    if unknown:
        raise SystemExit(f"Unknown assets after V8 row filtering: {unknown}")
    asset_features = {a: {"Train": {}, "Validate": {}} for a in assets}
    asset_labels = {a: {"Train": {}, "Validate": {}} for a in assets}
    for a in assets:
        data_labels = labels[labels["asset"] == a]
        data_features = features[features["asset"] == a]
        train_features = data_features[data_features["Month"] <= args.train_end].copy()
        quant_90 = train_features["rv_60m"].quantile(0.90)
        train_features["Vol Flag"] = train_features["rv_60m"] >= quant_90
        train_labels = data_labels[data_labels["Month"] <= args.train_end]
        validate_features = data_features[data_features["Month"] == args.validate].copy()
        validate_features["Vol Flag"] = validate_features["rv_60m"] >= quant_90
        validate_labels = data_labels[data_labels["Month"] == args.validate]
        asset_features[a]["Train"][args.train_end] = train_features
        asset_features[a]["Validate"][args.validate] = validate_features
        asset_labels[a]["Train"][args.train_end] = train_labels
        asset_labels[a]["Validate"][args.validate] = validate_labels

    del dataset, labels, features
    gc.collect()
    result_rows = []
    pooled_parts = []
    for h in args.horizons:
        # AdaBoost has no n_jobs parameter; the runner's --n-jobs controls asset threads.
        # Standard-library threads avoid joblib's multiprocessing /dev/shm probe in sandboxes.
        with ThreadPoolExecutor(max_workers=args.n_jobs) as pool:
            outputs = list(pool.map(
                lambda a: run_asset_horizon(a, h, args.train_end, args.validate, asset_features, asset_labels),
                assets,
            ))
        for a, (rows, part) in zip(assets, outputs):
            result_rows.extend(rows)
            if part is not None:
                pooled_parts.append(part)
            print(f"completed H={h} asset={a} validation=2021-{args.validate:02d}", flush=True)
        gc.collect()

    results = pd.DataFrame(result_rows, columns=RESULT_COLUMNS)
    if not pooled_parts:
        raise SystemExit("No valid predictions were produced")
    pooled_obs = pd.concat(pooled_parts, ignore_index=True)
    pooled_output = pooled_obs.rename(columns={"Probability": "p"}).copy()
    pooled_output["month"] = pd.to_datetime(pooled_output["timestamp"]).dt.strftime("%Y-%m")
    pooled_output = pooled_output[["timestamp", "asset", "month", "H", "p"]]
    expected_month = f"2021-{args.validate:02d}"
    if set(pooled_output["month"]) != {expected_month}:
        raise SystemExit("Pooled output contains an unexpected month or lockbox rows")
    if set(pooled_output["H"].unique()) != set(args.horizons):
        raise SystemExit("Pooled output horizons do not match the request")
    if pooled_output[["timestamp", "asset", "H"]].duplicated().any():
        raise SystemExit("Duplicate (timestamp, asset, H) output keys")
    if not pooled_output["p"].between(0, 1).all() or not np.isfinite(pooled_output["p"]).all():
        raise SystemExit("Invalid probabilities")

    results_path = args.output_dir / f"adaboost_results_m{args.validate}.csv"
    pooled_path = args.output_dir / f"adaboost_pooled_results_m{args.validate}.parquet"
    results.to_csv(results_path, index=False)
    pooled_output.to_parquet(pooled_path, index=False)

    pooled_metrics = {}
    for h, g in pooled_obs.groupby("H"):
        pooled_metrics[str(h)] = {
            "n": int(len(g)),
            "pr_auc": float(sklearn.metrics.average_precision_score(g["Label"], g["Probability"])),
            "recall": float(sklearn.metrics.recall_score(g["Label"], g["Prediction"], zero_division=0)),
            "precision": float(sklearn.metrics.precision_score(g["Label"], g["Prediction"], zero_division=0)),
            "brier": float(sklearn.metrics.brier_score_loss(g["Label"], g["Probability"])),
        }
    provenance = {
        "v8_commit": V8_COMMIT,
        "runner": Path(__file__).name,
        "runner_sha256": sha256_file(Path(__file__)),
        "dataset": {"release": "dataset-v4", "bytes": dataset_bytes, "sha256": dataset_sha256,
                    "content_check": content_check,
                    "rows": EXPECTED_ROWS, "columns": EXPECTED_COLUMNS, "lockbox_touched": False},
        "train_end_month": args.train_end,
        "validation_month": expected_month,
        "horizons": args.horizons,
        "requested_assets": assets,
        "assets_in_pooled_output": int(pooled_output["asset"].nunique()),
        "asset_threads": args.n_jobs,
        "parallel_backend": "concurrent.futures.ThreadPoolExecutor",
        "model": {"type": "AdaBoostClassifier", "base_estimator": "DecisionTreeClassifier(max_depth=1)",
                  "n_estimators": 50, "learning_rate": 0.05, "random_state": 42},
        "results_rows": int(len(results)),
        "pooled_rows": int(len(pooled_output)),
        "pooled_metrics": pooled_metrics,
        "versions": {"python": sys.version, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "elapsed_seconds": time.monotonic() - started,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    provenance_path = args.output_dir / f"adaboost_provenance_m{args.validate}.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"status": "completed", "results": str(results_path), "predictions": str(pooled_path),
                      "provenance": str(provenance_path), "pooled_rows": len(pooled_output),
                      "pooled_metrics": pooled_metrics, "elapsed_seconds": provenance["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
