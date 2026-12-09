# AdaBoost top-decile classification (March–June)

Matthew's original classifier is the notebook
[`IEOR 4525 Classification SubTask, V8.ipynb`](IEOR%204525%20Classification%20SubTask%2C%20V8.ipynb),
kept with its saved outputs. It builds training-fold 90th-percentile labels per asset and horizon, fits
depth-1 AdaBoost stumps on each expanding March–June fold, and reports PR-AUC, recall, accuracy and Brier
calibration by asset, horizon, fold and volatility regime, plus pooled metrics. It reads
`features/feature_dataset_all.parquet` (the rebuilt `dataset-v4` file, see `docs/REPRODUCING.md`) relative
to the folder it is run from. V8 is the last of Matthew's versions; earlier ones are not kept.

`run_adaboost.py` is the standalone Python implementation of that V8 classifier (`a4fc466`). It preserves the V8 row filtering, training-fold 90th-percentile labels, depth-1 AdaBoost stumps, seed, and slice metrics while adding:

- a byte-for-byte official **dataset-v4** guard;
- an explicit January–June filter before any labels/folds are built;
- one validation fold per process and `--n-jobs` asset-level threads;
- canonical `timestamp, asset, month, H, p` parquet output and provenance JSON.

AdaBoost has no model-level `n_jobs`; the runner's `--n-jobs` controls independent asset fits through `concurrent.futures.ThreadPoolExecutor`. Threads share the loaded panel instead of copying it per process.

## Pinned input

- Release: `dataset-v4`
- File: `feature_dataset_all.parquet`
- Bytes: `499689618`
- SHA-256: `6614b62020703c81fd4dfd2933a1270a12866a38405398527fa072cea9b68b0e`
- Shape: 873,103 rows × 184 columns

July and August are removed before labels or folds are constructed. No July model or score is produced.

## Four-fold run

Run from the repository root. The example below uses one output root; each fold was run as a separate job with its own output folder.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python classification/run_adaboost.py --dataset /path/to/feature_dataset_all.parquet \
  --train-end 2 --validate 3 --n-jobs 4 --output-dir results/m3
python classification/run_adaboost.py --dataset /path/to/feature_dataset_all.parquet \
  --train-end 3 --validate 4 --n-jobs 4 --output-dir results/m4
python classification/run_adaboost.py --dataset /path/to/feature_dataset_all.parquet \
  --train-end 4 --validate 5 --n-jobs 4 --output-dir results/m5
python classification/run_adaboost.py --dataset /path/to/feature_dataset_all.parquet \
  --train-end 5 --validate 6 --n-jobs 4 --output-dir results/m6
```

Use `--preflight-only` to verify the data hash/schema without loading the panel or fitting models. `--assets` and `--horizons` are available for small smoke checks.

Each fold writes:

- `adaboost_results_m{month}.csv`: V8 train/slice validation metrics;
- `adaboost_pooled_results_m{month}.parquet`: canonical probabilities;
- `adaboost_provenance_m{month}.json`: data/model/row/version provenance and pooled metrics.

The canonical scorer then labels and compares all models on identical matched rows:

```bash
python -m tuning.score_adaboost \
  --adaboost /path/to/adaboost_mar_jun.parquet \
  --dataset /path/to/feature_dataset_all.parquet \
  --forecasts /path/to/linear-v1 /path/to/models-v1 /path/to/models-v2 \
  --out-dir tuning/results
```

V8's global `dropna()` is intentionally preserved. The scorer reports `coverage_frac` and, when forecasts are supplied, evaluates every comparison model on the same AdaBoost-available rows.
