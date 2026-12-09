# Intraday volatility with XGBoost

The experiment forecasts log realized volatility 5, 15, and 30 minutes ahead. At each horizon, we compared 18 configurations across four expanding validation folds and ranked them by combined March–June RMSE.

## March–June validation results (dataset-v3)

The saved scores and A/B tables come from the frozen `dataset-v3` run. All three validation winners pool the tickers, include quotes, and use both raw predictors and per-ticker z-scores. The 5-minute winner also uses one-hot ticker IDs. Performance on `dataset-v4` has yet to be measured.

| Horizon | Ticker IDs | Validation RMSE |
|---|---|---:|
| 5 min | On | 0.828384 |
| 15 min | Off | 0.390005 |
| 30 min | Off | 0.266258 |

For each horizon, we selected the lowest RMSE among the 18 XGBoost configurations on the stacked March–June out-of-fold predictions. The winners CSV records the configuration, gap, matched row count, all five metrics, and historical baseline RMSE at the precision of the saved scores. [Validation winners](results/validation_winners.csv) · [5-minute scores](results/per_ticker_comparison_h5.csv) · [15-minute scores](results/per_ticker_comparison_h15.csv) · [30-minute scores](results/per_ticker_comparison_h30.csv)

### April COIN exclusion and training gaps

COIN first appears on April 14, 2021. The April fold trains through March, so it has no COIN rows from which to fit a per-ticker model. We excluded COIN from April scoring for every pooled and per-ticker configuration and the historical baseline so they all used the same ticker-minutes. COIN enters validation in May, once April is part of training, and remains eligible in June. [Dataset coverage](../docs/dataset.md)

| Horizon | Training gap | April COIN rows with a valid target | Of those, rows with a finite historical baseline | XGBoost matched rows, March–June | PR #23 all-17 rows, March–June |
|---|---:|---:|---:|---:|---:|
| 5 min | 5 min | 4,783 | 4,718 | 537,972 | 542,690 |
| 15 min | 15 min | 4,653 | 4,458 | 509,732 | 514,190 |
| 30 min | 30 min | 4,458 | 4,068 | 467,372 | 471,440 |

The training cutoff is the first validation timestamp minus the forecast horizon. Only timestamps strictly earlier than that cutoff enter training, so their forward targets end before validation begins. On these four monthly folds, the overnight and weekend breaks were long enough that PR #23’s fixed 30-minute gap produced the same masks on each horizon’s eligible v3 rows. The difference in scored rows comes from April COIN ticker-minutes with both a valid target and a finite historical baseline. For a head-to-head metric comparison, score both forecasts on the same ticker-minutes. [Fold definitions](validation.py) · [PR #23 all-17 row counts](../regression/lasso/results/overall.csv)

## Pipeline

| Module | Responsibility |
|---|---|
| `inputs.py` | Load a frozen release through the team API, filter on the horizon's target-valid flag and observed target, and select release-specific predictors. |
| `validation.py` | Call the shared monthly splitter for March through June 2021 with a 5-, 15-, or 30-minute gap matching the target. |
| `representations.py` | Produce raw, per-ticker normalized, and combined feature sets. Fit ticker means, standard deviations, and ID vocabularies on each fold's training rows. |
| `training.py`, `model_cache.py` | Fit and predict with `XGBRegressor`. Cache fits by their parameters, input data, schema, software versions, and experiment settings under `models/`. |
| `per_ticker.py`, `main.py` | Compare pooled models with IDs off or on against separate per-ticker fits. Stack the per-ticker predictions into one forecast. |
| `evaluation.py` | Align forecasts, targets, and the same-horizon historical log-volatility baseline before calculating the five metrics. |
| `final_holdout.py` | Refit the locked validation winner, apply its training transformations to July, and save the final estimator, matched predictions, and metrics. |
| `graphic_tables.py`, `table_comparisons.py`, `table_renderer.py` | Build the controlled-comparison and holdout graphics from saved scores. |

## Running the experiments

The default release is `dataset-v4`. The team API loads per-ticker Parquets from `~/.cache/intraday_vol/` (or `INTRADAY_VOL_DATA`) and downloads missing files. For a local combined Parquet, pass its path and release to `load_panel(path, release=...)`. Both routes use the team's timezone-safe Parquet reader. [Dataset setup and private-release access](../intraday_vol/api.py)

V4 uses the 123 ordered predictors in `intraday_vol.api.CANDIDATE_FEATURE_COLUMNS`. The without-quotes model uses 94. Adding quotes supplies 29 predictors, including transformed spreads, midpoint volatility, and trade-to-midpoint noise ratios. Both settings retain trade-derived Amihud and multi-day volatility features. The raw trailing `rv_{H}m` supplies the historical baseline separately from the v4 predictors. In the representation comparison, “raw” means the release's predictor values before per-ticker normalization.

From the repository root, install the dependencies and check the input pipeline without fitting any models.

```sh
python -m pip install -r xgb_baseline/requirements.txt
python -m unittest xgb_baseline.test_inputs -v
```

When ready to train, run validation from the repository root. Each command runs all configurations for one horizon. Running `xgb_baseline/main.py` directly in PyCharm defaults to 15 minutes on v4.

```sh
python -m xgb_baseline.main --horizon 5
python -m xgb_baseline.main --horizon 15
python -m xgb_baseline.main --horizon 30
```

V4 validation writes to `xgb_baseline/results/dataset-v4/`. To reproduce the legacy experiment with its original 75 or 98 predictors and column order, add `--release dataset-v3`; it writes to `xgb_baseline/results/`. To regenerate a graphic from the committed v3 scores without training, run `python -m xgb_baseline.graphic_tables --horizon 15`. Use `--release dataset-v4` to plot future v4 validation scores.

## Tuning handoff

- Start from `training.MODEL_PARAMS`. The reference runs use 250 trees, depth 3, learning rate 0.05, minimum child weight 20, full row and column sampling, and the CPU histogram method with the squared-error objective.
- To tune the selected pooled model efficiently, reuse the pooled path in `main.py` for the horizon's winning feature and ID settings. Keep the fold boundaries, fold-local normalization, and matched validation rows fixed across parameter candidates.
- Rank parameter candidates by RMSE across the concatenated March–June predictions. Keep the untuned baseline CSVs in this PR as a reference. The validation runner writes to the same horizon-specific result paths on subsequent runs, so archive candidate scores separately.

## July evaluation after tuning

July 2021 is the project's sole holdout month with all 17 assets. We already evaluated the untuned models on July while testing the evaluation and reporting code. Those preliminary outputs have been removed from the PR. Use March–June alone for feature selection and tuning, and disclose the earlier July evaluation when reporting the tuned results. [Dataset coverage](../docs/dataset.md)

After tuning, freeze the release, features, ticker-ID setting, and hyperparameters for each horizon. The runner defaults to v4 and starts with the pooled strategy, representation and ticker-ID settings from the v3 winners above. Check these settings and predictors against the final validation selection. Record the frozen hyperparameters in `training.MODEL_PARAMS` and `final_holdout.LOCKED_PARAMS`. The runner checks that they match before loading the panel.

From the repository root, run the following once the settings are frozen. If the horizons use different hyperparameters, run the first command separately for each horizon with its own frozen settings. Generate the graphic after all three runs finish.

```sh
python -m xgb_baseline.final_holdout --horizon 5 15 30
python -m xgb_baseline.graphic_tables --holdout
```

The runner refits on eligible pre-July rows with a gap equal to the forecast horizon and compares each model with its historical baseline on identical July ticker-minutes. It writes local predictions and a score CSV with the matched row count, MAE, RMSE, out-of-sample R², QLIKE, and Spearman correlation. The second command combines the three score files into one graphic. Git ignores these generated July files under `xgb_baseline/results/`.
