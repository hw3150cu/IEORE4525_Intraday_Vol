# Ridge, Lasso and the regression model choice: protocol

Written on 6 Dec 2026, after the OLS results (`OLS/PROTOCOL.md`) and before any Ridge or Lasso model was fitted. Choices changed after seeing results are logged under "Deviations".

## Why this follows from the OLS

The OLS protocol selected 4 of 8 feature groups. The pre-declared all-groups OLS scored about 0.01 higher in R², because groups that each add a little were rejected by the 0.002 threshold. Shrinkage is the principled way to use every group without hand-picking: Ridge shrinks all coefficients smoothly, and Lasso sets some exactly to zero. The penalty strength is the one tuning choice, and it is chosen by walk-forward validation exactly as the OLS feature set was.

## 1. Inherited unchanged from the OLS protocol

The rows, folds, preprocessing and metrics are identical to `OLS/PROTOCOL.md` sections 1–3: the same scored rows as the baseline; expanding monthly walk-forward with a 30-minute embargo; selection months March–June 2021; February only as an inner month for the nested check; July not loaded. The design matrix is the same `prepare_fold` output, with every statistic fitted on training rows only, now using **all 8 groups plus the anchor**, including the missing-value indicators (96 columns). Features are standardized with training standard deviations, which the penalties require.

## 2. Estimators

With Z the standardized training design and ỹ the target demeaned by asset, using Q = Z'Z/n and c = Z'ỹ/n:

- **Ridge**: minimise (1/2n)‖ỹ − Zβ‖² + (λ/2)‖β‖²; closed form β = (Q + λI)⁻¹c.
- **Lasso**: minimise (1/2n)‖ỹ − Zβ‖² + λ‖β‖₁; cyclic coordinate descent on (Q, c), warm-started down the λ grid, stopping when the largest coefficient change is below 1e-8 (at most 20,000 sweeps).
- Every coefficient is penalised, including the anchor. There is no intercept: the target and features are demeaned by asset.
- Penalty grids are fixed in absolute units so that one λ means the same thing in every month:
  - Ridge: λ ∈ {0} ∪ 10^[−5, 3], 33 log-spaced points.
  - Lasso: λ ∈ {0} ∪ 10^[−6, 0], 37 log-spaced points.
  - λ = 0 is the all-groups OLS, kept as the reference point.

## 3. Choosing λ

- Per horizon H, λ* minimises the validation sum of squared errors on liquid assets, pooled over March–June. Each horizon gets its own λ because the noise level differs by horizon.
- If λ* falls on the edge of the grid, the grid is extended by 8 points in that direction, and the extension is logged as a deviation.
- Nested honest estimate: for each month k from March to June, λ is chosen on the months before k (from February) and scored on k. The nested score is the number quoted.
- Also reported, but not used: the one-standard-error choice (the largest λ whose pooled MSE is within one standard error of the minimum, with the standard error taken across the four months).

## 4. Choosing among OLS, Lasso and Ridge

- Candidates: the protocol OLS (4 selected groups), Lasso(λ*) and Ridge(λ*).
- Score: the nested R² against the baseline on liquid assets, averaged over H = 5, 15, 30. For the OLS this is the nested result already in `OLS/results/nested_selection.csv`.
- Simplicity order: OLS, then Lasso, then Ridge. A model further down the order replaces the current choice only if:
  - its score is higher by at least 0.002, and
  - its per-month score (averaged over H) is higher in at least 3 of the 4 months.
- A Diebold–Mariano test on daily averaged squared-error differentials (Newey–West, 5 lags) between the chosen model and each alternative is reported, not used.
- July 2021 is scored once, with the chosen model refitted on January–June, and only after the choice above is recorded. Nothing is changed after July is seen.

## 5. Reported alongside

- Validation R² against λ, by horizon and month.
- Coefficients at λ* in every fold. For the Lasso, how often each feature is selected across folds and the order in which groups enter along the path.
- Metrics against the baseline: RMSE, R², median and mean QLIKE, Spearman, Mincer–Zarnowitz slope and bias, for liquid and all assets.
- Bias by time of day, to check whether the close bias seen in the OLS shrinks.
- Penalised estimators have no standard t-statistics, so no p-values are reported for Ridge or Lasso.
- Every (λ, month, horizon) evaluation is logged to `results/experiment_log.csv` in each model's folder.

## Deviations

None. No λ* fell on a grid edge, so no grid was extended.

## Notes

- Lasso coordinate descent hit the sweep limit in 56 of 570 fits, all at λ ≤ 4.6e-5. At the chosen H = 30 λ (4.6e-5), the forecasts match a fully converged sklearn fit to 6e-6 in every fold.

## Decision record (6 Dec 2026, before July was opened)

Chosen model: **Lasso**, with λ = 3.2e-3 / 1.5e-4 / 4.6e-5 for H = 5 / 15 / 30.

| model | nested R², H = 5 / 15 / 30 | score |
|---|---|---|
| OLS (selected groups) | 0.4386 / 0.3726 / 0.3780 | 0.3964 |
| Lasso | 0.4413 / 0.3831 / 0.3951 | 0.4065 |
| Ridge | 0.4386 / 0.3859 / 0.3931 | 0.4059 |

Lasso beat OLS by 0.0101, better in 4 of 4 months. Ridge was 0.0006 below Lasso, better in 0 of 4 months, so it did not replace it.

## Post-hoc stability check (does not change the decision)

`lasso/lasso_stability.ipynb`: 200 day-block bootstrap refits of the June fold at λ*.
- Which member of a correlated pair the Lasso keeps is close to arbitrary: 38 / 23 / 8 of 73 features at H = 5 / 15 / 30 are kept in between 10% and 90% of resamples.
- Individual signs are unreliable for about a third of features, for Ridge as well.
- Forecasts are stable (R² sd 0.001–0.003; correlation with the full-sample forecast at least 0.998 in all 200 resamples), and every group stays active.
- Consequence: the Lasso is reported as a forecaster and interpreted at the group level; its individual feature list is not presented as a finding.

## Pre-registered July test (written before July was loaded)

Independent audit before opening July: the λ choices, nested scores and model choice were recomputed from the raw evaluation logs. All 24 nested fits were refitted from scratch with sklearn and matched the logged errors to within 1e-8 relative. Truncating the data at the end of March gave identical forecasts, a placebo with shuffled targets showed no skill, and no July date appeared in any output. All checks passed.

Procedure, fixed now:
1. Load January–July 2021. August stays excluded.
2. One fold: train on every month before July, with the 30-minute embargo, and validate on July (`monthly_walk_forward_splits(val_months=["2021-07"], test_month="2021-08")`). All preprocessing (winsor limits, asset means, missing-value indicators, scaling) is fitted on January–June.
3. Models, all frozen:
   - **Lasso (the chosen model)**, λ = 3.2e-3 / 1.5e-4 / 4.6e-5 for H = 5 / 15 / 30.
   - For context only: the baseline; the selected OLS (memory + market + return_shape + daily_lag); Ridge with λ = 1.8e-2 / 3.2e-4 / 3.2e-4.
4. Same rows rule (`target_valid_h{H}` and `rv_{H}m` present). Same metrics: R² vs baseline, RMSE, median and mean QLIKE, Spearman, Mincer–Zarnowitz slope, bias; liquid 15 and all 17; by asset; bias by time of day; Diebold–Mariano tests of Lasso vs baseline, OLS and Ridge.
5. July is scored once. The ranking of models on July does not change the choice, and nothing is refitted or retuned after July is seen. If a bug is found afterwards, the fix and both results are reported.

## July result (scored once, after the procedure above)

Lasso July R² vs baseline (liquid): 0.435 / 0.404 / 0.410 for H = 5 / 15 / 30, against validation (nested) 0.441 / 0.383 / 0.395. Lasso beat the selected OLS at every horizon (DM t = 5.4–7.6) and tied Ridge. Nothing was refitted or changed after July was seen. Details: `july_test/july_test.ipynb`.

## Post-hoc check: the team's interaction terms (written 6 Dec 2026, before the check was run)

After July was scored, the team added a shared interaction layer to main (`intraday_vol/modeling/interactions.py`, four terms). Our design has only one similar term (market log-RV × session progress). This check asks whether the four terms would have improved the Lasso. Because July has already been used, the check runs on March–June only, it is reported and not acted on, and July is not scored again.

Fixed before running:
1. Variants, each added to the unchanged 96-column design as a ninth group `interactions`:
   - **base**: no new terms. Must reproduce the logged Lasso and Ridge results exactly (a built-in check).
   - **A, canonical**: the four terms of `DEFAULT_INTERACTION_SPEC` exactly as the team defines them (`rv15m_x_sessionprog`, `abs_overnight_gap_x_first30`, centered `rv15m_x_xasset_logrv`, `volume_tod_ratio_x_spread_z`).
   - **B, log scale**: the same four ideas built from our log features, because our target and features are in logs: `lrv_15m` × session progress; |overnight gap| × first 30 minutes (identical to A); centered `lrv_15m` × centered `xasset_logrv_mean`; `l_volume_tod_ratio` × `spread_zscore_15m`.
2. Centers are fitted with the team's `fit_interactions` on each fold's training rows only. Everything else (winsorizing, missing-value indicators, within-asset demeaning, scaling) is our unchanged preprocessing.
3. Lasso is the primary model; Ridge is reported alongside. Same grids, same λ rule, same nested walk-forward.
4. Reported: nested R² by horizon and the score (average over H); months better than the base Lasso; Diebold–Mariano against the base Lasso; bias in the first and last 30 minutes; the interaction coefficients in the June fold.
5. Reading the result: a variant "would have passed" if it beats the base by at least 0.002 in score and is better in at least 3 of 4 months (the model-choice rule). Either way, the chosen model, the July result and the report's headline numbers stay as they are. No further variants are tried after seeing these results.

### Result (run once, as fixed above)

| model | variant | nested R², H = 5 / 15 / 30 | score | gain vs base | months better |
|---|---|---|---|---|---|
| Lasso | base | 0.4413 / 0.3831 / 0.3951 | 0.4065 | – | – |
| Lasso | A, canonical | 0.4403 / 0.3839 / 0.3948 | 0.4064 | −0.0001 | 2 of 4 |
| Lasso | B, log scale | 0.4414 / 0.3821 / 0.3949 | 0.4061 | −0.0004 | 2 of 4 |
| Ridge | A, canonical | 0.4380 / 0.3859 / 0.3936 | 0.4058 | −0.00002 | 2 of 4 |
| Ridge | B, log scale | 0.4386 / 0.3854 / 0.3933 | 0.4058 | −0.0001 | 2 of 4 |

Neither variant would have passed (+0.002 and 3 of 4 months), and Diebold–Mariano tests against the base Lasso give |t| ≤ 1.95. The base variant reproduced the logged results exactly. An independent audit (results recomputed from the logs; terms and training-only centers recomputed by hand) passed 23 of 23 checks. The chosen Lasso and its July result are unchanged. Details: `lasso/interactions_check.ipynb`.

## Post-hoc check: the team's 53 log/normalized features (written 6 Dec 2026, before the check was run)

The team added `intraday_vol/modeling/transforms.py` to main: 53 row-wise log and ratio features. Mapped against our 73 features on January–June rows: 32 are numerically identical to ours, 8 are exact linear combinations of ours (log volatility ratios, range-to-RV, RV relative to market, log spread), and 13 are new (log dollar value ×3, realized Amihud ×3, log trade size at 5 and 30 minutes, log |1-minute return|, log |overnight gap|, negative part of the 5/15/30-minute return). As with the interaction check, July has already been used, so this runs on March–June only and is reported, not acted on.

Fixed before running:
1. Variants, each added to the unchanged design as a ninth group `team_log`:
   - **base**: no new columns; must reproduce the logged Lasso and Ridge results exactly.
   - **A, all non-duplicate team columns**: the 21 that are not identical to one of ours (the 8 linear combinations and the 13 new ones).
   - **B, leverage only**: `neg_ret_{5,15,30}m`, the team's strongest new-signal claim from January–February.
2. The features are stateless, so they are built once; everything else (winsorizing, missing-value indicators, within-asset demeaning, scaling) is our unchanged preprocessing.
3. Lasso is primary, Ridge reported; same grids, λ rule and nested walk-forward. Reported: nested R² by horizon, score, months better than base, Diebold–Mariano against the base Lasso, and the June-fold coefficients of the new columns.
4. A variant "would have passed" at +0.002 in score and 3 of 4 months better. Even then the chosen model and its July result do not change, because no untouched test month is left; a pass is reported as a candidate for future work. No other variants are tried after seeing the results.

### Result (run once, as fixed above)

| model | variant | nested R², H = 5 / 15 / 30 | score | gain vs base | months better |
|---|---|---|---|---|---|
| Lasso | base | 0.4413 / 0.3831 / 0.3951 | 0.4065 | – | – |
| Lasso | A, all 21 non-identical | 0.4413 / 0.3841 / 0.3939 | 0.4065 | −0.00004 | 2 of 4 |
| Lasso | B, leverage only | 0.4413 / 0.3831 / 0.3958 | 0.4067 | +0.0002 | 3 of 4 |
| Ridge | A, all 21 non-identical | 0.4398 / 0.3822 / 0.3928 | 0.4049 | −0.0010 | 0 of 4 |
| Ridge | B, leverage only | 0.4374 / 0.3858 / 0.3934 | 0.4055 | −0.0004 | 1 of 4 |

Neither variant would have passed (+0.002 and 3 of 4 months). Diebold–Mariano against the base Lasso: |t| ≤ 1.82 for both Lasso variants. The base variant reproduced the logged results exactly; every nested λ of variant A converged; an independent audit passed 19 of 19 checks. The chosen Lasso and its July result are unchanged. Details: `lasso/log_features_check.ipynb`.

## Changes after the PR #23 review (7 Dec 2026)

None of these changes a forecast, a selection or the model choice; every rerun notebook reproduces its earlier CSVs exactly, apart from the new columns.

1. **MAE.** `forecast_metrics` now also returns the mean absolute error (assignment §7), so every `overall.csv` and `model_choice_summary.csv` gains an `mae` column. Validation MAE (nested, liquid, H = 5 / 15 / 30): Lasso 0.336 / 0.208 / 0.171, selected OLS 0.337 / 0.210 / 0.173, Ridge 0.336 / 0.208 / 0.171, baseline 0.450 / 0.269 / 0.226.
2. **July addendum, not a second July test.** `july_test/july_addendum.ipynb` rebuilds the frozen July forecasts with the same code, asserts that all 8 saved metrics reproduce for all 24 rows (largest difference 3.6e-15), and only then writes `july_metrics_with_mae.csv` and `july_dm_tests_small_sample.csv`. The original July files are untouched. Lasso July MAE: 0.343 / 0.209 / 0.170, against 0.463 / 0.273 / 0.226 for the baseline.
3. **Small-sample Diebold–Mariano p-values.** `diebold_mariano` also returns `p_value_t`, from Student's t with n − 1 degrees of freedom (Harvey, Leybourne and Newbold, 1997). It matters only for the 21-day July tests: Lasso vs Ridge at H = 5 moves from p = 0.060 to 0.075; every other conclusion is unchanged.
4. **Loader fallback.** `ols_lib.read_dataset` reads `build/dataset/feature_dataset_all.parquet` when it exists, and otherwise the pinned release `dataset-v3` through `intraday_vol.api.load_dataset`. On a clean export of main without `build/`, it returned a frame identical to the local one.
5. **Duplicate missing-value indicators** (review finding 5). Result of `lasso/duplicate_flags_check.py` on every fold (Feb–Jun, all horizons):
   - exact duplicate indicator columns: 29 / 19 / 3 at H = 5 / 15 / 30, summed over folds (0–9 per fold);
   - sweep-limit Lasso fits: 34 / 22 / 0 with them, 33 / 22 / 0 without, so they explain 1 of 56; every sweep-limit fit is at λ ≤ 4.6e-5, while the smallest nested-chosen λ is 1.5e-4;
   - sweeps needed (June, H = 5) with / without duplicates: 5,567 / 5,567 at λ = 1e-3, 3,164 / 3,098 at 1e-4, 47,709 / 36,748 at 4.6e-5, 76,867 / 80,345 at 1e-5. Slow convergence comes from near-collinear features at tiny λ, not from the duplicates;
   - Lasso at the nested-chosen λ: largest forecast change 9.6e-7;
   - all-groups OLS (λ = 0): forecasts move only on validation rows where two indicators that are identical in training differ (Apr H = 30: 210 such rows, and exactly 210 forecasts move). R² changes by more than 0.0001 only at Feb H = 5 (0.4043 → 0.4040) and Apr H = 30 (0.4060 → 0.4065).
   The logged pipeline is left as it is. New runs on `dataset-v4` use the team's full-rank `FINAL_LINEAR_FEATURES` basis, which removes the issue.
6. **Report corrections.** Three rounding errors in the July table (OLS H = 5 RMSE 0.488, Lasso H = 5 QLIKE 0.152, baseline H = 15 bias +0.040); the July R² range (0.40–0.44); and the validation Lasso-vs-Ridge sentence, which wrongly called H = 5 a tie (t = 2.5, p = 0.01). Every July table cell is now generated from the CSV. The report also states its scope (pipeline iii only) and the July lockbox status.
7. **Companion run on `dataset-v4`.** It covers review findings 2, 4, 5 and 6 and is pre-registered separately in `v4/PROTOCOL_v4.md`: the three pipelines, leave-one-asset-out, the top-decile task, the team's 109-column basis with indicators de-duplicated across all columns, and the unit tests in `tests/test_regression_lib.py`. It runs on March–June only and leaves this protocol's July result unchanged. By a later team decision (issue #52), the chosen v4 model is scored on July once, in the team's final pass, as fixed in the addendum of `v4/PROTOCOL_v4.md`. The July result above does not change.
