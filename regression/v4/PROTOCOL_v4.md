# Regression on dataset-v4: three pipelines, leave-one-asset-out and the high-volatility task

Written 7 Dec 2026, before any model was fitted on `dataset-v4`.

## Why this run exists

The review of PR #23 left these points open:
- the team's shared feature basis (finding 4);
- the duplicate missing-value indicators (finding 5);
- two of the three training pipelines (finding 2);
- the leave-one-asset-out experiment (finding 2);
- the top-decile classification task (finding 2);
- unit tests (finding 6).

The team has since frozen `dataset-v4` and its 109-column linear basis for every later modelling and comparison run. This run is the regression track's entry on that basis.

**July is not used in this run.** July 2021 was scored once by the PR #23 model, and this run does not load it: the loader keeps months up to June by default and checks that it did. Everything below runs on January–June, with March–June as the validation months. The results do not change the PR #23 model or its July result. They are the regression track's numbers for the cross-track comparison on March–June. A later team decision adds one July pass for the chosen v4 model; see the addendum at the end.

## 1. Data

- **Data.** Release `dataset-v4`, rebuilt locally from `dataset-v3` with the team's `scripts/build_dataset_v4.py` (PR #36) and checked against the published release. If the local rebuild is missing, the loader reads the release itself.
- **Rows.** The baseline's rows, as in PR #23: `target_valid_h{H}` true and the backward `rv_{H}m` available.
- **Assets.** Primary: the liquid 15 (all but TGP and USX). All 17 are also reported.
- **Features.** The team's `LINEAR_BASIS_FEATURE_COLUMNS` (109 columns), used exactly as published: no extra transforms, no feature groups, no hand selection. A frozen copy of the list lives in `v4_lib.py` and is asserted equal to the team's constant whenever that is importable.

## 2. Preprocessing

Every statistic is fitted on each fold's training rows only.

1. **Winsorize** non-binary columns at the training 0.5% and 99.5% quantiles.
2. **Missing values.**
   - Add a 0/1 indicator for every column that is missing in more than 0.1% of training rows.
   - Indicators are de-duplicated across all columns by their exact training pattern. This is the fix for review finding 5: PR #23 de-duplicated within groups only.
   - Missing values are then filled with the training mean of the pipeline's unit: the asset in pipelines (i) and (iii), the pool in pipeline (ii).
3. **Demean** the target and features: by asset in pipeline (iii), by the pool in pipeline (ii), and within the single asset in pipeline (i).
4. **Standardize** by the training standard deviation.

## 3. Pipelines (assignment §5)

- **(i) Per-asset.** One model per asset, fitted on that asset's training rows only, with all preprocessing within the asset.
  - If an asset has fewer than 2,000 training rows in a fold, its forecast for that month is the historical-volatility baseline. This applies to COIN in April. The number of such rows is reported.
  - The penalty is one value per horizon, shared by all assets, chosen by the pooled validation error.
- **(ii) Pooled.** One model on all assets with a common intercept and no asset information.
- **(iii) Pooled with asset effects.** The within estimator of PR #23: asset-demeaned target and features, which is equivalent to asset dummies.

## 4. Models, penalty choice and scoring

These are unchanged from `PROTOCOL_ridge_lasso.md` unless stated.

- **Models.** In each pipeline: OLS on all columns (λ = 0), Ridge and Lasso.
- **Grids.** Ridge 0 plus 10^-5 to 10^3 (33 points); Lasso 0 plus 10^-6 to 10^0 (37 points).
  - If the chosen λ is at a grid edge, the grid is extended by 8 points on that side.
- **Lasso solver.** Cyclic coordinate descent on the Gram matrix, using scikit-learn's compiled routine.
  - It stops when the duality gap is below 1e-10 × (y'y/n), with at most 200,000 sweeps.
  - If the compiled routine is unavailable, the PR #23 Python solver is used.
  - Fits that hit the sweep limit are reported.
- **λ choice.** Per horizon, λ minimizes the pooled liquid validation SSE.
- **Honest scores.** Nested walk-forward exactly as in PR #23: for each outer month k in March–June, λ is chosen on the earlier months of February–June, and the model is scored on k.
- **Score.** The mean over H = 5, 15, 30 of the pooled liquid out-of-sample R² against the baseline on identical rows.
- **Metrics also reported.** MAE, RMSE, median QLIKE, Spearman correlation, Mincer–Zarnowitz slope and bias. Diebold–Mariano tests use daily mean squared errors with Newey–West (5 lags), with normal and t(n−1) p-values.

## 5. Decisions fixed now

- **D1. Model within pipeline (iii).**
  - Candidates in order of simplicity: OLS, Lasso, Ridge.
  - A more complex model replaces the current one only if its nested score is higher by at least 0.002 and it is higher in at least 3 of 4 months.
- **D2. Pipeline.**
  - Pipeline (iii) is the incumbent, because it is the PR #23 design.
  - Pipeline (i) or (ii) replaces it only if, with the model D1 chose, it scores higher by at least 0.002 and is higher in at least 3 of 4 months.
  - DM tests between pipelines are reported for every horizon.
- **D3. v4 against PR #23 (v3).**
  - The v4 model chosen by D1 and D2 is compared with the PR #23 Lasso on identical validation rows: nested R², months better, and DM tests.
  - This comparison is reported only. The PR #23 July result is not revisited.

## 6. Leave-one-asset-out (assignment §6)

**Splits.** For each outer month k (March–June), horizon H and asset a:
- **Train:** the other 16 assets' rows in that fold's training window (months before k, with the 30-minute embargo).
- **Test:** asset a in month k.

These follow the team's `loao_time_split_masks`, so training and test never share a month.

**Settings.** Each fit uses the pipeline's model with the λ that the nested run chose for (k, H). There is no re-tuning.

**Two variants.**
- **LOAO-(ii):** pipeline (ii). The held-out asset gets no asset information.
- **LOAO-(iii):** pipeline (iii).
  - The held-out asset's feature and target means come from its own rows before month k. Those rows are past information available at forecast time, in line with the team's leave-one-asset-out note in `modeling/support.py`.
  - If it has fewer than 2,000 such rows, the pooled training means are used.

**Reported.**
- Per-asset and pooled R² against the baseline.
- The transfer gap: the same pipeline's nested forecasts, trained with the asset included, on the identical rows.
- MAE and RMSE.

## 7. High-volatility classification (assignment §2 and §7)

- **Label.** As in the team's baseline notebook: rv_h{H} at or above the asset's 90th percentile, with thresholds fitted on the fold's training rows by `fit_decile_thresholds`. Rows of an asset with no threshold are dropped.
- **Score.** The regression forecast turned into a probability with a Gaussian error on the log scale:
  - p = 1 − Φ((log(threshold + ε) − ŷ) / σ̂);
  - σ̂ is the fold model's training RMSE;
  - flag when p ≥ 0.5, which is the same as ŷ ≥ log(threshold + ε).
- **Metrics.** PR-AUC, recall among top-decile intervals, precision, flag rate, Brier score and a 10-bin calibration table (the team's `metrics.calibration_table`).
- **Rows.** All 17 assets, as the baseline notebook, and the liquid 15.
- **Baseline.** Recomputed on identical rows with the baseline notebook's score, backward RV divided by the threshold. The baseline has no probability, so its calibration is not applicable.
- **Models.** The nested forecasts of every pipeline's Lasso, and of the model D1 chooses.

## 8. Unit tests

`tests/test_regression_lib.py` covers the solvers and the preprocessing on synthetic data:
- the Gram solvers against `numpy.linalg.lstsq` and scikit-learn;
- training-only statistics;
- global indicator de-duplication;
- the metrics, including MAE and the DM p-values;
- the July guard in the loaders.

## 9. No other variants

No other variant (features, pipelines, grids or thresholds) is tried after the results are seen. Any later check is labelled post-hoc.

## Result (run once, as fixed above; 7–8 Dec 2026)

Details are in `v4_results.ipynb` and `results/`. All numbers are on March–June, liquid 15, unless stated.

- **Checks.**
  - The local `dataset-v4` matches the release: TGP and COIN are identical cell by cell, and the per-asset stats match.
  - The rows and targets are identical to PR #23's.
  - The feature list is identical to PR #36's `LINEAR_BASIS_FEATURE_COLUMNS`.
  - The pooled Lasso's penalty hit the lower grid edge, so its grid was extended by 8 points, as specified.
- **D1.** The Lasso replaces OLS (+0.0026, 3 of 4 months). Ridge does not replace the Lasso (−0.0062, 1 of 4).
- **D2.** Pipeline (iii) stays. With the Lasso, per-asset scores −0.0158 (0 of 4 months) and pooled −0.0059 (1 of 4).
- **D3.** Against the PR #23 Lasso on identical rows:

  | H | v4 nested R² | PR #23 nested R² | DM t |
  |---|---|---|---|
  | 5 | 0.442 | 0.441 | 0.52 |
  | 15 | 0.383 | 0.383 | −0.36 |
  | 30 | 0.399 | 0.395 | 1.28 |

  None of the differences is significant.
- **Duplicate indicators.**
  - 10–51 exact duplicate indicators are dropped per pooled design.
  - H = 15 and H = 30 are full rank.
  - H = 5 has one exact linear relation among four warm-up indicators.
- **Lasso fits that hit the sweep cap**, all at λ ≤ 3.2e-4: 4 of 555 in pipeline (iii), 74 of 675 in pipeline (ii), and 1,249 of 8,547 single-asset fits in pipeline (i). None of the 108 nested-chosen fits hit it.
- **Leave-one-asset-out**, chosen Lasso:

  | held-out asset gets | R² (trained with the asset) | loss |
  |---|---|---|
  | no asset information | 0.427 / 0.370 / 0.379 (0.434 / 0.380 / 0.392) | 0.007–0.013 |
  | its own past means | 0.441 / 0.379 / 0.394 (0.442 / 0.383 / 0.399) | 0.002–0.005 |

  All 1,206 fits converged, and every held-out asset beats the baseline.
- **Classification**, all 17 assets.
  - The baseline reproduces the team's table exactly.
  - PR-AUC: 0.508 / 0.642 / 0.698 for the chosen Lasso, against 0.399 / 0.539 / 0.581 for the baseline.
  - At p ≥ 0.5: recall 0.20 / 0.40 / 0.50, precision 0.75 / 0.78 / 0.79.
  - Brier: 0.050 / 0.028 / 0.019, against 0.058 / 0.046 / 0.037 for always predicting the base rate.
  - Calibration is S-shaped: the probabilities are too moderate.
- **Post-hoc (not in this protocol).** Flagging the same share as the baseline (about 7%), the Lasso has recall 0.54 / 0.69 / 0.78 against 0.45 / 0.63 / 0.72, and precision 0.49 / 0.49 / 0.44 against 0.41 / 0.46 / 0.41. The output is `results/classification_matched_flag_rate_POSTHOC.csv`.

## Addendum: July lockbox pass for the unified Section 7 table (7 Dec 2026, before any v4 model is scored on July)

**Decision.** For parity, the team chose a single `dataset-v4` July table in report Section 7. The Section 7 owner agreed this in issue #52. The linear track's entry in that table is the v4 model chosen above, so it will be scored on July once. Everything below is fixed now, before any v4 forecast for July exists.

- **Model.**
  - The chosen model: pipeline (iii), pooled with asset effects, Lasso.
  - λ = 1.0 × 10⁻², 2.15 × 10⁻³ and 3.16 × 10⁻³ for H = 5, 15, 30. These are the values chosen on all four validation months (`results/nested_summary.csv`, `lam_star`).
  - Features, indicator de-duplication and preprocessing exactly as in sections 1–2.
- **Fold.**
  - Train on January–June 2021, with the 30-minute embargo before July. Every preprocessing statistic is fitted on January–June.
  - Test on the baseline's July rows.
- **Only this model.** No other pipeline, model or penalty is scored on July.
- **Headline, fixed now.**
  - This result is the linear entry in Section 7, whatever July shows.
  - The PR #23 (`dataset-v3`) July result is reported alongside it as the earlier pass.
  - Neither result is chosen over the other after scoring.
- **Timing.** One run, in the team's final July pass, after the other tracks have frozen their models. The July numbers are not shared before then.
- **Outputs.**
  - Forecasts in the team's `models-v0` schema (`timestamp, asset, month, date, y_true, y_base, y_pred`).
  - Metrics in the three slices of issue #44: equal-17, all-17 pooled and liquid-15. Reported: MAE, RMSE, OOS R², median QLIKE, Spearman, Mincer–Zarnowitz slope and bias.
  - Diebold–Mariano tests against the baseline, with t(n−1) p-values.
- **Disclosure.**
  - This is the linear track's second July pass.
  - The v4 choices (features, pipeline, model and λ) were all made on March–June under this protocol, and none used July data.
  - They were made after the PR #23 July result had been seen (6 Dec 2026).
- **Code, written and tested before the pass.** (This bullet was revised on 8 Dec 2026 after the PR #57 review, still before any v4 forecast for July existed. The model, fold, penalties and headline above are unchanged.)
  - The pass is `python regression/v4/july_v4.py july --final-pass`. It refuses to run without that flag.
  - **Run once.** Before July is read, the pass refuses to run if:
    - the working tree has uncommitted changes to tracked files (the manifest records the commit that ran);
    - `build/linear-v1/` or `results/JULY_V4_SCORED_ONCE.txt` already exists;
    - that marker is in a commit on any branch fetched from origin;
    - a `linear-v1` GitHub release exists, or the releases cannot be checked.

    It then creates the marker with an exclusive create, so two runs cannot both start. The marker stays even if the pass fails part-way, and a failure is appended to it; a failed pass is not rerun without a team decision. Right after the pass, the marker and `results/july_v4_metrics.csv` are committed and pushed, and `build/linear-v1/` is published as the `linear-v1` release.
  - Every protocol check raises an error explicitly, so `python -O` cannot remove it. Both modes check the 109-column list against `intraday_vol.api.LINEAR_BASIS_FEATURE_COLUMNS` and record the result in the manifest.
  - `python regression/v4/july_v4.py dryrun` runs the pass's loader, cut-off, split, fit and output code on June instead, with no July. Only the last month differs (June instead of July), and the run-once guard is not exercised. It trains on January–May at the nested June penalties, and its forecasts match the stored nested June forecasts to float32 precision (max difference 4.8e-7). A unit test runs the same loader on a synthetic January–August file, to check that a June cut-off keeps no July and a July cut-off keeps no August.
