## 5. Linear Models: OLS, Ridge, & Lasso

<!-- Owners: Myron, Cheryl -->
<!-- Key references: regression/regression_report.pdf, regression/PROTOCOL_ridge_lasso.md, regression/v4/PROTOCOL_v4.md, regression/v4/results/ -->

The linear track forecasts $y_{t,H}$ (Section 4.2) with OLS, Ridge (Hoerl & Kennard, 1970) and Lasso (Tibshirani, 1996). Its aim is a model that beats the baseline out of sample, chosen without flattering it: no look-ahead, few researcher choices, and every choice fixed in a written protocol before the corresponding models were fitted. The track ran twice:
- **On `dataset-v3`** with our own feature groups. This run produced the frozen model scored on the July lockbox (PR #23).
- **On `dataset-v4`** with the team's shared 109-column linear basis, for the cross-track comparison on March–June. This run covers all three pipelines, leave-one-asset-out and the classification task. Its chosen model is scored on July once, in the team's final pass (Section 5.3).

### 5.1 Pre-Registered Protocol & Fold-Local Preprocessing

**Protocols.** `regression/OLS/PROTOCOL.md`, `regression/PROTOCOL_ridge_lasso.md` and `regression/v4/PROTOCOL_v4.md` fixed the following before any model they cover was fitted:
- preprocessing;
- candidate features;
- penalty grids;
- metrics;
- decision rules.

Every evaluated configuration is logged.

**Features.**
- **`dataset-v3`:** 73 features in 8 pre-declared groups, each one economic hypothesis.
  - memory: log RV over 5–60 minutes and the day-so-far volatility rate;
  - seasonal: time-of-day harmonics and weekday;
  - market: other assets' mean and dispersion of log RV, and the market return;
  - daily lag: yesterday's log RV at the same minute;
  - range: log high–low range;
  - activity: ticks, volume and trade size;
  - liquidity: spread level, spread z-scores and quote imbalance;
  - return shape: signed and absolute returns, skew, kurtosis, autocorrelation and the overnight gap.

  The baseline's own log RV is always included as an anchor.
- **`dataset-v4`:** the team's `LINEAR_BASIS_FEATURE_COLUMNS` (109 columns), used exactly as published, with no groups and no extra transforms.

**Why 109 columns when the trees use 173.** The tree models (Section 6) use 173 columns. The other 64 are mostly copies of basis columns. For a linear model they add little information and break its design:
- **14 log differences.** Each is the difference of two log columns already in the basis, for example `log_vol_ratio_5_15`. On complete rows, each equals a linear combination of basis columns to float32 precision.
- **50 raw levels.** 42 are monotone transforms of a basis column: raw RV, range, volume, value, ticks, spread and trade size, each next to its log. Nine of them are exactly a window sum divided by the window length. They are heavy-tailed (median skewness 6.2), while the target is a log.
  The other eight are not copies: `rv_day_so_far`, the three `vol_ratio_*` levels, the signed `overnight_gap_ret`, `xasset_rv_mean`, `xasset_rv_mean_x_session` and `xasset_count`. Whether they add anything is tested in 5.5, item 6.

For a tree these duplicates cost little: it splits a column and its log at the same places. For a linear model they make the design singular.
- Winsorizing clips each column separately, so the 14 differences stop being exact, but the nine sum/mean pairs stay identical columns.
- On the June training rows, with missing-value indicators, the 173-column design is rank-deficient by 10 at $H = 5$ and by 9 at $H = 15$ and $30$. The nine are the sum/mean pairs; the tenth, at $H = 5$, is the warm-up indicator relation the basis also has (5.5, item 7). Its condition number is $10^{15}$–$10^{16}$, against $10^{5}$–$10^{6}$ for the basis, or $10^{12}$ at $H = 5$ from that relation (Table 5.7).
- OLS is then not identified, and the Lasso's coefficients are not unique among identical columns.

The basis was fixed in `PROTOCOL_v4.md` before any v4 model was fitted. Selection within it is left to the Lasso penalty, chosen by nested walk-forward. Section 5.4.2 finds post hoc that five of its families add nothing unique. A post-hoc check of the 173 columns is in 5.5, item 6.

**Preprocessing.** Every statistic is estimated on each fold's training rows only.
1. Winsorize non-binary columns at the training 0.5% and 99.5% quantiles.
2. For warm-up gaps, fill missing values with the training mean of the asset, and add a 0/1 indicator for any column missing in more than 0.1% of training rows. On `dataset-v4`, indicators with identical training patterns are de-duplicated across all columns. On `dataset-v3` this was done only within feature groups.
3. Demean the target and the features by asset. This within estimator is equivalent to asset fixed effects, and it is pipeline (iii) of Section 4.1.
4. Standardize by the training standard deviation.

**Estimators.** With $Q = Z^\top Z / n$ and $c = Z^\top \tilde y / n$ on the standardized, demeaned training design, all three models are solved from the Gram matrix, so a fold of 175k–600k rows reduces to a system of about 100 columns.
- **OLS:** $\hat\beta = Q^{-1} c$.
- **Ridge:** $\hat\beta = (Q + \lambda I)^{-1} c$.
- **Lasso:** cyclic coordinate descent (Friedman, Hastie, & Tibshirani, 2010) on $\tfrac{1}{2n}\lVert \tilde y - Z\beta \rVert^2 + \lambda \lVert \beta \rVert_1$.
  - It stops at a duality gap below $10^{-10}\,\tilde y^\top \tilde y / n$.
  - Fits that hit the sweep limit are reported (Section 5.5).

The solvers are checked against `numpy` and `scikit-learn` in `tests/test_regression_lib.py`.

**How each model was chosen.**
- **OLS on `dataset-v3`: group-wise forward selection.**
  - Starting from the anchor, a feature group is added only if it raises out-of-sample $R^2$ against the baseline (liquid 15, mean over $H$) by at least 0.002, and improves it in at least 3 of the 4 months.
  - Selecting groups instead of single features limits the search to $2^8$ models.
- **Ridge and Lasso: penalty by validation error.**
  - They use all features, with $\lambda$ chosen per horizon from a fixed log grid by pooled liquid validation error.
  - If the chosen $\lambda$ falls at a grid edge, the grid is extended on that side.
- **Nested walk-forward for honest scores.** Choosing features or $\lambda$ on the same months used to score them flatters the result. For each validation month $k$, every selection is therefore redone using only the months before $k$ (from February), and the result is scored on $k$. These nested scores drive the model choice.
- **Model-choice rule.** The candidates are ranked by simplicity: OLS, then Lasso, then Ridge. A more complex model replaces the current one only if its nested score (mean over $H$) is higher by at least 0.002 and higher in at least 3 of 4 months.

### 5.2 Multi-Horizon Performance (`dataset-v3` & `dataset-v4`)

**`dataset-v3` (the July model).**
- **OLS selection.** Forward selection added these groups, then stopped:
  - memory (+0.167);
  - market (+0.035);
  - return shape (+0.015);
  - yesterday's level (+0.004).

  The best remaining group, range, added +0.0019, just under the rule.
- **Lasso.** It replaced OLS by +0.010 in score, better in 4 of 4 months.
- **Ridge.** It did not replace the Lasso: −0.0006, better in 0 of 4 months.

**Table 5.1.** `dataset-v3`, nested $R^2$ against the baseline, March–June, liquid 15.

| model | $H=5$ | $H=15$ | $H=30$ | score | decision |
|---|---|---|---|---|---|
| OLS (4 selected groups) | 0.439 | 0.373 | 0.378 | 0.396 | starting point |
| **Lasso** | **0.441** | 0.383 | **0.395** | **0.407** | **chosen** (+0.010; 4 of 4 months) |
| Ridge | 0.439 | **0.386** | 0.393 | 0.406 | not chosen (−0.0006; 0 of 4) |

- **Chosen Lasso penalties.** $\lambda = 3.2\times10^{-3}$, $1.5\times10^{-4}$ and $4.6\times10^{-5}$ for $H = 5, 15, 30$, all well inside the grid. On `dataset-v3`, the Lasso keeps about 50 of 108 columns at $H = 5$ and 75–83 at the longer horizons (on `dataset-v4`, 30–49 of 124–146 columns; Section 5.4).
- **Selection optimism.** Nested scores are within 0.005 of the scores at the penalty chosen on all four months, so the selection itself barely flatters the result.
- **Against the baseline.** Diebold–Mariano tests (Diebold & Mariano, 1995) on daily mean squared errors (Newey & West, 1987, 5 lags, 86 days) give $t = 35.6$, $31.5$ and $20.5$.
- **Against the selected OLS.** The Lasso is better, with $t = 3.4$, $3.5$ and $5.5$.

![Top: cumulative OLS ladder in the pre-declared group order (validation R²). Memory carries most of the gain.](../figures/reg_ols_ladder.png)

![Lasso validation R² along the penalty path. Light shrinkage matches or slightly beats OLS on all groups (dashed); both beat the selected OLS (dotted).](../figures/reg_lasso_lambda_curve.png)

**`dataset-v4` (the team's basis).** The rows and targets are identical to the `dataset-v3` run. Within pipeline (iii), the Lasso again replaces OLS on all 109 columns (+0.0026, 3 of 4 months), and Ridge does not replace the Lasso (−0.0062, 1 of 4). Table 5.2 gives every required metric for the nested forecasts.

**Table 5.2.** `dataset-v4`, pipeline (iii), nested forecasts, March–June, liquid 15. Log-RV scale; the baseline is from Table 4.1.

| $H$ | model | MAE | RMSE | $R^2_{\text{OOS}}$ | QLIKE (median) | Spearman | MZ slope | bias |
|---|---|---|---|---|---|---|---|---|
| 5 | baseline | 0.450 | 0.618 | 0 | 0.251 | 0.666 | 0.63 | +0.013 |
| 5 | OLS | 0.337 | 0.462 | 0.441 | 0.152 | 0.784 | 0.99 | −0.019 |
| 5 | **Lasso** | **0.336** | **0.462** | **0.442** | **0.150** | **0.785** | 1.03 | −0.011 |
| 5 | Ridge | 0.338 | 0.465 | 0.433 | 0.151 | 0.781 | 1.06 | +0.003 |
| 15 | baseline | 0.269 | 0.345 | 0 | 0.095 | 0.827 | 0.81 | +0.034 |
| 15 | OLS | 0.208 | 0.270 | 0.384 | 0.058 | 0.882 | 1.01 | −0.015 |
| 15 | **Lasso** | 0.209 | 0.271 | 0.383 | 0.058 | 0.882 | 1.03 | −0.013 |
| 15 | Ridge | 0.208 | 0.270 | 0.385 | 0.058 | 0.882 | 1.02 | −0.013 |
| 30 | baseline | 0.226 | 0.290 | 0 | 0.067 | 0.868 | 0.83 | +0.065 |
| 30 | OLS | 0.172 | 0.227 | 0.391 | 0.039 | 0.906 | 1.02 | −0.017 |
| 30 | **Lasso** | **0.170** | **0.225** | **0.399** | **0.038** | **0.907** | 1.02 | −0.008 |
| 30 | Ridge | 0.173 | 0.227 | 0.387 | 0.039 | 0.905 | 1.04 | −0.009 |

**What the table shows.**
- **Gains over the baseline.** Against the baseline, the linear models cut squared error by 38–44% and absolute error by 22–25%.
- **Calibration.** They fix the baseline's over-reaction: the Mincer–Zarnowitz (Mincer & Zarnowitz, 1969) slope is 0.99–1.06, against 0.63–0.83 for the baseline.
- **All 17 assets.** $R^2$ is 0.461, 0.426 and 0.412, and RMSE is 0.828, 0.385 and 0.260.
- **OLS, Ridge and Lasso are close.** On the full basis they differ by under 0.01 in $R^2$. The Lasso's margin over OLS is within noise (DM $t = 0.6$, $-0.4$, $1.4$).

**`dataset-v4` against `dataset-v3`.** On identical rows, the v4 Lasso scores 0.442, 0.383 and 0.399, against 0.441, 0.383 and 0.395 for the v3 Lasso (DM $t = 0.5$, $-0.4$, $1.3$). The team's basis matches our hand-built features, with no loss and no gain beyond noise.

**Coefficient stability and selection frequency.** Correlated features, such as 15-minute ticks and volume ($\rho = 0.95$), let the Lasso keep one and drop the other almost arbitrarily. We refitted Lasso and Ridge on 200 bootstrap resamples of whole trading days (January–May training data, June forecasts).
- **The feature list is unstable at short horizons.** At $H = 5$, 38 of 109 columns are kept in between 10% and 90% of resamples; at $H = 15$, 23 of 98; at $H = 30$, 8 of 87. Within correlated pairs, the larger coefficient switches members in 24–33% of resamples.
- **Individual signs are unreliable** for about a third of the features, and Ridge is no better.
- **The forecasts are stable.** June $R^2$ varies with a standard deviation of 0.001–0.003, and every resampled forecast correlates at least 0.998 with the full-sample one. Every feature group stays active in all resamples.

The Lasso is therefore a reliable forecaster but not a reliable feature selector. We interpret it by feature group: on `dataset-v3`, volatility memory, the market's volatility and the shape of recent returns carry most of the weight (Section 5.4 breaks down family importance on `dataset-v4`, where range position, spreads and activity carry more unique weight than return shape).

![Lasso selection frequency of each column over 200 day-level bootstrap resamples. The shaded band marks unstable selection (10–90%).](../figures/reg_lasso_selection_frequency.png)

### 5.3 Training Pipelines, LOAO & Top-Decile Classification

All results in this subsection are from `dataset-v4`, on March–June, under `PROTOCOL_v4.md`.

**Pipelines.**
- **(i) Per-asset:** all preprocessing within the asset.
  - Each model is trained on one asset's rows. An asset-month with fewer than 2,000 training rows uses the baseline; this applies to COIN in April.
  - The penalty is shared across assets per horizon.
- **(ii) Pooled:** a common intercept and no asset information.
- **(iii) Pooled with asset effects:** the incumbent, because it is the `dataset-v3` design. Another pipeline replaces it only under the same rule: +0.002 in score and better in at least 3 of 4 months.

**Table 5.3.** Nested $R^2$ against the baseline by pipeline, March–June, liquid 15. "vs chosen" is the score difference and the number of months better.

| pipeline | model | $H=5$ | $H=15$ | $H=30$ | score | vs chosen |
|---|---|---|---|---|---|---|
| (i) per-asset | OLS | 0.352 | 0.122 | −0.008 | 0.155 | −0.253; 0/4 |
| (i) per-asset | Lasso | 0.442 | 0.369 | 0.366 | 0.392 | −0.016; 0/4 |
| (i) per-asset | Ridge | 0.439 | 0.362 | 0.360 | 0.387 | −0.021; 0/4 |
| (ii) pooled | OLS | 0.436 | 0.384 | 0.398 | 0.406 | −0.002; 1/4 |
| (ii) pooled | Lasso | 0.434 | 0.380 | 0.392 | 0.402 | −0.006; 1/4 |
| (ii) pooled | Ridge | 0.435 | 0.383 | 0.395 | 0.404 | −0.004; 1/4 |
| (iii) pooled + asset effects | OLS | 0.441 | 0.384 | 0.391 | 0.405 | −0.003; 1/4 |
| **(iii) pooled + asset effects** | **Lasso** | **0.442** | **0.383** | **0.399** | **0.408** | **chosen** |
| (iii) pooled + asset effects | Ridge | 0.433 | 0.385 | 0.387 | 0.402 | −0.006; 1/4 |

**Pooling with asset effects wins.**
- **Against the pooled Lasso.** The chosen Lasso is significantly better at $H = 5$ and $30$ (DM $t = 3.7$, $3.3$). The other horizon is a tie.
- **Against the per-asset Lasso.** It is significantly better at $H = 15$ and $30$ ($t = 2.7$, $4.8$). The other horizon is a tie.
- **Per-asset OLS breaks down.** Its $R^2$ falls to about 0 at $H = 30$, and to −0.36 in May. Roughly 120–145 columns fitted on one asset's history overfit, and only the penalty keeps the per-asset pipeline competitive.
- **Why pooling helps.** Volatility dynamics are shared across assets. Pooling estimates them on 17 times more data, and the asset effects absorb each asset's level.

![Nested R² by pipeline and model (dataset-v4). Off-scale per-asset OLS values are marked at the axis.](../figures/reg_v4_pipelines.png)

**The three evaluation slices (post-hoc).** The team's headline metric is all-17 equal-weight $R^2$ (Section 4.2), adopted after this track's model was chosen. Table 5.3b re-averages the same nested forecasts. Nothing is refitted, and the choice above is not revisited.

**Table 5.3b.** All-17 equal-weight $R^2$ against the baseline (mean of the 17 per-asset $R^2$), nested forecasts, `dataset-v4`, March–June. Sorted by the mean over $H$.

| pipeline | model | $H=5$ | $H=15$ | $H=30$ | mean |
|---|---|---|---|---|---|
| **(iii) pooled + asset effects** | **Lasso** | **0.439** | 0.388 | **0.401** | **0.410** |
| (ii) pooled | OLS | 0.435 | 0.390 | 0.400 | 0.409 |
| (iii) pooled + asset effects | OLS | 0.438 | 0.390 | 0.394 | 0.407 |
| (ii) pooled | Ridge | 0.434 | 0.389 | 0.398 | 0.407 |
| (ii) pooled | Lasso | 0.433 | 0.387 | 0.395 | 0.405 |
| (iii) pooled + asset effects | Ridge | 0.430 | 0.390 | 0.391 | 0.404 |
| (i) per-asset | Lasso | 0.438 | 0.376 | 0.370 | 0.395 |
| (i) per-asset | Ridge | 0.436 | 0.370 | 0.365 | 0.390 |
| (i) per-asset | OLS | 0.316 | 0.146 | 0.027 | 0.163 |

**What the slices show.**
- **The chosen Lasso in all three slices.**

  | slice | $H=5$ | $H=15$ | $H=30$ |
  |---|---|---|---|
  | liquid-15 pooled | 0.442 | 0.383 | 0.399 |
  | all-17 pooled | 0.461 | 0.426 | 0.412 |
  | all-17 equal-weight | 0.439 | 0.388 | 0.401 |

- **It still ranks first among the linear models** on the equal-weight mean, but only just: 0.4095, against 0.4085 for pooled OLS and 0.4074 for OLS with asset effects. On this metric the linear models in pipelines (ii) and (iii) are tied, and per-asset models are clearly worse.
- **The slice can change rankings.** Under all-17 pooled $R^2$ at $H = 5$, the per-asset Ridge (0.464) and OLS with asset effects (0.464) edge out the Lasso (0.461). TGP and USX make up 73%, 57% and 34% of the Lasso's pooled squared error, so the pooled slice mostly measures those two assets at $H = 5$.
- **TGP and USX are forecast as well as the rest in relative terms.** Their per-asset $R^2$ is 0.40–0.47, in line with the liquid assets. They dominate pooled averages only because their errors are large in absolute terms.

**Leave-one-asset-out (LOAO).** Each asset is held out in turn, using the split of Section 4.1, at the penalty the nested run chose. There is no re-tuning. There are 1,206 fits, and all converged. There are two variants:
- **(ii) No asset information:** the pooled pipeline.
- **(iii) Own past means:** the held-out asset's feature and target means come from its own rows before month $k$, which are known at forecast time. With fewer than 2,000 such rows, the pooled means are used.

**Table 5.4.** LOAO, chosen Lasso, pooled $R^2$ against the baseline, liquid 15. In brackets: the same pipeline trained with the asset, on identical rows.

| held-out asset gets | $H=5$ | $H=15$ | $H=30$ |
|---|---|---|---|
| no asset information | 0.427 (0.434) | 0.370 (0.380) | 0.379 (0.392) |
| its own past means | 0.441 (0.442) | 0.379 (0.383) | 0.394 (0.399) |

**What LOAO shows.**
- **Every asset beats the baseline.** All 17 held-out assets do, in both variants and at every horizon.
- **The transfer cost is small.** Not seeing the asset costs 0.007–0.013 in $R^2$ with no asset information, and 0.002–0.005 with its own past means.
- **The dynamics transfer across assets.** The asset's volatility level is the main asset-specific information.
- **Largest gaps.** NIO loses 0.04–0.05 at $H = 15$ and $30$ in both variants. ASML loses 0.03–0.05 without asset information.

![Leave-one-asset-out R² by held-out asset, chosen Lasso, compared with the pipeline-(iii) model trained with the asset.](../figures/reg_v4_loao.png)

**Top-decile classification.**
- **Label:** the same as the baseline's (Section 4.2). Our baseline numbers reproduce the team's table exactly.
- **Probability:** the regression forecast becomes a probability under a Gaussian error on the log scale,
  $$p = 1 - \Phi\big((\log(\text{threshold} + \varepsilon) - \hat y) / \hat\sigma\big),$$
  where $\hat\sigma$ is the fold model's training RMSE.
- **Flag:** at $p \ge 0.5$.

**Table 5.5.** Top-decile classification, March–June, all 17 assets: baseline against the chosen Lasso. Recall and precision are shown at the baseline's own flag rate of about 7% (a post-hoc comparison) and, for the Lasso, at the pre-registered $p \ge 0.5$.

| $H$ | base rate | PR-AUC (base / Lasso) | recall @ 7% | precision @ 7% | Lasso at $p \ge 0.5$: recall / precision (flag rate) | Brier: Lasso (base rate) |
|---|---|---|---|---|---|---|
| 5 | 0.062 | 0.399 / **0.508** | 0.45 / **0.54** | 0.41 / **0.49** | 0.20 / 0.75 (1.7%) | 0.050 (0.058) |
| 15 | 0.048 | 0.539 / **0.642** | 0.63 / **0.69** | 0.46 / **0.49** | 0.40 / 0.78 (2.4%) | 0.028 (0.046) |
| 30 | 0.038 | 0.581 / **0.698** | 0.72 / **0.78** | 0.41 / **0.44** | 0.50 / 0.79 (2.4%) | 0.019 (0.037) |

**What the classification shows.**
- **Ranking improves.** The Lasso raises PR-AUC by 0.10–0.12.
- **At the baseline's flag rate,** it catches more high-volatility intervals and is more precise.
- **The $p \ge 0.5$ rule is conservative.** It flags only 1.7–2.4% of intervals, at precision 0.75–0.79.
- **Calibration is S-shaped.** A constant error variance makes the probabilities too moderate, most visibly at $H = 5$: a predicted 0.14 is an observed 0.02, and a predicted 0.54 an observed 0.71.
- **Brier scores (Brier, 1950) still beat** always predicting the base rate.
- **Next step.** A recalibration fitted on training months is the obvious next step. It was not pre-registered, so it is not done here.

![Calibration of the chosen Lasso's top-decile probabilities by horizon (bins with fewer than 200 rows omitted).](../figures/reg_v4_calibration.png)

**July 2021 lockbox: two linear passes.**
- **First pass (`dataset-v3`, Table 5.6).** The frozen `dataset-v3` models were trained on January–June with the settings fixed on validation, and scored on July once, on 6 December 2026. No linear model has been tuned on July since.
- **Second pass (`dataset-v4`, for Section 8).** For parity, the team chose one `dataset-v4` July table for the cross-model comparison (issue #52). The chosen v4 model is therefore scored on July once, in the team's final pass after the other tracks freeze.
  - **Fixed before scoring** (`regression/v4/PROTOCOL_v4.md`, addendum):
    - the model, pipeline (iii) Lasso with $\lambda$ = 0.010, 0.0022 and 0.0032, trained on January–June;
    - that it is the Section 8 linear entry, whatever July shows;
    - that this `dataset-v3` result is reported alongside it.
  - **Choices made without July.** The v4 features, pipeline, model and penalty were all fixed on March–June without July data, but after the `dataset-v3` July result had been seen.
  - **Cross-model comparison:** Section 8.

**Table 5.6.** July 2021, liquid 15, one pass.

| $H$ | model | $R^2_{\text{OOS}}$ | MAE | RMSE | QLIKE (median) | Spearman | MZ slope |
|---|---|---|---|---|---|---|---|
| 5 | baseline | 0 | 0.463 | 0.645 | 0.261 | 0.626 | 0.58 |
| 5 | OLS (selected) | 0.426 | 0.347 | 0.488 | 0.157 | 0.751 | 0.99 |
| 5 | **Lasso** | **0.435** | **0.343** | **0.485** | **0.152** | **0.756** | 0.99 |
| 15 | baseline | 0 | 0.273 | 0.352 | 0.098 | 0.804 | 0.77 |
| 15 | OLS (selected) | 0.381 | 0.214 | 0.277 | 0.062 | 0.862 | 1.01 |
| 15 | **Lasso** | **0.404** | **0.209** | **0.271** | **0.059** | **0.868** | 1.00 |
| 30 | baseline | 0 | 0.226 | 0.286 | 0.069 | 0.858 | 0.80 |
| 30 | OLS (selected) | 0.378 | 0.175 | 0.226 | 0.041 | 0.891 | 1.02 |
| 30 | **Lasso** | **0.410** | **0.170** | **0.220** | **0.039** | **0.897** | 1.02 |

**July against validation.**
- **July lands close to validation.** The difference from the nested validation score is −0.007, +0.021 and +0.015, so there is no sign of overfitting to the validation months.
- **Ridge ties the Lasso** in July: 0.434, 0.405 and 0.410.
- **Disclosure.** July was scored before the other tracks froze their models. Those July numbers should not inform the other tracks' modelling choices. The MAE column was added after the review, from the same frozen forecasts (`regression/july_test/july_addendum.ipynb`).

### 5.4 Regression Validation, Feature Importance & Signal Decay

<!-- Owner: Cheryl. Source: regression/validation/v4_feature_analysis.py, make_v4_figures.py; results in regression/validation/results/v4_analysis/ -->

This subsection studies the model chosen in 5.2 and 5.3: the `dataset-v4` Lasso in pipeline (iii). It asks three questions:
1. Is the design fit for a linear model, and are its forecasts well behaved?
2. Which feature families carry the forecast?
3. How fast does the information go stale?

**Starting point.** We do not re-tune anything.
- **Rebuild.** Each fold is rebuilt with the run's own `fit_design` and solved at the nested penalty that the run chose for that month, read from `regression/v4/results/experiment_log.csv`.
- **Reproduction.** The rebuilt forecasts reproduce the committed nested $R^2$ (0.4423, 0.3825, 0.3990) to within $5\times10^{-7}$.
- **Convergence.** All 12 fold fits and all 1,476 refits below converged to the duality-gap tolerance.

**Scoring.** Results are on March–June for the liquid 15 names. Every comparison averages losses within each of the 86 sessions first. Its $t$-statistic is clustered by session, with 85 degrees of freedom.

#### 5.4.1 Is the Design Fit for a Linear Model?

**No look-ahead.**
- **The 75 columns that `dataset-v4` adds.** We rebuilt them for all 17 assets from `dataset-v3` truncated at two dates (2021-04-15 12:00 and 2021-06-01 09:45). All 74.6 million cells before each cut are identical to the release.
- **The `dataset-v3` features** passed the same test, starting from the raw files (`check_lookahead.py`).

**Rank and collinearity.** Table 5.7 reports the June training design; the other folds are alike.
- **No exact dependence among features.** The 109 basis features are linearly independent. The one exact relation at $H = 5$ is among four warm-up indicators (5.5, item 7).
- **Strong near-collinearity.** Some VIFs reach 900–1,500. The worst are share and dollar volume over the same window (within-asset $\rho = 0.998$) and the RV windows.
- **Consequence.** Single coefficients cannot be read, as the bootstrap in 5.2 also showed. We therefore measure importance by family and by refitting, not by coefficient size.

**Table 5.7.** June design (training rows), features only unless stated. The condition numbers with indicators are from `regression/v4/results/design_info.csv`.

| | $H=5$ | $H=15$ | $H=30$ |
|---|---|---|---|
| columns incl. missing indicators (indicators) | 146 (37) | 136 (27) | 127 (18) |
| rank / condition number incl. indicators | 145 / $2.3\times10^{12}$ | 136 / $6.1\times10^{5}$ | 127 / $1.2\times10^{5}$ |
| rank of the 109 features / condition number | 109 / $5.4\times10^{4}$ | 109 / $6.1\times10^{4}$ | 109 / $1.1\times10^{5}$ |
| pairs with $\lvert r\rvert > 0.9$ / $> 0.99$ | 17 / 0 | 18 / 0 | 26 / 0 |
| VIF $> 10$ / largest VIF | 47 / 867 | 48 / 924 | 52 / 1,538 |

**Residuals.** These are the out-of-sample residuals, realized minus forecast.
- **Overall.** Mean +0.011, +0.013 and +0.008; standard deviation 0.46, 0.27 and 0.23.
- **Tail at $H = 5$.** The residuals have a long left tail (skew −1.9, excess kurtosis 15.6). It comes from near-zero realized volatility inside the log.
- **Calibration.** The decile means of forecast and outcome agree to within 0.03–0.06. Per-asset Mincer–Zarnowitz slopes lie between 0.92 and 1.09.
- **Heteroskedasticity is moderate.** Residual variance differs by a factor of 2–2.8 across assets and 1.6–2.0 across 30-minute buckets.
- **Autocorrelation.** It is 0.75–0.97 at lag 1 and vanishes at lag $H$ (below 0.015 in absolute value). This is the overlap of consecutive targets, which is why all tests use session-level means.

**Stability.**
- **By month.** Nested $R^2$ by month is 0.431–0.451 at $H = 5$, 0.353–0.401 at $H = 15$ and 0.366–0.429 at $H = 30$. March, the shortest training window, is the weakest month at every horizon.
- **Signs.** Every feature kept in all four folds keeps the same sign in all four, except one at $H = 30$ (20/20, 19/19, 29/30).

**One systematic bias: the level on unusual days.** We sort the validation sessions into terciles by their mean market volatility.
- **The model.** It over-predicts on calm days (residual −0.016 to −0.024) and under-predicts on turbulent days (+0.04 to +0.06).
- **The baseline.** Its bias does not depend on the tercile.
- **Reading.** The model pulls the forecast toward the asset's usual level and reacts too little to a day-level shift in volatility. The residual analysis in 5.4.3 points the same way.

**Verdict.** The design is fit for penalized linear forecasting, under three conditions:
- interpret it by feature family, not by single coefficient;
- test with session-clustered or HAC errors;
- treat level shifts on turbulent days as the main known weakness.

#### 5.4.2 Feature Importance

**Feature families.** We group the 109 columns into 14 economic families, each one idea. For example, the recent-window family covers RV, range, absolute return, bipower, quarticity and midquote RV over 5–60 minutes. A missing-value indicator goes with its column. An indicator shared by columns in several families is removed only when all of them are.

**Three measures, all out of sample.**
- **Permutation (model fixed).** Each row gets the family's values from the same asset, at the same minute, on a random other session. This is the team's `conditional_permutation_index` (following Strobl et al., 2008), with 3 repeats. It measures how much the fitted model uses the family.
- **Drop and refit.** We remove the family and refit the Lasso at the same penalty. This measures the unique value of the family: what no other family can replace.
- **Leave one feature out.** The same refit, one column at a time (109 × 12 refits).

**Table 5.8.** Increase in out-of-sample MSE (%) by feature family. Values in parentheses have $\lvert t\rvert < 2$, and 0 means every coefficient in the family is zero. The last column is the family's mean share of $\sum\lvert\hat\beta\rvert$ over the four folds (features only).

| family (columns) | perm. H=5 | H=15 | H=30 | refit H=5 | H=15 | H=30 | share of \|β\|, H=15 |
|---|---|---|---|---|---|---|---|
| own vol, session to date (1) | 3.66 | 9.03 | 13.76 | 0.68 | 1.85 | 3.46 | 15% |
| own vol, recent windows (18) | 8.31 | 17.33 | 18.58 | 0.65 | 1.74 | 2.80 | 22% |
| market (other assets) (5) | 1.27 | 4.75 | 6.84 | 0.50 | 1.62 | 2.35 | 13% |
| liquidity / spread (13) | 0.61 | 2.92 | 3.54 | 0.48 | 1.46 | 1.73 | 9% |
| trading activity (16) | 2.62 | 6.78 | 8.91 | 0.42 | 1.29 | 1.51 | 12% |
| multi-day vol memory (6) | (0.07) | (0.18) | (0.13) | 0.27 | 0.74 | 1.28 | 4% |
| signed returns / range position (13) | 0.41 | 1.80 | 1.64 | 0.14 | 0.57 | 0.54 | 10% |
| downside / upside variance (9) | 0.16 | 0.39 | 1.30 | (−0.01) | (0.00) | (0.07) | 3% |
| higher moments (6) | (0.04) | (0.04) | 0.02 | (−0.02) | (0.02) | 0.02 | 1% |
| overnight gap (1) | 0 | (0.00) | (−0.00) | (0.00) | (0.00) | (0.02) | 0% |
| jumps (2) | 0 | (0.00) | (0.00) | (0.00) | (−0.00) | (0.01) | 0% |
| order-flow imbalance (8) | (−0.00) | (0.00) | (0.00) | (−0.00) | (0.00) | (0.00) | 0% |
| vol vs time-of-day norm (3) | (0.05) | (0.02) | (0.10) | (0.01) | (−0.02) | −0.09 | 0% |
| calendar (8) | 0 | (−0.00) | (0.09) | 0.19 | (0.20) | (−0.34) | 9% |

![Feature-family importance. Left: the family is permuted and the fitted model kept (bars beyond 12% are cut and labelled). Right: the family is dropped and the Lasso refitted at the same penalty. Faded bars: |t| < 2.](../figures/reg_v4_family_importance.png)

**What the table shows.**
- **Seven families carry unique information at every horizon:** session-to-date volatility, recent volatility, the market level, spreads, activity, multi-day memory and the position of the price in its recent range.
  - Together they are the whole model.
  - Each one's unique value rises with the horizon. For example, the market level is worth 0.5% of MSE at $H = 5$ and 2.4% at $H = 30$.
- **Five families add nothing:** downside/upside variance, higher moments, jumps, the overnight gap and order-flow imbalance. Dropping any of them changes MSE by at most 0.07%.
- **Harmful at $H = 30$.** Volatility relative to its time-of-day norm hurts slightly there (−0.09%, $t = -2.7$).
- **Calendar.** It helps at $H = 5$ (+0.19%, $t = 4.2$). At $H = 30$ dropping it lowers MSE by 0.34%, but with $t = -2.0$.
- **Permutation and refit disagree, for two reasons.**
  - *Collinearity.* The model leans heavily on the recent windows (19% when permuted), but a refit recovers most of that from activity, spreads and the day rate, which also track recent volatility. Only 2.8% is unique.
  - *Slow features.* The permutation swaps in the same asset's value from another session, and a multi-day average barely changes between sessions. The swap therefore understates slow features: multi-day memory looks idle when permuted (0.1%) but is worth 1.3% when removed. For the calendar family the swap changes nothing by construction.
- **Coefficient size is not importance.** The calendar harmonics hold 6–11% of $\sum\lvert\hat\beta\rvert$ but add almost nothing (their coefficients offset one another), and missing indicators hold another 5–11%. A normalized-$\lvert\beta\rvert$ importance chart would mislead here; Table 5.8 should be used instead.

**Single features.** Only 32 of the 109 columns are significant at any horizon, and no single column costs more than 3.5% of MSE.

**Table 5.9.** The eight features that are significant at every horizon (MSE increase in % when dropped).

| feature | family | H=5 | H=15 | H=30 | smallest t |
|---|---|---|---|---|---|
| `log_rv_day_rate` | own vol, session to date | 0.68 | 1.85 | 3.46 | 4.4 |
| `xasset_logrv_mean` | market (other assets) | 0.37 | 1.17 | 1.76 | 3.5 |
| `log_rv_60m` | own vol, recent windows | 0.16 | 0.88 | 1.47 | 7.2 |
| `log_mid_rv_30m` | own vol, recent windows | 0.05 | 0.23 | 0.23 | 4.5 |
| `dist_from_high_15m` | signed returns / range position | 0.02 | 0.12 | 0.04 | 2.8 |
| `dist_from_low_5m` | signed returns / range position | 0.04 | 0.10 | 0.13 | 2.8 |
| `dist_from_high_5m` | signed returns / range position | 0.05 | 0.09 | 0.08 | 3.6 |
| `log1p_ticks_sum_15m` | trading activity | 0.02 | 0.06 | 0.03 | 3.4 |

![Leave-one-feature-out: the eight features significant at every horizon (above the dotted line) and the three whose removal visibly lowers MSE (below).](../figures/reg_v4_lofo.png)

- **The core matches `dataset-v3`.** As in the `dataset-v3` analysis, the day-so-far rate, the market level and the 60-minute RV form the core.
- **What the `dataset-v4` additions contribute.** Of the 28 constructed columns that `dataset-v4` added to the basis:
  - two add measurable unique value: the 30-minute midquote RV (`log_mid_rv_30m`, 0.23% at $H = 15$ and $30$) and the 5-day mean of daily log RV (`log_rv_5d_mean`, 0.26% and 0.50%);
  - one hurts: the 20-day mean (−0.24% at $H = 30$, $t = -2.2$);
  - the rest are near copies of existing columns.

  This is why the `dataset-v4` and `dataset-v3` models score the same within noise (5.2).
- **Harmful near copies.** Removing the 30-minute tick count and the 15-minute share volume lowers MSE at $H = 5$ ($t = -2.9$, $-3.9$). Each is a near copy of a stronger window.

#### 5.4.3 Signal Decay

**By horizon.** Features are more informative about longer horizons.
- **Within-asset rank IC.** For 80% of the features, and for every one of the 30 strongest, the within-asset rank IC with the target is larger at $H = 30$ than at $H = 5$. For example, `log_mid_rv_30m` has 0.62, 0.74 and 0.77, and the day-so-far rate 0.61, 0.72 and 0.74.
- **Why.** The 5-minute target is noisy, which caps every IC there. This matches the rise of unique family value with $H$ in Table 5.8.

**Stale features.** We ask how much is lost when the model's inputs are $k$ minutes old.
- **Setup.**
  - The fitted model is fed every feature as it stood $k$ minutes earlier in the same session. Calendar features stay current.
  - It is scored against the fresh baseline on rows after 10:30, so that every lag exists.
- **Single features (Figure, right).** After 60 minutes, the strongest single features still keep 71–87% of their rank IC with the time-of-day-adjusted $H = 15$ target. Level-type features decay slowest (`log_rv_60m` 0.87, spread level 0.86, day rate 0.83).
- **The whole model (Figure, left) loses its edge much faster.**

**Table 5.10.** Out-of-sample $R^2$ against the fresh baseline when every feature is $k$ minutes old (rows after 10:30, liquid 15).

| $k$ (minutes) | 0 | 1 | 5 | 15 | 30 | 60 |
|---|---|---|---|---|---|---|
| $H=5$ | 0.445 | 0.442 | 0.432 | 0.412 | 0.380 | 0.278 |
| $H=15$ | 0.373 | 0.367 | 0.345 | 0.294 | 0.206 | −0.063 |
| $H=30$ | 0.353 | 0.346 | 0.320 | 0.253 | 0.127 | −0.201 |

![Signal decay. Left: R² of the fitted model fed k-minute-old features. Right: share of single-feature rank IC kept after 60 minutes (H = 15; features that change within a session, with |IC| ≥ 0.1, among the twelve with the largest leave-one-out value).](../figures/reg_v4_signal_decay.png)

**How fast the edge decays.**
- **Half-life.** At $H = 15$ the model keeps 93% of its $R^2$ with 5-minute-old data, 79% at 15 minutes and 55% at 30 minutes. At $H = 30$ the decay is faster still.
- **After an hour, the model does worse than the fresh baseline at $H = 15$ and $30$.**
- **Why single features decay slowly but the model does not.** The slow-moving volatility level that single features keep is also known to the fresh baseline. The model's edge over the baseline is the fresh part of the information.
- **Practical reading.** A one-minute delay costs under 0.01 in $R^2$. A 15-minute delay costs 0.03–0.10.

**Time of day.** Figure (below) repeats the family permutation within each 30-minute bucket at $H = 15$.
- **At the open (9:30–10:00).** Recent windows hold little same-day history and matter least (2.5%). The day-so-far rate (14.5%) and the position in the recent range (4.5%) matter most.
- **From 10:30 on.** The recent windows dominate. Their weight rises into the afternoon and peaks at 27–29% between 14:00 and 15:00, when the market level also peaks (9.7%).
- **In the last bucket.** Every family matters less.

A single linear model has to average over these regimes, and this is an opening for the tree models in Section 6.

![Permutation importance by 30-minute bucket, H = 15, top eight families.](../figures/reg_v4_tod_importance.png)

**What the model leaves behind.** The within-asset rank IC between each feature and the out-of-sample residual is at most 0.054, so the model uses the linear information well. The largest leftovers:
- **Daily volatility level:** `log_rv_prev_day` and `log_rv_5d_mean` (0.05 at every $H$) and `log_rv_60m` (0.05 at $H = 15$).
- **Spread level at $H = 5$:** 0.045.
- **Time of day at $H = 15$ and $30$:** `minutes_since_open`, 0.04.

These features already enter the model linearly. A residual IC therefore means their true effect is nonlinear or depends on the regime, which is consistent with the turbulent-day bias in 5.4.1.

**Implications for the tree models.**
- **Benchmark.** The linear benchmark uses its features close to fully, and the families that matter are few. Gains for trees should come from nonlinearity and interactions, not from more columns:
  - the day-level volatility regime (the turbulent-day bias and the residual IC of the multi-day level);
  - the open, where the useful mix of features differs most;
  - the market level in the afternoon.
- **Importance.** Report tree importance by family with refit or permutation ablation, not by gain or by coefficient size. As Table 5.8 shows, both mislead under this collinearity.
- **Feature pruning.** Post hoc, five families could be pruned for a linear model at no cost: downside/upside variance, higher moments, jumps, the overnight gap and order-flow imbalance. The chosen model keeps them, since the basis was fixed in advance (5.1). For trees they may still matter through interactions, so check them before dropping them there.

**Limitations.**
- **One fitted model.** The ablation uses the chosen Lasso at fixed penalties. A different penalty would move weight among near copies, but not between families.
- **The permutation is conditional.** It understates slow-moving features, so the refit column of Table 5.8 is the measure to rely on.
- **Forward fill across the open (causal, not look-ahead).** The data cleaning forward-fills prices across the session boundary in a few cases: 4 asset-sessions for trades (NET) and 7 for quotes (ABR, USX). In those sessions the overnight gap is zero and the first fresh return absorbs the gap. Within sessions, carried prices give zero returns in 62% of TGP's minutes and 46% of USX's. TGP and USX are excluded from the liquid-15 scores.
- **Sample.** Six months of 2021, one market regime.

### 5.5 Discussion & Limitations

1. **The features matter far more than the estimator.**
   - Recalibrating the baseline alone gives $R^2 \approx 0.18$.
   - Adding volatility memory, the HAR idea, raises it to 0.34.
   - OLS, Ridge and Lasso then differ by about 0.01.
2. **Shrinkage helps only a little here.**
   - **Why.** With 175k–600k training rows and about 100 columns, OLS variance is already small.
   - **Where shrinkage helps.** The Lasso's gain over the selected OLS on `dataset-v3` comes from keeping many groups that each add a little: together about 0.01, which the 0.002 rule rejected one at a time. Shrinkage matters most in the per-asset pipeline, where it rescues OLS.
3. **The selection was honest.** Nested scores sit within 0.005 (`dataset-v3`) and 0.010 (`dataset-v4`) of the scores at the penalty chosen on all four months, and July lands close to validation.
4. **Inference must respect overlap.**
   - Consecutive targets share up to $H - 1$ minutes, and assets move together.
   - Day-clustered standard errors are about 3.8 times the classical ones.
   - We therefore select by out-of-sample error and test with Diebold–Mariano on daily losses, not with coefficient $p$-values.
5. **The remaining errors.**
   - **Short-horizon noise.** At $H = 5$, much of the error is sampling noise in RV itself (Section 4.2).
   - **Late-afternoon bias.** In July all linear models over-predict by about 0.05–0.10 between roughly 14:00 and 15:30.
   - **Day-level shifts.** On March–June the chosen Lasso under-predicts the most turbulent third of days by 0.04–0.06 and over-predicts the calmest third by about 0.02 (Section 5.4.1).
   - **Stale inputs.** The model's edge over the baseline decays quickly with data latency: at $H = 15$ it keeps 79% of its $R^2$ with 15-minute-old features and 55% with 30-minute-old features (Section 5.4.3).
6. **Later team features were checked post-hoc** on March–June only, against the replacement rule. None meets it, so the chosen model stands.
   - **Interaction terms:** score change −0.0001.
   - **Log features:** score change up to +0.0002.
   - **The trees' 173 columns** (Section 6), with the same within Lasso, preprocessing and nested penalties:
     - **Rule score:** +0.00197 (0.4099 against 0.4080, liquid 15, mean over $H$), just short of the 0.002 bar. It is better in 3 of 4 months (June only by 0.0001), and most of the gain is in March, the fold with the least training data.
     - **Equal-17 $R^2$:** 0.439, 0.392 and 0.404, against 0.439, 0.388 and 0.401.
     - **Significance:** no Diebold–Mariano test on pooled Liquid-15 or All-17 daily losses reaches the 5% level (all $\lvert t\rvert < 1.95$).
     - **Forecasts:** they correlate 0.999 with the chosen Lasso's.
     - **Solver:** 26 of 555 path fits hit the sweep limit (4 of 555 for the basis), all at penalties at least 6 times below those chosen.

     The raw levels thus add at most a small gain within noise. Their main effect is a singular design, which is why the linear track keeps the basis. This matches Section 5.4.2 from the other side: removing any of five basis families changes MSE by at most 0.07%. The Lasso is insensitive to redundant columns in both directions.
7. **Solver and design checks.**
   - **Sweep limit.** Coordinate descent hit its sweep limit only at penalties at least 10 times below the chosen ones. On `dataset-v4` this happened in pipeline (iii) in 4 of 555 path fits, and in none of the 108 fits behind the reported forecasts.
   - **Duplicate indicators.** Duplicate missing-value indicators on `dataset-v3` moved Lasso forecasts by at most $10^{-6}$.
   - **Rank.** On `dataset-v4`, the $H = 15$ and $30$ designs are full rank. At $H = 5$, one exact relation remains among four warm-up indicators, and the Lasso is unaffected by it.
8. **Short July sample.** July has 21 trading days, and AMZN, NET, TSLA and USX have only 8. Per-asset July results and July DM tests are therefore noisy. They are reported with Student-$t$ $p$-values on 20 degrees of freedom (Harvey, Leybourne, & Newbold, 1997).

Source: `regression/regression_report.pdf`; `regression/OLS/`, `regression/lasso/`, `regression/ridge/`, `regression/july_test/` and `regression/v4/` (notebooks and `results/` CSVs). The three-slice table is from `regression/v4/eval_slices.py` (`results/eval_slices_POSTHOC.csv`). The 173-column check is from `regression/v4/posthoc_all173.py` (`results/all173_*_POSTHOC.csv`).
