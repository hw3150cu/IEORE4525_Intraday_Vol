## 4. Validation Protocol & Historical-Volatility Baseline


### 4.1 Walk-Forward Validation, Embargo & Lockbox Governance
As part of our data pipeline, we developed a suite of data methodologies to assist our research in creating, implementing, testing, and tuning our models for quantitative predictions and classifications. Specifically, we implemented some of the following useful approaches:
* Based on the project instructions, we utilized 4 training/validation folds paired with one final train/test fold. The provided training and validation/test periods consist of an expanding monthly walk-forward splits month-by-month with a gap of $H$ minutes between the training and validation set. Due to the potential for lookahead bias, we cannot just use random splits, since it is important to avoid lookahead bias and to maintain the integrity of the time series.
* The final evaluation used January through June 2021 for training and July 2021 for testing. The team froze the official five-model lineup before scoring it on July data (Section 8). Earlier July evaluations included the dataset-v3 linear models (Section 5.3) and the untuned XGBoost models used to check the scoring and reporting workflow (Section 6.1).
* For comparisons between the modes, we utilize three training pipelines:
  - Per-Asset Comparisons
  - Pooled Comparisons
  - Pooled Comparisons With Asset Effects / Normalized Features

### 4.2 Historical-Volatility Benchmark

**Forecast.** With one-minute log returns $r_t = \log(P_t / P_{t-1})$, computed within a session, the target and the baseline forecast are

$$
y_{t,H} = \log\Big(\sqrt{\textstyle\sum_{j=1}^{H} r_{t+j}^2} + \varepsilon\Big),
\qquad
\hat y^{\text{base}}_{t,H} = \log\Big(\sqrt{\textstyle\sum_{j=0}^{H-1} r_{t-j}^2} + \varepsilon\Big),
\qquad \varepsilon = 10^{-5}.
$$

The forecast is the realized volatility of the previous $H$ minutes. It has no fitted parameters and uses only information available at time $t$. It is the benchmark of assignment §5.1, and out-of-sample $R^2$ for every later model is defined against it, on the same rows:

$$
R^2_{\text{OOS}} = 1 - \frac{\sum (y - \hat y)^2}{\sum (y - \hat y^{\text{base}})^2}.
$$

**Evaluation.** The baseline is scored on the walk-forward validation months March–June 2021 (Section 4.1); July 2021 is not used. It has no parameters, so only the classification thresholds below are fitted, on each fold's training months.

**Scored rows.** Every model is scored on the rows where the forward target is valid (`target_valid_h{H}`) and the baseline's backward window exists. That is 542,690, 514,190 and 471,440 rows for $H = 5, 15, 30$. Using the same rows makes every out-of-sample $R^2$ against the baseline a like-for-like comparison.

**Liquid and all-asset results.** TGP and USX trade thinly: 22% and 12% of their 5-minute forward windows contain no price change, so the target sits at $\log\varepsilon \approx -11.5$. These two assets dominate squared-error averages: they account for 74%, 60% and 36% of the baseline's pooled squared error at $H = 5, 15, 30$. The linear track's model selection (Section 5) uses the 15 liquid assets.

**Three evaluation slices.** Following the team's alignment (issue #44), models are compared on three slices of the same rows:
1. **All-17 equal-weight**, the team's headline. Each asset's own $R^2_{\text{OOS}}$ against the baseline, computed over its March–June rows, is averaged with weight 1/17. $R^2$ has no scale, so each asset really counts 1/17. A mean of per-asset RMSE would not do this: TGP's and USX's RMSE is about 5 times the median of the other 15 at $H = 5$ (2.16 and 1.90 against 0.41 for the chosen Lasso).
2. **All-17 pooled:** $R^2_{\text{OOS}}$ over all rows of all 17 assets.
3. **Liquid-15 pooled:** $R^2_{\text{OOS}}$ over all rows of the 15 liquid assets.

The baseline has $R^2_{\text{OOS}} = 0$ in every slice by construction. Its equal-weight mean RMSE is 0.862, 0.435 and 0.325.

**Metrics.**
- MAE and RMSE on log RV.
- Bias, $\overline{\hat y - y}$.
- QLIKE, $e^{2d} - 2d - 1$ with $d = y - \hat y$ (Patton, 2011). We report the median, because two illiquid assets dominate the mean.
- Spearman rank correlation.
- The Mincer–Zarnowitz regression $y = a + b\,\hat y$. An unbiased, well-scaled forecast has $b = 1$.

**Table 4.1.** Historical-volatility baseline, walk-forward validation March–June 2021, log-RV scale.

| $H$ | assets | MAE | RMSE | bias | QLIKE (median) | Spearman | MZ slope $b$ | MZ $R^2$ |
|---|---|---|---|---|---|---|---|---|
| 5 | all 17 | 0.617 | 1.128 | +0.012 | 0.286 | 0.600 | 0.40 | 0.16 |
| 5 | liquid 15 | 0.450 | 0.618 | +0.013 | 0.251 | 0.666 | 0.63 | 0.41 |
| 15 | all 17 | 0.315 | 0.509 | +0.034 | 0.108 | 0.793 | 0.69 | 0.50 |
| 15 | liquid 15 | 0.269 | 0.345 | +0.034 | 0.095 | 0.827 | 0.81 | 0.70 |
| 30 | all 17 | 0.250 | 0.340 | +0.065 | 0.075 | 0.846 | 0.79 | 0.71 |
| 30 | liquid 15 | 0.226 | 0.290 | +0.065 | 0.067 | 0.868 | 0.83 | 0.77 |

**Top-decile classification.**
- **Label:** $\mathrm{RV}_{t,H}$ at or above its asset's 90th percentile, with the threshold fitted on each fold's training rows.
- **Baseline score:** backward RV divided by that threshold, flagged at a score of at least 1.

**Table 4.2.** Baseline top-decile classification, March–June 2021, all 17 assets.

| $H$ | base rate | PR-AUC | recall | precision |
|---|---|---|---|---|
| 5 | 0.062 | 0.399 | 0.454 | 0.406 |
| 15 | 0.048 | 0.539 | 0.634 | 0.455 |
| 30 | 0.038 | 0.581 | 0.725 | 0.408 |

The baseline ranks well: its PR-AUC is about 6–15 times the base rate. It gives a ranking rather than a probability, so calibration is assessed only for the learned models (Section 5.3).

![Baseline error by 30-minute bucket, liquid 15. The baseline over-predicts after the open and under-predicts into the close. H = 30 has no forecast in the first bucket, because a full backward window is not yet available.](../figures/base_error_by_time_of_day.png)

![Baseline RMSE by asset, H = 15. TGP and USX are far above the other assets.](../figures/base_rmse_by_asset_h15.png)

**What the baseline gets wrong.** These are the gaps the learned models have to close.

1. **It over-reacts.** The Mincer–Zarnowitz slope is below 1 at every horizon: 0.63, 0.81 and 0.83 on the liquid assets. Volatility mean-reverts, so high recent volatility is followed by somewhat lower volatility, and low by higher. Shrinking the forecast toward a longer-run level would already help.
2. **The look-back is too short.** A 30-minute backward window rescaled by $\sqrt{H/30}$ beats the same-length window at every horizon. At $H = 5$ it cuts RMSE by 19% (0.632 to 0.513, liquid assets, on the rows where every look-back up to 60 minutes exists), because a five-return estimate is mostly noise.
3. **It ignores the intraday pattern.** At $H = 15$ the bias is +0.20 in the first half hour, while volatility decays from the open. In the last half hour it is −0.10 at $H = 15$ and −0.15 at $H = 30$, while volatility rises into the close.
4. **It ignores the market regime.** Ranking is best in turbulent markets (Spearman 0.83 at $H = 15$), but there the baseline over-predicts by about 10% as market-wide spikes decay.
5. **Short horizons are inherently noisy.** Under Gaussian returns, the sampling error of log RV from $H$ returns is about $1/\sqrt{2H}$: 0.35, 0.19 and 0.13. The forecast and the target are both such estimates, so even perfect knowledge of volatility leaves the baseline an RMSE floor of about 0.49, 0.27 and 0.19. The observed values are 0.62, 0.35 and 0.29. Absolute gains at $H = 5$ will therefore be limited for every model.
6. **Illiquid assets dominate averages.** TGP and USX have RMSE of 1.35 and 0.86 at $H = 15$, against 0.30–0.41 for the other 15 assets. They raise mean QLIKE from 0.28 to 206.

**Stability across folds.** At $H = 15$ (all 17 assets), Spearman correlation stays between 0.75 and 0.80 across the four folds. RMSE drifts from 0.45 in March to 0.53–0.55 in May and June.

**Limitations.** The baseline is undefined in the first $H$ minutes of each session, so those minutes are excluded from scoring for every model. The noise floor assumes Gaussian returns with constant volatility within the window, and fat tails only raise it. The volatility regimes are reporting strata computed on validation rows, not predictors.

Source: `baseline/historical_vol_baseline.ipynb`, `baseline/results/`, `baseline/baseline_report.pdf`.
