# OLS feature-selection protocol

Written on 6 Dec 2026, before any regression was fitted. Every choice below is fixed in advance. Anything changed after seeing results is logged in the "Deviations" section at the end, with the reason.

## Why a protocol

A feature set picked by trying many combinations on the same validation data will look better than it is. Each extra choice (which features, which transform, which threshold, which horizon to report) is a "researcher degree of freedom", and the best of many tries is biased upward even when no single fit peeks at the future. This protocol limits those choices, records every model that is evaluated, and measures how much optimism the selection itself adds.

## 1. Data and rows

- Dataset: `build/dataset/feature_dataset_all.parquet` (release dataset-v3).
- Horizons: H = 5, 15, 30 minutes. Target `target_h{H}` = log(RV + 1e-5).
- Rows scored: `target_valid_h{H}` true and `rv_{H}m` present. These are exactly the baseline rows, so every comparison is like-for-like.
- Training rows: the same filter, on each fold's training months, all 17 assets.
- Primary results use the 15 liquid assets; all 17 are reported as secondary.

## 2. Folds and the lockbox

- Expanding monthly walk-forward with a 30-minute embargo (`monthly_walk_forward_splits`). Each validation month's model trains on every earlier month.
- Selection months: March, April, May, June 2021.
- February is used only as an inner validation month in the nested check (section 6).
- July 2021 is the lockbox. It is not loaded for modelling until the final model of the whole regression section (OLS, Ridge, Lasso) is frozen, and it is scored once.

## 3. Preprocessing (fixed, not tuned)

Every statistic is estimated on the fold's training rows only, then applied to validation.

1. Row-wise transforms (no fitted parameters): `log(x + 1e-5)` for volatility, range and spread levels; `log1p` for volume and tick counts; `log(x + 0.01)` for ratios; `log(|x| + 1e-5)` for absolute returns. Signed and bounded features are left as they are.
2. Two engineered features:
   - day volatility rate: `log(rv_day_so_far + 1e-5) - 0.5 log(minutes_since_open)`, because the raw cumulative sum grows with time of day;
   - market volatility × session progress: `xasset_logrv_mean × minutes_since_open / 390`. This replaces the raw-scale interaction, which moves when asset coverage changes.
3. Winsorize every continuous feature at its training 0.5% and 99.5% quantiles.
4. Asset effects: demean the target and every feature by its training mean per asset (the within estimator, which is equivalent to asset dummies). An asset with fewer than 2,000 training rows uses the pooled training mean.
5. Missing values: set to the asset's training mean (0 after demeaning) and add a 0/1 indicator for every feature missing in more than 0.1% of training rows. Indicators that are identical within a group are deduplicated.
6. Standardize with training standard deviations.
7. Exact duplicates are dropped by design: `_mean_` columns (equal to `_sum_` / window), `value_*` (log value = log volume + log price), raw `xasset_rv_mean` and its session interaction, and `xasset_count`.

## 4. The model space: 1 anchor + 8 groups

Selection is over groups, not single features. 8 groups give 2^8 = 256 possible models instead of 2^80, and each group is one economic hypothesis.

| group | hypothesis | features |
|---|---|---|
| anchor (always in) | recalibrated baseline | log rv_{H}m |
| memory | volatility has long memory (HAR) | log rv_5m, rv_15m, rv_30m, rv_60m, day volatility rate |
| seasonal | intraday U-shape, weekday effect | tod sin/cos (3 harmonics), weekday dummies |
| market | market-wide volatility spills over | xasset log-RV mean and dispersion, return dispersion, abs market return, market vol × session |
| daily_lag | yesterday at this minute | log rv{5,15,30}m_lag1d, log rv_tod_ratio_{5,15,30}m |
| range | high-low range is a second volatility estimate | log range_{5,15,30}m |
| activity | trading activity leads volatility | log1p ticks and volume (5/15/30m), log avg trade size, volume acceleration, log volume_tod_ratio |
| liquidity | wide or unstable spreads signal stress | log spread level/mean/std, spread z-scores, quote imbalances, stale flags |
| return_shape | asymmetry and tail shape | signed ret_15m, log abs returns, realized skew/kurtosis, return autocorrelation, vol ratios, distance from high/low, abs overnight gap |

## 5. Selection rule

- Estimator: OLS (least squares), one pooled model per horizon, refitted for every fold.
- Score: out-of-sample R² against the baseline on the same rows, R²_oos = 1 - SSE_model / SSE_baseline, on liquid assets. A model's score is the average over H = 5, 15, 30 of R²_oos pooled across the selection months. One feature set serves all three horizons.
- Forward stepwise over groups, starting from the anchor. A candidate group is eligible only if:
  - it raises the score by at least 0.002, and
  - it improves the per-month score (averaged over H) in at least 75% of the selection months, rounded up (3 of 4).
  
  The eligible group with the largest gain is added; stop when none is eligible.
- The threshold and the 75% rule are parsimony rules, chosen now: a group must help clearly and consistently, not just on average.

## 6. Honest estimate of the selection (nested walk-forward)

For each month k in March to June, run the same selection using only the months before k (from February), then score the chosen set on month k. This mimics what we could have done in real time. The gap between this nested score and the score of the set chosen on all four months measures selection optimism. The nested score is the number to quote.

## 7. Reported alongside (not used to select)

- The fixed ladder in the order of the table above (cumulative), to show where gains come from.
- The kitchen-sink model with all groups.
- Per horizon: RMSE, OOS R², median QLIKE, Spearman, Mincer-Zarnowitz slope; liquid 15 and all 17; per month.
- Diebold-Mariano test of squared-error loss against the baseline, on daily averages (handles overlapping targets and cross-asset correlation), with Newey-West variance (5 lags).
- Coefficients of the selected model in every fold (stability), and standard errors clustered by trading day for the June model.
- Bias by time of day against the baseline.
- One declared sensitivity: the selected set trained on the 15 liquid assets only.

## 8. Disclosure

Every (feature set, month, horizon) evaluation is appended to `results/experiment_log.csv`. The report states the number of distinct feature sets evaluated.

## Deviations

None so far.

## Lockbox disclosure

Before this protocol was written, an exploratory profile of the dataset printed the median `target_h15` for every month, including July and August 2021 (July: −6.04). No July features, forecasts or errors were computed, and no choice in this protocol used that number. All feature-group design came from January–February data.

## Post-hoc checks (run after the results, not used to change the model)

- Winsorizing within asset (after demeaning) instead of pooled was tested because pooled limits clip up to 8% of some assets' rows (NIO volume, UBS day rate, TGP trade size). It scored slightly worse (selected model R² 0.437 / 0.371 / 0.379 vs 0.438 / 0.374 / 0.383), so the protocol's choice stands.
