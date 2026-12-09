# Feature Engineering Appendix — Full Screening Tables, Formulas & Diagnostics

This appendix holds the complete statistical evidence, exact formulas, clustering maps, distributional/censoring audits, inner-fold ablation tables, and reproducibility procedures summarized in [`docs/features.md`](features.md).

> **Sample discipline (binding).** Every number below was computed strictly on **January–February 2021** (`[2021-01-01, 2021-03-01)` America/New_York; `188,853` rows across 16 assets; `COIN` absent before its April 2021 IPO). March–June 2021 validation months and July 2021 lockbox test month were never read.

---

## Appendix A — Raw 98-Feature Screening (`dataset-v3`)

Source: `scripts/run_feature_screening.py` → `analysis/feature_screen_ic.csv`, `analysis/feature_clusters.csv`.

### A.1 Scope & Method

| Item | Value |
|---|---|
| Source artifact | `dataset-v3` feature parquet (`873,103` rows × `109` columns) |
| Training sample | **188,853 rows × 98 features**, `2021-01-04 09:30` → `2021-02-26 16:00` ET |
| Assets in sample | 16 (`COIN` lists 2021-04-14) |
| Valid target rows | H=5: `186,437` · H=15: `181,607` · H=30: `174,362` |
| Feature composition | `98` = 81 intraday + 7 cross-asset + 8 calendar + 2 staleness indicators |

- **Univariate rank IC**: Spearman correlation (Pearson on average ranks, no SciPy required) on valid target rows with `≥ 200` finite pairs and non-constant inputs; reported both pooled across assets and as the **median of the 16 per-asset H=15 ICs**.
- **Redundancy clustering**: Within-asset pairwise Pearson correlation (`min_periods=200`), clipped to `±(1 − 1e-12)`, Fisher-z transformed (`atanh`), combined via **median** across assets, and inverted (`rho = tanh(median(atanh(r)))`). Greedy seed clustering sorts features by `|IC_15|` descending and assigns each feature to the first existing seed with `|rho| ≥ 0.85`.
- **Dead-feature rule**: `|IC| < 0.01` at all three horizons **and** (`overall NaN ≥ 5%` or `worst-per-asset NaN ≥ 10%`).
- **Missingness overview**: 87/98 features have ≥1 NaN (median NaN rate **3.58%**). Highest overall NaN rates: `rv_60m` 15.35%, `rv_tod_ratio_30m` 10.73%, `rv30m_lag1d` 10.73%, `xasset_*` level/dispersion 8.81%, `ret_30m`/`rv_30m` 7.67%. Highest worst-per-asset NaN: `qa_volume_imbalance` **33.88%** (TGP), `xasset_*` 16.49% (AMZN). Staleness indicators have 0% NaNs but are constant in 7–8 assets on valid H=15 rows.

### A.2 Top-20 Univariate Rank ICs (Raw Features)

#### H = 5 (`186,437` valid rows)

| Rank | Feature | IC | NaN | Rank | Feature | IC | NaN |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | `rv_30m` | +0.700 | 7.7% | 11 | `dist_from_high_30m` | −0.405 | 7.4% |
| 2 | `rv_15m` | +0.694 | 3.8% | 12 | `xasset_logrv_mean` | +0.400 | 8.8% |
| 3 | `rv_60m` | +0.681 | 15.3% | 13 | `dist_from_high_15m` | −0.396 | 3.6% |
| 4 | `range_15m` | +0.671 | 3.6% | 14 | `xasset_rv_mean` | +0.389 | 8.8% |
| 5 | `range_30m` | +0.671 | 7.4% | 15 | `rv_day_so_far` | +0.383 | 0.3% |
| 6 | `range_5m` | +0.641 | 1.0% | 16 | `dist_from_high_5m` | −0.364 | 1.0% |
| 7 | `rv_5m` | +0.614 | 1.3% | 17 | `dist_from_low_15m` | +0.359 | 3.6% |
| 8 | `rv30m_lag1d` | +0.565 | 10.7% | 18 | `dist_from_low_30m` | +0.350 | 7.4% |
| 9 | `rv15m_lag1d` | +0.558 | 7.0% | 19 | `dist_from_low_5m` | +0.343 | 1.0% |
| 10 | `rv5m_lag1d` | +0.488 | 4.5% | 20 | `minutes_since_open` | −0.340 | 0.0% |

#### H = 15 (`181,607` valid rows)

| Rank | Feature | Pooled IC | Per-Asset Median IC | NaN | Rank | Feature | Pooled IC | Per-Asset Median IC | NaN |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | `rv_30m` | +0.831 | +0.729 | 7.7% | 11 | `rv_day_so_far` | +0.485 | +0.031 | 0.3% |
| 2 | `rv_60m` | +0.823 | +0.695 | 15.3% | 12 | `dist_from_high_30m` | −0.468 | −0.378 | 7.4% |
| 3 | `rv_15m` | +0.812 | +0.721 | 3.8% | 13 | `dist_from_high_15m` | −0.452 | −0.370 | 3.6% |
| 4 | `range_30m` | +0.780 | +0.667 | 7.4% | 14 | `xasset_logrv_mean` | +0.438 | +0.658 | 8.8% |
| 5 | `range_15m` | +0.773 | +0.674 | 3.6% | 15 | `xasset_rv_mean` | +0.424 | +0.648 | 8.8% |
| 6 | `range_5m` | +0.721 | +0.663 | 1.0% | 16 | `spread_std_15m` | +0.419 | +0.527 | 3.6% |
| 7 | `rv_5m` | +0.701 | +0.621 | 1.3% | 17 | `spread_std_30m` | +0.419 | +0.546 | 7.4% |
| 8 | `rv30m_lag1d` | +0.685 | +0.439 | 10.7% | 18 | `dist_from_low_15m` | +0.410 | +0.295 | 3.6% |
| 9 | `rv15m_lag1d` | +0.667 | +0.448 | 7.0% | 19 | `dist_from_low_30m` | +0.407 | +0.266 | 7.4% |
| 10 | `rv5m_lag1d` | +0.571 | +0.403 | 4.5% | 20 | `dist_from_high_5m` | −0.402 | −0.367 | 1.0% |

#### H = 30 (`174,362` valid rows)

| Rank | Feature | IC | NaN | Rank | Feature | IC | NaN |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | `rv_30m` | +0.862 | 7.7% | 11 | `rv_day_so_far` | +0.527 | 0.3% |
| 2 | `rv_60m` | +0.860 | 15.3% | 12 | `dist_from_high_30m` | −0.479 | 7.4% |
| 3 | `rv_15m` | +0.837 | 3.8% | 13 | `dist_from_high_15m` | −0.462 | 3.6% |
| 4 | `range_30m` | +0.801 | 7.4% | 14 | `spread_std_30m` | +0.444 | 7.4% |
| 5 | `range_15m` | +0.791 | 3.6% | 15 | `spread_std_15m` | +0.442 | 3.6% |
| 6 | `range_5m` | +0.735 | 1.0% | 16 | `xasset_logrv_mean` | +0.436 | 8.8% |
| 7 | `rv30m_lag1d` | +0.718 | 10.7% | 17 | `xasset_rv_mean` | +0.422 | 8.8% |
| 8 | `rv_5m` | +0.715 | 1.3% | 18 | `dist_from_low_15m` | +0.421 | 3.6% |
| 9 | `rv15m_lag1d` | +0.696 | 7.0% | 19 | `dist_from_low_30m` | +0.421 | 7.4% |
| 10 | `rv5m_lag1d` | +0.590 | 4.5% | 20 | `spread_mean_5m` | +0.415 | 1.0% |

### A.3 Pooled vs. Per-Asset IC Dispersion (H = 15)

| Feature | Pooled IC | Per-Asset Median IC | Gap (pooled − median) | Confound |
|---|---:|---:|---:|---|
| `value_{mean,sum}_30m` | +0.016 | +0.544 | −0.528 | Cross-ticker price/scale level |
| `value_{mean,sum}_15m` | +0.029 | +0.549 | −0.519 | Cross-ticker price/scale level |
| `value_{mean,sum}_5m` | +0.041 | +0.524 | −0.482 | Cross-ticker price/scale level |
| `rv_day_so_far` | +0.485 | +0.031 | +0.454 | Session clock drift (`+0.5 log t`); rescued by `log_rv_day_rate` |
| `ticks_{sum,mean}_30m` | +0.259 | +0.620 | −0.361 | Cross-ticker activity scale |
| `ticks_{sum,mean}_15m` | +0.267 | +0.605 | −0.337 | Cross-ticker activity scale |
| `volume_mean_30m` | +0.255 | +0.565 | −0.311 | Cross-ticker share scale |
| `Bid-Ask / Trade Stale Indicator` | +0.177 / +0.118 | −0.036 / −0.103 | sign flip | Volatile small-caps (e.g., TGP) are staler cross-sectionally |

### A.4 Raw Redundancy Clusters (68 = 15 Multi-Member + 53 Singletons)

#### Multi-member clusters (15)

| # | Seed | `\|IC15\|` | Size | Mean `\|ρ\|` | Members |
|---:|---|---:|---:|---:|---|
| 0 | `rv_30m` | 0.831 | 4 | 0.854 | `rv_30m`, `rv_60m`, `rv_15m`, `range_30m` |
| 2 | `range_5m` | 0.721 | 2 | 0.881 | `range_5m`, `rv_5m` |
| 3 | `rv30m_lag1d` | 0.685 | 2 | 0.917 | `rv30m_lag1d`, `rv15m_lag1d` |
| 8 | `xasset_logrv_mean` | 0.438 | 2 | 0.950 | `xasset_logrv_mean`, `xasset_rv_mean` |
| 9 | `spread_std_15m` | 0.419 | 3 | 0.835 | `spread_std_15m`, `spread_std_30m`, `spread_std_5m` |
| 13 | `spread_mean_5m` | 0.388 | 2 | 0.870 | `spread_mean_5m`, `spread_mean_15m` |
| 18 | `rv_tod_ratio_30m` | 0.364 | 2 | 0.886 | `rv_tod_ratio_30m`, `rv_tod_ratio_15m` |
| 21 | `ticks_mean_5m` | 0.272 | 8 | 0.862 | `ticks_{mean,sum}_5m`, `volume_{mean,sum}_5m`, `ticks_{mean,sum}_15m`, `value_{mean,sum}_5m` |
| 24 | `volume_mean_15m` | 0.263 | 8 | 0.942 | `volume_{mean,sum}_{15,30}m`, `value_{sum,mean}_{15,30}m` |
| 25 | `ticks_mean_30m` | 0.259 | 2 | 1.000 | `ticks_mean_30m`, `ticks_sum_30m` |
| 44 | `ret_15m` | 0.039 | 2 | 0.995 | `ret_15m`, `mid_ret_15m` |
| 48 | `mid_ret_5m` | 0.026 | 2 | 0.985 | `mid_ret_5m`, `ret_5m` |
| 55 | `vol_ratio_5_30` | 0.019 | 2 | 0.869 | `vol_ratio_5_30`, `vol_ratio_5_15` |
| 58 | `mid_ret_1m` | 0.011 | 2 | 0.930 | `mid_ret_1m`, `ret_1m` |
| 64 | `spread_zscore_30m` | 0.005 | 2 | 0.950 | `spread_zscore_30m`, `spread_zscore_15m` |

*(Clusters #21, #24, #25 form one 18-feature activity family with mean cross-block `|ρ| = 0.806`, max `0.965`. Sensitivity checks: mean Fisher-z → 66 clusters; per-asset Spearman → 67 clusters; observation-weighted Fisher-z → 66 clusters. Full map in `analysis/feature_clusters.csv`.)*

#### Near-threshold pairs to collapse in compact linear baselines

`range_15m`–`rv_15m` (`0.866`), `dist_from_high_15m`–`30m` (`0.847`), `dist_from_low_15m`–`30m` (`0.827`), `spread_mean_30m`–`15m` (`0.950`), `spread`–`spread_std_5m` (`0.833`), `avg_trade_size_mean_15m`–`30m` (`0.810`), `qa_ticks_imbalance_mean_15m`–`30m` (`0.836`), `qa_volume_imbalance_mean_15m`–`30m` (`0.808`), `qa_volume_imbalance`–`qa_ticks_imbalance` (`0.799`), `rv5m_lag1d`–`rv15m_lag1d` (`0.819`).

#### Dead & zero-signal raw features (`|IC| < 0.01` at H=5, 15, 30)

| Feature | IC H=5 | IC H=15 | IC H=30 | NaN Rate | Classification |
|---|---:|---:|---:|---:|---|
| `spread_zscore_30m` | +0.0036 | +0.0050 | +0.0021 | 7.48% | **Dead** |
| `spread_zscore_15m` | −0.0044 | −0.0044 | −0.0067 | 4.03% | Zero-signal |
| `qa_volume_imbalance_mean_15m` | +0.0058 | +0.0081 | +0.0068 | 3.59% | Zero-signal |
| `rskew_15m` | −0.0026 | −0.0030 | −0.0063 | 1.86% | Zero-signal |
| `qa_volume_imbalance_mean_5m` | +0.0037 | +0.0034 | +0.0012 | 1.23% | Zero-signal |
| `spread_chg_1m` | −0.0079 | −0.0062 | −0.0066 | 0.26% | Zero-signal |
| `day_of_week` | +0.0027 | +0.0038 | +0.0039 | 0.00% | Zero-signal |

*(Also borderline: `qa_volume_imbalance` with `|IC15| = 0.0103`, per-asset median `−0.002`, and 33.9% NaN on TGP.)*

---

## Appendix B — Log & Normalized Transforms (PR #30, 53 Columns)

Source: `intraday_vol/modeling/transforms.py`, `intraday_vol/modeling/normalization.py`, `scripts/screen_log_normalized_features.py` → `analysis/log_norm_screen_janfeb.csv`, `analysis/log_norm_inner_ridge_janfeb.csv`.

### B.1 Exact Formulas (`EPS = 1e-5`, `RATIO_EPS = 1e-2`, `SESSION_MINUTES = 390.0`)

Every transform is strictly row-wise, float64, NaN-preserving, coerces domain violations (`< 0`, `minutes_since_open < 1`) to `NaN`, and never emits `±inf`.

| Group | Count | Output Columns | Formula |
|---|---:|---|---|
| `log_rv` | 8 | `log_rv_{5,15,30,60}m`, `log_rv{5,15,30}m_lag1d`, `log_rv_day_rate` | `log(rv + EPS)`; `log(rv_day_so_far + EPS) - 0.5 * log(minutes_since_open)` (`NaN` if `minutes < 1`) |
| `log_range` | 6 | `log_range_{5,15,30}m`, `log_range_to_rv_{5,15,30}m`† | `log(range + EPS)`; `log(range + EPS) - log(rv + EPS)` |
| `log_diurnal_ratios` | 6 | `log_rv_tod_ratio_{5,15,30}m`, `log_vol_ratio_{5_15,5_30,15_30}`† | `log(rv_tod_ratio + RATIO_EPS)`; `log(rv_short + EPS) - log(rv_long + EPS)` |
| `log_cross_asset` | 2 | `log_rv_rel_market_15m`†, `xasset_logrv_mean_x_session` | `log(rv_15m + EPS) - xasset_logrv_mean`; `xasset_logrv_mean * minutes_since_open / 390` |
| `log_activity` | 13 | `log1p_{ticks,volume,value}_sum_{5,15,30}m`, `log_volume_tod_ratio`, `log1p_avg_trade_size_mean_{5,15,30}m` | `log1p(x)` for counts/sizes; `log(volume_tod_ratio + RATIO_EPS)` |
| `log_liquidity` | 10 | `log_spread`, `log_spread_{mean,std}_{5,15,30}m`, `log_realized_amihud_{5,15,30}m`† | `log(x + EPS)`; `log(rv + EPS) - log1p(value_sum)` |
| `leverage_magnitude` | 8 | `log_abs_ret_{1,5,15,30}m`, `log_abs_overnight_gap`, `neg_ret_{5,15,30}m` | `log(|x| + EPS)`; `min(ret, 0.0)` |

`†` = 10 columns in `LOG_DIFFERENCE_FEATURES` omitted when `include_differences=False` (`LINEAR_BASIS_COLUMNS`, 43 cols).

### B.2 Gaussianization & Linearity Gains (H = 15, Jan–Feb 2021)

| Transition | Pooled Pearson r | Per-Asset Median Spearman | Skewness | Excess Kurtosis |
|---|---:|---:|---:|---:|
| `rv_day_so_far` → **`log_rv_day_rate`** | +0.464 → **+0.766** | +0.031 → **+0.719** | +1.61 → **+0.01** | +3.90 → **+2.32** |
| `rv_30m` → **`log_rv_30m`** | +0.727 → **+0.796** | +0.729 → +0.729 | +2.83 → **+0.34** | +17.01 → **+0.18** |
| `rv_60m` → **`log_rv_60m`** | +0.721 → **+0.781** | +0.695 → +0.695 | +2.32 → **+0.36** | +9.78 → **−0.26** |
| `range_30m` → **`log_range_30m`** | +0.680 → **+0.752** | +0.667 → +0.667 | +3.58 → **+0.18** | +30.90 → **+0.09** |
| `rv30m_lag1d` → **`log_rv30m_lag1d`** | +0.583 → **+0.651** | +0.439 → +0.439 | +2.88 → **+0.36** | +17.75 → **+0.21** |
| `ret_30m` → **`neg_ret_30m`** | −0.040 → **−0.344** | −0.065 → **−0.165** | +0.56 → −3.72 | +14.84 → +22.77 |
| `realized_amihud_15m` → **`log_realized_amihud_15m`** | +0.100 → **+0.231** | −0.100 → −0.100 | +41.06 → **+1.06** | +2133.7 → **+0.55** |
| `volume_tod_ratio` → **`log_volume_tod_ratio`** | +0.039 → +0.034 (within +0.147 → **+0.239**) | +0.219 → +0.219 | +131.10 → **−1.18** | +26209.5 → **+2.61** |
| `spread_std_5m` → **`log_spread_std_5m`** | +0.340 → +0.290 | +0.423 → +0.423 | +103.62 → **−0.21** | +14750.7 → **−0.17** |
| `spread` → **`log_spread`** | +0.389 → **+0.404** | +0.429 → +0.429 | +70.59 → **+0.95** | +8703.7 → **+0.99** |

### B.3 Per-Asset Normalization Unlocks Pooled Activity Signal (H = 15)

| Feature | Pooled Spearman | Per-Asset Demean | Per-Asset Robust | Best Gain |
|---|---:|---:|---:|---:|
| `value_sum_15m` | +0.029 | +0.405 | **+0.435** | **+0.406** |
| `log1p_value_sum_15m` | +0.029 | +0.424 | **+0.425** | **+0.395** |
| `ticks_sum_15m` | +0.267 | +0.366 | **+0.453** | **+0.185** |
| `log1p_ticks_sum_15m` | +0.267 | **+0.448** | **+0.448** | **+0.180** |
| `volume_sum_15m` | +0.263 | +0.334 | **+0.440** | **+0.177** |
| `log1p_volume_sum_15m` | +0.263 | **+0.431** | +0.430 | **+0.167** |

### B.4 Inner Jan → Feb 2021 Ridge Diagnostic (`α = 1000`, PR #30 Regimes)

*(5 of 16 February assets — `ABR`, `ASML`, `NFLX`, `TGP`, `UBS` — have zero January rows, making this an implicit cold-start / LOAO test for per-asset demeaning.)*

| Horizon | Regime | RMSE | R² vs Baseline | Spearman | Median QLIKE |
|---|---|---:|---:|---:|---:|
| **H=5** | `hist_vol_anchor` | 0.8737 | +0.2992 | +0.6065 | 0.28033 |
| *(n_val=115,823)* | `raw_pooled` | 0.7872 | +0.4311 | +0.6952 | 0.20797 |
| | `raw_pooled_dummies` | 0.7878 | +0.4303 | +0.6988 | 0.20620 |
| | **`log_norm_pooled`** | **0.7744** | **+0.4494** | **+0.7215** | **0.19830** |
| | `log_norm_per_asset_dummies` *(naive all-col)* | 0.7899 | +0.4271 | +0.6918 | 0.24197 |
| | `log_norm_selective_asset_dummies` *(activity/liq)* | 0.7822 | +0.4382 | +0.7213 | 0.20037 |
| **H=15** | `hist_vol_anchor` | 0.4173 | +0.1527 | +0.8090 | 0.09886 |
| *(n_val=109,743)* | `raw_pooled` | 0.3850 | +0.2788 | +0.8433 | 0.09190 |
| | `raw_pooled_dummies` | 0.3812 | +0.2929 | +0.8415 | 0.08841 |
| | **`log_norm_pooled`** | **0.3564** | **+0.3818** | **+0.8645** | **0.07125** |
| | `log_norm_per_asset_dummies` *(naive all-col)* | 0.3921 | +0.2521 | +0.8296 | 0.09909 |
| | `log_norm_selective_asset_dummies` *(activity/liq)* | 0.3675 | +0.3430 | +0.8557 | 0.07688 |
| **H=30** | `hist_vol_anchor` | 0.3014 | +0.1611 | +0.8597 | 0.06703 |
| *(n_val=100,623)* | `raw_pooled` | 0.2997 | +0.1704 | +0.8751 | 0.06859 |
| | `raw_pooled_dummies` | 0.2936 | +0.2036 | +0.8747 | 0.06426 |
| | **`log_norm_pooled`** | **0.2598** | **+0.3767** | **+0.8974** | **0.04651** |
| | `log_norm_per_asset_dummies` *(naive all-col)* | 0.3071 | +0.1290 | +0.8590 | 0.06841 |
| | `log_norm_selective_asset_dummies` *(α=100)* | 0.2650 | +0.3513 | +0.8963 | 0.04792 |

---

## Appendix C — Volatility Decomposition, Quote Volatility & Multi-Day HAR (PR #33, 22 + 9 Columns)

Source: `intraday_vol/features/volatility_decomp.py`, `scripts/screen_volatility_decomp.py` → `analysis/vol_decomp_screen_janfeb.csv`, `analysis/vol_decomp_inner_ridge_janfeb.csv`.

### C.1 Exact Formulas & Grid/Warmup Invariants

- **Session-grid alignment**: intraday rolling windows reindex each `America/New_York` calendar session onto the complete 1-minute grid between its first and last observed minute — matching `intraday_vol.features.intraday._reindex_sessions` verbatim (plus explicit ET timezone conversion). Verified across all `188,853` Jan–Feb `dataset-v3` rows: **0** NaN-mask discrepancies between `rv_{15,30}m` and `log_rq_{15,30}m` / `log_bv_{15,30}m` (`7,246` and `14,491` NaNs identically), and identical total NaN counts on `log_mid_rv_{5,15,30}m` (`2,416`, `7,246`, `14,491`; 2 single-row trade-vs-quote differences).
- **Multi-day HAR majority warmups**: `.shift(1)` on completed prior sessions scaled to 390-min daily rate (`min_session_returns=30`), with strict-majority rolling thresholds `min_periods_5d=3` (of 5) and `min_periods_20d=10` (of 20). Zero intraday opening-minute warmup NaNs once warmed up; 0% warmup NaNs in Feb–Jul for existing assets.

| Group | Columns (`†` = omitted in 109 OLS basis) | Exact Formula |
|---|---|---|
| `jump_semivariance` (12) | `log_rs_pos_{15,30}m`, `log_rs_neg_{15,30}m` | `log(sqrt(Σ r_i² · 1_{r_i > 0}) + ε)`, `log(sqrt(Σ r_i² · 1_{r_i < 0}) + ε)` |
| `jump_semivariance` | `signed_sv_ratio_{15,30}m` | `(RS+ − RS−) / (RS+ + RS−) ∈ [−1, +1]` (`NaN` if `RS+ + RS− = 0`) |
| `jump_semivariance` | `log_bv_{15,30}m` | `log(sqrt((π/2) · (w/(w−1)) · Σ |r_i||r_{i−1}|) + ε)` |
| `jump_semivariance` | `log_jump_ratio_{15,30}m` | `max(log(RV_w + ε) − log(BV_w + ε), 0)` |
| `jump_semivariance` | `log_rq_{15,30}m` | `log(((w/3) · Σ r_i⁴)^(1/4) + ε)` — **L4 tail-weighted vol level**; BPQ HARQ ratio `RQ^(1/2)/RV` lies in joint span with `log_rv_*` |
| `quote_volatility` (6) | `log_mid_rv_{5,15,30}m`, `log_noise_ratio_{5,15,30}m`† | `log(sqrt(Σ mid_ret_1m²) + ε)`; `log(rv_{w}m + ε) − log(mid_rv_{w}m + ε)` |
| `har_multiday` (4) | `log_rv_prev_day`, `log_rv_5d_mean`, `log_rv_20d_mean`, `log_rv_day_vs_5d`† | Prior-session daily log-RV (`shift(1)`), trailing 5d/20d means (`min_periods=3/10`), and `prev_day − 5d_mean` |
| `quote_intensity` *(optional `panels-v1`, 9)* | `log1p_quote_ticks_sum_{5,15,30}m`, `log_quote_to_trade_ratio_{5,15,30}m`, `log_quote_range_{5,15,30}m` | `log1p(Σ(bid+ask ticks))`, `log1p(q_ticks) − log1p(t_ticks)`, `log((max Ask High − min Bid Low)/Mid + ε)` |

### C.2 Full Univariate Screen — All 22 Decomposition Features (Jan–Feb 2021)

| Feature | Group | NaN Rate | Skew | Pooled Pearson (H=15) | Pooled Spearman (H=15) | Per-Asset Median Spearman (H=15) | Pooled Pearson (H=30) | Pooled Spearman (H=30) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `log_rq_30m` | `jump_semivariance` | 0.0767 | +0.365 | +0.7817 | **+0.8192** | +0.7101 | **+0.8445** | **+0.8526** |
| `log_mid_rv_30m` | `quote_volatility` | 0.0767 | −0.363 | +0.7552 | **+0.8086** | **+0.7308** | +0.7976 | +0.8326 |
| `log_rq_15m` | `jump_semivariance` | 0.0384 | −0.154 | +0.7563 | +0.8031 | +0.7035 | +0.8033 | +0.8312 |
| `log_rs_neg_30m` | `jump_semivariance` | 0.0767 | −0.160 | +0.7473 | **+0.7970** | +0.6802 | +0.7984 | +0.8273 |
| `log_rs_pos_30m` | `jump_semivariance` | 0.0767 | −0.056 | +0.7346 | +0.7783 | +0.6629 | +0.7868 | +0.8064 |
| `log_mid_rv_15m` | `quote_volatility` | 0.0384 | −1.672 | +0.6627 | +0.7735 | **+0.7212** | +0.6946 | +0.7934 |
| `log_bv_30m` | `jump_semivariance` | 0.0767 | −2.900 | +0.5728 | +0.7663 | +0.7166 | +0.5809 | +0.7844 |
| `log_rs_neg_15m` | `jump_semivariance` | 0.0384 | −1.425 | +0.6302 | **+0.7365** | +0.6316 | +0.6477 | +0.7588 |
| `log_bv_15m` | `jump_semivariance` | 0.0384 | −3.098 | +0.4220 | +0.7204 | +0.6960 | +0.4076 | +0.7307 |
| `log_rs_pos_15m` | `jump_semivariance` | 0.0384 | −1.347 | +0.6045 | +0.7156 | +0.6051 | +0.6324 | +0.7366 |
| `log_mid_rv_5m` | `quote_volatility` | 0.0128 | −2.441 | +0.4023 | +0.6415 | +0.6183 | +0.4059 | +0.6514 |
| `log_rv_prev_day` | `har_multiday` | 0.0331 | +0.308 | +0.6039 | +0.6327 | +0.2646 | +0.6680 | +0.6766 |
| `log_rv_5d_mean` | `har_multiday` | 0.0994 | +0.220 | +0.6080 | +0.6250 | +0.1777 | +0.6699 | +0.6692 |
| `log_rv_20d_mean` | `har_multiday` | 0.3313 | +0.302 | +0.5866 | +0.5901 | +0.0680 | +0.6399 | +0.6317 |
| `log_rv_day_vs_5d` | `har_multiday` | 0.0994 | +0.829 | +0.1347 | +0.1276 | +0.2048 | +0.1431 | +0.1330 |
| `log_jump_ratio_30m` | `jump_semivariance` | 0.0767 | +9.827 | +0.0477 | +0.0835 | **−0.0661** | +0.0951 | +0.1026 |
| `log_jump_ratio_15m` | `jump_semivariance` | 0.0384 | +6.329 | +0.0655 | +0.0731 | **−0.0473** | +0.1125 | +0.0904 |
| `log_noise_ratio_30m` | `quote_volatility` | 0.0767 | +8.344 | +0.0749 | +0.0526 | **−0.0510** | +0.1072 | +0.0655 |
| `signed_sv_ratio_30m` | `jump_semivariance` | 0.0768 | +0.029 | −0.0512 | −0.0481 | **−0.0568** | −0.0568 | −0.0529 |
| `log_noise_ratio_15m` | `quote_volatility` | 0.0384 | +6.544 | +0.0503 | +0.0466 | −0.0323 | +0.0609 | +0.0536 |
| `signed_sv_ratio_15m` | `jump_semivariance` | 0.0391 | +0.009 | −0.0396 | −0.0339 | −0.0338 | −0.0385 | −0.0350 |
| `log_noise_ratio_5m` | `quote_volatility` | 0.0128 | +2.896 | +0.0145 | +0.0273 | −0.0166 | +0.0164 | +0.0301 |

### C.3 `log(ε)` Censoring Floor & `log_bv` Staleness Overlap Audit (Jan–Feb 2021)

Floor defined as `≤ log(1e-5) + 1e-6 ≈ −11.5129`:

| Feature | Rows at Floor | Share of Finite Rows | `Trade Stale Indicator > 0` Share | Raw Pearson (H=15) | 1%/99% Clipped Pearson (H=15) |
|---|---:|---:|---:|---:|---:|
| `log_bv_15m` | 3,816 | **2.10%** | 67.7% | 0.4220 | 0.4179 *(exceeds 1% clip)* |
| `log_bv_30m` | 1,175 | 0.67% | 72.8% | 0.5728 | **0.7284** *(floor clipped)* |
| `log_mid_rv_5m` | 6,977 | **3.74%** | 39.4% | 0.4023 | 0.3984 *(exceeds 1% clip)* |
| `log_mid_rv_15m` | 687 | 0.38% | 37.3% | 0.6627 | **0.7402** *(floor clipped)* |
| `log_mid_rv_30m` | 101 | 0.06% | 21.8% | 0.7552 | **0.7761** *(floor clipped)* |
| `log_rs_pos_15m` | 821 | 0.45% | 75.0% | 0.6045 | **0.6856** *(floor clipped)* |
| `log_rs_neg_15m` | 928 | 0.51% | 75.2% | 0.6302 | **0.7106** *(floor clipped)* |
| `log_rq_15m` | 134 | 0.07% | 92.5% | 0.7563 | **0.7767** *(floor clipped)* |
| `log_rq_30m` | 5 | 0.00% | 80.0% | 0.7817 | **0.7834** |

### C.4 Full Inner Jan → Feb 2021 Ridge Ablation (`α = 1000`, PR #33 Regimes)

#### Full February (`all_feb`)

| Horizon | Regime | `n_features` | RMSE | R² vs Baseline | Spearman | Median QLIKE |
|---:|---|---:|---:|---:|---:|---:|
| H=5 | `log_norm_pooled` | 123 | 0.7744 | 0.4494 | 0.7215 | 0.1983 |
| H=5 | `+ jump_semivariance` | 136 | 0.7731 | 0.4513 | 0.7189 | 0.1978 |
| H=5 | `+ quote_volatility` | 129 | 0.7737 | 0.4504 | **0.7220** | 0.1958 |
| H=5 | `+ har_multiday` | 129 | 0.7735 | 0.4507 | 0.7214 | 0.1943 |
| H=5 | `+ all_decomp` | 148 | 0.7718 | 0.4532 | 0.7199 | **0.1919** |
| H=5 | `+ all_decomp_ols_basis` | 134 | **0.7717** | **0.4532** | 0.7196 | 0.1938 |
| H=15 | `log_norm_pooled` | 115 | 0.3564 | 0.3818 | 0.8645 | 0.0713 |
| H=15 | `+ jump_semivariance` | 128 | 0.3573 | 0.3787 | 0.8640 | 0.0711 |
| H=15 | `+ quote_volatility` | 121 | 0.3560 | 0.3835 | **0.8649** | 0.0707 |
| H=15 | `+ har_multiday` | 121 | **0.3556** | **0.3848** | 0.8638 | 0.0709 |
| H=15 | `+ all_decomp` | 140 | 0.3563 | 0.3824 | 0.8638 | **0.0702** |
| H=15 | `+ all_decomp_ols_basis` | 126 | 0.3563 | 0.3824 | 0.8637 | 0.0704 |
| H=30 | `log_norm_pooled` | 111 | 0.2598 | 0.3767 | 0.8974 | 0.0465 |
| H=30 | `+ jump_semivariance` | 123 | 0.2596 | 0.3777 | **0.8975** | **0.0464** |
| H=30 | `+ quote_volatility` | 117 | 0.2597 | 0.3772 | 0.8973 | 0.0465 |
| H=30 | `+ har_multiday` | 117 | 0.2595 | 0.3778 | 0.8964 | 0.0476 |
| H=30 | `+ all_decomp` | 135 | 0.2592 | 0.3794 | 0.8966 | 0.0476 |
| H=30 | `+ all_decomp_ols_basis` | 121 | **0.2591** | **0.3800** | 0.8968 | 0.0475 |

#### Opening Hour (`open_60m`, `minutes_since_open < 60`)

| Horizon | Regime | `n_val` | RMSE | R² vs Baseline | Spearman | Median QLIKE |
|---:|---|---:|---:|---:|---:|---:|
| H=5 | `log_norm_pooled` | 16,719 | 0.7251 | 0.4582 | 0.7066 | 0.1776 |
| H=5 | `+ har_multiday` | 16,719 | **0.7218** | **0.4632** | **0.7153** | 0.1700 |
| H=5 | `+ all_decomp` | 16,719 | 0.7234 | 0.4608 | 0.7137 | **0.1682** |
| H=5 | `+ all_decomp_ols_basis` | 16,719 | 0.7219 | 0.4629 | 0.7148 | 0.1693 |
| H=15 | `log_norm_pooled` | 13,679 | 0.3093 | 0.3521 | 0.8562 | 0.0698 |
| H=15 | `+ quote_volatility` | 13,679 | 0.3086 | 0.3552 | 0.8568 | 0.0697 |
| H=15 | `+ har_multiday` | 13,679 | 0.3053 | 0.3689 | 0.8587 | 0.0667 |
| H=15 | `+ all_decomp` | 13,679 | 0.3043 | 0.3730 | **0.8597** | **0.0666** |
| H=15 | `+ all_decomp_ols_basis` | 13,679 | **0.3043** | **0.3730** | 0.8588 | 0.0674 |
| H=30 | `log_norm_pooled` | 9,119 | 0.2654 | 0.5083 | 0.8974 | 0.0544 |
| H=30 | `+ jump_semivariance` | 9,119 | 0.2645 | 0.5115 | **0.8985** | 0.0543 |
| H=30 | `+ har_multiday` | 9,119 | 0.2615 | 0.5227 | 0.8966 | 0.0505 |
| H=30 | `+ all_decomp` | 9,119 | 0.2606 | 0.5258 | 0.8976 | **0.0502** |
| H=30 | `+ all_decomp_ols_basis` | 9,119 | **0.2601** | **0.5278** | 0.8980 | 0.0504 |

---

## Appendix D — Reproducing All Screening Artifacts

From the repository root with a `dataset-v3` parquet:

```sh
python scripts/run_feature_screening.py <path-to-feature_dataset_all.parquet>
python scripts/screen_log_normalized_features.py <path-to-feature_dataset_all.parquet>
python scripts/screen_volatility_decomp.py <path-to-feature_dataset_all.parquet>
python scripts/screen_effective_dimensionality.py <path-to-feature_dataset_all.parquet>
```

Every script asserts every analyzed row falls strictly inside `[2021-01-01, 2021-03-01)` America/New_York and uses `intraday_vol.api.read_parquet_robust` for pandas 2/3 + pyarrow portability.

**Cross-environment reproducibility.** Given the same feature parquet and pandas/pyarrow stack, outputs are deterministic. Rebuilding `dataset-v3` from raw CSVs or switching pandas/pyarrow versions can shift rolling-std rounding on zero-spread stretches (up to `~1.2e-3` on two screen rows) and toggle one `spread_zscore` missingness pattern (`n_features` ±1), while headline `α = 1000` OOS R² values remain stable within `6e-4`. Treat the conclusions as stable rather than expecting byte-identical CSVs across environments.
