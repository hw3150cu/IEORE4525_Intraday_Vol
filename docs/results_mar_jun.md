# March–June 2021 walk-forward comparison (`dataset-v4`, all 17 assets)

Validation-period results behind the model choices, before the July 2021 lockbox (report §5–§6; the July results are in report §8 and `tuning/results/final_eval_july_*.csv`). Moved here from the top-level README. Release names (`linear-v0`, `models-v0/v1/v2`) are the GitHub releases holding each model's forecasts.

Row-aligned strict walk-forward out-of-sample comparison on **identical March–June 2021 validation rows** (`H=5: 542,690` · `H=15: 514,190` · `H=30: 471,440`; zero July rows). Headline slice: **All-17 Equal-Weight** (Issue #44); secondary slice: **All-17 Pooled**. Bold marks the best value per horizon in each column (ties at 4 decimals both bolded; closest to `1.000` for MZ slope).

| $H$ | Model | Features | Eq-17 $R^2_{\text{OOS}}$ | Eq-17 RMSE | Eq-17 MAE | Pool $R^2_{\text{OOS}}$ | Pool RMSE | QLIKE (med) | Spearman | MZ slope |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | Historical baseline | — | 0.0000 | 0.8619 | 0.6125 | 0.0000 | 1.1278 | 0.2858 | 0.6001 | 0.400 |
| 5 | OLS (Pipeline iii) | 109 basis | 0.4384 | 0.6392 | — | 0.4636 | — | — | — | — |
| 5 | Ridge (Pipeline iii) | 109 basis | 0.4302 | 0.6433 | — | 0.4577 | — | — | — | — |
| 5 | Lasso (`linear-v0`, Pipeline iii) | 109 basis | 0.4390 | 0.6397 | 0.4680 | 0.4607 | 0.8282 | 0.1874 | 0.7110 | 1.059 |
| 5 | Per-Asset Tuned XGB (Pipeline i)* | 173 all | 0.4251 | 0.6468 | 0.4688 | 0.4505 | 0.8360 | 0.1822 | 0.7064 | 1.049 |
| 5 | Untuned XGB (`models-v0`) | 123 cand | 0.4428 | 0.6407 | 0.4650 | 0.4519 | 0.8349 | 0.1793 | 0.7109 | **1.011** |
| 5 | Wave 3 Tuned XGB (`models-v1`, 5-seed) | 173 all | 0.4477 | 0.6384 | **0.4604** | 0.4548 | 0.8328 | **0.1747** | 0.7157 | 1.014 |
| 5 | Wave 4 Tuned XGB (`models-v2`, 5-seed) | 173 all | 0.4497 | 0.6355 | 0.4625 | 0.4639 | 0.8258 | 0.1789 | 0.7112 | 1.060 |
| 5 | Causal Selector (`tuning/blend.py`) | 173 + 109 | 0.4494 | 0.6352 | 0.4629 | **0.4653** | **0.8247** | 0.1807 | 0.7129 | 1.075 |
| 5 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | 173 + 109 | **0.4502** | **0.6350** | 0.4611 | 0.4652 | **0.8247** | 0.1791 | **0.7172** | 1.065 |
| 15 | Historical baseline | — | 0.0000 | 0.4345 | 0.3154 | 0.0000 | 0.5086 | 0.1081 | 0.7926 | 0.687 |
| 15 | OLS (Pipeline iii) | 109 basis | 0.3899 | 0.3354 | — | 0.4269 | — | — | — | — |
| 15 | Ridge (Pipeline iii) | 109 basis | 0.3903 | 0.3353 | — | 0.4275 | — | — | — | — |
| 15 | Lasso (`linear-v0`, Pipeline iii) | 109 basis | 0.3881 | 0.3358 | 0.2412 | 0.4261 | 0.3853 | 0.0664 | 0.8580 | 1.014 |
| 15 | Per-Asset Tuned XGB (Pipeline i)* | 173 all | 0.3334 | 0.3491 | 0.2519 | 0.3887 | 0.3976 | 0.0716 | 0.8462 | 1.041 |
| 15 | Untuned XGB (`models-v0`) | 123 cand | 0.3913 | 0.3365 | 0.2421 | 0.4149 | 0.3890 | 0.0654 | 0.8546 | **1.003** |
| 15 | Wave 2 Tuned XGB (pilot) | 123 cand | 0.3924 | 0.3355 | 0.2416 | 0.4222 | 0.3866 | 0.0657 | 0.8564 | 1.009 |
| 15 | Wave 3 Tuned XGB (`models-v1`, 5-seed) | 173 all | 0.3950 | 0.3352 | 0.2408 | 0.4211 | 0.3869 | 0.0648 | 0.8567 | 1.014 |
| 15 | Wave 4 Tuned XGB (`models-v2`, 5-seed) | 173 all | 0.3990 | 0.3338 | 0.2396 | 0.4275 | 0.3848 | 0.0646 | 0.8589 | 1.019 |
| 15 | Causal Selector (`tuning/blend.py`) | 173 + 109 | 0.4026 | 0.3327 | 0.2385 | **0.4319** | **0.3833** | 0.0642 | **0.8604** | 1.026 |
| 15 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | 173 + 109 | **0.4034** | **0.3326** | **0.2384** | 0.4318 | 0.3834 | **0.0641** | 0.8603 | 1.022 |
| 30 | Historical baseline | — | 0.0000 | 0.3250 | 0.2502 | 0.0000 | 0.3398 | 0.0751 | 0.8455 | 0.793 |
| 30 | OLS (Pipeline iii) | 109 basis | 0.3938 | 0.2520 | — | 0.4077 | — | — | — | — |
| 30 | Ridge (Pipeline iii) | 109 basis | 0.3908 | 0.2527 | — | 0.4044 | — | — | — | — |
| 30 | Lasso (`linear-v0`, Pipeline iii) | 109 basis | 0.4013 | 0.2507 | 0.1887 | 0.4123 | 0.2605 | 0.0424 | 0.8930 | **1.004** |
| 30 | Per-Asset Tuned XGB (Pipeline i)* | 173 all | 0.3054 | 0.2694 | 0.2051 | 0.3279 | 0.2786 | 0.0502 | 0.8795 | 1.042 |
| 30 | Untuned XGB (`models-v0`) | 123 cand | 0.3894 | 0.2534 | 0.1909 | 0.3978 | 0.2637 | 0.0429 | 0.8909 | 1.013 |
| 30 | Wave 2 Tuned XGB (pilot) | 123 cand | 0.3943 | 0.2522 | 0.1900 | 0.4047 | 0.2622 | 0.0427 | 0.8919 | 1.014 |
| 30 | Wave 3 Tuned XGB (`models-v1`, 5-seed) | 173 all | 0.4016 | 0.2509 | 0.1890 | 0.4091 | 0.2612 | 0.0421 | 0.8927 | 1.012 |
| 30 | Wave 4 Tuned XGB (`models-v2`, 5-seed) | 173 all | 0.4020 | 0.2507 | 0.1889 | 0.4108 | 0.2608 | 0.0422 | 0.8934 | 1.019 |
| 30 | Causal Selector (`tuning/blend.py`) | 173 + 109 | **0.4129** | **0.2485** | **0.1868** | **0.4214** | **0.2585** | 0.0413 | **0.8950** | 1.015 |
| 30 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | 173 + 109 | 0.4125 | 0.2486 | 0.1869 | 0.4205 | 0.2587 | **0.0412** | 0.8949 | 1.016 |

*\*Pipeline (i) Per-Asset Tuned XGB (Wave 3 hyperparameters with per-asset `min_child_weight` cap and early stopping, `seed=42`) falls back to the historical baseline on April `COIN` (0 prior training rows). On matched rows excluding April `COIN`, Per-Asset gets Eq-17 $R^2 = 0.4300 / 0.3366 / 0.3072$ at $H=5/15/30$ — trailing matched `seed=42` Pooled Wave 3 by **`−180 / −586 / −943 bps`** (and 5-seed bagged Pooled Wave 4 by **`−205 / −631 / −957 bps`**). ★ `Equal-Weight Blend-3` (`equal_avg_3`) is the single zero-parameter blend rule frozen identically across all 3 horizons (Report Table 6.3 details the full 8-variant ablation).*

**Pairwise Diebold–Mariano tests (`tuning.blend.pairwise_dm_summary`; Newey–West HAC, 86 trading days, 5 lags; positive $t$ = first model better):**
- **$H=5$ — Wave 4 vs. Lasso (`linear-v0`):** **+108 bps Eq-17 (DM $t = +4.44$)** & **+32 bps Pooled (DM $t = +2.46$)**, wins **15/17 assets**, **4/4 months** (`Equal-Weight Blend-3` hits **`0.4502` / Pool `0.4652`**, **+113 bps** vs. Lasso $t=+6.66$, `+5 bps` vs. Wave 4 $t=+0.63$).
- **$H=15$ — Wave 4 vs. Lasso (`linear-v0`):** **+108 bps Eq-17 (DM $t = +2.74$)**, wins **13/17 assets**, **4/4 months** (`Equal-Weight Blend-3` hits **`0.4034` / Pool `0.4318`**, **+152 bps** vs. Lasso $t=+5.30$, **+44 bps** vs. Wave 4 $t=+3.60$, `4/4` months).
- **$H=30$ — Wave 4 vs. Untuned XGB (`models-v0`):** **+126 bps Eq-17 (DM $t = +3.95$)**, wins **15/17 assets**, **4/4 months** (vs. Lasso standalone: statistical tie `+7 bps`, $t=+0.14$; without April `COIN`, Lasso `0.4036` > Wave 4 `0.4029`); **`Equal-Weight Blend-3` hits `0.4125`** (**+105 bps** vs. Wave 4 $t=+4.87$, `17/17`, `4/4` mo; **+112 bps** vs. Lasso $t=+3.81$, `4/4` mo) and **`Causal Selector` hits `0.4129` / Pool `0.4214`** (**+116 bps** vs. Lasso $t=+6.21$, `17/17`, `4/4` mo).
- **April `COIN` IPO cold-start (Wave 4 bundle vs. Wave 3):** Wave 4 beats Wave 3 on all 3 horizons (`H=5: 0.3413` `+156 bps`, `H=15: 0.2976` `+367 bps`, `H=30: 0.2821` `+76 bps`; reflects the combined Wave 4 changes including 5% ticker dropout, `equal_17` weights, widened bounds, and locked `reg:squarederror`).

*Sources: `linear-v0`, `models-v0`, `models-v1`, and `models-v2` forecast parquets (GitHub release `final`), `regression/v4/results/eval_slices_POSTHOC.csv`, `tuning/results/optuna_summary_h{15,30}_pilot50_eq17r2.json`, `tuning/results/optuna_summary_h{5,15,30}_wave{3_173_c8020,4_173_eq17w}.json`, `tuning/results/per_asset_summary_h{5,15,30}_wave3_per_asset.json`, and `tuning/results/blend_comparison_mar_jun.csv` (`tuning/blend.py`).*
