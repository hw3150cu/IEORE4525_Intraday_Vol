## 6. Non-Linear Models (XGBoost), Tuning, & Comparisons

### 6.1 Controlled XGBoost Factorial Baseline

We trained our first set of XGBoost models on `dataset-v3` to forecast log realized volatility 5, 15, and 30 minutes ahead. We wanted to answer two questions. Could XGBoost outperform the historical volatility baseline, and which modeling choices improved its forecasts?

At each horizon, we tested **18 configurations**. We varied whether the model included quote features, whether it used raw predictors, per-ticker z-scores, or both, and whether we trained a pooled model without ticker IDs, a pooled model with one-hot ticker IDs, or a separate model for each ticker. Each A/B comparison used the same XGBoost settings. We fitted 250 trees with maximum depth 3, learning rate 0.05, and `min_child_weight=20`. We used squared-error loss (`reg:squarederror`), full row and column sampling (`subsample=1.0`, `colsample_bytree=1.0`), seed 42, and the CPU histogram method.

We evaluated each configuration across four expanding validation folds from March through June 2021. The gap between training and validation matched the forecast horizon, and each fold used only its training rows to estimate per-ticker means and standard deviations. COIN first appeared in April, so the April training set contained no history for a separate COIN model. We excluded COIN from April scoring for every model and the historical baseline, then included it from May onward. This ensured that every comparison within a horizon used exactly the same ticker-minutes.

We counted a change as an improvement when it **lowered RMSE across all four months’ predictions combined**. In each figure, a row holds the other settings fixed. The highlight identifies the setting with the lowest combined RMSE, and the month count shows how often it won in an individual month. We used these controlled comparisons to judge how consistently a change helped. To select the final configuration for each horizon, we ranked all 18 by their combined RMSE.

**Preliminary July evaluation.** After selecting the three untuned `dataset-v3` winners by March–June RMSE, we refitted them on pre-July data and evaluated them on July 2021 data to test the scoring and reporting workflow. We removed the preliminary scores and figures from the tuning handoff. The saved March–June scores reproduce the three selections. The project record does not establish whether seeing the preliminary July results influenced later modeling decisions. Section 8 reports the subsequent official evaluation of the frozen five-model lineup.

#### Assumption 1. Quote and liquidity features would improve forecasts

We expected quote information to help XGBoost interpret trading activity. For example, an increase in volume might carry different information when the bid–ask spread is widening than when it is stable.

**Experiment result.** We added quote features to each of the nine combinations of feature representation and training strategy. Adding quotes lowered RMSE in **9 of 9** comparisons at 5 minutes, **6 of 9** at 15 minutes, and **9 of 9** at 30 minutes.

**Interpretation.** The same trading volume can move prices by different amounts depending on the liquidity available. A buy order can exhaust the shares available at the best ask and execute the remainder at a higher price. The best ask can also change when sellers cancel orders or place new ones inside the spread. Spreads, midpoint returns, and trading imbalances therefore give the model information that volume alone cannot convey. Our results support including these features together, most consistently at 5 and 30 minutes. Because we added the quote features as a group, the specific interaction between volume and a widening spread remains a possible explanation.

![5-minute comparison with and without quote features](../figures/xgb_v3_h5_quotes.png)

![15-minute comparison with and without quote features](../figures/xgb_v3_h15_quotes.png)

![30-minute comparison with and without quote features](../figures/xgb_v3_h30_quotes.png)

#### Assumption 2. Both a feature’s absolute level and its level relative to the ticker’s history would help predict volatility

We compared three representations of the same predictors. Raw values preserved each feature’s observed level. Per-ticker z-scores measured how far that level was from the stock’s training mean, in units of its training standard deviation. The third representation gave the model both.

**Experiment result.** Holding the quote setting and training strategy fixed gave us six comparisons per horizon. Raw values plus z-scores ranked first in **5 of 6** comparisons at 5 minutes, **2 of 6** at 15 minutes, and **3 of 6** at 30 minutes. The single lowest-RMSE configuration at every horizon used both.

**Interpretation.** Two stocks can both have a spread one standard deviation above their own average while their actual spreads differ considerably. The 15-minute pooled model with quotes and no ticker IDs shows why this distinction mattered. Its RMSE was **0.47236** with z-scores alone, **0.39017** with raw values alone, and **0.39000** with both. Restoring the absolute levels produced most of the gain in this comparison. Once the model had the raw values, adding information about how unusual each observation was for its ticker produced a much smaller improvement.

![5-minute comparison of raw features, per-ticker z-scores, and both together](../figures/xgb_v3_h5_representation.png)

![15-minute comparison of raw features, per-ticker z-scores, and both together](../figures/xgb_v3_h15_representation.png)

![30-minute comparison of raw features, per-ticker z-scores, and both together](../figures/xgb_v3_h30_representation.png)

#### Assumption 3. Giving a pooled model the ticker’s identity would improve forecasts

We added one-hot ticker IDs to each pooled configuration, holding its quote setting and feature representation fixed. This allowed a tree to split on the identity of a stock without imposing a numerical ordering on the tickers.

**Experiment result.** Adding IDs lowered RMSE in **6 of 6** comparisons at 5 minutes, **4 of 6** at 15 minutes, and **3 of 6** at 30 minutes. The benefit was most consistent at the shortest horizon.

**Interpretation.** Ticker identity was particularly useful when normalization had removed information about each stock’s typical feature levels. In the 15-minute pooled model with quotes and z-scores alone, adding IDs lowered RMSE from **0.47236 to 0.39285**. When the model already had both raw values and z-scores, adding IDs moved RMSE from **0.39000 to 0.39028**, a slight deterioration. This explains how IDs could help in four of the six 15-minute comparisons even though the best individual configuration omitted them. The value of knowing the ticker depended on what the model could already learn from its predictors.

![5-minute pooled-model comparison with ticker IDs off and on](../figures/xgb_v3_h5_ticker_ids.png)

![15-minute pooled-model comparison with ticker IDs off and on](../figures/xgb_v3_h15_ticker_ids.png)

![30-minute pooled-model comparison with ticker IDs off and on](../figures/xgb_v3_h30_ticker_ids.png)

#### Assumption 4. Training across tickers would help XGBoost learn shared volatility patterns

We compared each pooled model with separate per-ticker models using the same quote setting and feature representation. We combined the per-ticker predictions before calculating RMSE so that both strategies were evaluated on the same observations. Comparing both pooled ID settings across three feature representations and two quote settings gave us twelve comparisons per horizon.

**Experiment result.** Pooled training lowered RMSE in **10 of 12** comparisons at **each** horizon. For example, at 15 minutes, with quotes, raw values, and z-scores, the separate models had an aggregate RMSE of **0.40167**. The pooled model without ticker IDs reduced it to **0.39000**, a **2.9% reduction** on the same validation rows.

**Interpretation.** A separate model must learn from one stock’s history how volatility behaves after events such as a widening spread. A pooled model can learn from similar episodes across stocks, giving it more examples during the early folds when each ticker has a short training history. The same two exceptions appeared at every horizon. Separate models won when the pooled model used only z-scores and omitted ticker IDs, both with and without quotes. A separate model inherently knows which stock it is forecasting. These results suggest that pooling worked best when the model could learn shared patterns while retaining information about differences across stocks.

![5-minute comparison of pooled and per-ticker training](../figures/xgb_v3_h5_strategy.png)

![15-minute comparison of pooled and per-ticker training](../figures/xgb_v3_h15_strategy.png)

![30-minute comparison of pooled and per-ticker training](../figures/xgb_v3_h30_strategy.png)

#### Overall validation result

**All three winning configurations pooled tickers, included quote features, and combined raw predictors with per-ticker z-scores.** The 5-minute winner also included ticker IDs. The 15- and 30-minute winners omitted them.

| Forecast horizon | Matched validation ticker-minutes | Ticker IDs in winner | XGBoost RMSE | Historical baseline RMSE | RMSE reduction |
|---|---:|---|---:|---:|---:|
| 5 min | 537,972 | On | 0.8284 | 1.1313 | 26.8% |
| 15 min | 509,732 | Off | 0.3900 | 0.5091 | 23.4% |
| 30 min | 467,372 | Off | 0.2663 | 0.3394 | 21.5% |

The top two configurations were nearly tied at every horizon. The winner’s RMSE was lower than the runner-up’s by **0.00026239** at 5 minutes, **0.00000349** at 15 minutes, and **0.00002403** at 30 minutes (0.0317%, 0.0009%, and 0.0090% of the winning RMSE, respectively). At 15 minutes, the runner-up used raw features and ticker IDs, so two settings differed from the winner. The matched ID-on versus ID-off comparisons under Assumption 3 isolate the ID effect and show how consistently it helped across settings.

On matched March–June validation rows, the untuned XGBoost winners reduced RMSE by **21.5% to 26.8%** relative to the historical volatility baseline. Adding quotes and pooling across tickers produced the most consistent gains. The benefits of normalization and ticker identity depended more on the forecast horizon and on which other information the model received.

### 6.2 Nested Walk-Forward Tuning on `dataset-v4`

**Motivation & protocol.** Section 5.4 showed that the `dataset-v4` within-Lasso extracts nearly all linear signal from the feature pool, leaving three specific openings for gradient-boosted trees (XGBoost; Chen & Guestrin, 2016): (1) regime-dependent feature weights across the trading day (especially the first hour after the open and the afternoon session), (2) non-linear day-level volatility shifts (Lasso's turbulent-day under-prediction bias of $+0.04$ to $+0.06$), and (3) cross-asset and raw/log threshold interactions. All tree tuning follows the pre-registered protocol in `tuning/PROTOCOL_tuning.md`:

- **Strict lockbox & row parity:** Only January–June 2021 rows are loaded (`enforce_lockbox_guard` rejects any row $\ge$ `2021-07-01`). Scored validation rows match `regression/v4` exactly across all 17 assets (`H=5: 542,690` · `H=15: 514,190` · `H=30: 471,440`), with a 30-minute embargo before every validation fold.
- **Target & headline objective:** Models predict `target_mode="log_rv"` ($y_{t,H} = \log(\text{RV}_{t,H} + 10^{-5})$) directly, with hyperparameter selection targeting the team's headline **All-17 Equal-Weight OOS $R^2$** (Issue #44) and secondary **All-17 Pooled** metrics reported alongside across MAE, RMSE, QLIKE median, Spearman rank correlation, bias, and Mincer–Zarnowitz (MZ; Mincer & Zarnowitz, 1969) slope.
- **Strict nesting & reproducibility:** Every outer month $k \in \{\text{Mar, Apr, May, Jun}\}$ tunes exclusively inside prior months using an inner chronological 80/20 split (row-balanced across all assets on a single clock timestamp with a 30-minute embargo, matching `20.0%–20.1%` inner validation rows) before refitting on 100% of the outer training window across 5 deterministic seeds (`42, 137, 2026, 777, 9999`) to form a 5-seed bagged ensemble.

**Iterative tuning progression (Waves 1–4).** Rather than tuning a black-box grid once, tree modeling progressed through four disciplined, hypothesis-driven waves on `dataset-v4`:

1. **Wave 1 — Structural gate (`tuning/structural.py`, PRs #46/#49/#50; `models-v0`):** Controlled sweeps over target transform (`log_rv` vs. demeaned residuals), feature representation (`v4_raw` vs. appended per-ticker z-scores), and ticker encoding (`none`, `onehot`, `native_cat`) established that direct `log_rv` prediction on raw `dataset-v4` features with XGBoost's native categorical partition (`native_cat`) outperforms target-demeaning and redundant z-score columns while cutting memory footprint in half. On default tree parameters (`models-v0`, 123 candidate cols), this baseline already beats `linear-v0` Lasso on All-17 Equal-Weight $R^2$ at $H=5$ (`0.4428` vs. `0.4390`) and $H=15$ (`0.3913` vs. `0.3881`), though it trails Lasso at $H=30$ (`0.3894` vs. `0.4013`).
2. **Wave 2 — Nested Optuna pilot (`123` cols, PRs #55/#56):** 50-trial nested Optuna TPE search (Akiba et al., 2019) on the 123-column candidate pool improved $H=15$ (`0.3924`) and $H=30$ (`0.3943`, `+49 bps` over untuned `models-v0`), showing that deeper subsampling and heavier leaf regularization were needed.
3. **Wave 3 — Full 173 causal features, chronological 80/20 inner split, LR decay & 5-seed bagging (PRs #64/#66/#69; `models-v1`):** Expanding from 123 to all **173 causal `dataset-v4` features** (`ALL_173_FEATURE_COLUMNS`, adding 50 raw/unlogged scale, term-structure ratio, and signed-gap columns with zero overlap against `TARGET_COLUMNS`), switching to the row-balanced chronological 80/20 inner split, adding per-round learning-rate decay (`LearningRateScheduler`), and 5-seed bagging moved XGBoost ahead of `linear-v0` Lasso at $H=5$ (`0.4477`, `+87 bps`, DM $t=+4.54$) and $H=15$ (`0.3950`, `+69 bps`, DM $t=+1.61$), and into a statistical tie at $H=30$ (`0.4016` vs. `0.4013`, `+3 bps`, DM $t=+0.06$; `+122 bps` vs. untuned `models-v0`, DM $t=+5.41$).
4. **Wave 4 — Loss alignment, re-centered search bounds & cold-start ticker dropout (PRs #72/#73/#74; `models-v2`):** Diagnostics on Wave 3 revealed four clear bottlenecks: (a) `reg:pseudohubererror` won only 1 of 12 folds ($H=5$ March) and hurt All-17 Pooled $R^2$ there (`0.4135` vs. `0.4615–0.4692` in Apr–Jun); (b) winning trials hit search-space bounds (`colsample_bytree = 0.25`, `min_child_weight = 500`, `max_leaves = 256`, and early stopping right at the sampled `n_estimators` cap on $H=15$ May–June: `750/750` and `1032/1050`); (c) uniform row weights caused tree splits to spend capacity on high-variance illiquid tickers (`TGP`/`USX` = ~73% of pooled SSE at $H=5$) rather than the equal-17 objective; and (d) unseen April `COIN` rows fell down arbitrary tree default branches. Wave 4 addressed these together by locking `reg:squarederror`, re-centering search bounds (widening active edges while narrowing unused ends: `n_estimators` `250..1500 → 1000..2500`, `min_child_weight` `10..500 → 20..1500`, `colsample_bytree` `0.25..0.90 → 0.12..0.65`, `reg_lambda` up to `300`, `lr` `0.005..0.05 → 0.003..0.04`), applying fold-local **`equal_17` sample weights** ($w_i \propto 1/\text{SSE}_{\text{base},a}$, normalized to $\bar{w}=1$), and introducing deterministic **5% training-only ticker dropout** (`--ticker-dropout 0.05`). Even with widened upper/lower edges, individual Wave 4 folds still approach the new limits (`colsample_bytree = 0.120` at $H=30$ April, `reg_lambda = 289` at $H=5$ March, `min_child_weight = 1397` at $H=30$ June, and `2400/2400` trees at $H=5$ June).

**Table 6.1.** Row-aligned March–June 2021 out-of-sample comparison on `dataset-v4` across identical rows (`H=5: 542,690` · `H=15: 514,190` · `H=30: 471,440`; all 17 assets, zero July rows). Bold marks the best value per horizon in each column (ties at 4 decimals both bolded; closest to `1.000` for MZ slope).

| $H$ | Model | Eq-17 $R^2_{\text{OOS}}$ | Eq-17 RMSE | Eq-17 MAE | Pool $R^2_{\text{OOS}}$ | Pool RMSE | QLIKE (med) | Spearman | MZ slope | No-Apr-COIN Eq-17 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | Historical baseline | 0.0000 | 0.8619 | 0.6125 | 0.0000 | 1.1278 | 0.2858 | 0.6001 | 0.400 | 0.0000 |
| 5 | Lasso (`linear-v0`, Pipeline iii) | 0.4390 | 0.6397 | 0.4680 | 0.4607 | 0.8282 | 0.1874 | 0.7110 | 1.059 | 0.4405 |
| 5 | Per-Asset Tuned XGB (Pipeline i) | 0.4251 | 0.6468 | 0.4688 | 0.4505 | 0.8360 | 0.1822 | 0.7064 | 1.049 | 0.4300 |
| 5 | Untuned XGB (`models-v0`, 123) | 0.4428 | 0.6407 | 0.4650 | 0.4519 | 0.8349 | 0.1793 | 0.7109 | **1.011** | 0.4439 |
| 5 | Wave 3 Tuned XGB (`models-v1`, 173) | 0.4477 | 0.6384 | **0.4604** | 0.4548 | 0.8328 | **0.1747** | 0.7157 | 1.014 | 0.4487 |
| 5 | Wave 4 Tuned XGB (`models-v2`, 173) | 0.4497 | 0.6355 | 0.4625 | 0.4639 | 0.8258 | 0.1789 | 0.7112 | 1.060 | 0.4505 |
| 5 | Causal Selector (`tuning/blend.py`) | 0.4494 | 0.6352 | 0.4629 | **0.4653** | **0.8247** | 0.1807 | 0.7129 | 1.075 | 0.4502 |
| 5 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | **0.4502** | **0.6350** | 0.4611 | 0.4652 | **0.8247** | 0.1791 | **0.7172** | 1.065 | **0.4512** |
| 15 | Historical baseline | 0.0000 | 0.4345 | 0.3154 | 0.0000 | 0.5086 | 0.1081 | 0.7926 | 0.687 | 0.0000 |
| 15 | Lasso (`linear-v0`, Pipeline iii) | 0.3881 | 0.3358 | 0.2412 | 0.4261 | 0.3853 | 0.0664 | 0.8580 | 1.014 | 0.3895 |
| 15 | Per-Asset Tuned XGB (Pipeline i) | 0.3334 | 0.3491 | 0.2519 | 0.3887 | 0.3976 | 0.0716 | 0.8462 | 1.041 | 0.3366 |
| 15 | Untuned XGB (`models-v0`, 123) | 0.3913 | 0.3365 | 0.2421 | 0.4149 | 0.3890 | 0.0654 | 0.8546 | **1.003** | 0.3930 |
| 15 | Wave 3 Tuned XGB (`models-v1`, 173) | 0.3950 | 0.3352 | 0.2408 | 0.4211 | 0.3869 | 0.0648 | 0.8567 | 1.014 | 0.3964 |
| 15 | Wave 4 Tuned XGB (`models-v2`, 173) | 0.3990 | 0.3338 | 0.2396 | 0.4275 | 0.3848 | 0.0646 | 0.8589 | 1.019 | 0.3997 |
| 15 | Causal Selector (`tuning/blend.py`) | 0.4026 | 0.3327 | 0.2385 | **0.4319** | **0.3833** | 0.0642 | **0.8604** | 1.026 | 0.4035 |
| 15 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | **0.4034** | **0.3326** | **0.2384** | 0.4318 | 0.3834 | **0.0641** | 0.8603 | 1.022 | **0.4044** |
| 30 | Historical baseline | 0.0000 | 0.3250 | 0.2502 | 0.0000 | 0.3398 | 0.0751 | 0.8455 | 0.793 | 0.0000 |
| 30 | Lasso (`linear-v0`, Pipeline iii) | 0.4013 | 0.2507 | 0.1887 | 0.4123 | 0.2605 | 0.0424 | 0.8930 | **1.004** | 0.4036 |
| 30 | Per-Asset Tuned XGB (Pipeline i) | 0.3054 | 0.2694 | 0.2051 | 0.3279 | 0.2786 | 0.0502 | 0.8795 | 1.042 | 0.3072 |
| 30 | Untuned XGB (`models-v0`, 123) | 0.3894 | 0.2534 | 0.1909 | 0.3978 | 0.2637 | 0.0429 | 0.8909 | 1.013 | 0.3913 |
| 30 | Wave 3 Tuned XGB (`models-v1`, 173) | 0.4016 | 0.2509 | 0.1890 | 0.4091 | 0.2612 | 0.0421 | 0.8927 | 1.012 | 0.4027 |
| 30 | Wave 4 Tuned XGB (`models-v2`, 173) | 0.4020 | 0.2507 | 0.1889 | 0.4108 | 0.2608 | 0.0422 | 0.8934 | 1.019 | 0.4029 |
| 30 | Causal Selector (`tuning/blend.py`) | **0.4129** | **0.2485** | **0.1868** | **0.4214** | **0.2585** | 0.0413 | **0.8950** | 1.015 | **0.4145** |
| 30 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | 0.4125 | 0.2486 | 0.1869 | 0.4205 | 0.2587 | **0.0412** | 0.8949 | 1.016 | 0.4138 |

*★ `Equal-Weight Blend-3` (`equal_avg_3`) is the single zero-parameter blend rule fixed after the Mar–Jun ablation identically across all three horizons before Section 8 July evaluation (Table 6.3 details the full 8-variant ablation).*

![March–June 2021 walk-forward progression on dataset-v4 across All-17 Equal-Weight (left) and All-17 Pooled (right) OOS R² (plotting the archived models-v2 0.05-step Grid Blend-2 alongside standalone models).](../figures/xgb_model_progression.png)

**Table 6.2.** Pairwise Diebold–Mariano tests (Diebold & Mariano, 1995) on daily loss contributions (`tuning.blend.pairwise_dm_summary`; Newey & West, 1987, HAC, 86 trading days, 5 lags; finite-sample Student-$t$ $p$-values per Harvey, Leybourne, & Newbold, 1997; positive $t$ favors the first model; all rows use exact Eq-17 normalized-MSE daily contributions whose mean equals $\Delta$ Eq-17 $R^2$ and exact daily row-sum pooled squared-error differences).

| $H$ | Comparison | $\Delta$ Eq-17 $R^2$ | Eq-17 DM $t$ | Pool DM $t$ | Asset wins | Month wins |
|---:|---|---:|---:|---:|---:|---:|
| 5 | Wave 4 vs. Wave 3 (`models-v1`) | +20 bps | **+2.18** | +1.84 | 11/17 | 2/4 |
| 5 | Wave 4 vs. Lasso (`linear-v0`) | +108 bps | **+4.44** | **+2.46** | 15/17 | **4/4** |
| 5 | Wave 4 vs. Untuned XGB (`models-v0`) | +70 bps | **+6.34** | **+6.52** | 15/17 | **4/4** |
| 5 | Equal-Weight Blend-3 vs. Wave 4 | +5 bps | +0.63 | +0.87 | 8/17 | 2/4 |
| 5 | Equal-Weight Blend-3 vs. Lasso (`linear-v0`) | **+113 bps** | **+6.66** | **+4.57** | **16/17** | **4/4** |
| 15 | Wave 4 vs. Wave 3 (`models-v1`) | +40 bps | **+3.19** | **+3.80** | 14/17 | **4/4** |
| 15 | Wave 4 vs. Lasso (`linear-v0`) | +108 bps | **+2.74** | +0.59 | 13/17 | **4/4** |
| 15 | Wave 4 vs. Untuned XGB (`models-v0`) | +76 bps | **+7.35** | **+5.58** | 15/17 | **4/4** |
| 15 | Equal-Weight Blend-3 vs. Wave 4 | +44 bps | **+3.60** | **+4.33** | 15/17 | **4/4** |
| 15 | Equal-Weight Blend-3 vs. Lasso (`linear-v0`) | **+152 bps** | **+5.30** | **+3.58** | **16/17** | **4/4** |
| 30 | Wave 4 vs. Untuned XGB (`models-v0`) | **+126 bps** | **+3.95** | **+4.80** | 15/17 | **4/4** |
| 30 | Wave 4 vs. Lasso (`linear-v0`) | +7 bps | +0.14 | −0.32 | 11/17 | 2/4 |
| 30 | Equal-Weight Blend-3 vs. Wave 4 | +105 bps | **+4.87** | **+4.50** | **17/17** | **4/4** |
| 30 | Equal-Weight Blend-3 vs. Lasso (`linear-v0`) | +112 bps | **+3.81** | **+2.81** | 15/17 | **4/4** |
| 30 | Causal Selector vs. Lasso (`linear-v0`) | +116 bps | **+6.21** | **+4.75** | **17/17** | **4/4** |

**What tuning learned structurally.**
- **Horizon-specific tree geometry:** Across all 4 outer folds, Optuna unanimously selected `grow_policy="lossguide"` at $H=5$ (4/4) and $H=15$ (4/4, with `cosine` LR decay 4/4), capturing sharp localized microstructure regimes, while unanimously selecting smoother balanced `grow_policy="depthwise"` at $H=30$ (4/4).
- **Horizon-specific tree count and regularization (`chosen_by_month`):** Tree counts expanded substantially above Wave 3 on all 4 $H=30$ folds (`960/1731/1812/1996` vs. `343/647/906/1243`) and in 3 of 4 $H=5$ folds (`691/1218/1472/2400` vs. `791/1028/787/1097`), while at $H=15$ Wave 4 stopped earlier than Wave 3 in 2 of 4 folds (March `560` vs. `782` and June `825` vs. `1032`) and ran deeper in April (`2237` vs. `1006`) and May (`911` vs. `750`). Widened regularization bounds were selectively used across folds (`min_child_weight = 563` at $H=5$ June and `971–1397` at $H=30$ May–June; `reg_lambda = 289` at $H=5$ March; `colsample_bytree < 0.25` in 4 of 12 folds, reaching `0.120–0.124` in April at $H=5$ and $H=30$).
- **Wave 4 leads standalone Eq-17 $R^2$/RMSE at $H=5$ and all Table 6.1 standalone error/ranking metrics at $H=15$, while the standalone nonlinear premium narrows at $H=30$:** At $H=5$, Wave 4 turns Wave 3's pooled deficit (`t = -1.39`) into a statistically significant win over Lasso on **both** Equal-17 (`t = +4.44`, `+108 bps`) and Pooled (`t = +2.46`, `0.4639` vs. Lasso `0.4607` and Pipeline (iii) OLS `0.4636`, though Pipeline (i) Ridge edges it on Pooled $R^2$ at `0.4642` and Wave 3 retains an edge on $H=5$ MAE `0.4604`, QLIKE median `0.1747`, and Spearman `0.7157`). At $H=15$, Wave 4 leads every standalone model in Table 6.1 on Equal-17 $R^2$ (`0.3990`, winning 4/4 months vs. Wave 3, Lasso, and Untuned XGB; `+40 bps` vs. Wave 3 `t = +3.19`, `+108 bps` vs. Lasso `t = +2.74`), RMSE (`0.3338`), MAE (`0.2396`), QLIKE median (`0.0646`), and Spearman (`0.8589`), while virtually tying Pipeline (iii) Ridge on All-17 Pooled $R^2$ (`0.42745` vs. Ridge `0.42748` in `eval_slices_POSTHOC.csv`, both `0.4275`). At $H=30$, standalone Wave 4 ties Lasso (`+7 bps`, $t=+0.14$) — confirming that 30-minute volatility is predominantly persistent-linear and the marginal standalone tree premium narrows with horizon.
- **Honest $H=5$ calibration & QLIKE tradeoff:** Moving from Wave 3 to Wave 4 reduced mean bias (`0.0434 → 0.0296` All-17 Pooled; `0.0419 → 0.0283` Equal-17, where `bias = mean(y_pred - y_true)`) and cut Equal-17 RMSE significantly (`DM t = +2.18`; Pooled `DM t = +1.84`, borderline at 5%). However, the combined Wave 4 changes (locked objective, re-centered bounds, `equal_17` weights, and 5% ticker dropout; no isolated uniform-weight ablation was run) slightly raised $H=5$ pooled QLIKE median (`0.1747 → 0.1789`) and widened All-17 MZ slope compression (`1.014 → 1.060` vs. `1.026` on Liquid-15, localized to the illiquid `TGP`/`USX` tail). QLIKE median improves at $H=15$ (`0.0648 → 0.0646`) and is marginally worse at $H=30$ (`0.0421 → 0.0422`).
- **Turbulent-day residuals (5-seed bag, Wave 3 vs. Wave 4 vs. Lasso):** On the most turbulent tercile of trading days (Liquid-15, computed directly on the released `models-v1` / `models-v2` 5-seed bag predictions using `turbulent_day_residuals`), both tree waves sit below Lasso's `+0.04` to `+0.06` under-prediction (Section 5.4.1). Moving from Wave 3 to Wave 4 widened turbulent-day under-prediction at $H=5$ (**`+0.0206 → +0.0294`**) while reducing it slightly at $H=15$ (**`+0.0340 → +0.0335`**) and $H=30$ (**`+0.0425 → +0.0399`**); as with the $H=5$ QLIKE/MZ shift, these reflect the combined Wave 4 bundle rather than any single knob.

![Per-asset OOS R² gain (bps) of Wave 4 XGBoost and the archived models-v2 Grid Blend-2 (0.05-step W4 + Lasso) over linear-v0 Lasso across all 17 tickers.](../figures/xgb_per_asset_gain_vs_lasso.png)

### 6.3 Pooling vs. Per-Asset, `COIN` IPO Cold-Start, Intraday Regimes & Causal Blending

**1. Pipeline (i) Per-Asset vs. Pooled XGBoost (`tuning/per_asset_xgb.py`, `tuning/results/per_asset_summary_h{5,15,30}_wave3_per_asset.json`).** To isolate cross-asset pooling on matched single-seed fits without confounding it with 5-seed bagging or Wave 4's tuning changes, we fitted single-seed (`seed=42`) per-asset XGBoost models independently on each ticker using the **Wave 3 per-fold hyperparameters** (with `min_child_weight` capped at `max(10, n_train/40)` and per-asset inner early stopping) and compared them against **Pooled Wave 3 (`seed=42`)**, **Pooled Wave 3 (5-seed bag)**, and **Pooled Wave 4 (5-seed bag)** on identical **matched rows excluding April `COIN`** (where every pipeline emits its own model forecast):

- **$H=5$:** Per-Asset matched `0.4300` vs. Pooled Wave 3 `seed=42` matched `0.4480` (**`+180 bps`**; 5-seed bag `0.4487`, `+187 bps`) and Pooled Wave 4 bag matched `0.4505` (**`+205 bps`**; `+247 bps` full panel).
- **$H=15$:** Per-Asset matched `0.3366` vs. Pooled Wave 3 `seed=42` matched `0.3952` (**`+586 bps`**; 5-seed bag `0.3964`, `+598 bps`) and Pooled Wave 4 bag matched `0.3997` (**`+631 bps`**; `+656 bps` full panel).
- **$H=30$:** Per-Asset matched `0.3072` vs. Pooled Wave 3 `seed=42` matched `0.4014` (**`+943 bps`**; 5-seed bag `0.4027`, `+955 bps`) and Pooled Wave 4 bag matched `0.4029` (**`+957 bps`**; `+965 bps` full panel).

Even on matched single-seed fits (`seed=42`, Wave 3 hyperparameters with a per-asset `min_child_weight` cap and per-asset early stopping), the pooling advantage widens monotonically from `+180 bps` at $H=5$ to `+943 bps` at $H=30$: overlapping forward targets reduce the effective independent sample size per asset, causing single-stock trees to overfit severely while a pooled model leverages $17\times$ more cross-asset transitions.

**2. New-listing cold-start (`COIN`, April 14, 2021) and Wave 4 cold-start gains.** `COIN` debuted via direct listing on April 14, 2021 and began trading in the early afternoon (`scored_mask` cleanly excludes the pre-listing morning bins `09:30–13:29 ET`; first scored row is `13:30 ET`). During April, `COIN` is completely unseen in training and carries heavy warm-up NaN rates (`76.9%` on `log_rv_20d_mean`, `23.1%` on `log_rv_5d_mean`). In Wave 3 (`0%` ticker dropout), routing unseen `COIN` down XGBoost's missing-category branch prevented lookahead but sent `COIN` down arbitrary default partitions, producing under-dispersed MZ slopes (`1.22–1.26`). Wave 4 introduced deterministic **5% training-only ticker dropout** (`asset_cat -> NaN`) alongside `equal_17` sample weights, re-centered bounds, and locked `reg:squarederror`; together, the Wave 4 changes lifted April `COIN` cold-start OOS $R^2$ across **every horizon** (no standalone `--ticker-dropout 0` ablation was run to isolate dropout from the other Wave 4 changes):

- **$H=5$ (`n=4,718`):** Lasso `0.2816` (`bias −0.151`, under-predicts) $\to$ Untuned `0.3127` $\to$ Wave 3 `0.3257` $\to$ **Wave 4 `0.3413` (`+156 bps` vs. W3, `+597 bps` vs. Lasso).**
- **$H=15$ (`n=4,458`):** Lasso `0.2563` $\to$ Untuned `0.2425` $\to$ Wave 3 `0.2609` (`MZ 1.26`) $\to$ **Wave 4 `0.2976` (`+367 bps` vs. W3, `MZ 1.21`).**
- **$H=30$ (`n=4,068`):** Lasso `0.1947` $\to$ Wave 3 `0.2745` $\to$ **Wave 4 `0.2821` (`+76 bps` vs. W3, `+874 bps` vs. Lasso).**

Excluding April `COIN` (`No-Apr-COIN Eq-17` column in Table 6.1) leaves the $H=5$ and $H=15$ rankings unchanged while cutting the April `COIN` Equal-17 drag in half (`-14 bps` in Wave 3 to `-7 bps` in Wave 4 at $H=15$). At **$H=30$**, however, removing April `COIN` reverses the narrow standalone tie: **Lasso (`0.4036`) overtakes standalone Wave 4 (`0.4029`) and Wave 3 (`0.4027`)**, showing that standalone trees' slight `+7 bps` full-panel edge at $H=30$ is driven by better `COIN` cold-start generalization, whereas both **Causal Selector (`0.4145`, `+109 bps` vs. Lasso, `+116 bps` vs. Wave 4)** and **Equal-Weight Blend-3 (`0.4138`, `+102 bps` vs. Lasso, `+109 bps` vs. Wave 4)** still beat standalone models by over `+100 bps` even without April `COIN`.

![Left: Pipeline (i) Per-Asset vs. Pooled Wave 3 (seed 42: +180/+586/+943 bps) and Pooled Wave 4 (5-seed bag: +205/+631/+957 bps) on matched rows excluding April COIN. Right: April 2021 COIN IPO cold-start OOS R² showing Wave 4's +76 to +367 bps gain over Wave 3.](../figures/xgb_coin_coldstart_and_pooling.png)

**3. Where trees beat linear models intraday — confirming Section 5.4.3.** Splitting March–June rows into `open_60m` (`09:30–10:30 ET`), `midday` (`10:30–15:00 ET`), and `close_60m` (`15:00–16:00 ET`) directly confirms Section 5.4.3's hypothesis:

| $H$ | Regime | Lasso (`linear-v0`) | Wave 3 XGB | Wave 4 XGB | `models-v2` Grid Blend-2 | Wave 4 vs. Lasso |
|---:|---|---:|---:|---:|---:|---:|
| 5 | `open_60m` | 0.4223 | 0.4512 | **0.4527** | 0.4485 | **+304 bps** |
| 5 | `midday` | 0.4416 | 0.4459 | 0.4483 | **0.4486** | +67 bps |
| 5 | `close_60m` | 0.4370 | 0.4528 | **0.4534** | 0.4525 | **+164 bps** |
| 15 | `open_60m` | 0.4507 | 0.4801 | **0.4811** | 0.4801 | **+304 bps** |
| 15 | `midday` | 0.3790 | 0.3805 | 0.3846 | **0.3895** | +56 bps |
| 15 | `close_60m` | 0.3824 | 0.4031 | 0.4083 | **0.4096** | **+259 bps** |
| 30 | `open_60m` | 0.6566 | 0.6605 | 0.6620 | **0.6681** | +54 bps |
| 30 | `midday` | 0.3570 | 0.3547 | 0.3552 | **0.3671** | −18 bps |
| 30 | `close_60m` | 0.3804 | 0.4011 | 0.3999 | **0.4079** | **+195 bps** |

Trees dominate the **open (`+304 bps` at $H=5/15$)** and **close (`+164` to `+259 bps` across all horizons)**, where diurnal transitions and regime interactions break linearity. In **calm midday at $H=30$**, Lasso's smooth global shrinkage slightly edges standalone trees (`0.3570` vs. `0.3552`).

**4. Linear–Tree blending & ablation (`tuning/blend.py`, `tuning/results/blend_comparison_mar_jun.csv`).** Because linear models and boosted trees make complementary errors across midday vs. open/close regimes — and because Wave 3 (uniform-weighted trees) and Wave 4 (`equal_17`-weighted trees) bring complementary variance profiles — we evaluated a controlled 8-variant ensemble ablation spanning zero-parameter equal averages (`equal_avg_3`, `equal_avg_2`), causally fitted convex simplex QP blends (`blend2_global`, `blend2_regime`, `blend3_global`, `blend3_regime` minimizing the exact global Eq-17 normalized MSE strictly on prior outer months `2021-03..k-1`, with an un-tuned `1/K` prior in March), a trace-scaled affine Ridge stacker (`blend3_affine`, `l2 = 0.01 * trace(G)/(k+1)`), and a month-by-month **`causal_selector`** choosing among the 4 learned simplex variants strictly on prior months (`March → blend2_global`). *Causality note:* all meta-weights and per-asset normalizers are fit strictly on prior outer months, while component selection (`W4, W3, Lasso`) and the `open_60m/midday/close_60m` cutoffs were informed by March–June validation diagnostics; **July 2021 remains the only fully out-of-design evaluation**.

**Table 6.3.** Controlled Mar–Jun ensemble ablation (`tuning/results/blend_comparison_mar_jun.csv`). Reports both full Mar–Jun and learned-only Apr–Jun (zero March prior). Bold marks the best value per horizon in each column (ties at 4 decimals both bolded; highest positive $t$ for DM columns); `★` marks the single zero-parameter rule (`equal_avg_3`) fixed after the Mar–Jun ablation across all three horizons before the official July evaluation.

| $H$ | Blend Variant | Mar–Jun Eq-17 $R^2$ | Mar–Jun Pool $R^2$ | QLIKE (med) | Spearman | Apr–Jun Eq-17 $R^2$ | DM vs. W4 (Eq-17 / Pool) | DM vs. Lasso (Eq-17 / Pool) |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 5 | `equal_avg_3` (1/3 W4 + W3 + Lasso) ★ | **0.4502** | 0.4652 | 0.1791 | **0.7172** | **0.4518** | **+0.63** / +0.87 | +6.66 / +4.57 |
| 5 | `equal_avg_2` (1/2 W4 + Lasso) | 0.4490 | 0.4651 | 0.1815 | 0.7137 | 0.4508 | −0.80 / +1.84 | **+6.76** / **+7.06** |
| 5 | `blend2_global` (W4 + Lasso, QP) | 0.4493 | 0.4646 | 0.1810 | 0.7121 | 0.4512 | −0.49 / +1.64 | +6.28 / +4.12 |
| 5 | `blend2_regime` (W4 + Lasso × ToD) | 0.4494 | 0.4646 | 0.1810 | 0.7128 | 0.4513 | −0.38 / +1.57 | +6.49 / +4.31 |
| 5 | `blend3_global` (W4 + W3 + Lasso, QP) | 0.4499 | 0.4636 | 0.1788 | 0.7160 | 0.4514 | +0.28 / −0.20 | +5.91 / +2.87 |
| 5 | `blend3_regime` (W4 + W3 + Lasso × ToD) | 0.4500 | 0.4635 | 0.1788 | **0.7172** | 0.4515 | +0.37 / −0.29 | +6.09 / +2.81 |
| 5 | `blend3_affine` (intercept + scaled Ridge) | 0.4483 | 0.4643 | **0.1776** | 0.7165 | 0.4492 | −1.88 / +0.29 | +4.33 / +3.29 |
| 5 | `causal_selector` (prior-month pick) | 0.4494 | **0.4653** | 0.1807 | 0.7129 | 0.4513 | −0.36 / **+2.40** | +6.44 / +5.17 |
| 15 | `equal_avg_3` (1/3 W4 + W3 + Lasso) ★ | **0.4034** | 0.4318 | 0.0641 | 0.8603 | 0.4082 | +3.60 / +4.33 | +5.30 / +3.58 |
| 15 | `equal_avg_2` (1/2 W4 + Lasso) | 0.4030 | 0.4323 | 0.0643 | 0.8604 | **0.4086** | +2.18 / +4.02 | **+6.74** / **+5.23** |
| 15 | `blend2_global` (W4 + Lasso, QP) | 0.4027 | 0.4315 | 0.0641 | 0.8603 | 0.4081 | +2.39 / +4.61 | +5.90 / +3.61 |
| 15 | `blend2_regime` (W4 + Lasso × ToD) | 0.4028 | 0.4319 | 0.0642 | 0.8604 | 0.4083 | +2.37 / +4.41 | +6.08 / +4.29 |
| 15 | `blend3_global` (W4 + W3 + Lasso, QP) | 0.4033 | 0.4318 | **0.0640** | 0.8604 | 0.4080 | **+3.75** / **+5.27** | +5.18 / +3.48 |
| 15 | `blend3_regime` (W4 + W3 + Lasso × ToD) | 0.4033 | **0.4325** | **0.0640** | **0.8605** | 0.4082 | +3.52 / +5.05 | +5.30 / +4.35 |
| 15 | `blend3_affine` (intercept + scaled Ridge) | 0.3981 | 0.4286 | 0.0643 | 0.8593 | 0.4012 | −0.41 / +0.80 | +2.34 / +1.06 |
| 15 | `causal_selector` (prior-month pick) | 0.4026 | 0.4319 | 0.0642 | 0.8604 | 0.4080 | +2.26 / +4.22 | +5.91 / +4.07 |
| 30 | `equal_avg_3` (1/3 W4 + W3 + Lasso) ★ | 0.4125 | 0.4205 | **0.0412** | 0.8949 | 0.4220 | **+4.87** / **+4.50** | +3.81 / +2.81 |
| 30 | `equal_avg_2` (1/2 W4 + Lasso) | **0.4132** | 0.4214 | **0.0412** | **0.8950** | **0.4221** | +3.81 / +3.64 | +5.82 / +4.51 |
| 30 | `blend2_global` (W4 + Lasso, QP) | 0.4129 | 0.4212 | 0.0413 | **0.8950** | 0.4217 | +3.52 / +3.44 | +6.12 / +4.65 |
| 30 | `blend2_regime` (W4 + Lasso × ToD) | 0.4129 | **0.4215** | 0.0413 | **0.8950** | 0.4217 | +3.54 / +3.48 | +6.14 / **+4.89** |
| 30 | `blend3_global` (W4 + W3 + Lasso, QP) | 0.4123 | 0.4208 | 0.0413 | 0.8949 | 0.4218 | +3.42 / +3.35 | +5.33 / +4.18 |
| 30 | `blend3_regime` (W4 + W3 + Lasso × ToD) | 0.4123 | 0.4210 | 0.0413 | 0.8949 | 0.4218 | +3.43 / +3.40 | +5.34 / +4.35 |
| 30 | `blend3_affine` (intercept + scaled Ridge) | 0.4060 | 0.4148 | 0.0418 | 0.8939 | 0.4135 | +1.80 / +2.13 | +1.04 / +0.56 |
| 30 | `causal_selector` (prior-month pick) | 0.4129 | 0.4214 | 0.0413 | **0.8950** | 0.4217 | +3.52 / +3.47 | **+6.21** / +4.75 |

![Left: Standalone ensemble components (Lasso, Wave 3 XGB, Wave 4 XGB) vs. the frozen zero-parameter Equal-Weight Blend-3 (1/3 each), Causal Selector, and in-sample hindsight oracle ceiling across all three horizons (Mar–Jun 2021, All-17 Equal-Weight OOS R²). Right: 8-variant ensemble ablation gain (bps) over the best standalone component (Wave 4 XGB) with dotted oracle ceilings.](../figures/xgb_ensemble_components_and_performance.png)

**Key ensemble findings:**
- **Zero-parameter equal averaging (`equal_avg_3`) beats every causally fitted scheme on $H=5/15$ Mar–Jun and $H=30$ Apr–Jun — and is fixed after the ablation as our single rule for the official July evaluation:** `equal_avg_3` (`1/3 W4 + 1/3 W3 + 1/3 Lasso`) achieves **`0.4502 / 0.4034 / 0.4125`** Mar–Jun Eq-17 $R^2$ (`0.4518 / 0.4082 / 0.4220` on Apr–Jun), outperforming every learned simplex variant and the month-by-month `causal_selector` (`0.4494 / 0.4026 / 0.4129`) on Mar–Jun at $H=5$ and $H=15$ and beating every learned variant on Apr–Jun at $H=30$ (`0.4220` vs. `0.4217–0.4218`), while trailing `blend2_global`, `blend2_regime`, and `causal_selector` by only `4 bps` on full Mar–Jun at $H=30$ (`0.4125` vs. `0.4129`) and `blend2_regime` by `1 bp` on Apr–Jun at $H=15$ (`0.4082` vs. `0.4083`). Blending pays substantially at $H=15$ (`+44 bps` vs. Wave 4, `t=+3.60`, `4/4` mo) and $H=30$ (`+105 bps` vs. Wave 4, `t=+4.87`, `17/17`, `4/4` mo), while at $H=5$ the gain over standalone Wave 4 is modest (`+5 bps`, `t=+0.63`).
- **Why meta-weight optimization hits a hard ceiling:** An in-sample hindsight oracle fitting per-regime simplex weights directly on Mar–Jun reaches only **`0.4509 / 0.4041 / 0.4136`** (`+7 / +8 / +11 bps` above `equal_avg_3`), showing that virtually all ensemble gain comes from **cross-family diversity** (linear shrinkage + uniform-weighted trees + equal-17-weighted trees) rather than tuning meta-weights. After the March–June ablation, we fixed `equal_avg_3` before the official five-model July evaluation. We used the same one-third weights for Lasso, Wave 3 and Wave 4 at every horizon and throughout July. Section 6.1 documents the earlier preliminary July evaluation and the uncertainty about its influence on later modeling decisions.
- **Ablation nuances (March prior, regime vs. global, and affine stacking):** (a) Among learned variants, `blend3`'s Mar–Jun lead over `blend2` at $H=5/15$ is largely an artifact of March's fixed `1/3` start (`2/3` trees) vs. `blend2`'s `1/2` start — on learned-only Apr–Jun at $H=15$, `blend2_regime` (`0.4083`) edges `blend3_regime` (`0.4082`) and `blend3_global` (`0.4080`, DM `t = −0.84` vs. `blend2_global`). (b) Regime-aware fitting improves `blend2` on All-17 Pooled $R^2$ at $H=15$ (`t = +2.56`) and $H=30$ (`t = +2.45`), but Equal-17 gains (`+0.5` to `+1.1 bps`, `t = +0.50` to `+0.96`) are not statistically significant and `blend3_regime` does not beat `blend3_global` at $H=30$ or $H=5$ Pooled. (c) Trace-scaled affine Ridge (`blend3_affine`) underperforms every simplex/equal blend by `7–20 bps` at $H=5$, `44–52 bps` at $H=15$, and `63–72 bps` at $H=30$ (`16–86 bps` on Apr–Jun), confirming that simplex/equal constraints prevent intercept/scale overfitting.
- **Full-sample diagnostic regime structure (Figure below):** Fitting `blend3_regime` on full Mar–Jun as an interpretability diagnostic confirms Sections 5.4.3 & 6.3: the exact Eq-17 simplex puts heavier tree weight (`W4+W3`) at `open_60m` and `close_60m` and heavier Lasso weight during `midday` at every horizon (`92% / 74% / 89%` at $H=5$, `80% / 58% / 76%` at $H=15$, and `58% / 49% / 66%` at $H=30$).

![Mar–Jun full-sample diagnostic simplex weights by intraday regime (open_60m, midday, close_60m) for H=5, 15, and 30 minutes under the exact global Eq-17 objective (interpretability diagnostic; frozen July rule uses equal 1/3 weights).](../figures/xgb_blend_regime_weights.png)

![Left: Monthly All-17 Equal-Weight OOS R² stability across March–June 2021 (plotting the archived models-v2 0.05-step Grid Blend-2 alongside Lasso and Wave 4). Right: Intraday per-asset MSE reduction (%) vs. linear-v0 Lasso by 30-minute ET bucket, confirming blend and tree gains peak at the open and close.](../figures/xgb_monthly_stability_and_tod.png)

### 6.4 Additional Validation Checks & Model Freeze Criteria

- **Post-hoc ElasticNet (`L1 + L2`) check on clean 173 features:** Tested both per-asset ($H=30$, 60 asset-folds: `EN(0.5)` vs. `Lasso` paired log-MSE `−0.7%`, $t=-0.59$, exact 30/60 split) and pooled Pipeline (iii) `within` across all three horizons (`ALL_173_FEATURE_COLUMNS`, exact `v4_lib` preprocessing, strict nested prior-month selection): fixed `EN(0.5)` loses significantly to `Lasso-173` on all three horizons (`DM t = −2.05 / −3.41 / −2.23`), and nested-tuned `l1_ratio` is significantly worse at $H=5$ (`−21 bps`, $t=-2.26$) and not significant at $H=15$ (`+7 bps`, $t=+0.83$) or $H=30$ (`+3 bps`, $t=+0.69$). Thus `within/lasso` stands cleanly as the linear benchmark.
- **Frozen candidate artifacts for Section 8 July lockbox evaluation:** All March–June predictions and bit-exact verified Fold 4 boosters are archived in the GitHub release `final` as the artifacts `linear-v0` (Pipeline iii `within/lasso`), `models-v0` (untuned XGBoost), `models-v1` (Wave 3 XGBoost), and **`models-v2`** (Wave 4 XGBoost + archived `0.05`-step Grid Blend-2). For Section 8, we fix one single zero-parameter ensemble rule across all three horizons after the Mar–Jun ablation and before the official July evaluation — **`Equal-Weight Blend-3` (`1/3 Wave 4 + 1/3 Wave 3 + 1/3 Lasso`, `tuning/blend.py`)** — reproduced directly from the `linear-v0`, `models-v1`, and `models-v2` release components alongside `Causal Selector` (`tuning/results/blend_summary_h{5,15,30}.json`). After the team signed off on the freeze, we scored the official five-model lineup once on July 2021 data (Section 8). The earlier untuned XGBoost evaluation is documented in Section 6.1.
- **Operational note:** Late-fold Wave 4 173-column refits peaked at `4.7–5.4 GiB` RSS (`4,845–5,530 MiB`) with `--n-jobs 6` (`MALLOC_ARENA_MAX=2`); single-shot July refits on 6 months of data should keep `MALLOC_ARENA_MAX=2` and `--n-jobs 4` to stay comfortably within memory limits.

![Unified cross-model comparison across OLS, Ridge, Lasso (linear-v0), Per-Asset XGB, Untuned XGB (models-v0), Wave 3 XGB (models-v1), Wave 4 XGB (models-v2), and the frozen ★ Equal-Weight Blend-3 on identical March–June 2021 rows (all 17 assets) across All-17 Equal-Weight OOS R², All-17 Pooled OOS R², median QLIKE reduction vs. historical baseline, and Spearman rank correlation.](../figures/eval_cross_model_mar_jun.png)

**Calibration and feature-family importance of the tree models.** To keep this section comparable with Sections 5.3 and 5.4.2, the same two diagnostics are drawn for the trees, in the same layout (`tuning/make_xgb_figures.py`).

**Calibration of top-decile probabilities.** Each model's forecast is turned into a top-decile probability with its pinned March–June error scale (the rule of the final evaluation, `tuning/results/july_eval_prereg.json`), so all four curves use one rule. Section 5.3 used each fold's training RMSE instead, so its Lasso curve differs slightly from the one here.
- **Same S-shape as the Lasso.** At $H = 5$ Blend-3's predicted 0.14 is an observed 0.02, and a predicted 0.54 an observed 0.67. By $H = 30$ the curve is close to the diagonal (0.45 → 0.44, 0.65 → 0.76).
- **The trees do not fix calibration.** Wave 3, Wave 4 and Blend-3 lie on top of the Lasso at every horizon. Their Brier scores are within 0.001 of it (Blend-3: 0.052 / 0.028 / 0.019, against 0.058 / 0.046 / 0.037 for always predicting the base rate).
- **Next step.** As in Section 5.3, a recalibration fitted on training months would help every model alike; it was not pre-registered, so it is not done here.

![Calibration of top-decile probabilities by horizon for the Lasso, Wave 3, Wave 4 and Equal-Weight Blend-3 (all 17 assets, March–June; bins with fewer than 200 rows omitted).](../figures/xgb_calibration.png)

**Feature-family importance.** The method is Section 5.4.2's (`tuning/xgb_feature_importance.py`):
- each family's columns are permuted together by swapping sessions within (asset, minute) strata, with the fitted model kept;
- the loss is the per-session MSE on the liquid rows, with session-clustered $t$-statistics and three repeats;
- the families are Section 5.4.2's, with the 64 tree-only columns (173 − 109: raw levels and extra transforms) assigned to the family of the quantity they measure.

Only the June (Fold 4) boosters are published (not Folds 1–3); we evaluate Wave 3 (`models-v1`) here, covering the 22 June sessions, while the Lasso's analysis covers all 86 March–June sessions. Applied to the rebuilt June design, the June booster's predictions correlate 0.999 with the published 5-seed June forecasts at every horizon. Section 5.4.2's drop-and-refit panel would need many XGBoost refits and is not repeated.
- **The trees concentrate on the asset's own recent volatility.** Permuting it raises June MSE by 19% / 43% / 55% at $H = 5 / 15 / 30$, against 8% / 17% / 19% for the Lasso. The trees split directly on the raw and log RV, range, bipower, quarticity and quote-midpoint RV columns of this block.
- **Every other family matters less to the trees than to the Lasso**, though all four below are significant ($|t| \ge 2$):
  - session-to-date volatility: 1.0 / 3.3 / 6.4% (Lasso 3.7 / 9.0 / 13.8%);
  - trading activity: 1.2 / 2.4 / 2.6% (2.6 / 6.8 / 8.9%);
  - the market level: 0.6 / 1.7 / 2.8% (1.3 / 4.8 / 6.8%);
  - spreads: 0.2 / 0.7 / 0.8% (0.6 / 2.9 / 3.5%).
- **The time-of-day volatility norm matters a little for the trees.** That family adds 0.1 / 0.4 / 1.0% ($|t| \ge 2$), against about zero for the Lasso.
- **The calendar row tests only `day_of_week`.** The permutation swaps sessions within (asset, minute) strata, so the seven clock-time columns (`minutes_since_open`, `tod_*`) never change. This is why the Lasso's 9% coefficient share on calendar (Table 5.8) reads about zero under permutation. For the trees, `day_of_week` adds up to 1.1% (not significant).
- **Two confounds limit the side-by-side comparison.**
  - *Sample:* the tree panel is June only (22 sessions, including the 16 June FOMC spike); the Lasso panel is March–June (86 sessions).
  - *Family size:* the tree families have more columns, and a family with more columns can lose more when permuted together. Own recent volatility has 37 columns against 18 (adding raw levels and the `vol_ratio_*` / `log_vol_ratio_*`, `log_noise_ratio_*` and `log_range_to_rv_*` columns), trading activity 38 against 16, and liquidity/spread 23 against 13.
  - The tree analysis also uses a single seed.

![Feature-family importance, family permuted and model kept. Left: Wave 3 XGBoost, June fold (22 sessions). Right: the Lasso, March–June (86 sessions; left panel of the Section 5.4.2 figure). Families in the Section 5.4.2 order; the calendar row permutes `day_of_week` only; bars beyond 12% are cut and labelled; faded bars: |t| < 2.](../figures/xgb_family_importance.png)

**By time of day ($H = 15$).** The trees lean on recent volatility most in the early afternoon: permuting it raises MSE by 81% and 74% in the 14:00 and 14:30 buckets, against 23–40% before noon. The market family also peaks at 14:00 (6.8%). June includes the 16 June FOMC statement at 14:00, which likely contributes; one month cannot separate it from a regular afternoon pattern.

![Wave 3 permutation importance by 30-minute bucket, H = 15, June fold, top eight families.](../figures/xgb_tod_importance.png)
