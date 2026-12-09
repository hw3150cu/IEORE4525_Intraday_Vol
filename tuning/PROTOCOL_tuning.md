# XGBoost Hyperparameter Tuning Protocol (`tuning/`)

This document specifies the exact methodology, target scale, validation splits,
feature pools, Optuna search space, and reproducibility contracts for the
`dataset-v4` tree-tuning pipeline implemented in `tuning/`.

## 1. Target Scale & Metric Parity

- **Target variable**: Every model in `tuning/` optimizes and evaluates on the
  exact `dataset-v4` target column `target_h{H} = log(RV_{t,t+H} + 1e-5)` for
  `H in {5, 15, 30}` — the **identical log-RV scale** used by `baseline/` and
  `regression/v4/`.
- **`target_mode` naming**:
  - `log_rv` (canonical name; previously aliased as `raw` in Wave 1–2 logs):
    trains directly on the stored `target_h{H} = log(RV + 1e-5)` column without
    per-asset demeaning.
  - `within`: subtracts fold-local per-asset training means (`mu_asset(train)`)
    from `target_h{H}` during training and adds them back at prediction time.
  - No model in `tuning/` ever trains on un-logged raw-RV MSE.
- **Row parity**: `tuning/splits.py:scored_mask` enforces
  `target_valid_h{H} == True`, finite `target_h{H}`, and finite backward
  `rv_{H}m`, matching `regression/v4/` row-for-row (`542,690` / `514,190` /
  `471,440` scored rows across March–June for `H=5 / 15 / 30`).
- **Evaluation slices** (`tuning/metrics.py`, aligned on Issue #44 — strictly All-17):
  1. **All-17 Equal-Weight** (`equal_17`, headline tuning objective):
     `mean_a(1 - SSE_a / SSE_base_a)` across all 17 tickers (`1/17` scale-free
     weight per stock), reported alongside per-stock averaged RMSE, MAE, median
     QLIKE, Spearman rank correlation, Bias, and Mincer–Zarnowitz slope; matched
     during early stopping (Waves 2–4) and training gradients (Wave 4 via
     `--train-weight-mode equal_17`, normalized so `mean(sample_weight) == 1.0`).
  2. **All-17 Pooled** (`all_17`): pooled across all 17 assets (`542,690` /
     `514,190` / `471,440` rows) across all 5+ metrics (MAE, RMSE, OOS R²,
     median/mean QLIKE, Spearman, Bias, MZ slope), plus turbulent-day residuals
     and Newey–West Diebold–Mariano tests.
  - *(Legacy `liquid_15` columns remain supported in code for backward
    compatibility with Wave 1–2 logs, but headline reporting focuses strictly on
    All-17 Equal-Weight and All-17 Pooled.)*

## 2. Validation Splits & Lockbox Guard

- **Lockbox invariant (`tuning/splits.py:enforce_lockbox_guard`)**: July 2021
  (and anything after `2021-06-30`) is physically excluded before any split or
  preprocessing runs; passing a validation month `>= 2021-07` raises `ValueError`.
- **Outer splits (`intraday_project.pdf` §6, Table 1)**:
  - Fold 1: Train `Jan–Feb` → Validate `2021-03`
  - Fold 2: Train `Jan–Mar` → Validate `2021-04`
  - Fold 3: Train `Jan–Apr` → Validate `2021-05`
  - Fold 4: Train `Jan–May` → Validate `2021-06`
  - Final Test (single-use after model freeze): Train `Jan–Jun` → Test `2021-07`
  - Embargo: **30 minutes** (`>= H` for all `H in {5, 15, 30}`) between the end
    of every training set and the start of its validation set.
- **Inner tuning splits** (strictly inside each outer fold's training period):
  - **Wave 2 (`--inner-split-mode expanding_monthly`)**: expanding monthly inner
    folds strictly prior to the outer month (`Feb` for Mar; `Feb..May` for Jun).
  - **Wave 3 (`--inner-split-mode chrono_80_20`)**: fixed chronological
    **80% Inner-Train / 20% Inner-Val** split on unique NY timestamps inside
    `outer_fold.train_mask`, separated by a strict **30-minute embargo**.
    Eliminates Fold 1's 50/50 data starvation (`Jan` only → 80% of `Jan–Feb`)
    and aligns Fold 4 / Final inner validation (~1 full trading month) with the
    1-month outer forecast horizon.
- **Full outer-train refit**: After Optuna selects hyperparameters and boosting
  rounds (`n_trees`) strictly on the inner split, the final fold model is
  **retrained on 100% of the outer fold's training period** (inner train + inner
  val combined) before predicting the blind outer validation month.

## 3. Feature Pools & Fold-Local Preprocessing (`tuning/features.py`)

- `all_173` (Wave 3): all **173** causal numeric features in frozen `dataset-v4`
  (123 `CANDIDATE_FEATURE_COLUMNS` + 50 additional causal columns including
  signed `overnight_gap_ret`, arithmetic `xasset_rv_mean*`, `rv_day_so_far`,
  `vol_ratio_*`, and `xasset_count`), removing any reliance on linear-model
  feature pruning.
- `full_123`: canonical `api.CANDIDATE_FEATURE_COLUMNS` (123 features).
- `pruned_no_zero_fams`: 94 features dropping zero-value linear families from
  Report §5.4.
- **Ticker encoding & cold-start IPO handling (`COIN`, April 14, 2021)**:
  - `native_cat` (Wave 1 structural gate winner) builds a fold-local
    `CategoricalDtype` strictly from `train_assets`. Unseen validation tickers
    (`COIN` in April, plus held-out tickers in Leave-One-Asset-Out) map to `NaN`
    with zero leakage; April 14 pre-listing morning bins (`09:30–13:29 ET`) are
    excluded by `scored_mask` (first scored `COIN` row is `13:30 ET`).
  - **Wave 4 `--ticker-dropout 0.05`:** deterministically masks `asset_cat -> NaN`
    on 5% of **training rows only** (never validation rows) so XGBoost's `NaN`
    categorical branch learns a calibrated generic cross-asset forecast instead
    of routing cold-start listings down an arbitrary default partition (Wave 3
    cold-start `COIN` showed under-dispersed MZ slopes of `1.22–1.26` vs.
    `1.02–1.06` once in-vocabulary in May–June).
  - **Reporting discipline:** Main tables keep April `COIN` (realistic cold-start
    forecasting) and include a sensitivity breakdown with/without April `COIN`
    plus dedicated cold-start metrics. Pipeline (i) Per-Asset comparison
    (`tuning/per_asset_xgb.py`) reports **both** matched rows where all
    pipelines produce their own forecasts (excluding April `COIN`) and the full
    panel with baseline fallback.

## 4. Optuna Search Space, LR Decay & Multi-Seed Bagging (`tuning/optuna_xgb.py`)

- **Sampler & persistence**: `TPESampler(seed=1000 + 10*H + seed, multivariate=True)`
  with SQLite persistence (`tuning/studies/`) and top-5 warm-starting across
  sequential outer months.
- **Wave 3 search space**:
  - `grow_policy`: `{"depthwise", "lossguide"}` (`max_depth in [3, 10]` or
    `max_leaves in [16, 256]` log-int)
  - `n_estimators`: `250..1500` step `50` (early-stopped at `100` rounds on
    Equal-17 validation RMSE)
  - `learning_rate`: `[0.005, 0.05]` (log-uniform)
  - `lr_schedule` (`--lr-decay`): `{"constant", "cosine", "exponential"}` with
    `lr_end_ratio in [0.15, 0.70]` via `xgboost.callback.LearningRateScheduler`,
    anchored to the sampled `n_estimators` so the 100% outer-train refit replays
    the exact per-round learning-rate curve
  - `min_child_weight`: `[10, 500]` (log), `gamma`: `[1e-4, 2.0]` (log)
  - `colsample_bytree`: `[0.25, 0.90]`, `colsample_bylevel`: `[0.40, 1.0]`,
    `colsample_bynode`: `[0.40, 1.0]`, `subsample`: `[0.55, 1.0]`
  - `reg_alpha`: `[1e-4, 20.0]` (log), `reg_lambda`: `[1e-2, 100.0]` (log)
  - `max_bin`: `{128, 256, 512}`, `objective`: `{"reg:squarederror", "reg:pseudohubererror"}`
- **Multi-seed stability & bagging**: Each outer fold's chosen config is
  retrained across 5 seeds `(42, 137, 2026, 777, 9999)` and averaged into a
  5-seed bagged ensemble (`optuna_seeds_h{H}_{tag}.csv`).

## 5. Reproducibility & Code Map

- `tuning/splits.py` — lockbox guard, row-parity mask, outer/inner splitters, feature pools
- `tuning/features.py` — fold-local zero-leakage preprocessing, target normalization, & training ticker dropout
- `tuning/metrics.py` — All-17 Equal-Weight & All-17 Pooled metrics, DM test, turbulent-day residuals
- `tuning/structural.py` — Wave 1 structural gate harness
- `tuning/optuna_xgb.py` — Wave 2, Wave 3, & Wave 4 nested Optuna CLI
- `tuning/per_asset_xgb.py` — Pipeline (i) Per-Asset tuned XGBoost comparison (matched & full-panel with fallback)
- `tuning/blend.py` — zero-parameter equal-weight & causally fitted simplex Linear–Tree blending + 8-variant ablation (`tuning/results/blend_comparison_mar_jun.csv`, `blend_summary_h{5,15,30}.json`)
- `tests/test_tuning.py` — unit tests enforcing zero leakage, lockbox guard, embargo, metric parity, LR decay, ticker dropout, per-asset cold-start handling, causal blend non-lookahead, and bit-exact seed determinism (`pytest -q -W error`)

### Canonical Wave 4 Command (Trajectory-Refined Search Space + Equal-17 Training Weights)

Based on Wave 3 boundary hits (`colsample_bytree` hitting `0.25`, `min_child_weight`
hitting `500`, `max_depth`/`max_leaves` hitting `10`/`256`, `reg_lambda` near `100`,
and `reg:squarederror` winning 11/12 folds), `--search-space wave4` locks
`reg:squarederror`, widens `n_estimators` (`1000..2500` step `100`), `lr`
(`[0.003, 0.04]`), `min_child_weight` (`[20, 1500]`), `max_depth` (`[3, 12]`),
`max_leaves` (`[16, 384]`), `colsample_bytree` (`[0.12, 0.65]`),
`colsample_bylevel` (`[0.25, 1.0]`), `reg_lambda` (`[1e-2, 300]`), and
`max_bin` (`{64, 128, 256, 512}`), aligns training gradients with the All-17
Equal-Weight headline metric (`--train-weight-mode equal_17`, normalized so
`mean(sample_weight) == 1.0`), and uses `--n-trials 120 --patience 15 --min-trials 25`:

```bash
MALLOC_ARENA_MAX=2 python3 -m tuning.optuna_xgb \
  --horizon 15 \
  --objective-slice equal_17 \
  --search-space wave4 \
  --train-weight-mode equal_17 \
  --inner-split-mode chrono_80_20 \
  --inner-val-frac 0.20 \
  --feature-set all_173 \
  --target-mode log_rv \
  --representation v4_raw \
  --ticker-encoding native_cat \
  --ticker-dropout 0.05 \
  --n-trials 120 \
  --max-estimators 2500 \
  --lr-decay \
  --early-stopping-rounds 100 \
  --patience 15 \
  --min-trials 25 \
  --verify-seeds 42 137 2026 777 9999 \
  --n-jobs 6 \
  --tag wave4_173_eq17w
```

### Canonical Wave 3 Command

```bash
python3 -m tuning.optuna_xgb \
  --horizon 15 \
  --objective-slice equal_17 \
  --inner-split-mode chrono_80_20 \
  --inner-val-frac 0.20 \
  --feature-set all_173 \
  --target-mode log_rv \
  --representation v4_raw \
  --ticker-encoding native_cat \
  --n-trials 100 \
  --max-estimators 1500 \
  --n-estimators-max 1500 \
  --lr-min 0.005 \
  --lr-max 0.05 \
  --lr-decay \
  --early-stopping-rounds 100 \
  --patience 25 \
  --verify-seeds 42 137 2026 777 9999 \
  --n-jobs 6 \
  --tag wave3_173_c8020
```

### Canonical Blending Command (Directly on GitHub Release Assets)

Download `linear-v0`, `models-v1`, and `models-v2` release parquets into local directories and run:

```bash
python3 -m tuning.blend \
  --lasso-dir /path/to/linear-v0 \
  --wave3-dir /path/to/models-v1 \
  --wave4-dir /path/to/models-v2 \
  --output-dir tuning/results
```

## 6. Completed Wave 3 (`models-v1`), Wave 4 (`models-v2`) & Blend Summary

| $H$ | Model | Eq-17 $R^2_{\text{OOS}}$ | All-17 Pool $R^2_{\text{OOS}}$ | Apr `COIN` $R^2$ | vs. `linear-v0` Lasso (Eq-17 DM $t$) |
|---:|---|---:|---:|---:|---|
| 5 | Wave 3 (`models-v1`, PR #66) | 0.4477 | 0.4548 | 0.3257 | +87 bps ($t=+4.54$, 14/17) |
| 5 | Wave 4 (`models-v2`, PR #72) | 0.4497 | 0.4639 | **0.3413** | +108 bps ($t=+4.44$, 15/17; Pool $t=+2.46$) |
| 5 | Causal Selector (`tuning/blend.py`) | 0.4494 | **0.4653** | — | +105 bps ($t=+6.44$, 16/17, 4/4 mo) |
| 5 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | **0.4502** | 0.4652 | — | **+113 bps ($t=+6.66$, 16/17, 4/4 mo; +5 bps vs W4, $t=+0.63$)** |
| 15 | Wave 3 (`models-v1`, PR #64) | 0.3950 | 0.4211 | 0.2609 | +69 bps ($t=+1.61$, 12/17) |
| 15 | Wave 4 (`models-v2`, PR #73) | 0.3990 | 0.4275 | **0.2976** | +108 bps ($t=+2.74$, 13/17, 4/4 mo) |
| 15 | Causal Selector (`tuning/blend.py`) | 0.4026 | **0.4319** | — | +144 bps ($t=+5.91$, 16/17, 4/4 mo) |
| 15 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | **0.4034** | 0.4318 | — | **+152 bps ($t=+5.30$, 16/17; +44 bps vs W4, $t=+3.60$, 4/4 mo)** |
| 30 | Wave 3 (`models-v1`, PR #69) | 0.4016 | 0.4091 | 0.2745 | +3 bps ($t=+0.06$, 10/17) |
| 30 | Wave 4 (`models-v2`, PR #74) | 0.4020 | 0.4108 | **0.2821** | +7 bps ($t=+0.14$; +126 bps vs. `models-v0`, $t=+3.95$) |
| 30 | Causal Selector (`tuning/blend.py`) | **0.4129** | **0.4214** | — | **+116 bps ($t=+6.21$, 17/17, 4/4 mo; +109 bps vs W4, $t=+3.52$)** |
| 30 | Equal-Weight Blend-3 (`1/3 W4+W3+Lasso`) ★ | 0.4125 | 0.4205 | — | +112 bps ($t=+3.81$, 15/17; +105 bps vs W4, $t=+4.87$, 17/17, 4/4 mo) |

*★ Single zero-parameter blend rule fixed after the Mar–Jun ablation and before July lockbox evaluation (only July 2021 provides a fully out-of-selection estimate). All DM $t$-statistics use `tuning.blend.pairwise_dm_summary` (exact Eq-17 normalized-MSE daily contributions, Newey–West HAC, 86 trading days, 5 lags).*

Pipeline (i) Per-Asset Tuned XGBoost (Wave 3 hyperparameters, `seed=42`, `tuning/results/per_asset_summary_h{5,15,30}_wave3_per_asset.json`) trails matched `seed=42` Pooled Wave 3 by `−180 / −586 / −943 bps` and 5-seed bagged Pooled Wave 4 by `−205 / −631 / −957 bps` on identical rows excluding April `COIN`.

