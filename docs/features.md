# Feature Engineering Guide — Candidate Feature Pool, Recipes & Train-Only Evidence

This is the single master reference for the team's engineered **candidate feature pool** in `dataset-v4`: **how many candidate features we built**, **which algebraic view fits unpenalized linear vs. tree/penalized models**, **how every feature is constructed**, and **what the strictly train-only (January–February 2021) screening shows**. Final feature selection and pruning are decided during March–June walk-forward model validation, not here.

- For data cleaning, schema, staleness flags, and walk-forward split rules, see [`docs/dataset.md`](dataset.md).
- For full univariate tables, all 68 raw cluster lists, exact formulas, censoring audits, full Ridge ablation tables, and reproducibility details, see [`docs/feature_appendix.md`](feature_appendix.md).
- For the 20 verified academic reference PDFs backing these features, see [`papers/README.md`](../papers/README.md).

> **Sample discipline (binding).** Every IC, cluster count, rank, censoring rate, and inner-fold Ridge metric in this document and in `docs/feature_appendix.md` was computed strictly on **January–February 2021** (`[2021-01-01, 2021-03-01)` America/New_York; `188,853` rows, 16 assets; `COIN` absent). March–June 2021 validation months and July 2021 lockbox test month were never read.

---

## 1. Candidate Feature Pool at a Glance

We start from **98** raw features in release `dataset-v3` (48 already clean/bounded + 50 skewed raw levels). Applying our two deterministic, zero-lookahead feature modules — `transforms.py` (PR #30, 53 log/scale replacements) and `volatility_decomp.py` (PR #33, 22 jump/semivariance/quote-RV/multi-day HAR additions) — yields **one pre-built engineered candidate pool in `dataset-v4`** with two algebraic views (starting points for walk-forward model selection, *not* final selected subsets):

| Algebraic View | API Constant | Candidate Count | Exact Composition | Independent Clusters (`\|ρ\| ≥ 0.85`, Jan–Feb) | Complete-Row Rank (Jan–Feb) | Effective Spectral Rank |
|---|---|---:|---|---:|---:|---:|
| **Full candidate pool** *(trees / penalized models)* | **`CANDIDATE_FEATURE_COLUMNS`** | **123** | `48` retained raw + `53` log/norm + `22` decomp | **89** | 109 / 123 *(−14 exact diffs)* | 32.87 |
| **Full-rank linear basis** *(unpenalized OLS / Ridge)* | **`LINEAR_BASIS_FEATURE_COLUMNS`** | **109** | `123` minus `14` exact `(a − b)` linear-span diffs (`include_differences=False`) | **78** | **109 / 109** *(exact full rank)* | 30.92 |

**Optional add-ons (not counted in 123 / 109):**
- **`+4` design-matrix interactions** via `build_design_matrix(interactions=True)` (`session_progress × RV`, `|overnight_gap| × first_30m`, centered market × idiosyncratic vol, `volume × spread_z`).
- **`+9` raw-panel quote-intensity features** via `build_quote_intensity_features(panel)` when reading raw cleaned `panels-v1` (`log1p_quote_ticks_sum_{5,15,30}m`, `log_quote_to_trade_ratio_{5,15,30}m`, `log_quote_range_{5,15,30}m`).
- **Asset encoding / normalization** (assignment §5 pipeline 3): asset dummies (`encode_asset_ids`) + fold-safe `PerAssetNormalizer` (`fit_asset_normalizer`).

### Feature Lineage & Why We Stop Here

| Stage / Diagnostic Pool | Columns | Clusters (`\|ρ\| ≥ 0.85`) | Complete-Row Rank (`n_complete`) | Effective Spectral Rank | Role |
|---|---:|---:|---:|---:|---|
| `raw_98` (`dataset-v3` raw) | 98 | 68 | 89 / 98 (`142,014`) | 33.64 | Baseline raw matrix (−9 `_mean = _sum/w` dupes) |
| `log_replaced_101` (PR #30) | 101 | 77 | 91 / 101 (`142,014`) | 32.28 | Replaced 50 skewed raw cols with 53 log/norm |
| `log_ols_basis_91` (PR #30 OLS) | 91 | 69 | 91 / 91 (`142,014`) | 31.76 | Full-rank pre-decomp linear basis (−10 diffs) |
| `combined_151` *(diagnostic)* | 151 | 88 | 132 / 151 (`142,014`) | 34.54 | Raw + PR #30 side-by-side (not recommended) |
| **`log_plus_decomp_123`** *(candidate pool)* | **123** | **89** | **109 / 123** (`103,559`) | **32.87** | **Full candidate pool (`CANDIDATE_FEATURE_COLUMNS`) — starting point for trees / penalized models** |
| **`log_plus_decomp_ols_109`** *(linear basis)* | **109** | **78** | **109 / 109** (`103,559`) | **30.92** | **Full-rank algebraic basis (`LINEAR_BASIS_FEATURE_COLUMNS`) — starting point for OLS / Ridge / Lasso** |
| `combined_all_173` *(diagnostic)* | 173 | 100 | 150 / 173 (`103,559`) | 35.55 | Kitchen-sink upper bound (duplicates raw + log) |

Even as columns grew from **98 → 173**, intrinsic **effective spectral rank stayed at ~31–36** because all features derive from the same 1-minute trade + quote tape. Feature engineering has reached its natural plateau; the highest-leverage next step is walk-forward modeling.

---

## 2. Complete Inventory of the 123 Candidate Features

Every feature below belongs to one of three disjoint sources (**48 + 53 + 22 = 123**, zero overlap). Columns marked `†` (**14 total**: 10 in `LOG_DIFFERENCE_FEATURES` + 4 in `DECOMP_DIFFERENCE_FEATURES`) are exact linear combinations of parent log columns on complete rows and are dropped automatically for OLS when `include_differences=False` (yielding the **109** full-rank linear basis).

### 2.1 Retained Clean / Bounded Raw Features from `dataset-v3` (48 columns)

| Group | Count | Columns | Train-Only Signal Note (H=15) |
|---|---:|---|---|
| Calendar & diurnal harmonics | 8 | `minutes_since_open`, `day_of_week`, `tod_sin/cos`, `tod_sin2/cos2`, `tod_sin3/cos3` | Structural deseasonalization (`minutes_since_open` IC −0.380); `day_of_week` zero univariate IC |
| Staleness flags | 2 | `Trade Stale Indicator`, `Bid-Ask Stale Indicator` | Illiquidity controls; sign flips pooled (+0.12/+0.18) vs within-asset (−0.10/−0.04) |
| Signed returns (trade & mid) | 7 | `ret_{1,5,15,30}m`, `mid_ret_{1,5,15}m` | Weak univariate IC; `ret`/`mid_ret` pairs have `ρ = 0.93–0.99` |
| Distance from highs / lows | 6 | `dist_from_high_{5,15,30}m`, `dist_from_low_{5,15,30}m` | Strong (−0.47 to +0.41); `15m`/`30m` pairs near-duplicate (`ρ ≈ 0.83–0.85`) |
| Volume acceleration | 3 | `volume_accel_{5,15,30}m` | Modest/weak univariate signal (short/long volume mean − 1) |
| Quote liquidity & imbalances | 12 | `spread_chg_{1,5}m`, `spread_zscore_{15,30}m`, `qa_{volume,ticks}_imbalance`, `qa_{volume,ticks}_imbalance_mean_{5,15,30}m` | Thin univariate signal (`spread_zscore_30m` dead; `qa_volume_imbalance` 33.9% NaN on TGP); interaction candidates for trees |
| Higher moments & autocorr | 6 | `ret1m_autocorr_{15,30}m`, `rskew_{15,30}m`, `rkurt_{15,30}m` | Thin univariate IC; `rskew_15m` near zero |
| Scale-free cross-asset | 4 | `xasset_ret_mean`, `xasset_logrv_mean`, `xasset_ret_dispersion`, `xasset_logrv_dispersion` | `xasset_logrv_mean` strong (+0.438 pooled / +0.658 per-asset median); `xasset_ret_dispersion` +0.321 |

*(The other 50 raw `dataset-v3` columns — raw `rv_*`, `range_*`, `vol_ratio_*`, `rv_tod_ratio_*`, `rv_day_so_far`, `overnight_gap_ret`, `spread*`, `{volume,value,ticks}_{sum,mean}_*`, `volume_tod_ratio`, `avg_trade_size_*`, `xasset_rv_mean*`, `xasset_count` — are replaced by the log/scale-normalized columns below.)*

### 2.2 Log & Scale-Normalized Transforms (`intraday_vol/modeling/transforms.py`, 53 columns)

| Group | Count | Columns (`†` = omitted in 109 OLS basis) | Train-Only Signal Note (H=15) |
|---|---:|---|---|
| `log_rv` | 8 | `log_rv_{5,15,30,60}m`, `log_rv{5,15,30}m_lag1d`, `log_rv_day_rate` | Strongest linear predictors (`log_rv_30m` Pearson +0.796, kurtosis +0.18); **`log_rv_day_rate`** rescues `rv_day_so_far` (within-asset IC `0.031 → 0.719`, 0.26% NaN) |
| `log_range` | 6 | `log_range_{5,15,30}m`, `log_range_to_rv_{5,15,30}m`† | `log_range_30m` Pearson +0.752 (kurtosis +0.09); range-to-RV contrasts jump vs bounce |
| `log_diurnal_ratios` | 6 | `log_rv_tod_ratio_{5,15,30}m`, `log_vol_ratio_{5_15,5_30,15_30}`† | Additive log diurnal ratios & term-structure slopes |
| `log_cross_asset` | 2 | `log_rv_rel_market_15m`†, `xasset_logrv_mean_x_session` | Idiosyncratic vol vs market factor + close-commonality session interaction |
| `log_activity` | 13 | `log1p_{ticks,volume,value}_sum_{5,15,30}m`, `log_volume_tod_ratio`, `log1p_avg_trade_size_mean_{5,15,30}m` | Compresses extreme power laws (`volume_tod_ratio` kurtosis `26,209 → 2.6`); strong within asset (+0.52–0.62) once asset-normalized |
| `log_liquidity` | 10 | `log_spread`, `log_spread_{mean,std}_{5,15,30}m`, `log_realized_amihud_{5,15,30}m`† | `log_spread` kurtosis `8,704 → 1.0`; realized Amihud log illiquidity |
| `leverage_magnitude` | 8 | `log_abs_ret_{1,5,15,30}m`, `log_abs_overnight_gap`, `neg_ret_{5,15,30}m` | `neg_ret_30m` Pearson **−0.344** vs signed `ret_30m` −0.040; `log_abs_overnight_gap` recovers unsigned gap signal |

### 2.3 Volatility Decomposition, Quote Volatility & Multi-Day HAR (`intraday_vol/features/volatility_decomp.py`, 22 columns)

| Group | Count | Columns (`†` = omitted in 109 OLS basis) | Train-Only Signal Note (H=15) |
|---|---:|---|---|
| `jump_semivariance` | 12 | `log_rs_pos_{15,30}m`, `log_rs_neg_{15,30}m`, `signed_sv_ratio_{15,30}m`, `log_bv_{15,30}m`, `log_jump_ratio_{15,30}m`, `log_rq_{15,30}m` | `log_rq_30m` L4 vol level +0.819 Spearman; `log_rs_neg` (+0.797) > `log_rs_pos` (+0.778); `log_jump_ratio` is a regime discriminator (flips −0.066 within asset); `signed_sv_ratio` is an incremental HAR asymmetry term (−0.048) |
| `quote_volatility` | 6 | `log_mid_rv_{5,15,30}m`, `log_noise_ratio_{5,15,30}m`† | `log_mid_rv_30m` achieves highest per-asset median IC of all 22 decomp cols (**+0.731**); `log_noise_ratio` isolates bid-ask bounce inflation |
| `har_multiday` | 4 | `log_rv_prev_day`, `log_rv_5d_mean`, `log_rv_20d_mean`, `log_rv_day_vs_5d`† | Strictly prior completed sessions (majority `3/5` & `10/20` warmups); **zero intraday open warmup NaNs** once warmed up; drives +0.005–0.021 opening-hour R² gain |

---

## 3. Canonical Loading Recipe (`dataset-v4` — Pre-Built, No On-the-Fly Rebuild)

All 123 / 109 deterministic, zero-lookahead candidate features are pre-materialized in **`dataset-v4`** (rebuilt locally with `scripts/rebuild_data.py`) (`873,103 rows × 184 cols`) and exposed as column constants in `intraday_vol.api`. Teammates should **load directly from `dataset-v4`** rather than rebuilding features on the fly; only fold-dependent statistics (`FeaturePreprocessor`, `PerAssetNormalizer`) and model-driven feature selection/pruning run inside each walk-forward fold.

```python
from intraday_vol.api import (
    load_dataset,
    CANDIDATE_FEATURE_COLUMNS,     # 123-col candidate pool: 48 retained raw + 53 transforms + 22 decomp
    LINEAR_BASIS_FEATURE_COLUMNS,  # 109-col exact full-rank basis: 123 - 14 exact (a - b) linear-span diffs
    TARGET_COLUMNS,
)
from intraday_vol.modeling.transforms import TRANSFORM_GROUPS
from intraday_vol.modeling.normalization import fit_asset_normalizer

# Option A — Full engineered candidate pool (e.g. XGBoost / LightGBM / Lasso starting pool): 123 cols + targets
df_full = load_dataset(columns=list(CANDIDATE_FEATURE_COLUMNS) + list(TARGET_COLUMNS))
candidate_cols = list(CANDIDATE_FEATURE_COLUMNS)       # 123 cols

# Option B — Exact full-rank algebraic basis (e.g. unpenalized OLS / Ridge starting pool): 109 cols + targets
df_lin = load_dataset(columns=list(LINEAR_BASIS_FEATURE_COLUMNS) + list(TARGET_COLUMNS))
linear_basis_cols = list(LINEAR_BASIS_FEATURE_COLUMNS) # 109 cols

# Optional Pipeline 3 — fold-safe selective per-asset normalization (FIT ON TRAIN FOLD ONLY!)
# Normalize ONLY activity/liquidity levels; never per-asset demean log_rv/log_range for COIN/LOAO.
activity_liq = [
    c for c in (TRANSFORM_GROUPS["log_activity"] + TRANSFORM_GROUPS["log_liquidity"])
    if c != "log_volume_tod_ratio"
]
norm = fit_asset_normalizer(
    train_df, activity_liq, asset_col="asset", method="robust",
    min_asset_rows=200, unseen_fallback="pooled",
)
train_norm, val_norm = norm.transform(train_df), norm.transform(val_df)
```

*(Need the earlier 109-column raw-feature release for legacy `baseline/` or PR #23 reproduction? Pass `load_dataset(release="dataset-v3")`.)*

---

## 4. Empirical Progression (Strictly Train-Only Jan → Feb 2021 Ridge)

Inner walk-forward split strictly inside the training window (train = Jan 2021, 30-min embargo, eval = Feb 2021; `α = 1000`, identical valid row mask across all stages; zero March–July rows read):

### Full February (`all_feb`)

| Horizon | Hist-Vol Anchor | Raw 98 (`raw_pooled`) | + Log/Norm (PR #30) | + Vol Decomp OLS-Basis (PR #33) | Best PR #33 Subset |
|---|---:|---:|---:|---:|---|
| **H=5** RMSE (R²) | 0.8737 (0.2992) | 0.7872 (0.4311) | 0.7744 (0.4494) | **0.7717 (0.4532)** | `all_decomp_ols` (QLIKE `−2.3%`) |
| **H=15** RMSE (R²) | 0.4173 (0.1527) | 0.3850 (0.2788) | 0.3564 (0.3818) | **0.3563 (0.3824)** | `plus_har_multiday`: **0.3556 (0.3848)** |
| **H=30** RMSE (R²) | 0.3014 (0.1611) | 0.2997 (0.1704) | 0.2598 (0.3767) | **0.2591 (0.3800)** | `all_decomp_ols` (`+0.0034` R²) |

### Opening Hour (`open_60m`, `minutes_since_open < 60`)

| Horizon | + Log/Norm (PR #30) RMSE (R²) | + Vol Decomp OLS-Basis (PR #33) RMSE (R²) | Opening-Hour Gain |
|---|---:|---:|---|
| **H=5** (`n=16,719`) | 0.7251 (0.4582) | **0.7219 (0.4629)** | **−0.0032** RMSE, **+0.0047** R², QLIKE **−4.7%** |
| **H=15** (`n=13,679`) | 0.3093 (0.3521) | **0.3043 (0.3730)** | **−0.0050** RMSE, **+0.0209** R², QLIKE **−3.5%** |
| **H=30** (`n=9,119`) | 0.2654 (0.5083) | **0.2601 (0.5278)** | **−0.0053** RMSE, **+0.0195** R², QLIKE **−7.2%** |

**Takeaway:** PR #30 delivered the primary linear breakthrough (`−0.013` to `−0.040` full-day RMSE) by aligning predictor and target scales; PR #33 adds a clean incremental gain across all three horizons, concentrated most strongly in the opening hour (`+0.005` to `+0.021` R²) and offering nonlinear regime-switching signals for tree models.

---

## 5. Six Critical Modeling & Reporting Caveats

1. **Never touch March–July 2021 for feature screening.** All numbers here are Jan–Feb 2021 priors only; March–June walk-forward validation decides final feature selection, and July stays untouched until the model is frozen.
2. **Pass `include_differences=False` (or use `LINEAR_BASIS_FEATURE_COLUMNS`) for unpenalized OLS — and still expect near-collinearity.** Dropping the 14 exact `(a − b)` difference columns removes *exact* linear dependencies (`109 / 109` numerical rank on complete rows), whereas substantial *near-collinearity* across window and activity families remains (e.g., within-asset `log1p_value_sum_*` vs `log1p_volume_sum_*` `ρ ≈ 0.998`, multi-window `log_rv_*`; **78** redundancy clusters and **~31** effective spectral dimensions). Use Ridge/Lasso or cluster pruning whenever individual OLS coefficients are interpreted; keep all 123 columns (`CANDIDATE_FEATURE_COLUMNS`) when pre-built contrasts help penalized shrinkage or axis-aligned tree splits.
3. **Never per-asset demean `log_rv_*` / `log_range_*` on pooled panels with COIN / LOAO.** Stripping stock vol levels forces the model to rely on asset dummies that are all-zero for unseen tickers (dropping H=15 Ridge R² from `0.382 → 0.252`). Normalize only cross-asset-incomparable activity/liquidity columns (`PerAssetNormalizer` with `unseen_fallback="pooled"`).
4. **Interpret `log_rq_*` accurately.** `log_rq_{15,30}m` is an **L4 tail-weighted volatility level** (`¼ log(RQ)`), *not* a standalone RV estimation-error proxy. The BPQ (2016) HARQ attenuation mechanism uses the dimensionless ratio `RQ^(1/2)/RV`, whose log lies in the joint span of `log_rq` and `log_rv`.
5. **Watch the `log(1e-5) ≈ −11.51` censoring floor & `log_bv` staleness overlap.** Quiet small-cap stretches collapse `log_bv` to `−11.51` (~68–73% coincide with `Trade Stale Indicator > 0`), so low-BV episodes are not "pure continuous diffusion." Canonical 1%/99% winsorization clips `log_bv_30m` cleanly (`0.67%` at floor → Pearson jumps `0.573 → 0.728`), whereas `log_bv_15m` (`2.10%`) and `log_mid_rv_5m` (`3.74%`) exceed the 1% clip threshold; prefer `log_bv_30m` or pair short windows with staleness flags in linear models.
6. **Do not drop rows on complete cases.** High-NaN warmup features (`rv_60m` 15.3%, `log_rv_20d_mean` 33.1% inside Jan–Feb due to days 1–10 majority warmup, 0% in Feb–Jul) carry strong signal and describe the opening regime; use tree native missingness or train-only imputation + missingness indicators (`intraday_vol/modeling/preprocessing.py`).

---

## 6. Provenance & Machine-Readable Artifacts

- **Provenance**: Base §4.1–4.4 features → PRs #6/#7; Type-3 core → PR #11 (`papers/`); extended Type-3 → PR #15; interactions → PRs #13/#20; raw screening → PRs #21/#28; preprocessing → PRs #19/#26; canonical loader → PR #22; 53 log/normalized transforms + `PerAssetNormalizer` → PR #30; effective-dimensionality audit → PR #32; 22 volatility-decomposition / quote-RV / multi-day HAR features + 10 reference PDFs → PR #33.
- **CSVs in `analysis/`**:
  - `feature_screen_ic.csv`, `feature_clusters.csv` — raw 98-feature screening & 68 clusters (`scripts/run_feature_screening.py`).
  - `log_norm_screen_janfeb.csv`, `log_norm_inner_ridge_janfeb.csv` — PR #30 transform screening & Ridge ablation (`scripts/screen_log_normalized_features.py`).
  - `vol_decomp_screen_janfeb.csv`, `vol_decomp_inner_ridge_janfeb.csv` — PR #33 decomposition screening & Ridge ablation (`scripts/screen_volatility_decomp.py`).
  - `log_norm_effective_dim_janfeb.csv` — 7-set effective dimensionality, cluster counts, complete-row ranks & spectral ranks (`scripts/screen_effective_dimensionality.py`).
- **Full tables & formulas**: see [`docs/feature_appendix.md`](feature_appendix.md).
