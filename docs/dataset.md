# Feature dataset artifact (v4 — current)

> **Getting the data.** The course CSVs are licensed and not distributed, so this dataset is not downloadable from the repository. Rebuild it bit-for-bit from the raw files with `python scripts/rebuild_data.py`, then check it with `python scripts/verify_data.py` (both described in [`REPRODUCING.md`](REPRODUCING.md)). The names `panels-v1`, `dataset-v3` and `dataset-v4` below are the frozen versions our models used; the rebuild writes them to `~/.cache/intraday_vol/<name>/`, where `load_dataset` finds them.

Built end-to-end from `raw_data/*.csv` through the reviewed pipeline on `main`:

V4 cleaning (`intraday_vol.data.cleaning`, lookahead-free + staleness flags) → `intraday_vol.features.intraday` → `intraday_vol.features.cross_asset` (+calendar) → `intraday_vol.targets.forward_rv` (`dataset-v3`, 109 cols) → `intraday_vol.modeling.transforms` (+53 canonical log/scale features, PR #30) → `intraday_vol.features.volatility_decomp` (+22 jump/semivariance/quote-RV/multi-day HAR features, PR #33).

## Contents

Use **`dataset-v4`** (supersedes `dataset-v3` as the default; `dataset-v3` remains frozen and loadable via `load_dataset(release="dataset-v3")` for historical baseline & PR #23 reproducibility).

- **873,103 rows × 184 columns** total — one row per `(asset, minute)` on the regular-session grid 09:30–16:00 ET, tz-aware `America/New_York`:
  - `2` keys: `timestamp`, `asset`
  - `9` targets & validity flags: `rv_h{5,15,30}`, `target_h{5,15,30}`, `target_valid_h{5,15,30}`
  - `98` raw `dataset-v3` features (81 intraday + 7 cross-asset + 8 calendar + 2 staleness indicators)
  - `53` canonical log & scale-normalized transforms (`intraday_vol/modeling/transforms.py`)
  - `22` volatility-decomposition, quote-midpoint RV & multi-day HAR features (`intraday_vol/features/volatility_decomp.py`)
- Per-asset parquet files (`ABR.parquet` … `ZNGA.parquet`, float32, zstd-12) plus `feature_dataset_all.parquet` and `build_stats_v4.json`.
- **Canonical loader (recommended — never hand-roll parquet reads or rebuild features on the fly)**:
  ```python
  from intraday_vol.api import (
      load_dataset,
      CANDIDATE_FEATURE_COLUMNS,     # 123-col engineered candidate pool (trees / penalized models)
      LINEAR_BASIS_FEATURE_COLUMNS,  # 109-col exact full-rank basis (unpenalized OLS)
      TARGET_COLUMNS,
  )

  df = load_dataset(columns=list(LINEAR_BASIS_FEATURE_COLUMNS) + list(TARGET_COLUMNS))
  ```
  See [`docs/features.md`](features.md) for the complete candidate pool inventory (note: actual feature selection is still decided via March–June walk-forward validation) and [`docs/feature_appendix.md`](feature_appendix.md) for full Jan–Feb screening tables.

## Validation (v4 build)

- exact `873,103` rows × `184` columns; zero duplicate `(asset, timestamp)` keys; zero `±inf` or float32 overflows
- every original `dataset-v3` column preserved intact; zero-lookahead truncation check on `ABR <= 2021-05-15` (`28,543` rows) passes with exact match across all 75 appended columns
- coverage matches V4 panel facts (e.g. TGP `2021-02-01` → `2021-08-13`, `53,176` rows; `target_valid` shares `0.987 / 0.962 / 0.923` for H=5/15/30)

## Caveats for modeling

1. **Fold-dependent preprocessing stays inside each training fold**: `dataset-v4` contains *only* deterministic, zero-lookahead, parameter-free features. Winsorization, imputation, scaling (`FeaturePreprocessor`), and per-asset normalization (`PerAssetNormalizer`) must always be fitted on training rows only.
2. **Warmup NaNs are expected**: rolling windows, prior-day lags, and multi-day HAR means (`min_periods=3/5, 10/20`) are NaN early in each asset's history/session — do not `dropna` blindly or you lose the open.
3. **Staleness is explicit**: `Trade Stale Indicator` / `Bid-Ask Stale Indicator` mark minutes whose prices/quotes are carried rather than observed (TGP: 61% carried, ABR: 6%).
4. **Walk-forward only**: filter scored rows with `target_valid_h{H}` and use `intraday_vol.validation.walk_forward.monthly_walk_forward_splits` with embargo `≥ H`; never random-split.
5. **Staggered coverage**: `COIN` lists `2021-04-14`; six assets extend into August. July 2021 is the final lockbox test month with all 17 assets.

Regenerate everything from the raw CSVs with `python scripts/rebuild_data.py` (it runs `scripts/build_feature_dataset.py` for `dataset-v3`, then `scripts/build_dataset_v4.py` for `dataset-v4`), and confirm the result with `python scripts/verify_data.py`.
