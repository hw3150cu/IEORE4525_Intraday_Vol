# Forecasting Intraday Volatility from Trade and Quote Activity

IEOR 4525 final project. We forecast short-horizon realized volatility,
`y = log(RV_{t,H} + 1e-5)` for `H ∈ {5, 15, 30}` minutes, from one-minute trade, bid and ask
bars of 17 U.S. equities (January–August 2021). We compare a historical-volatility baseline,
OLS / Ridge / Lasso, and tuned XGBoost across the three training pipelines the assignment asks
for, plus a top-decile high-volatility classifier. Validation is an expanding monthly walk-forward
over March–June with an embargo of at least `H` minutes, and July 2021 was scored exactly once as
an untouched lockbox.

**Read first:** the compiled report [`report/IEOR4525_Final_Report.pdf`](report/IEOR4525_Final_Report.pdf)
(Markdown sources in [`report/sections/`](report/sections/)), then
[`docs/REPRODUCING.md`](docs/REPRODUCING.md) to replicate it.

## Results at a glance — July 2021 lockbox (single pass)

Equal-weight average over the 17 assets (`tuning/results/final_eval_july_regression.csv`, report §8).
Out-of-sample R² is measured against the historical-volatility baseline.

| Model | H=5 R² | H=15 R² | H=30 R² | H=30 RMSE (log RV) |
|---|---:|---:|---:|---:|
| Historical-volatility baseline | 0.0000 | 0.0000 | 0.0000 | 0.3117 |
| Lasso, pooled with asset ids + per-asset normalization (`linear-v1`) | 0.4198 | 0.4004 | 0.3999 | 0.2407 |
| Wave 3 tuned XGBoost, 5-seed bag (`models-final`, `xgb_v1`) | 0.4229 | 0.4114 | 0.4167 | 0.2378 |
| Wave 4 tuned XGBoost, 5-seed bag (`models-final`, `xgb_v2`) | 0.4251 | 0.4099 | 0.4170 | 0.2378 |
| **Equal-Weight Blend-3** = (Wave 4 + Wave 3 + Lasso) / 3 | **0.4259** | **0.4130** | **0.4195** | **0.2372** |

The March–June validation comparison that fixed these choices (all candidate models, Diebold–Mariano
tests) is in [`docs/results_mar_jun.md`](docs/results_mar_jun.md).

## What is in this repository — and what is not

| Kept | Where |
|---|---|
| All code: cleaning, features, targets, validation, models, tuning, evaluation | `intraday_vol/`, `baseline/`, `regression/`, `xgb_baseline/`, `tuning/`, `classification/`, `experiments/`, `scripts/` |
| Trained models and their forecasts | [GitHub Releases](../../releases) — see *Models* below |
| Result tables, logs, figures, run-once lockbox records | `*/results/`, `*/figures/`, `report/figures/` |
| Report, protocols, documentation | `report/`, `docs/`, `*/PROTOCOL*.md`, `*/README.md` |
| Unit tests | `tests/`, `xgb_baseline/test_inputs.py` |

| **Not** included | Why | How to get it |
|---|---|---|
| Raw minute-bar CSVs (`raw_data/*.csv`) | Licensed course data (Bloomberg export); may not be redistributed | Course files → [`raw_data/README.md`](raw_data/README.md) (names + SHA-256) |
| Cleaned panels and feature matrices (`panels-v1`, `dataset-v3`, `dataset-v4`) | Row-level derivatives of the same data | Rebuilt exactly by `scripts/rebuild_data.py`, checked by `scripts/verify_data.py` |
| Literature PDFs | Publisher copyright | Citations in report §10; annotated list in [`papers/README.md`](papers/README.md) |
| Assignment handout | Course material | Course site; its requirements are summarized below |

## Models (GitHub Releases)

Each release has a JSON manifest (inputs, settings, seeds, row counts) and a `SHA256SUMS.txt`.
Forecast parquets hold `timestamp, asset, y_true, y_base, y_pred` (log-RV target, baseline and forecast),
with no prices or volumes.

| Release | Contents | Produced by |
|---|---|---|
| `models-v0` | Untuned XGBoost (123 candidate features, fixed parameters): June-fold boosters `xgb_v0_h{H}_fold4_jun.ubj` + March–June forecasts | pre-Optuna probe; exact parameters in `models_v0_manifest.json` |
| `models-v1` | **Wave 3** tuned XGBoost (173 features, 5-seed bag): boosters + March–June forecasts | `python -m tuning.optuna_xgb … --tag wave3_173_c8020` |
| `models-v2` | **Wave 4** tuned XGBoost (equal-17 weights, 5% ticker dropout): boosters + March–June forecasts + causal linear–tree blend forecasts | `… --tag wave4_173_eq17w`, `python -m tuning.blend` |
| `linear-v0` | Lasso (pipeline iii, 109-column basis) March–June forecasts | `regression/v4/run_v4.py`, `regression/v4/export_forecasts.py` |
| `linear-v1` | Lasso July 2021 lockbox forecasts (single pass) | `python regression/v4/july_v4.py july --final-pass` |
| `models-final` | Wave 3 & Wave 4 July 2021 lockbox forecasts (ensemble + per-seed) | `python -m tuning.july_trees july --final-pass` |

```sh
gh release download models-v2 -D build/models-v2      # or download from the Releases page
python -c "import xgboost as xgb; b = xgb.Booster(); b.load_model('build/models-v2/xgb_v2_h15_fold4_jun.ubj'); print(b.num_boosted_rounds())"
```

## Replicating our results (short version)

Full step-by-step guide, run times and expected outputs: **[`docs/REPRODUCING.md`](docs/REPRODUCING.md)**.

```sh
python -m pip install -r requirements.txt                 # Python 3.12
python -m pytest -q -W error                              # 397 unit tests, no data needed
# copy the 17 course CSVs into raw_data/   (see raw_data/README.md)
python scripts/rebuild_data.py                            # panels-v1, dataset-v3, dataset-v4 → ~/.cache/intraday_vol
python scripts/verify_data.py                             # must print "OK: every file matches the published data"
gh release download linear-v1    -D build/linear-v1    -p '*.parquet'
gh release download models-final -D build/models-final -p '*.parquet'
python scripts/replicate_july_scores.py --forecasts build/linear-v1 build/models-final   # re-scores the July lockbox
```

Every step above was run from a clean checkout of this commit before submission: the rebuild matched
the published data bit for bit, all 5,965 July table cells were reproduced, and refitting the tuned
trees on the rebuilt data reproduced the released June forecasts exactly.

After the rebuild, every script and notebook loads data through one function and needs no network:

```python
from intraday_vol.api import load_dataset, CANDIDATE_FEATURE_COLUMNS, LINEAR_BASIS_FEATURE_COLUMNS, TARGET_COLUMNS
df = load_dataset()                       # dataset-v4: 873,103 rows × 184 columns, 17 assets
panel = load_dataset(processed=False)     # cleaned minute bars (panels-v1)
```

## Pipeline

```
raw_data/*.csv  (course data, not distributed)
    │  intraday_vol/data/cleaning.py        parse trade/bid/ask blocks separately, merge on timestamp,
    ▼                                       09:30–16:00 ET, lookahead-free, staleness indicators
cleaned per-asset panels  (panels-v1)
    ├─► intraday_vol/targets/forward_rv.py          forward RV targets + validity flags (no window crosses a close/gap)
    ├─► intraday_vol/features/intraday.py           §4.1–4.3 price/volatility, activity, quote/liquidity features
    ├─► intraday_vol/features/cross_asset.py        §4.4 calendar + self-excluded cross-asset features
    ▼
dataset-v3  (109 columns)  ── scripts/build_feature_dataset.py
    ├─► intraday_vol/modeling/transforms.py         53 stateless log/scale transforms
    ├─► intraday_vol/features/volatility_decomp.py  22 jump/semivariance/quarticity, quote-RV, multi-day HAR features
    ▼
dataset-v4  (184 columns)  ── scripts/build_dataset_v4.py
    │  intraday_vol/validation/walk_forward.py      expanding monthly folds, embargo ≥ H, leave-one-asset-out
    │  intraday_vol/modeling/{support,normalization,preprocessing}.py   fold-local scaling, asset ids, decile labels
    ▼
baseline/ (hist-vol) · regression/ (OLS/Ridge/Lasso, 3 pipelines) · xgb_baseline/ (untuned XGBoost factorial)
tuning/ (Optuna Waves 1–4, blends, July lockbox) · classification/ (AdaBoost top decile) · experiments/chronos/ (exploratory)
    ▼
intraday_vol/evaluation/metrics.py, tuning/metrics.py   MAE, RMSE, OOS R², QLIKE, Spearman, PR-AUC, recall, calibration
```

Module contracts and invariants: [`docs/dataset.md`](docs/dataset.md), [`docs/features.md`](docs/features.md),
[`docs/feature_appendix.md`](docs/feature_appendix.md). Assignment item → implementation map:
[`docs/feature_coverage.md`](docs/feature_coverage.md).

| Folder | What it holds | Protocol / entry point |
|---|---|---|
| `intraday_vol/` | The shared, unit-tested pipeline package and data loader | `intraday_vol/api.py` |
| `baseline/` | Historical-volatility baseline (report §4) | `historical_vol_baseline.ipynb` |
| `regression/` | OLS, Ridge, Lasso: early studies (`OLS/`, `ridge/`, `lasso/`), the final `dataset-v4` run (`v4/`), July test (`july_test/`), feature validation (`validation/`) | `regression/v4/PROTOCOL_v4.md` |
| `xgb_baseline/` | Controlled untuned XGBoost factorial: quotes × representation × 3 pipelines (report §6.1) | `xgb_baseline/README.md` |
| `tuning/` | Optuna tuning Waves 1–4, per-asset pipeline, blends, July lockbox scripts and records (report §6, §8) | `tuning/PROTOCOL_tuning.md` |
| `classification/` | AdaBoost top-decile classifier (report §7) | `classification/README.md` |
| `experiments/chronos/` | Exploratory zero-shot Chronos blend component (not part of the frozen lineup) | `experiments/chronos/README.md` |
| `scripts/` | Data rebuild/verification, dataset builders, feature screening | `docs/REPRODUCING.md` |
| `analysis/` | Feature-screening outputs on January–February (report §3) | — |
| `notebooks/` | Data-cleaning development notebooks (report §2) | — |
| `report/` | Report sections, figures, compiled PDF, build scripts | `report/README.md` |

## Assignment constraints we followed

- Target `y = log(RV + ε)`, RV the 2-norm of the next `H` one-minute log returns, `H ∈ {5, 15, 30}`;
  secondary task: classify top-decile RV intervals (thresholds fitted on training rows only).
- **No future information** in any feature at time `t` (truncation tests in `tests/` and `regression/validation/check_lookahead.py`).
- Regular session 09:30–16:00 ET; trade/bid/ask blocks merged by timestamp, never by CSV row.
- Walk-forward validation by month, embargo ≥ `H`; no random row splits; July 2021 untouched until all
  choices were frozen, then scored once behind committed run-once guards (`tuning/results/*SCORED_ONCE*`, `regression/v4/results/`).
- Three training pipelines: per-asset, pooled, pooled with asset ids and per-asset normalized features;
  plus leave-one-asset-out.

## Team and contributions

| Area | Members | Main locations |
|---|---|---|
| Data cleaning, classification, report assembly | Matthew | `intraday_vol/data/cleaning.py`, `notebooks/`, `classification/`, report §1, §2, §7, §8 |
| Pipeline infrastructure, feature engineering, tuning, blends, July tree pass | Hao | `intraday_vol/`, `scripts/`, `tuning/`, report §3, §6.2–6.4, Appendix A |
| Feature diagnostics, linear models | Cheryl | `regression/validation/`, `analysis/`, report §3.3, §5 |
| Historical-volatility baseline, linear models, linear July pass | Myron | `baseline/`, `regression/`, report §4, §5 |
| XGBoost baseline factorial | Adam | `xgb_baseline/`, report §6.1 |

AI assistance is disclosed per member in report §10.3 (`report/sections/10_references_and_ai_disclosure.md`).

## Note on repository history

For submission the development history (feature branches, pull requests, data releases) was squashed
into a single commit so that no licensed data or personal information remains in Git. Commit hashes and
pull-request numbers (`#NN`) recorded in result manifests, lockbox markers, protocols and release notes
refer to that earlier development history, and the compute machines appear only as `worker-1/2/3`;
the result files and numbers themselves are unchanged.
