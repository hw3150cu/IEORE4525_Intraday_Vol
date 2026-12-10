# Forecasting Intraday Volatility from Trade and Quote Activity

IEOR 4525 final project. We forecast short-horizon realized volatility,
`y = log(RV_{t,H} + 1e-5)` for `H ∈ {5, 15, 30}` minutes, from one-minute trade, bid and ask
bars of 17 U.S. equities (January–August 2021). We compare a historical-volatility baseline,
OLS / Ridge / Lasso, and tuned XGBoost across the three training pipelines the assignment asks
for, plus a top-decile high-volatility classifier. Validation is an expanding monthly walk-forward
over March–June with an embargo of at least `H` minutes, and July 2021 was scored exactly once as
an untouched lockbox.

**Read first:** the short version [`report/IEOR4525_Final_Report_Simplified.pdf`](report/IEOR4525_Final_Report_Simplified.pdf)
(editable slides: [`report/IEOR4525_Final_Report_Simplified.pptx`](report/IEOR4525_Final_Report_Simplified.pptx)), the full
compiled report [`report/IEOR4525_Final_Report.pdf`](report/IEOR4525_Final_Report.pdf)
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

These are the official lockbox numbers: the pre-registered lineup, scored once, before Chronos was added.

Untuned XGBoost was not part of that pass. Adam's untuned model (Section 6.1 of the report) was scored on July
once before any tuning, on the same July rows but the earlier `dataset-v3` features, and only its pooled R² was
recorded: 0.470 / 0.437 / 0.399 at H = 5 / 15 / 30, against 0.470 / 0.449 / 0.426 for tuned Wave 3 and
0.473 / 0.452 / 0.429 for Blend-3 on the same pooled metric (untuned: `xgb_baseline/results/preliminary_july_dataset_v3/`; others:
`tuning/results/final_eval_july_regression.csv`, slice `all_17`). Tuning adds little at 5 minutes and about +0.01 to +0.03 at 15 and 30 minutes.

### Final ensemble: Blend-4 (Lasso, XGBoost Wave 3, XGBoost Wave 4, Chronos-3 small)

Our final ensemble, **Blend-4**, is a fixed-weight average of four forecasts of `log(RV + ε)`:

| Component | Weight | Model | Source |
|---|---:|---|---|
| Lasso | 31.67% | Pooled Lasso with asset ids and per-asset normalized features, 109-column basis | `linear-v0` / `linear-v1` |
| XGBoost Wave 3 | 31.67% | Optuna-tuned XGBoost, 173 features, 5-seed bag | `models-v1` / `models-final` (`xgb_v1`) |
| XGBoost Wave 4 | 31.67% | Optuna-tuned XGBoost, 173 features, equal-17 training weights, 5-seed bag | `models-v2` / `models-final` (`xgb_v2`) |
| Chronos-3 small | 5% | `amazon/chronos-3-small` (156M parameters, `chronos-forecasting` 3.0.0), **zero-shot**: never trained or fine-tuned on our data | `experiments/chronos/results/` |

That is `Blend-4 = 0.95 × (Lasso + Wave 3 + Wave 4) / 3 + 0.05 × Chronos-3`, i.e. 95% Blend-3 plus 5%
Chronos-3 (not equal 25% weights). For each asset, Chronos-3 reads its own log trailing-RV series on a
clock grid (up to 385 past points, through each day's 16:00 close, ending at the forecast time) plus six of
our features as covariates (`minutes_since_open`, `xasset_logrv_mean`, `log_rv_tod_ratio_{H}m`,
`log_volume_tod_ratio`, `log_spread_mean_{H}m`, and `log_jump_ratio_30m` at H = 30 or `log_jump_ratio_15m`
otherwise). All assets at the same minute
are forecast in one call (`cross_learning=True`, no asset id), and the median of its forecast distribution
is the point forecast. It ran in bfloat16 on a GPU, with weights SHA-256
`db823149…f6d4` (full hash in `experiments/chronos/results/grid_runs.json`).

Blend-4 beats Blend-3 at every horizon, in every March–June month and in July, and every 95% interval of
the gain is above zero. `experiments/chronos/score_all_models.py` scores every model (Lasso, Wave 3, Wave 4, Chronos-3 alone,
Blend-3, Blend-4) on these same rows (`results/grid_all_models.csv`); Blend-4 is the best of them at every horizon in
both periods. Chronos-3 forecasts on a
clock grid (one forecast every `H` minutes per asset), so both blends are scored on those rows, not on the
every-minute rows of the table above. Rows scored: 109,648 / 35,579 / 17,064 (March–June) and
20,405 / 6,625 / 3,180 (July) at H = 5 / 15 / 30; the intervals resample whole trading days.

| H | Mar–Jun Blend-3 R² | Mar–Jun **Blend-4** R² | Gain (95% CI) | July Blend-3 R² | July **Blend-4** R² | July gain (95% CI) |
|---|---:|---:|---|---:|---:|---|
| 5 | 0.4506 | **0.4512** | +6.0 bps (+4.3 to +8.1) | 0.4172 | **0.4194** | +21.9 bps (+2.5 to +46.1) |
| 15 | 0.4174 | **0.4196** | +22.7 bps (+18.9 to +27.3) | 0.4191 | **0.4203** | +11.8 bps (+2.7 to +23.2) |
| 30 | 0.4732 | **0.4761** | +29.4 bps (+23.8 to +35.8) | 0.4900 | **0.4919** | +18.6 bps (+8.0 to +30.7) |

What a reader should know about these numbers:
- **July is post-hoc.** The 5% weight was fixed before any Chronos result, but the other Chronos-3 settings
  (features, context length, batching) were screened on March–June, and July was scored after the
  official single pass above. The official lockbox numbers stay those of Blend-3.
- **The gain is small.** Chronos-3 alone is a little weaker than our models and its errors are highly
  correlated with Blend-3's (0.93–0.97), so it adds modest diversification; pooled RMSE barely moves.
- **Pretraining overlap.** Chronos-3 is not trained on our data, but its public pretraining corpus may
  include 2021 market data.

Code and results: [`experiments/chronos/`](experiments/chronos/README.md) (`run_grid.py` makes the
forecasts on a GPU, `score_grid.py` scores Blend-4; every forecast is in `results/`). Report §8.3 has
the full discussion and `report/figures/eval_chronos_blend_gain.png` the gains by month.

The March–June validation comparison that fixed these choices (all candidate models, Diebold–Mariano
tests) is in [`docs/results_mar_jun.md`](docs/results_mar_jun.md).

## What is in this repository — and what is not

| Kept | Where |
|---|---|
| All code: cleaning, features, targets, validation, models, tuning, evaluation | `intraday_vol/`, `baseline/`, `regression/`, `xgb_baseline/`, `tuning/`, `classification/`, `experiments/`, `scripts/` |
| Trained models and their forecasts | [GitHub release `final`](../../releases/tag/final) — see *Models* below |
| Result tables, logs, figures, run-once lockbox records | `*/results/`, `*/figures/`, `report/figures/` |
| Report, protocols, documentation | `report/`, `docs/`, `*/PROTOCOL*.md`, `*/README.md` |
| Unit tests | `tests/`, `xgb_baseline/test_inputs.py` |

| **Not** included | Why | How to get it |
|---|---|---|
| Raw minute-bar CSVs (`raw_data/*.csv`) | Licensed course data (Bloomberg export); may not be redistributed | Course files → [`raw_data/README.md`](raw_data/README.md) (names + SHA-256) |
| Cleaned panels and feature matrices (`panels-v1`, `dataset-v3`, `dataset-v4`) | Row-level derivatives of the same data | Rebuilt exactly by `scripts/rebuild_data.py`, checked by `scripts/verify_data.py` |
| Literature PDFs | Publisher copyright | Citations in report §10; annotated list in [`papers/README.md`](papers/README.md) |
| Assignment handout | Course material | Course site; its requirements are summarized below |

## Models (GitHub release `final`)

All trained models and forecasts are in one GitHub release, **`final`**, with one `SHA256SUMS.txt` and one JSON
manifest per artifact below (inputs, settings, seeds, row counts). The artifact names (`models-v0` … `linear-v1`)
are used throughout the report and code; during development each was its own release.
Every reported number is re-scored from these forecast files: nothing needs to be refitted.
Forecast parquets hold `timestamp, asset, y_true, y_base, y_pred` (log-RV target, baseline and forecast),
with no prices or volumes.

| Artifact (manifest) | Contents | Produced by |
|---|---|---|
| `models-v0` | Untuned XGBoost (123 candidate features, fixed parameters): June-fold boosters `xgb_v0_h{H}_fold4_jun.ubj` + March–June forecasts | pre-Optuna probe; exact parameters in `models_v0_manifest.json` |
| `models-v1` | **Wave 3** tuned XGBoost (173 features, 5-seed bag): boosters + March–June forecasts | `python -m tuning.optuna_xgb … --tag wave3_173_c8020` |
| `models-v2` | **Wave 4** tuned XGBoost (equal-17 weights, 5% ticker dropout): boosters + March–June forecasts + causal linear–tree blend forecasts | `… --tag wave4_173_eq17w`, `python -m tuning.blend` |
| `linear-v0` | Lasso (pipeline iii, 109-column basis) March–June forecasts | `regression/v4/run_v4.py`, `regression/v4/export_forecasts.py` |
| `linear-v1` | Lasso July 2021 lockbox forecasts (single pass) | `python regression/v4/july_v4.py july --final-pass` |
| `models-final` | Wave 3 & Wave 4 July 2021 lockbox forecasts (ensemble + per-seed) | `python -m tuning.july_trees july --final-pass` |

```sh
gh release download final -D build/final            # or download from the Releases page (251 MB)
(cd build/final && sha256sum -c SHA256SUMS.txt)       # macOS: shasum -a 256 -c
python -c "import xgboost as xgb; b = xgb.Booster(); b.load_model('build/final/xgb_v2_h15_fold4_jun.ubj'); print(b.num_boosted_rounds())"
```

## Replicating our results (short version)

Full step-by-step guide, run times and expected outputs: **[`docs/REPRODUCING.md`](docs/REPRODUCING.md)**.

```sh
python -m pip install -r requirements.txt                 # Python 3.12
python -m pytest -q -W error                              # 397 unit tests, no data needed
# copy the 17 course CSVs into raw_data/   (see raw_data/README.md)
python scripts/rebuild_data.py                            # panels-v1, dataset-v3, dataset-v4 → ~/.cache/intraday_vol
python scripts/verify_data.py                             # must print "OK: every file matches the published data"
gh release download final -D build/final
python scripts/replicate_july_scores.py --forecasts build/final   # re-scores the July lockbox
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
tuning/ (Optuna Waves 1–4, blends, July lockbox) · classification/ (AdaBoost top decile) · experiments/chronos/ (Chronos-3, final Blend-4)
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
| `classification/` | AdaBoost top-decile classifier: Matthew's V8 notebook and its scripted version (report §7) | `classification/README.md` |
| `experiments/chronos/` | Zero-shot Chronos-3 small forecasts and the final Blend-4 ensemble (added after the lockbox pass) | `experiments/chronos/README.md` |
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

| Member | What they did | Where it is |
|---|---|---|
| **Matthew** | Data cleaning: developed the cleaning procedure (trade, bid and ask blocks parsed separately and merged on timestamp, regular session only, staleness indicators), now used by the pipeline as `intraday_vol/data/cleaning.py`. | `notebooks/IEOR 4525 Phase 1, Data Cleaning*.ipynb` (V1–V4) |
| | AdaBoost top-decile classifier: training-fold decile labels, depth-1 stumps per asset and horizon, March–June folds, PR-AUC / recall / calibration by asset, horizon, fold and regime. | `classification/IEOR 4525 Classification SubTask, V8.ipynb`; scripted as `classification/run_adaboost.py` |
| | Raised the checks that forward targets stay within one session and the questions that fixed the output format and the final-evaluation method. | GitHub issues |
| | Report: first Word drafts and section structure, §1 Introduction, §2 Data cleaning, §7 Classification. | `report/archive/`, `report/sections/01_*`, `02_*`, `07_*` |
| **Hao** | Shared pipeline package and dataset builds: targets, features, cross-asset and volatility-decomposition features, transforms, walk-forward folds, metrics, data loader. | `intraday_vol/`, `scripts/` |
| | XGBoost tuning (Optuna Waves 1–4), per-asset pipeline, linear–tree blends, the July tree pass and the final-evaluation scoring. | `tuning/` (`optuna_xgb.py`, `per_asset_xgb.py`, `blend.py`, `july_trees.py`, `july_eval.py`) |
| | Zero-shot Chronos-3 small experiment and the final Blend-4 ensemble (Lasso, XGBoost Wave 3, XGBoost Wave 4, Chronos-3). | `experiments/chronos/` |
| | Scripted port of Matthew's V8 AdaBoost and its matched-row scoring against the regression models. | `classification/run_adaboost.py`, `tuning/score_adaboost.py` |
| | Code administration and review: maintained `main`, the model releases and the test suite; reviewed teammates' pull requests (baseline, linear models, regression validation, XGBoost baseline, classification); prepared the submission (data rebuild, verification and replication scripts). | `tests/`, `scripts/rebuild_data.py`, `scripts/verify_data.py`, `scripts/replicate_july_scores.py` |
| | Report: §3 Feature engineering, §6.2–6.4, §8, Appendix A, PDF build. | `report/sections/03_*`, `06_*`, `08_*`, `09_*`; `report/build_pdf.py` |
| **Cheryl** | Linear models, diagnostics side: feature ablation and signal-decay tools. | `intraday_vol/evaluation/ablation.py`, `intraday_vol/evaluation/signal_decay.py`, `scripts/run_feature_diagnostics.py` |
| | Validation of the final Lasso on `dataset-v4`: look-ahead and design-matrix checks, leave-one-family-out and permutation importance, time-of-day importance, signal decay, residual and staleness diagnostics. | `regression/validation/` (write-up: `feature_ablation_signal_decay_report.pdf`) |
| | Why the linear models use the 109-column basis rather than the trees' 173, with a post-hoc 173-column check kept out of July. | `regression/v4/posthoc_all173.py`, `regression/v4/results/all173_structure_POSTHOC.csv` |
| | Report: §3.3 ablation summary, §5.4 validation and feature importance, the 109-column rationale in §5. | `report/sections/03_*`, `05_*` |
| **Myron** | Historical-volatility baseline. | `baseline/` (`historical_vol_baseline.ipynb`, `baseline_report.pdf`) |
| | Linear models, modelling side: first OLS, Ridge and Lasso studies with Diebold–Mariano model choice, and post-hoc checks of the interaction terms and log features. | `regression/OLS/`, `regression/ridge/`, `regression/lasso/`, `regression/penalized_lib.py`, `regression/model_choice.ipynb`, `regression/regression_report.pdf` |
| | Final linear run on `dataset-v4` across the three training pipelines and evaluation slices, the March–June forecast export (`linear-v0`) and the single July Lasso pass (`linear-v1`). | `regression/v4/` (`run_v4.py`, `v4_lib.py`, `eval_slices.py`, `export_forecasts.py`, `july_v4.py`, `PROTOCOL_v4.md`) |
| | Report: §4.2 baseline, §5.1–5.3 and §5.5 linear models. | `report/sections/04_*`, `05_*` |
| **Adam** | Controlled untuned XGBoost comparison: 18 configurations per horizon (with or without quote features × raw, per-ticker z-score or both × pooled, pooled with ticker IDs or per-ticker), four March–June folds, scored on matched rows against the baseline, with unit tests and comparison figures. | `xgb_baseline/` (`inputs.py`, `representations.py`, `training.py`, `per_ticker.py`, `evaluation.py`, `graphic_tables.py`, `test_*.py`) |
| | Refit of each horizon's validation winner and its July holdout check (preliminary, disclosed in §6.1). | `xgb_baseline/final_holdout.py`, `xgb_baseline/results/` |
| | Report: §6.1 controlled XGBoost baseline. | `report/sections/06_*` |

AI assistance is disclosed per member in report §10.3 (`report/sections/10_references_and_ai_disclosure.md`).

## Note on repository history

For submission the development history (feature branches, pull requests, data releases) was squashed
into a single commit so that no licensed data or personal information remains in Git. Commit hashes and
pull-request numbers (`#NN`) in lockbox markers, protocols and older notes refer to that earlier
development history, and the compute machines appear only as `worker-1/2/3`; the result files and numbers
themselves are unchanged. The release manifests and the `tuning/results/*_source.json` run records now
cite `d97bec3` as `commit`, keep the original ID as `pre_squash_commit`, and say in `commit_note` that the
producing script and the modules it imports are byte-identical at both commits (apart from docstrings and
one error message in `intraday_vol/api.py`). On 2026-12-10 the history was rewritten once more to drop one
printed output of `notebooks/IEOR 4525 Phase 1, Data Cleaning V2.ipynb` that listed licensed minute bars;
no code, result or other file changed. The commit messages were then rewritten once more to drop the
assistant co-author trailer, and the run records were repointed at the resulting squashed commit; again
no code, result or number changed. The run-once lockbox markers (`*_SCORED_ONCE*.txt`) are left exactly
as written at run time.

## License

Our code, documentation, report and figures are released under the [MIT License](LICENSE). The license
grants no rights to the Bloomberg-sourced course data, which this repository and its releases do not contain.
