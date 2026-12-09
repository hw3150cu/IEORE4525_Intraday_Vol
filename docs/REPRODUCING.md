# Reproducing our results — a guide for graders

This guide takes you from a fresh clone to our reported numbers in four levels. Each level stands
on its own, so you can stop at any of them:

| Level | What it shows | Needs | Time |
|---|---|---|---|
| 0 | Code installs and all unit tests pass; released models load | this repository | minutes |
| 1 | Our exact data, rebuilt from the raw course files and verified value-for-value | the 17 course CSVs, ~4 GB RAM | ~3 minutes |
| 2 | The reported July 2021 lockbox and March–June tables, re-scored from our released forecasts | level 1 + model releases | minutes |
| 3 | Models refitted from scratch reproduce our released forecasts | level 1 + CPU time | minutes to hours per stage |

Run every command from the repository root. Times are wall-clock on one machine at 4–6 threads,
taken from the run records committed in `*/results/`.

**How results are checked.** Most scripts write their tables into the same `*/results/` files we
committed. After a run, check them with

```sh
python scripts/compare_results.py      # every modified .csv/.json result file vs the committed version
```

It prints `SAME` when every number agrees (to 1e-8 relative; with the pinned `requirements.txt` the
differences we saw were at most 3e-12). It prints `PROVENANCE` when only the run's own commit or
clean-tree flag differs, which is expected, and `DIFFERS` otherwise, ending with `OK: …` or `FAILED: …`.
`git checkout -- .` restores the committed files afterwards. Scripts that write elsewhere say so below.

---

## Level 0 — install, test, load a model

```sh
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -W error              # 397 tests on synthetic fixtures, no data needed (~30 s)
python -m unittest xgb_baseline.test_inputs -v
```

`requirements.txt` pins the exact versions we verified together. Optional tools, needed only for
some extras and not installed by it: `jupyter` to rerun the notebooks (`pip install notebook`),
`pandoc` ≥ 3 and Chrome/Chromium to rebuild the report PDF, and `torch` + `chronos-forecasting`
(GPU) for the exploratory Chronos experiment.

The trained models and their forecasts are attached to this repository's **GitHub Releases**
(the repository is private, so use your invitation: run `gh auth login` once, or download the files
from the Releases page in the browser):

```sh
for t in models-v0 models-v1 models-v2 models-final linear-v0 linear-v1; do
  gh release download "$t" -D "build/$t"
  (cd "build/$t" && sha256sum -c SHA256SUMS.txt)          # macOS: shasum -a 256 -c
done
python - <<'EOF'
import xgboost as xgb
from intraday_vol.api import read_parquet_robust
b = xgb.Booster(); b.load_model("build/models-v2/xgb_v2_h15_fold4_jun.ubj")
print("Wave 4 H=15 booster:", b.num_boosted_rounds(), "trees,", len(b.feature_names or []), "features")
print(read_parquet_robust("build/models-final/xgb_v2_h15_july.parquet").head())
EOF
```

| Release | Files | Report |
|---|---|---|
| `models-v0` | `xgb_v0_h{5,15,30}_fold4_jun.ubj`, `xgb_v0_h{H}_val_mar_jun.parquet` — untuned XGBoost | §6 |
| `models-v1` | `xgb_v1_h{H}_fold4_jun.ubj`, `xgb_v1_h{H}_val_mar_jun.parquet` — Wave 3 tuned XGBoost | §6.2–6.4 |
| `models-v2` | `xgb_v2_*` (Wave 4) and `blend_v2_h{H}_val_mar_jun.parquet` (causal blend) | §6.2–6.4 |
| `linear-v0` | `lasso_v4_h{H}_val_mar_jun.parquet` — Lasso, March–June | §5 |
| `linear-v1` | `lasso_v4_h{H}_july.parquet` — Lasso, July lockbox | §8 |
| `models-final` | `xgb_v{1,2}_h{H}_july.parquet` (+ per-seed files and per-pair records) — trees, July lockbox | §8 |

`*_fold4_jun.ubj` is the booster trained on January–May that produced the June forecasts. Every
release's JSON manifest lists features, hyperparameters, seeds and row counts.

## Level 1 — rebuild and verify the data

The raw data are licensed course files and are not in the repository. Copy the 17 CSVs into
`raw_data/` and check them against the checksums in [`raw_data/README.md`](../raw_data/README.md). Then:

```sh
python scripts/rebuild_data.py      # cleaning → panels-v1 → dataset-v3 → dataset-v4 (~3 min, ~4 GB RAM peak)
python scripts/verify_data.py       # expected last line: "OK: every file matches the published data"
```

`rebuild_data.py` writes the layout that `intraday_vol.api.load_dataset` reads, under
`~/.cache/intraday_vol/` (set `INTRADAY_VOL_DATA` or pass `--data-dir` to put it elsewhere):

```
~/.cache/intraday_vol/panels-v1/panel_<ASSET>.parquet          873,103 rows × 30 cols in total
~/.cache/intraday_vol/dataset-v3/<ASSET>.parquet               873,103 × 109
~/.cache/intraday_vol/dataset-v4/<ASSET>.parquet               873,103 × 184   ← all final models
~/.cache/intraday_vol/dataset-v4/feature_dataset_all.parquet   same rows, one file (scripts' --dataset)
```

`verify_data.py` compares each of the 51 per-asset files with `docs/data_fingerprints.json`. Those
fingerprints were computed from the exact files our models were trained and scored on. `IDENTICAL`
means every value is bit-for-bit equal. `EQUIVALENT` means only last-bit float differences from
another numpy/pandas build: same non-null counts and column sums to 1e-6, which changes no reported
digit. The fingerprint ignores the parquet writer, compression and timestamp resolution, but your
files will not be byte-identical to ours.

A few scripts were pinned to the byte-level hash of our `dataset-v4` file. Give them
`--accept-rebuilt` and they check content instead:
`classification/run_adaboost.py`, `tuning/xgb_feature_importance.py`, `experiments/chronos/run_grid.py`.
The July `--final-pass` modes stay pinned on purpose; see the lockbox note below.

After level 1 every notebook and script runs offline. In code:

```python
from intraday_vol.api import load_dataset
df = load_dataset()                                    # dataset-v4, 873,103 × 184
```

## Level 2 — re-score the reported tables from the released forecasts

Below, `DS=~/.cache/intraday_vol/dataset-v4/feature_dataset_all.parquet`, and level 0 has put the
releases under `build/`.

**July 2021 lockbox (report §8, the headline table).**

```sh
python scripts/replicate_july_scores.py --forecasts build/linear-v1 build/models-final
```

This script recomputes all seven July tables with the team's scoring function
(`tuning.july_eval.score`) and the committed pre-registration (`tuning/results/july_eval_prereg.json`).
It writes them to `build/replication/` and compares every cell with
`tuning/results/final_eval_july_*.csv`. It ends with `OK: all … cells … reproduced`.

**March–June, all models (report §5–§6, `docs/results_mar_jun.md`).**

```sh
python -m tuning.july_eval dryrun --forecasts build/linear-v0 build/models-v1 build/models-v2 --dataset "$DS"
#   → "dry run passed: the committed March-June numbers are reproduced"
python -m tuning.blend --lasso-dir build/linear-v0 --wave3-dir build/models-v1 --wave4-dir build/models-v2
#   → rewrites tuning/results/blend_*
python -m tuning.score_adaboost --adaboost classification/results/adaboost_mar_jun.parquet \
  --dataset "$DS" --forecasts build/linear-v0 build/models-v1 build/models-v2
#   → rewrites tuning/results/mar_jun_*_with_adaboost.csv (report §7 comparison table)
python scripts/compare_results.py tuning/results      # → "OK: all regenerated numbers match the committed results"
```

## Level 3 — refit the models

Each stage's protocol file states its design, the decisions fixed in advance and its outputs.
Large row-level outputs go to `build/`, which Git ignores.

| Stage (report §) | Command | Time | Check |
|---|---|---|---|
| Historical-vol baseline (§4) | run `baseline/historical_vol_baseline.ipynb` | minutes | `compare_results.py baseline/results` |
| Linear models, 3 pipelines + LOAO + classification (§5) | `python regression/v4/run_v4.py main`; `… loao 5` / `loao 15` / `loao 30`; `… loao_score`; `… classify`; then `python regression/v4/export_forecasts.py` → `build/linear-v0/` | see `regression/v4/PROTOCOL_v4.md` | `compare_results.py regression/v4/results`; exported forecasts match release `linear-v0` |
| XGBoost baseline factorial (§6.1) | `python -m xgb_baseline.main --horizon 5` (then 15, 30) | per `xgb_baseline/README.md` | `compare_results.py xgb_baseline/results` |
| **Tuned trees, refit check (§6, §8)** | `mkdir -p build/published && cp build/models-v1/*_val_mar_jun.parquet build/models-v2/xgb_v2_*_val_mar_jun.parquet build/published/` then `python -m tuning.july_trees dryrun --parquet "$DS" --published build/published --n-jobs 6` (`--pairs w3h5 w4h30 …` splits the six wave/horizon pairs across machines; then `python -m tuning.july_trees assemble --month 2021-06`) | 9–26 min per pair | refits January–May with the frozen settings and 5 seeds, predicts June, compares with the released forecasts; `tuning/results/july_trees_dryrun.csv` reports `reproduced=True` for all six pairs |
| Tuned trees, full searches (§6.2) | Wave 3 / Wave 4 commands in `tuning/PROTOCOL_tuning.md` §5 | 0.5–6 h per horizon at 6 threads | `tuning/results/optuna_summary_h{H}_{tag}.json` |
| Per-asset pipeline (i) (§6.4) | `python -m tuning.per_asset_xgb --horizon 15 --summary-json tuning/results/optuna_summary_h15_wave3_173_c8020.json` (and H = 5, 30) | 5–11 min per horizon | `tuning/results/per_asset_summary_*.json` |
| AdaBoost top decile (§7) | four folds as in `classification/README.md`, with `--dataset "$DS" --accept-rebuilt` | 1.5–5 min per fold | compare `build/…/adaboost_results_m{3..6}.csv` with `classification/results/folds/` |
| Feature screening (§3) | `python scripts/run_feature_screening.py "$DS"` and the other `scripts/screen_*.py` | minutes | `analysis/*.csv` |
| Final Blend-4: Lasso, XGBoost Wave 3, Wave 4 + 5% zero-shot Chronos-3 small (added after the lockbox pass) | `experiments/chronos/README.md`, with `--accept-rebuilt` | GPU | `experiments/chronos/results/` |

**About the July lockbox.** July 2021 was scored exactly once, after the team froze every choice. The
`--final-pass` modes of `regression/v4/july_v4.py`, `tuning/july_trees.py` and `tuning/july_eval.py`
refuse to run again: they check the committed run-once markers (`*SCORED_ONCE*`) and the byte
hash of the original dataset file. This is deliberate and is part of the evidence that July never
influenced a modeling decision. To verify that work, use:
- the level-2 re-scoring of the released July forecasts, which uses the same scoring code;
- the level-3 `july_trees dryrun`, which runs the July pass's own refit code one month earlier, on
  June, and must reproduce the released June forecasts;
- the per-pair records in release `models-final` (`xgb_v{1,2}_h{H}_july.json`), which list
  the settings, seeds, row counts and checksums of every July output.

## Rebuilding the report

```sh
python report/assemble.py --check      # sections in order, every figure link resolves
python report/build_pdf.py             # needs pandoc ≥ 3 and headless Chrome/Chromium (see the script's docstring)
```

## Where each reported number comes from

| Report | Table / figure source |
|---|---|
| §2 Data cleaning | `intraday_vol/data/cleaning.py`, `notebooks/` |
| §3 Features | `docs/features.md`, `docs/feature_appendix.md`, `analysis/`, `regression/validation/results/` |
| §4 Validation & baseline | `intraday_vol/validation/walk_forward.py`, `baseline/results/` |
| §5 Linear models | `regression/v4/results/`, `regression/v4/PROTOCOL_v4.md` |
| §6 Trees & tuning | `xgb_baseline/results/`, `tuning/results/` (`optuna_summary_*`, `blend_*`, `per_asset_*`) |
| §7 Classification | `classification/results/`, `tuning/results/*adaboost*` |
| §8 Final evaluation (July) | `tuning/results/final_eval_july_*.csv`, `regression/v4/results/july_v4_metrics.csv` |
| Figures | `report/figures/` (made by `tuning/make_xgb_figures.py`, `regression/v4/v4_results.ipynb` and others) |

## Troubleshooting

- `DatasetError: … is not in the local cache` — run level 1 first (or set `INTRADAY_VOL_DATA` to
  where you rebuilt the data). Nothing is downloaded: the data files are not published.
- `rebuild_data.py` warns that a raw CSV differs — you have another export of the course data. The
  pipeline still runs, but numbers will differ slightly from the report.
- `pd.read_parquet` fails on the `timestamp` column under pandas 3 — read files with
  `intraday_vol.api.read_parquet_robust` (every script in the repository does).
- Memory: the full `dataset-v4` is about 1.5 GB in RAM. Peaks we measured: data rebuild 3.9 GB,
  one AdaBoost fold 4.1 GB, one tree refit (`july_trees dryrun`, one pair at 4 threads) 4.4 GB. Run one
  such job at a time on an 8 GB machine; the tuning commands set `MALLOC_ARENA_MAX=2`.
