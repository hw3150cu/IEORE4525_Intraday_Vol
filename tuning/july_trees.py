"""The single July 2021 pass of the frozen tuned XGBoost models (Wave 3 = models-v1, Wave 4 = models-v2).

The work is six independent (wave, horizon) pairs, five seeds each. Each pair can run on its own
machine (``--pairs w4h5 w3h30``), at most 6 threads per fit; ``assemble`` merges the pairs. From the
repository root:

    python -m tuning.july_trees dryrun --parquet DATASET_V4 --published DIR [--pairs ...]
        No July. Runs the July pass's loader, fold, refit and output code on June instead: train on
        January-May with each wave's frozen settings and seeds, predict June, and compare the bag
        with the published June forecasts in DIR (xgb_v1_h{H}_val_mar_jun.parquet and
        xgb_v2_h{H}_val_mar_jun.parquet from the models-v1/v2 releases). Only the last month differs
        from the July pass, and the run-once guard is not used. Writes build/models-final-dryrun/.
    python -m tuning.july_trees assemble --month 2021-06
        Merges the dry-run pairs into tuning/results/july_trees_dryrun.csv; fails unless all six
        pairs reproduce the published forecasts.

    python -m tuning.july_trees preflight
        On a machine with GitHub access, right before the July pass: no July marker on any branch of
        origin and no models-final release. Writes build/july_trees_receipt.json for machines without
        network access, which pass it with --receipt.
    python -m tuning.july_trees july --final-pass --parquet DATASET_V4 [--pairs ...] [--receipt FILE]
        The one July pass, run only after the team's freeze sign-off. For each pair: train on
        January-June with the frozen settings, predict July once, and write build/models-final/
        (models-v0 schema, per-seed forecasts, per-pair record). Guarded by tuning/final_pass.py:
        one marker per pair (tuning/results/july_trees_markers/), the dataset-v4 file pinned by its
        SHA-256, and the marker claimed before July is read.
    python -m tuning.july_trees assemble --month 2021-07
        With every pair's outputs and markers in one checkout: checks they share one commit and the
        pinned dataset, and writes the models-final manifest and checksums.

Fixed in advance (models-v1/v2 manifests; tuning/results/optuna_summary_h{H}_{tag}.json):
- hyperparameters and number of trees: the nested search's choice for June (Fold 4), its latest,
  made on January-May data only;
- seeds 42, 137, 2026, 777 and 9999, averaged: the 5-seed bag behind the March-June forecasts;
- every other setting of each run: 173 features, v4_raw representation, native categorical ticker,
  log-RV target, and for Wave 4 the equal-17 training weights and 5% ticker dropout.
The refit itself is tuning.optuna_xgb.fit_and_predict_outer_fold, the function that produced the
published forecasts. Nothing here can change a hyperparameter, a seed or the rows.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from intraday_vol.api import read_parquet_robust
from tuning import splits as S
from tuning.final_pass import (
    DATASET_V4_SHA256,
    REPO,
    ProtocolError,
    append_marker,
    claim_marker,
    file_identity,
    now,
    preflight,
    require,
    require_canonical_dataset,
    sha256_file,
    source_state,
    write_receipt,
)
from tuning.metrics import baseline_log_rv, evaluate_all_and_liquid
from tuning.optuna_xgb import MAX_CORES, fit_and_predict_outer_fold

RESULTS = REPO / "tuning/results"
WAVES: dict[int, dict[str, str]] = {
    3: {"release": "models-v1", "tag": "wave3_173_c8020", "prefix": "xgb_v1"},
    4: {"release": "models-v2", "tag": "wave4_173_eq17w", "prefix": "xgb_v2"},
}
PAIRS: tuple[tuple[int, int], ...] = tuple((w, H) for w in WAVES for H in S.HORIZONS)
SEEDS: tuple[int, ...] = (42, 137, 2026, 777, 9999)   # models-v1/v2 manifests, oof_prediction_column
FROZEN_FROM = "2021-06"                                # settings the nested search chose for June
JULY_MONTH = "2021-07"
JULY_RELEASE = "models-final"
JULY_DIR = REPO / "build/models-final"
DRYRUN_DIR = REPO / "build/models-final-dryrun"
MARKER_DIR = RESULTS / "july_trees_markers"
RECEIPT = REPO / "build/july_trees_receipt.json"
DRYRUN_REPORT = RESULTS / "july_trees_dryrun.csv"
DRYRUN_TOL = 1e-6


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def marker_path(wave: int, horizon: int) -> Path:
    return MARKER_DIR / f"JULY_TREES_SCORED_ONCE_w{wave}_h{horizon}.txt"


def parse_pairs(tokens: list[str] | None) -> list[tuple[int, int]]:
    """``["w4h5", "w3h30"]`` -> ``[(4, 5), (3, 30)]``; no tokens means all six pairs."""
    if not tokens:
        return list(PAIRS)
    out = []
    for t in tokens:
        m = re.fullmatch(r"w(\d)h(\d+)", t.strip().lower())
        require(m is not None and (int(m[1]), int(m[2])) in PAIRS, f"unknown pair {t!r}; use e.g. w4h5")
        out.append((int(m[1]), int(m[2])))
    require(len(set(out)) == len(out), f"a pair is listed twice: {tokens}")
    return out


def label_for(month: str) -> str:
    return "july" if month == JULY_MONTH else "dryrun_" + month.replace("-", "_")


def stem(cfg: dict, month: str) -> str:
    return f"{cfg['prefix']}_h{cfg['horizon']}_{label_for(month)}"


def pair_outputs(out_dir: Path, cfg: dict, month: str) -> list[Path]:
    st = stem(cfg, month)
    return [out_dir / f"{st}.parquet", out_dir / f"{st}_seeds.parquet", out_dir / f"{st}.json"]


# --------------------------------------------------------------------------
# frozen settings and data
# --------------------------------------------------------------------------
def wave_config(wave: int, horizon: int) -> dict:
    """Everything the refit needs, read from the committed nested-run summary of ``wave`` at ``horizon``."""
    require(wave in WAVES, f"wave must be one of {tuple(WAVES)}, not {wave!r}")
    require(horizon in S.HORIZONS, f"horizon must be one of {S.HORIZONS}, not {horizon!r}")
    info = WAVES[wave]
    path = RESULTS / f"optuna_summary_h{horizon}_{info['tag']}.json"
    s = json.loads(path.read_text())
    chosen = s["chosen_by_month"][FROZEN_FROM]
    fset_mode = s.get("feature_set_mode", "auto")
    cfg = {
        "wave": wave,
        "horizon": horizon,
        "release": info["release"],
        "prefix": info["prefix"],
        "summary": str(path.relative_to(REPO)),
        "frozen_from": FROZEN_FROM,
        "params": chosen["params"],
        "n_trees": int(chosen["n_trees"]),
        "target_mode": s["target_mode"],
        "representation": s["representation"],
        "ticker_encoding": s["ticker_encoding"],
        "train_liquid_only": bool(s["train_liquid_only"]),
        "feature_set": "full_123" if fset_mode == "auto" else fset_mode,
        "train_weight_mode": s.get("train_weight_mode", "uniform"),
        "ticker_dropout": float(s.get("ticker_dropout", 0.0)),
    }
    require(cfg["feature_set"] == "all_173", f"{path.name}: expected the all-173 feature set, got {cfg['feature_set']}")
    return cfg


def load_frame(parquet: Path, last_month: str) -> pd.DataFrame:
    """dataset-v4 rows from January to ``last_month``, by the tuning loader and its cut-off."""
    df = S.load_trainval_dataset(parquet, include_all_173=True, last_month=last_month)
    months = set(df["month"])
    after = (pd.Period(last_month, "M") + 1).strftime("%Y-%m")
    require(df["month"].max() == last_month and after not in months, f"loaded months {sorted(months)}")
    return df


def dataset_info(parquet: Path, df: pd.DataFrame, ident: dict | None = None) -> dict:
    """Identity and coverage of the dataset a pass read."""
    ts = pd.DatetimeIndex(df["timestamp"])
    return {**(ident if ident is not None else file_identity(parquet)), "rows_loaded": int(len(df)),
            "rows_by_month": {str(k): int(v) for k, v in df["month"].value_counts().sort_index().items()},
            "assets": int(df["asset"].nunique()), "first_timestamp": str(ts.min()), "last_timestamp": str(ts.max())}


# --------------------------------------------------------------------------
# refit
# --------------------------------------------------------------------------
def refit_month(
    df: pd.DataFrame, cfg: dict, month: str, seeds: tuple[int, ...], n_jobs: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit on every month before ``month`` once per seed and predict ``month``.

    Returns the bag in the models-v0 schema and the per-seed forecasts.
    """
    H = cfg["horizon"]
    fold = S.make_final_fold(df, H, month)
    m = df["month"].to_numpy()
    require(m[fold.train_mask].max() < month and set(m[fold.val_mask]) == {month},
            f"H={H}: train/validation months are wrong")
    val = df.loc[fold.val_mask]
    y_true, per_seed = None, {}
    for seed in seeds:
        t0 = time.time()
        y_val_raw, pred = fit_and_predict_outer_fold(
            df,
            H,
            fold.train_mask,
            fold.val_mask,
            cfg["params"],
            cfg["n_trees"],
            target_mode=cfg["target_mode"],
            representation=cfg["representation"],
            ticker_encoding=cfg["ticker_encoding"],
            train_liquid_only=cfg["train_liquid_only"],
            seed=seed,
            n_jobs=n_jobs,
            default_feature_set=cfg["feature_set"],
            train_weight_mode=cfg["train_weight_mode"],
            ticker_dropout=cfg["ticker_dropout"],
        )
        if y_true is None:
            y_true = np.asarray(y_val_raw, dtype=np.float64)
        else:
            require(np.array_equal(y_true, y_val_raw), f"H={H}: target rows changed between seeds")
        per_seed[seed] = np.asarray(pred, dtype=np.float64)
        log(f"Wave {cfg['wave']} H={H} {month} seed {seed}: {int(fold.train_mask.sum()):,} training rows, "
            f"{len(pred):,} forecasts, {cfg['n_trees']} trees ({time.time() - t0:.0f}s)")
    bag = np.mean(np.vstack([per_seed[s] for s in seeds]), axis=0)   # same order and reduction as optuna_xgb
    y_base = baseline_log_rv(val[f"rv_{H}m"])
    require(bool(np.isfinite(y_true).all()), f"Wave {cfg['wave']} H={H} {month}: non-finite y_true")
    require(bool(np.isfinite(y_base).all()), f"Wave {cfg['wave']} H={H} {month}: non-finite y_base")
    require(bool(np.isfinite(bag).all()), f"Wave {cfg['wave']} H={H} {month}: non-finite y_pred")
    keys = {
        "timestamp": val["timestamp"].to_numpy(),
        "asset": val["asset"].astype(str).to_numpy(),
        "month": val["month"].astype(str).to_numpy(),
        "date": val["date"].to_numpy(),
    }
    out = pd.DataFrame({
        **keys,
        "y_true": y_true,
        "y_base": y_base,
        "y_pred": bag,
    })
    seeds_frame = pd.DataFrame({"timestamp": keys["timestamp"], "asset": keys["asset"],
                                **{f"y_pred_seed{s}": per_seed[s] for s in seeds}})
    return out, seeds_frame


# --------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------
def _to_table(frame: pd.DataFrame) -> pa.Table:
    """models-v0/v1/v2 schema: NY timestamps, large_string asset and month, date32, float64 values."""
    f = frame.copy()
    f["timestamp"] = pd.DatetimeIndex(f["timestamp"]).tz_convert("America/New_York")
    f = f.sort_values(["timestamp", "asset"], kind="stable").reset_index(drop=True)
    t = pa.Table.from_pandas(f, preserve_index=False)
    return t.cast(pa.schema([x.with_type(pa.large_string()) if x.name in ("asset", "month") else x for x in t.schema]))


def write_pair(out_dir: Path, cfg: dict, month: str, frame: pd.DataFrame, seeds_frame: pd.DataFrame,
               record: dict) -> None:
    """One pair's forecasts, per-seed forecasts and record, written as soon as the pair is done."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pred, seeds_path, rec = pair_outputs(out_dir, cfg, month)
    pq.write_table(_to_table(frame), pred)
    pq.write_table(_to_table(seeds_frame), seeds_path)
    rec.write_text(json.dumps({
        **record,
        "wave": cfg["wave"], "horizon": cfg["horizon"], "month": month, "rows": int(len(frame)),
        "predictions_file": pred.name, "seed_predictions_file": seeds_path.name,
        "predictions_sha256": sha256_file(pred),
        "seed_predictions_sha256": sha256_file(seeds_path),
        "source_release": cfg["release"], "seeds": list(SEEDS),
        "settings": {k: cfg[k] for k in ("summary", "frozen_from", "params", "n_trees", "target_mode",
                                         "representation", "ticker_encoding", "train_liquid_only",
                                         "feature_set", "train_weight_mode", "ticker_dropout")},
    }, indent=1, default=str) + "\n")


def compare_published(frame: pd.DataFrame, published_dir: Path, cfg: dict, month: str) -> dict:
    """Largest differences between the refit bag and the published forecasts for ``month``."""
    pub = read_parquet_robust(published_dir / f"{cfg['prefix']}_h{cfg['horizon']}_val_mar_jun.parquet")
    pub = pub[pub["month"].astype(str) == month]
    key = ["timestamp", "asset"]
    utc = lambda f: pd.DatetimeIndex(f["timestamp"]).tz_convert("UTC").as_unit("ns")  # noqa: E731
    a = frame.assign(timestamp=utc(frame), asset=frame["asset"].astype(str))
    b = pub.assign(timestamp=utc(pub), asset=pub["asset"].astype(str))
    j = a.merge(b, on=key, how="outer", suffixes=("", "_pub"), indicator=True)
    both = j["_merge"] == "both"
    out = {"wave": cfg["wave"], "H": cfg["horizon"], "rows": len(frame), "published_rows": len(pub),
           "unmatched_rows": int((~both).sum())}
    for c in ("y_true", "y_base", "y_pred"):
        out[f"max_abs_diff_{c}"] = float(np.abs(j.loc[both, c].to_numpy(np.float64)
                                                - j.loc[both, f"{c}_pub"].to_numpy(np.float64)).max())
    m_new = evaluate_all_and_liquid(*(frame[c].to_numpy(np.float64) for c in ("y_true", "y_pred", "y_base")),
                                    frame["asset"].to_numpy())
    out["eq17_r2"] = m_new["equal_17"]["oos_r2"]
    out["reproduced"] = out["unmatched_rows"] == 0 and all(
        out[f"max_abs_diff_{c}"] <= DRYRUN_TOL for c in ("y_true", "y_base", "y_pred"))
    return out


def assemble(month: str) -> int:
    """Merge the pairs of a pass. July: all six pairs, one commit, the pinned dataset, every marker
    COMPLETED; writes the models-final manifest and checksums. June: writes the dry-run report."""
    out_dir = JULY_DIR if month == JULY_MONTH else DRYRUN_DIR
    recs = {}
    for w, H in PAIRS:
        path = pair_outputs(out_dir, wave_config(w, H), month)[2]
        if path.exists():
            recs[(w, H)] = json.loads(path.read_text())
    missing = [f"w{w}h{H}" for w, H in PAIRS if (w, H) not in recs]
    if month != JULY_MONTH:
        rows = [dict(r["comparison"], machine=r.get("machine")) for r in recs.values() if r.get("comparison")]
        report = pd.DataFrame(rows)
        if not report.empty:
            report.to_csv(DRYRUN_REPORT, index=False)
            print(report.to_string(index=False))
        ok = not missing and len(report) == len(PAIRS) and bool(report["reproduced"].all())
        log("dry run passed: the July pass's code reproduces the published June forecasts for all six pairs"
            if ok else f"dry run NOT passed (missing pairs {missing})")
        return 0 if ok else 1
    require(not missing, f"pairs missing from {out_dir}: {missing}")
    require(all(r.get("status") == "frozen_july_single_pass" for r in recs.values()),
            "a pair record is not from a frozen July single pass")
    require(all(r.get("month") == JULY_MONTH for r in recs.values()), "a pair record is not for July")
    require(all(r.get("source", {}).get("clean") is True for r in recs.values()),
            "a pair ran on a dirty working tree")
    commits = {r["source"]["commit"] for r in recs.values()}
    require(len(commits) == 1, f"the pairs ran on different commits: {sorted(commits)}")
    commit = commits.pop()
    require(all(r["dataset"]["sha256"] == DATASET_V4_SHA256 for r in recs.values()), "a pair read another dataset")
    expected_files: list[Path] = []
    for w, H in PAIRS:
        rec = recs[(w, H)]
        pred = out_dir / rec["predictions_file"]
        require(pred.exists(), f"{pred.name} is missing from {out_dir}")
        require(sha256_file(pred) == rec["predictions_sha256"], f"{pred.name} changed")
        seeds_p = out_dir / rec["seed_predictions_file"]
        require(seeds_p.exists(), f"{seeds_p.name} is missing from {out_dir}")
        require("seed_predictions_sha256" in rec and sha256_file(seeds_p) == rec["seed_predictions_sha256"],
                f"{seeds_p.name} changed")
        rec_p = pair_outputs(out_dir, wave_config(w, H), JULY_MONTH)[2]
        expected_files.extend([pred, seeds_p, rec_p])
        text = marker_path(w, H).read_text() if marker_path(w, H).exists() else ""
        require("COMPLETED" in text and "FAILED" not in text, f"marker for w{w}h{H} is not COMPLETED: {text!r}")
        require(f"commit {commit}" in text, f"marker for w{w}h{H} does not match commit {commit}: {text!r}")
    manifest = {
        "release": JULY_RELEASE, "status": "frozen_july_single_pass", "dataset_release": "dataset-v4",
        "month": JULY_MONTH, "lockbox_touched": True,
        "training": f"all months before {JULY_MONTH}, 30-minute embargo, the baseline's scored rows",
        "seeds": list(SEEDS), "y_pred": f"mean of the {len(SEEDS)} seeds' forecasts",
        "schema": ["timestamp", "asset", "month", "date", "y_true", "y_base", "y_pred"],
        "source": {"script": "tuning/july_trees.py", "commit": commit},
        "dataset": next(iter(recs.values()))["dataset"],
        "models": {f"wave{w}_h{H}": recs[(w, H)] for w, H in PAIRS},
    }
    manifest_path = out_dir / "models_final_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    expected_files.append(manifest_path)
    sums = [f"{sha256_file(p)}  {p.name}" for p in sorted(expected_files, key=lambda p: p.name)]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    log("models-final assembled. Commit tuning/results/july_trees_markers/ and publish build/models-final/ "
        "as the models-final release, then score it with tuning/july_eval.py.")
    return 0


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------
def dryrun(parquet: Path, published: Path | None, pairs, seeds, n_jobs: int, machine: str | None) -> int:
    month = FROZEN_FROM
    cfgs = {pair: wave_config(*pair) for pair in pairs}
    df = load_frame(parquet, month)                                  # January-June: no July
    info = dataset_info(parquet, df)
    source = source_state()
    for (w, H), cfg in cfgs.items():
        frame, seeds_frame = refit_month(df, cfg, month, seeds, n_jobs)
        comparison = None
        if published is not None and tuple(seeds) == SEEDS:
            comparison = compare_published(frame, published, cfg, month)
            log(f"Wave {w} H={H} dry run: {comparison['rows']:,} rows, unmatched {comparison['unmatched_rows']}, "
                f"max |forecast - published| = {comparison['max_abs_diff_y_pred']:.2e}, "
                f"Eq-17 R2 {comparison['eq17_r2']:.4f}")
        write_pair(DRYRUN_DIR, cfg, month, frame, seeds_frame,
                   {"status": "dryrun_june", "source": source, "dataset": info, "comparison": comparison,
                    "machine": machine, "n_jobs": n_jobs})
    return assemble(month) if set(pairs) == set(PAIRS) else 0


def july(final_pass: bool, parquet: Path, pairs, n_jobs: int, receipt: Path | None, machine: str | None) -> int:
    if not final_pass:
        sys.exit("Refusing to open the July lockbox without --final-pass (tuning/july_trees.py docstring).")
    cfgs = {pair: wave_config(*pair) for pair in pairs}
    markers = {pair: marker_path(*pair) for pair in pairs}
    source = source_state()
    preflight(source, list(markers.values()),
              [p for pair, cfg in cfgs.items() for p in pair_outputs(JULY_DIR, cfg, JULY_MONTH)],
              JULY_RELEASE, receipt=receipt)
    ds_ident = require_canonical_dataset(parquet)                    # before July is read
    MARKER_DIR.mkdir(parents=True, exist_ok=True)
    claimed, done = [], set()
    try:
        for (w, H), m in markers.items():
            claim_marker(m, f"STARTED {now()} on {machine or 'an unnamed machine'}: Wave {w} XGBoost H={H}, "
                            f"July 2021 pass, commit {source['commit']}, seeds {list(SEEDS)}, settings chosen for "
                            f"{FROZEN_FROM}. Without a COMPLETED line below, the pass stopped after July may have "
                            "been read: do not rerun it without a team decision.\n")
            claimed.append((w, H))
        df = load_frame(parquet, JULY_MONTH)
        info = dataset_info(parquet, df, ident=ds_ident)
        for (w, H), cfg in cfgs.items():
            frame, seeds_frame = refit_month(df, cfg, JULY_MONTH, SEEDS, n_jobs)
            write_pair(JULY_DIR, cfg, JULY_MONTH, frame, seeds_frame,
                       {"status": "frozen_july_single_pass", "source": source, "dataset": info,
                        "machine": machine, "n_jobs": n_jobs})
            append_marker(markers[(w, H)], f"COMPLETED {now()}: {stem(cfg, JULY_MONTH)}.parquet written.")
            done.add((w, H))
    except BaseException as exc:                                     # incl. Ctrl-C: the markers record it
        for pair in claimed:
            if pair not in done:
                append_marker(markers[pair], f"FAILED {now()}: {type(exc).__name__}: {exc}. July may have been "
                                             "read; do not rerun without a team decision.")
        raise
    if set(pairs) == set(PAIRS):
        return assemble(JULY_MONTH)
    log(f"July pass done for {[f'w{w}h{H}' for w, H in pairs]}. Collect every pair's outputs and markers in one "
        "checkout, then run: python -m tuning.july_trees assemble --month 2021-07")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("dryrun", "preflight", "july", "assemble"))
    ap.add_argument("--final-pass", action="store_true", help="required to open the July lockbox")
    ap.add_argument("--parquet", type=Path, help="the dataset-v4 release parquet")
    ap.add_argument("--published", type=Path, help="dry run: folder with the published models-v1/v2 forecasts")
    ap.add_argument("--pairs", nargs="+", help="wave/horizon pairs to run here, e.g. w4h5 w3h30 (default: all six)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="dry run only")
    ap.add_argument("--n-jobs", type=int, default=MAX_CORES, help=f"threads per fit (at most {MAX_CORES})")
    ap.add_argument("--receipt", type=Path, help="July on a machine without GitHub access: the preflight receipt")
    ap.add_argument("--machine", help="name of this machine, recorded with each pair")
    ap.add_argument("--month", choices=(FROZEN_FROM, JULY_MONTH), help="assemble: which pass")
    args = ap.parse_args(argv)
    try:
        require(1 <= args.n_jobs <= MAX_CORES, f"--n-jobs must be between 1 and {MAX_CORES}")
        pairs = parse_pairs(args.pairs)
        if args.mode == "assemble":
            require(args.month is not None, "--month is required")
            return assemble(args.month)
        if args.mode == "preflight":
            receipt = write_receipt(RECEIPT, source_state(), [marker_path(*p) for p in PAIRS], JULY_RELEASE)
            log(f"network checks passed for commit {receipt['commit']}; receipt at {RECEIPT.relative_to(REPO)}")
            return 0
        require(args.parquet is not None and args.parquet.exists(), "--parquet must point to the dataset-v4 parquet")
        if args.mode == "dryrun":
            return dryrun(args.parquet, args.published, pairs, tuple(args.seeds), args.n_jobs, args.machine)
        return july(args.final_pass, args.parquet, pairs, args.n_jobs, args.receipt, args.machine)
    except ProtocolError as exc:
        sys.exit(f"Stopped by a protocol check: {exc}")


if __name__ == "__main__":
    sys.exit(main())
