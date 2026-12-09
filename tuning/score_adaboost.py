"""Score saved March-June AdaBoost top-decile predictions on the team's canonical labels and rows.

Implements the Issue #71 comparability contract:
- Input parquet schema: ``timestamp, asset, month, H, p`` (March-June 2021 only; July is strictly refused).
- Labels and thresholds match Tables 4.2, 5.5, and ``tuning/july_eval.py`` exactly: per-asset 90th
  percentile of ``rv_h{H}`` fitted month-by-month on strictly prior valid training rows with a
  30-minute embargo (``fit_decile_thresholds``), on the canonical scored rows (``scored_mask``;
  April COIN has no training rows and is dropped).
- When ``--forecasts`` is supplied (published ``linear-v0``, ``models-v1``, ``models-v2`` parquets),
  Baseline, Lasso, Wave 3, Wave 4, Blend-3, and AdaBoost are all scored on the exact intersection of
  rows where AdaBoost has a valid prediction, guaranteeing like-for-like comparison even if AdaBoost's
  ``dropna()`` retains fewer rows.

Usage (from repository root):

    python -m tuning.score_adaboost \\
        --adaboost PATH/adaboost_mar_jun.parquet \\
        --dataset PATH/feature_dataset_all.parquet \\
        [--forecasts DIR [DIR ...]] \\
        [--out-dir tuning/results]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from intraday_vol.api import read_parquet_robust
from intraday_vol.evaluation.metrics import calibration_table as compute_calibration_table
from intraday_vol.evaluation.metrics import pr_auc
from tuning import july_eval as E
from tuning import splits as S
from tuning.final_pass import (
    ProtocolError,
    file_identity,
    rel_path,
    require,
    sha256_file,
    source_state,
)

REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp", "asset", "month", "H", "p")
ADABOOST_MODEL = "adaboost"


def _utc_ns_key(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(ts))
    ny = idx.tz_localize("America/New_York") if idx.tz is None else idx.tz_convert("America/New_York")
    return ny.tz_convert("UTC").as_unit("ns").asi8


def load_adaboost_predictions(path: Path, horizons: Sequence[int] = S.HORIZONS) -> pd.DataFrame:
    """Load and validate March-June AdaBoost probabilities; strictly refuses July or invalid values."""
    require(Path(path).exists(), f"AdaBoost predictions file does not exist: {path}")
    df = read_parquet_robust(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    require(not missing, f"AdaBoost parquet is missing required columns {missing}; expected {list(REQUIRED_COLUMNS)}")
    out = df[list(REQUIRED_COLUMNS)].copy()
    require(len(out) > 0, "AdaBoost parquet is empty")

    for col in ("timestamp", "asset", "month", "H"):
        bad_na = int(out[col].isna().sum())
        require(bad_na == 0, f"AdaBoost parquet has {bad_na} missing values in {col!r}")

    out["asset"] = out["asset"].astype(str)
    out["month"] = out["month"].astype(str)
    h_num = pd.to_numeric(out["H"], errors="coerce")
    require(bool(h_num.notna().all() and np.all(np.floor(h_num) == h_num)),
            "AdaBoost parquet column 'H' must contain integer horizons")
    out["H"] = h_num.astype(int)
    bad_h = sorted(set(out["H"]) - set(S.HORIZONS))
    require(not bad_h, f"AdaBoost parquet has unknown horizons {bad_h}; expected subset of {list(S.HORIZONS)}")

    p = out["p"].to_numpy(dtype=np.float64)
    bad_fin = int((~np.isfinite(p)).sum())
    require(bad_fin == 0, f"AdaBoost parquet has {bad_fin} non-finite 'p' values")
    require(bool(((p >= 0.0) & (p <= 1.0)).all()),
            f"AdaBoost 'p' must lie in [0, 1]; got [{float(p.min()):.4g}, {float(p.max()):.4g}]")
    out["p"] = p

    ts = pd.DatetimeIndex(pd.to_datetime(out["timestamp"]))
    ny = ts.tz_localize("America/New_York") if ts.tz is None else ts.tz_convert("America/New_York")
    out["timestamp"] = ny.as_unit("ns")
    derived_month = pd.Series(ny.strftime("%Y-%m"), index=out.index)
    mismatch = int((derived_month != out["month"]).sum())
    require(mismatch == 0, f"AdaBoost 'month' disagrees with NY timestamp on {mismatch} rows")

    months_present = sorted(set(out["month"]))
    lockbox_months = [m for m in months_present if m >= S.LOCKBOX_MONTH]
    require(not lockbox_months,
            f"Lockbox breach: AdaBoost predictions include post-June months {lockbox_months}; March-June only")
    outside = [m for m in months_present if m not in E.MAR_JUN]
    require(not outside, f"AdaBoost predictions include months outside March-June: {outside}")

    out = out[out["H"].isin(horizons)].copy()
    require(len(out) > 0, f"No AdaBoost rows remain for requested horizons {list(horizons)}")
    out["_k"] = _utc_ns_key(out["timestamp"])
    dups = int(out.duplicated(["H", "_k", "asset"]).sum())
    require(dups == 0, f"AdaBoost parquet has {dups} duplicate (H, timestamp, asset) rows")
    return out.sort_values(["H", "_k", "asset"], kind="stable").reset_index(drop=True)


def load_mar_jun_dataset(dataset: Path) -> pd.DataFrame:
    """Load dataset-v4 columns required for canonical scored rows and per-asset decile labels (<= 2021-06)."""
    cols = ["timestamp", "asset"]
    for H in S.HORIZONS:
        cols += [f"rv_h{H}", f"target_h{H}", f"target_valid_h{H}", f"rv_{H}m"]
    ds = S.enforce_lockbox_guard(read_parquet_robust(dataset, columns=cols), last_month=S.LAST_TRAINVAL_MONTH)
    ds["asset"] = ds["asset"].astype(str)
    return ds


def _adaboost_metrics_rows(
    lab: pd.DataFrame,
    H: int,
    canonical_counts: dict[str, int],
    *,
    matched_scope: str,
) -> tuple[list[dict], list[dict]]:
    cls_rows: list[dict] = []
    cal_rows: list[dict] = []
    liquid = S.liquid_mask(lab["asset"])
    for scope, mask in (("all 17", np.ones(len(lab), bool)), ("liquid 15", liquid)):
        g = lab[mask]
        y = g["label"].to_numpy(dtype=np.float64)
        p = g["p"].to_numpy(dtype=np.float64)
        require(len(y) > 0, f"H={H} {scope}: no matched AdaBoost rows to score")
        pos = y == 1
        flag = p >= 0.5
        canon_n = canonical_counts[scope]
        cls_rows.append({
            "H": H,
            "scope": scope,
            "model": ADABOOST_MODEL,
            "n": int(len(y)),
            "canonical_n": int(canon_n),
            "coverage_frac": float(len(y) / canon_n) if canon_n > 0 else float("nan"),
            "base_rate": float(y.mean()),
            "pr_auc": pr_auc(y, p),
            "recall": float(flag[pos].mean()) if pos.any() else float("nan"),
            "precision": float(y[flag].mean()) if flag.any() else 0.0,
            "flag_rate": float(flag.mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "sigma": np.nan,
            "matched_rows_scope": matched_scope,
        })
        cal = compute_calibration_table(y, p, n_bins=10)
        for rec in cal.to_dict(orient="records"):
            cal_rows.append({"H": H, "scope": scope, "model": ADABOOST_MODEL, **rec})
    return cls_rows, cal_rows


def score_adaboost(
    adaboost_df: pd.DataFrame,
    ds: pd.DataFrame,
    *,
    forecast_dirs: Sequence[Path] | None = None,
    prereg_path: Path = E.PREREG,
    horizons: Sequence[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Score AdaBoost (and optionally all 5 benchmark/ML models on identical matched rows) over March-June."""
    hs = tuple(horizons) if horizons is not None else tuple(sorted(set(adaboost_df["H"])))
    sigma = None
    weights = None
    if forecast_dirs:
        require(Path(prereg_path).exists(), f"{prereg_path} is missing; required to score comparison models")
        pre = json.loads(Path(prereg_path).read_text())
        sigma = pre["classification"]["sigma"]
        weights = pre["blend_weights"]

    cls_rows: list[dict] = []
    cal_rows: list[dict] = []
    coverage_report: dict[str, dict] = {}

    for H in hs:
        ada_h = adaboost_df[adaboost_df["H"] == H]
        require(len(ada_h) > 0, f"H={H}: no AdaBoost predictions found")
        months_present = sorted(set(ada_h["month"]))
        missing_months = [m for m in E.MAR_JUN if m not in months_present]

        if forecast_dirs:
            base_frame = E.load_forecasts(forecast_dirs, "mar_jun", H, E.MAR_JUN, weights=weights)
        else:
            ok = S.scored_mask(ds, H) & ds["month"].isin(E.MAR_JUN).to_numpy()
            base_frame = ds.loc[ok, ["timestamp", "asset", "month", "date"]].copy()
            base_frame["asset"] = base_frame["asset"].astype(str)
            base_frame["month"] = base_frame["month"].astype(str)

        canon_lab = E.label_rows(base_frame, ds, H)
        canon_lab["_k"] = _utc_ns_key(canon_lab["timestamp"])
        canon_liq = S.liquid_mask(canon_lab["asset"])
        canon_counts = {"all 17": int(len(canon_lab)), "liquid 15": int(canon_liq.sum())}

        matched = canon_lab.merge(ada_h[["_k", "asset", "p"]], on=["_k", "asset"], how="inner", validate="one_to_one")
        require(len(matched) > 0, f"H={H}: zero AdaBoost rows matched the canonical March-June labelled rows")
        unmatched_ada = int(len(ada_h) - len(matched))
        matched_scope = (
            "full_canonical" if (len(matched) == len(canon_lab) and not missing_months) else "adaboost_matched_subset"
        )

        coverage_report[str(H)] = {
            "months": list(E.MAR_JUN),
            "months_present": months_present,
            "missing_months": missing_months,
            "adaboost_input_rows": int(len(ada_h)),
            "canonical_labelled_rows": int(len(canon_lab)),
            "matched_rows": int(len(matched)),
            "unmatched_adaboost_rows": unmatched_ada,
            "coverage_frac": float(len(matched) / len(canon_lab)),
            "matched_rows_scope": matched_scope,
        }

        if forecast_dirs:
            require(sigma is not None, "pre-registration sigma is required to score comparison models")
            comp_cls = E.classification_table(matched, H, sigma)
            for row in comp_cls:
                cn = canon_counts[row["scope"]]
                row["canonical_n"] = cn
                row["coverage_frac"] = float(row["n"] / cn) if cn > 0 else float("nan")
                row["matched_rows_scope"] = matched_scope
            cls_rows.extend(comp_cls)
            cal_rows.extend(E.calibration_rows(matched, H, sigma))

        ada_cls, ada_cal = _adaboost_metrics_rows(matched, H, canon_counts, matched_scope=matched_scope)
        cls_rows.extend(ada_cls)
        cal_rows.extend(ada_cal)

    cls_cols = [
        "H", "scope", "model", "n", "canonical_n", "coverage_frac",
        "base_rate", "pr_auc", "recall", "precision", "flag_rate", "brier", "sigma", "matched_rows_scope",
    ]
    cls_df = pd.DataFrame(cls_rows)[cls_cols]
    cal_df = pd.DataFrame(cal_rows)
    return cls_df, cal_df, coverage_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adaboost", type=Path, required=True, help="March-June AdaBoost predictions parquet")
    ap.add_argument("--dataset", type=Path, required=True, help="dataset-v4 parquet (loaded strictly <= 2021-06)")
    ap.add_argument("--forecasts", type=Path, nargs="+", help="optional folders with published Mar-Jun forecasts")
    ap.add_argument("--horizons", type=int, nargs="+", default=list(S.HORIZONS), help="horizons to score (default: 5 15 30)")
    ap.add_argument("--out-dir", type=Path, default=E.RESULTS, help="output directory for CSVs and provenance JSON")
    args = ap.parse_args(argv)
    try:
        source = source_state()
        require(args.dataset.exists(), f"--dataset does not exist: {args.dataset}")
        ada = load_adaboost_predictions(args.adaboost, horizons=args.horizons)
        ds_ident = file_identity(args.dataset)
        ds = load_mar_jun_dataset(args.dataset)
        ds_cov = {
            **ds_ident,
            "rows_by_month": {str(k): int(v) for k, v in ds["month"].value_counts().sort_index().items()},
            "assets": int(ds["asset"].nunique()),
        }
        cls_df, cal_df, cov = score_adaboost(ada, ds, forecast_dirs=args.forecasts, horizons=args.horizons)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        cls_path = args.out_dir / "mar_jun_classification_with_adaboost.csv"
        cal_path = args.out_dir / "mar_jun_calibration_with_adaboost.csv"
        src_path = args.out_dir / "mar_jun_adaboost_source.json"
        cls_df.to_csv(cls_path, index=False)
        cal_df.to_csv(cal_path, index=False)

        forecasts_sha = {}
        if args.forecasts:
            for H in args.horizons:
                for name in E.FILES["mar_jun"].values():
                    p = E.find(args.forecasts, name.format(H=H))
                    forecasts_sha[p.name] = sha256_file(p)
        prov = {
            "script": "tuning/score_adaboost.py",
            **source,
            "lockbox_touched": False,
            "adaboost": file_identity(args.adaboost),
            "dataset": ds_cov,
            "prereg": {"file": rel_path(E.PREREG), "sha256": sha256_file(E.PREREG)} if args.forecasts else None,
            "forecasts_sha256": forecasts_sha,
            "coverage": cov,
        }
        src_path.write_text(json.dumps(prov, indent=1) + "\n")
        print(cls_df[cls_df["scope"] == "all 17"][
            ["H", "model", "n", "coverage_frac", "pr_auc", "recall", "precision", "brier"]
        ].to_string(index=False))
        return 0
    except ProtocolError as exc:
        sys.exit(f"Stopped by a protocol check: {exc}")


if __name__ == "__main__":
    sys.exit(main())
