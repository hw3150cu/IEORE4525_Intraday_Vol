"""Export the chosen v4 linear model's March-June forecasts in the team's models-v0 schema.

The forecasts are the nested ones of run_v4.py (stage main): for each validation month k,
the Lasso penalty was chosen on the months before k only. Nothing is refitted here and
July is never loaded. Output, in build/linear-v0/ (published as the `linear-v0` pre-release):

- lasso_v4_h{5,15,30}_val_mar_jun.parquet: timestamp, asset, month, date, y_true, y_base, y_pred
  (the columns and dtypes of models-v0), on the baseline's scored rows;
- linear_v0_manifest.json: model, penalties and metrics in the three slices of issue #44,
  computed from the exported files with the team's tuning.metrics;
- SHA256SUMS.txt.

Run from the repository root after run_v4.py main:

    python regression/v4/export_forecasts.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "regression/OLS"), str(REPO)]
import v4_lib as V  # noqa: E402
from july_v4 import on_grid  # noqa: E402
from tuning.metrics import evaluate_all_and_liquid  # noqa: E402

FORECASTS = REPO / "build/regression_v4/nested_forecasts.parquet"
OUT = REPO / "build/linear-v0"
PIPELINE, MODEL = "within", "lasso"
MONTHS = ["2021-03", "2021-04", "2021-05", "2021-06"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = V.load_v4().reset_index(drop=True)            # January-June only; asserts July is absent
    preds = pd.read_parquet(FORECASTS)
    preds = preds[(preds.pipeline == PIPELINE) & (preds.model == MODEL)]
    summary = pd.read_csv(HERE / "results/nested_summary.csv")
    summary = summary[(summary.pipeline == PIPELINE) & (summary.model == MODEL)].set_index("H")
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("America/New_York")
    ts = ts.dt.tz_convert("America/New_York")

    horizons = {}
    for H in (5, 15, 30):
        g = preds[preds.H == H].sort_values("row")
        r = g["row"].to_numpy()
        out = pd.DataFrame({
            "timestamp": ts.iloc[r].to_numpy(),
            "asset": df["asset"].iloc[r].astype(str).to_numpy(),
            "month": g["month"].astype(str).to_numpy(),
            "y_true": df[f"target_h{H}"].iloc[r].to_numpy(np.float32),
            "y_base": np.log(df[f"rv_{H}m"].iloc[r].to_numpy(np.float64) + V.L.EPS).astype(np.float32),
            "y_pred": g["pred"].to_numpy(np.float32),
        })
        out["timestamp"] = pd.DatetimeIndex(out["timestamp"]).tz_convert("America/New_York")
        out.insert(3, "date", out["timestamp"].dt.date)
        assert sorted(out["month"].unique()) == MONTHS
        assert (out["timestamp"].dt.strftime("%Y-%m") == out["month"]).all()
        assert np.isfinite(out[["y_true", "y_base", "y_pred"]].to_numpy()).all()
        out = out.sort_values(["timestamp", "asset"], kind="stable").reset_index(drop=True)
        path = OUT / f"lasso_v4_h{H}_val_mar_jun.parquet"
        table = pa.Table.from_pandas(out, preserve_index=False)
        table = table.cast(pa.schema([f.with_type(pa.large_string()) if f.name in ("asset", "month") else f
                                      for f in table.schema]).with_metadata(table.schema.metadata))
        pq.write_table(table, path)                   # string columns as large_string, as in models-v0

        back = pd.read_parquet(path)                  # metrics from the file as published
        y, b, p = (back[c].to_numpy(np.float64) for c in ("y_true", "y_base", "y_pred"))
        metrics = evaluate_all_and_liquid(y, p, b, back["asset"].to_numpy())
        horizons[str(H)] = {
            "predictions_file": path.name,
            "predictions_size_bytes": path.stat().st_size,
            "rows": len(back),
            "lambda_by_month": {m: float(v) for m, v in g.groupby("month")["lam"].first().items()},  # exact, as used
            "lambda_july_pass": on_grid(float(summary.loc[H, "lam_star"])),  # exact grid value, as july_v4 uses
            "metrics_mar_jun": metrics,
        }
        print(f"H={H}: {len(back):,} rows, liquid-15 R2 {metrics['liquid_15']['oos_r2']:.4f}, "
              f"equal-17 R2 {metrics['equal_17']['oos_r2']:.4f}")

    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout  # noqa: E731
    changes = [x for x in git("status", "--porcelain", "--untracked-files=no").splitlines() if x]
    manifest = {
        "release": "linear-v0",
        "status": "frozen_mar_jun_nested",
        "dataset_release": "dataset-v4",
        "lockbox_touched": False,
        "validation_months": MONTHS,
        "model": {
            "track": "linear (report section 5)",
            "pipeline": "(iii) pooled with asset effects (within estimator)",
            "estimator": "Lasso, Gram-matrix coordinate descent",
            "features": f"LINEAR_BASIS_FEATURE_COLUMNS ({len(V.LINEAR_BASIS)} columns) + de-duplicated missing-value indicators",
            "forecasts": "nested walk-forward: the penalty for month k is chosen on the months before k only",
            "july_pass": "lambda_july_pass, trained on January-June; scored once in the team's final July pass "
                         "(regression/v4/PROTOCOL_v4.md, addendum)",
        },
        "schema": ["timestamp", "asset", "month", "date", "y_true", "y_base", "y_pred"],
        "rows": "the baseline's scored rows (target_valid_h{H} and backward RV available)",
        "source": {"script": "regression/v4/export_forecasts.py", "commit": git("rev-parse", "HEAD").strip(),
                   "tracked_changes": changes, "clean": not changes},
        "horizons": horizons,
    }
    (OUT / "linear_v0_manifest.json").write_text(json.dumps(manifest, indent=1))
    files = sorted(p for p in OUT.iterdir() if p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    print(f"wrote {OUT.relative_to(REPO)}: {', '.join(p.name for p in files)} + SHA256SUMS.txt")


if __name__ == "__main__":
    main()
