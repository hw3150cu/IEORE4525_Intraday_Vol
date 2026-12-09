"""Post-hoc: the v4 nested linear forecasts in the three evaluation slices of issue #44.

Slices, on the baseline's scored rows, March-June 2021 (July is never loaded):
- liquid-15 pooled: R^2 against the baseline over all rows of the 15 liquid assets;
- all-17 pooled: the same over all 17 assets;
- all-17 equal-weight: each asset's own R^2 against the baseline over its March-June rows,
  averaged with weight 1/17. The mean of per-asset RMSE is also written, for reference.

No model is refitted and no choice depends on these numbers: they re-average the saved
forecasts of run_v4.py (stage main). Run from the repository root:

    python regression/v4/eval_slices.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "regression/OLS"), str(REPO)]
import v4_lib as V  # noqa: E402

FORECASTS = REPO / "build/regression_v4/nested_forecasts.parquet"
OUT = HERE / "results/eval_slices_POSTHOC.csv"
ILLIQUID = ["TGP", "USX"]


def main() -> None:
    df = V.load_v4()                      # January-June only; asserts July is absent
    preds = pd.read_parquet(FORECASTS)
    asset = df["asset"].to_numpy()
    liquid = ~np.isin(asset, ILLIQUID)
    rows = []
    for H in (5, 15, 30):
        y = df[f"target_h{H}"].to_numpy(np.float64)
        base = np.log(df[f"rv_{H}m"].to_numpy(np.float64) + V.L.EPS)
        for (pipeline, model), g in preds[preds.H == H].groupby(["pipeline", "model"]):
            r = g["row"].to_numpy()
            e2 = (y[r] - g["pred"].to_numpy()) ** 2
            b2 = (y[r] - base[r]) ** 2
            lq = liquid[r]
            per = pd.DataFrame({"asset": asset[r], "e2": e2, "b2": b2}).groupby("asset").agg(["sum", "count"])
            per_r2 = 1 - per[("e2", "sum")] / per[("b2", "sum")]
            per_rmse = np.sqrt(per[("e2", "sum")] / per[("e2", "count")])
            rows.append(dict(
                H=H, pipeline=pipeline, model=model, n=len(r), n_assets=len(per),
                liquid15_pooled_r2=1 - e2[lq].sum() / b2[lq].sum(),
                all17_pooled_r2=1 - e2.sum() / b2.sum(),
                all17_equal_r2=per_r2.mean(),
                all17_equal_rmse=per_rmse.mean(),
                baseline_equal_rmse=np.sqrt(per[("b2", "sum")] / per[("b2", "count")]).mean(),
                illiquid_share_of_sse=e2[~lq].sum() / e2.sum(),
                baseline_illiquid_share_of_sse=b2[~lq].sum() / b2.sum(),
            ))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(REPO)}")
    wide = out.pivot_table(index=["pipeline", "model"], columns="H", values="all17_equal_r2")
    wide["mean"] = wide.mean(axis=1)
    print(wide.sort_values("mean", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
