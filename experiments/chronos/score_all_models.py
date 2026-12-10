"""Score every model on the rows Chronos-3 forecasts, so Blend-4 can be compared with all other models.

Chronos-3 forecasts once every H minutes per asset (the clock grid), so Blend-4 exists only on those rows. This
script scores the benchmark, Lasso, Wave 3, Wave 4, Chronos-3 alone, Blend-3 and Blend-4 on exactly those rows,
from the published forecasts. Nothing is refitted.

    python experiments/chronos/score_all_models.py --forecasts build/linear-v0 build/linear-v1 \
        build/models-v1 build/models-v2 build/models-final

Writes experiments/chronos/results/grid_all_models.csv (Equal-17 OOS R^2 and pooled RMSE per period, horizon, model).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_grid as G  # noqa: E402

MAR_JUN = ["2021-03", "2021-04", "2021-05", "2021-06"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--forecasts", nargs="+", required=True, help="folders holding the published forecasts")
    ap.add_argument("--out", type=Path, default=G.RESULTS / "grid_all_models.csv")
    args = ap.parse_args()
    rows = []
    for month, period in (("", "Mar-Jun"), ("2021-07", "July (post-hoc)")):
        for H in (5, 15, 30):
            f = G.load(H, args.forecasts, month)
            if not month:
                f = f[f.month.isin(MAR_JUN)]
            y, base, asset = f.y_true.to_numpy(), f.y_base.to_numpy(), f.asset.to_numpy()
            models = {
                "Historical benchmark": base,
                "Lasso": f.lasso.to_numpy(),
                "Wave 3 XGBoost": f.w3.to_numpy(),
                "Wave 4 XGBoost": f.w4.to_numpy(),
                "Chronos-3 alone": f.chronos.to_numpy(),
                "Blend-3": f.blend3.to_numpy(),
                "Blend-4": (1 - G.WEIGHT) * f.blend3.to_numpy() + G.WEIGHT * f.chronos.to_numpy(),
            }
            for name, pred in models.items():
                rows.append({"period": period, "H": H, "rows": len(f), "model": name,
                             "eq17_r2": round(G.eq17(y, pred, base, asset), 4),
                             "rmse": round(float(np.sqrt(np.mean((y - pred) ** 2))), 4)})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.pivot_table(index=["period", "model"], columns="H", values="eq17_r2", sort=False).to_string())


if __name__ == "__main__":
    main()
