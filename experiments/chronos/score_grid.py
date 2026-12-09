"""Score the full-grid Chronos-3 forecasts against Equal-Weight Blend-3 on identical rows (March-June 2021).

Rule: 95% Blend-3 (31.67% each to Lasso, Wave 3, Wave 4) + 5% Chronos. Only the 5% weight was set before any
Chronos result; the other settings were screened on March-June (see README).
The Lasso, Wave 3 and Wave 4 forecasts are the published out-of-sample March-June forecasts
(linear-v0, models-v1, models-v2); only Chronos is new. Metric: Equal-17 OOS R^2 against the
historical-volatility baseline (mean over assets of 1 - SSE/SSE_baseline). The interval resamples whole
trading days with replacement (forecasts unchanged), so it keeps the dependence within each day.

    python experiments/chronos/score_grid.py --forecasts DIR [DIR ...]

Writes experiments/chronos/results/grid_summary.json and report/figures/eval_chronos_blend_gain.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from intraday_vol.api import read_parquet_robust  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
FIGURE = ROOT / "report" / "figures" / "eval_chronos_blend_gain.png"
FILES = {"lasso": "lasso_v4_h{H}_val_mar_jun.parquet", "w3": "xgb_v1_h{H}_val_mar_jun.parquet",
         "w4": "xgb_v2_h{H}_val_mar_jun.parquet"}
JULY_FILES = {"lasso": "lasso_v4_h{H}_july.parquet", "w3": "xgb_v1_h{H}_july.parquet", "w4": "xgb_v2_h{H}_july.parquet"}
WEIGHT = 0.05
HCOL = {5: "#257de0", 15: "#f47230", 30: "#00b894"}


def find(dirs, name: str) -> Path:
    hits = [p for d in dirs for p in Path(d).rglob(name)]
    if len(hits) != 1:
        raise SystemExit(f"{name}: expected one file, found {len(hits)}")
    return hits[0]


def eq17(y: np.ndarray, pred: np.ndarray, base: np.ndarray, asset: np.ndarray) -> float:
    """Equal-17 OOS R^2: one minus the mean over assets of SSE / baseline SSE."""
    a = pd.Series(asset)
    sse = pd.Series((y - pred) ** 2).groupby(a).sum()
    sse0 = pd.Series((y - base) ** 2).groupby(a).sum()
    return float(1 - (sse / sse0).mean())


def blend_gain(f: pd.DataFrame) -> float:
    """Equal-17 R^2 of 95% Blend-3 + 5% Chronos minus that of Blend-3, in bps."""
    args = (f.y_true.to_numpy(), f.y_base.to_numpy(), f.asset.to_numpy())
    mixed = (1 - WEIGHT) * f.blend3.to_numpy() + WEIGHT * f.chronos.to_numpy()
    return 1e4 * (eq17(args[0], mixed, *args[1:]) - eq17(args[0], f.blend3.to_numpy(), *args[1:]))


def day_bootstrap(f: pd.DataFrame, n_boot: int, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    day = f.timestamp.dt.tz_convert("America/New_York").dt.date.to_numpy()
    days, inv = np.unique(day, return_inverse=True)
    rows_of = [np.flatnonzero(inv == j) for j in range(len(days))]
    out = []
    for _ in range(n_boot):
        pick = np.concatenate([rows_of[j] for j in rng.integers(0, len(days), len(days))])
        out.append(blend_gain(f.iloc[pick].reset_index(drop=True)))
    return np.array(out)


def load(H: int, dirs, month: str = "") -> pd.DataFrame:
    f = pd.read_csv(RESULTS / f"grid_h{H}_chronos{'_' + month if month else ''}.csv.gz")
    f["timestamp"] = pd.to_datetime(f.timestamp, utc=True)
    for m, name in (JULY_FILES if month else FILES).items():
        fc = read_parquet_robust(find(dirs, name.format(H=H)), columns=["timestamp", "asset", "y_true", "y_base", "y_pred"])
        fc["timestamp"] = pd.to_datetime(fc.timestamp, utc=True)
        fc = fc.rename(columns={"y_pred": m})
        if "y_true" in f:
            fc = fc.drop(columns=["y_true", "y_base"])
        f = f.merge(fc, on=["timestamp", "asset"], how="inner", validate="one_to_one")
    f["blend3"] = f[list(FILES)].mean(axis=1)
    f["month"] = f.timestamp.dt.tz_convert("America/New_York").dt.strftime("%Y-%m")
    return f


def figure(summary: dict, july: dict | None = None) -> None:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    ink, grid = "#191919", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.15, 1.6]})
    hs = [5, 15, 30]
    periods = [("March-June", summary, None)] + ([("July (post-hoc)", july, "///")] if july else [])
    w = 0.38 if july else 0.6
    for j, (label, sm, hatch) in enumerate(periods):
        x = np.arange(3) + (j - (len(periods) - 1) / 2) * w
        g = [sm[str(H)]["gain_bps"] for H in hs]
        lo = [sm[str(H)]["gain_ci95_bps"][0] for H in hs]
        hi = [sm[str(H)]["gain_ci95_bps"][1] for H in hs]
        a.bar(x, g, width=w - 0.04, color=[HCOL[H] for H in hs], hatch=hatch, edgecolor="white", linewidth=0,
              alpha=1.0 if hatch is None else 0.75, label=label)
        a.errorbar(x, g, yerr=[np.subtract(g, lo), np.subtract(hi, g)], fmt="none", ecolor=ink, capsize=3, lw=1)
        for i, v in enumerate(g):
            a.text(x[i], max(hi[i], 0) + 1.5, f"{v:+.1f}", ha="center", fontsize=7.5, color=ink)
    a.set_xticks(range(3), [f"H = {H}" for H in hs])
    a.set_ylabel("gain in Equal-17 OOS $R^2$ (bps)")
    a.set_title("95% Blend-3 + 5% Chronos vs Blend-3\n(95% day-resampled intervals)", fontsize=9)
    a.axhline(0, color=ink, lw=0.8)
    a.grid(axis="y", color=grid, lw=0.6)
    a.set_axisbelow(True)
    if july:
        from matplotlib.patches import Patch  # noqa: PLC0415
        a.legend(handles=[Patch(facecolor="#9a9a9a", label="March-June"),
                          Patch(facecolor="#9a9a9a", alpha=0.75, hatch="///", edgecolor="white", label="July (post-hoc)")],
                 frameon=False, fontsize=7.5, loc="upper center")
    months = list(summary["5"]["gain_by_month_bps"]) + (list(july["5"]["gain_by_month_bps"]) if july else [])
    bw = 0.26
    for i, H in enumerate(hs):
        v = [{**summary[str(H)]["gain_by_month_bps"], **(july[str(H)]["gain_by_month_bps"] if july else {})}[m] for m in months]
        bars = b.bar(np.arange(len(months)) + (i - 1) * bw, v, width=bw - 0.02, color=HCOL[H], label=f"H = {H}")
        if july:
            bars[-1].set_hatch("///"); bars[-1].set_edgecolor("white"); bars[-1].set_alpha(0.75)
    b.set_xticks(range(len(months)), [pd.Timestamp(m + "-01").strftime("%B") + (" *" if july and m == months[-1] else "")
                                      for m in months])
    b.set_title("The same gain by month" + (" (* July: post-hoc, after the official single pass)" if july else ""),
                fontsize=9)
    b.set_ylabel("bps")
    b.axhline(0, color=ink, lw=0.8)
    b.grid(axis="y", color=grid, lw=0.6)
    b.set_axisbelow(True)
    b.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecasts", nargs="+", required=True, help="folders holding the published Mar-Jun forecasts")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--month", default="", help="2021-07 scores the post-hoc July run; default March-June")
    args = ap.parse_args()
    summary = {}
    for H in (5, 15, 30):
        f = load(H, args.forecasts, args.month)
        y, base, asset = f.y_true.to_numpy(), f.y_base.to_numpy(), f.asset.to_numpy()
        boot = day_bootstrap(f, args.n_boot)
        summary[str(H)] = {
            "rows": int(len(f)), "sessions": int(f.timestamp.dt.tz_convert("America/New_York").dt.date.nunique()),
            "chronos_eq17_r2": round(eq17(y, f.chronos.to_numpy(), base, asset), 4),
            "blend3_eq17_r2": round(eq17(y, f.blend3.to_numpy(), base, asset), 4),
            "gain_bps": round(blend_gain(f), 1),
            "gain_ci95_bps": [round(float(np.quantile(boot, 0.025)), 1), round(float(np.quantile(boot, 0.975)), 1)],
            "share_of_resamples_positive": round(float(np.mean(boot > 0)), 3),
            "gain_by_month_bps": {m: round(blend_gain(g.reset_index(drop=True)), 1) for m, g in f.groupby("month")},
            "error_corr_with_blend3": round(float(np.corrcoef(y - f.blend3, y - f.chronos)[0, 1]), 3),
            # RMSE of log volatility over all rows (pooled), for intuition next to Equal-17 R^2
            "rmse_chronos": round(float(np.sqrt(np.mean((y - f.chronos) ** 2))), 4),
            "rmse_blend3": round(float(np.sqrt(np.mean((y - f.blend3) ** 2))), 4),
            "rmse_blend5": round(float(np.sqrt(np.mean((y - (1 - WEIGHT) * f.blend3 - WEIGHT * f.chronos) ** 2))), 4),
        }
        s = summary[str(H)]
        print(f"H={H}: {s['rows']:,} rows | Chronos {s['chronos_eq17_r2']:+.4f} | Blend-3 {s['blend3_eq17_r2']:.4f} | "
              f"5%: {s['gain_bps']:+.1f} bps [{s['gain_ci95_bps'][0]:+.1f}, {s['gain_ci95_bps'][1]:+.1f}] | "
              f"by month {s['gain_by_month_bps']} | RMSE Blend-3 {s['rmse_blend3']:.4f} -> 5% blend {s['rmse_blend5']:.4f} "
              f"({100 * (s['rmse_blend5'] / s['rmse_blend3'] - 1):+.2f}%), Chronos {s['rmse_chronos']:.4f}", flush=True)
    summary["rule"] = "0.95 * mean(Lasso, Wave 3, Wave 4) + 0.05 * Chronos-3 small (median); 5% weight set before any Chronos result, other settings screened on March-June"
    if args.month:
        summary["note"] = ("Post-hoc: the rule was fixed on March-June and scored on July after the official single July "
                           "pass of the frozen lineup; the official July results are unchanged.")
        out = RESULTS / "july_posthoc_summary.json"
    else:
        summary["lockbox_touched"] = False
        out = RESULTS / "grid_summary.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    marjun = json.loads((RESULTS / "grid_summary.json").read_text())
    july = json.loads((RESULTS / "july_posthoc_summary.json").read_text()) if (RESULTS / "july_posthoc_summary.json").exists() else None
    figure(marjun, july)
    print("wrote", out, "and", FIGURE)


if __name__ == "__main__":
    main()
