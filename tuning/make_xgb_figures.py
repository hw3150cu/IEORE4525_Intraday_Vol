"""Report figures for Section 6, drawn in the style of regression/validation/make_v4_figures.py.

xgb_family_importance.png / xgb_tod_importance.png: feature-family permutation importance of the Wave 3
June-fold booster (tuning/xgb_feature_importance.py), drawn exactly like reg_v4_family_importance.png
(left panel) and reg_v4_tod_importance.png, with the same family order.

xgb_calibration.png: top-decile calibration of Lasso, Wave 3, Wave 4 and Blend-3 by horizon, from the
March-June scoring table tuning/results/final_eval_dryrun_mar_jun_calibration.csv (PR #86). Bins with
fewer than 200 rows are omitted, as in reg_v4_calibration.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "tuning" / "results"
FIG = ROOT / "report" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = {"lasso": ("Lasso (linear-v0)", "#257de0", 1.6), "w3": ("Wave 3 XGB", "#00b894", 1.6),
          "w4": ("Wave 4 XGB", "#f47230", 1.6), "blend3": ("Equal-Weight Blend-3", INK, 2.4)}
MIN_ROWS = 200
HCOL = {5: "#257de0", 15: "#f47230", 30: "#00b894"}
BLUES = LinearSegmentedColormap.from_list("b", ["#eaf3fe", "#cce3fd", "#7fb6f2", "#257de0", "#0e3d7e"])
IMP = RES / "xgb_importance"
LASSO_PERM = ROOT / "regression" / "validation" / "results" / "v4_analysis" / "family_permutation.csv"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def calibration() -> None:
    cal = pd.read_csv(RES / "final_eval_dryrun_mar_jun_calibration.csv")
    cal = cal[cal.scope == "all 17"]
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.5), sharey=True)
    for ax, H in zip(axes, (5, 15, 30)):
        ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1, label="perfect calibration")
        dropped = 0
        for m, (label, color, lw) in MODELS.items():
            g = cal[(cal.H == H) & (cal.model == m)].sort_values("bin_left")
            dropped += int(g.loc[g["count"] < MIN_ROWS, "count"].sum())
            g = g[g["count"] >= MIN_ROWS]
            ax.plot(g.mean_predicted, g.empirical_rate, marker="o", ms=3.5, color=color, lw=lw, label=label)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=f"H = {H}", xlabel="predicted probability")
        ax.grid(color=GRID, lw=0.6)
        if dropped:
            ax.text(0.98, 0.04, f"{dropped:,} row-model pairs in\nsparse bins not shown", ha="right", va="bottom",
                    fontsize=6.5, color=MUTED, transform=ax.transAxes)
    axes[0].set_ylabel("observed top-decile rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "xgb_calibration.png", dpi=200)
    plt.close(fig)
    print("wrote", FIG / "xgb_calibration.png")


def hbars(ax, tab, order, value, label_key, cap=None):
    """Horizontal grouped bars, one per horizon; faded when |t| < 2 (as in make_v4_figures.py)."""
    y = np.arange(len(order))
    h = 0.26
    for i, H in enumerate((5, 15, 30)):
        t = tab[tab.H == H].set_index(label_key).reindex(order)
        v = t[value].to_numpy()
        shown = np.clip(v, None, cap) if cap else v
        alpha = np.where(t.t.abs().to_numpy() >= 2, 1.0, 0.3)
        for k in range(len(order)):
            if not np.isfinite(v[k]):
                continue
            ax.barh(y[k] + (i - 1) * h, shown[k], height=h - 0.03, color=HCOL[H], alpha=alpha[k], linewidth=0)
            if cap and v[k] > cap:
                ax.text(cap, y[k] + (i - 1) * h, f" {v[k]:.0f}%", va="center", fontsize=6.5, color=HCOL[H])
    ax.set_yticks(y, order)
    if not ax.yaxis_inverted():  # shared y-axes: invert once
        ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def family_importance() -> None:
    xg = pd.concat([pd.read_csv(IMP / f"xgb_family_permutation_h{H}.csv") for H in (5, 15, 30)])
    lasso = pd.read_csv(LASSO_PERM)
    order = lasso[lasso.H == 30].sort_values("delta_pct", ascending=False).family.tolist()  # Section 5 order
    order += [f for f in xg.family.unique() if f not in order]
    cap = 12
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.6), sharey=True)
    hbars(axes[0], xg, order, "delta_pct", "family", cap=cap)
    axes[0].set_title("Wave 3 XGBoost, June fold (22 sessions)", fontsize=9, color=INK)
    hbars(axes[1], lasso, order, "delta_pct", "family", cap=cap)
    axes[1].set_title("Lasso, March-June (86 sessions; Section 5.4.2)", fontsize=9, color=INK)
    for ax in axes:
        ax.set_xlabel("% MSE increase when permuted (model fixed)")
        ax.set_xlim(right=cap * 1.25)
    hs = [Patch(color=HCOL[H], label=f"H = {H}") for H in (5, 15, 30)]
    hs.append(Patch(color="#9a9a9a", alpha=0.3, label="faded: |t| < 2"))
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "xgb_family_importance.png", dpi=200)
    plt.close(fig)
    print("wrote", FIG / "xgb_family_importance.png")


def tod_importance() -> None:
    t = pd.read_csv(IMP / "xgb_tod_permutation_h15.csv")
    top = t.groupby("family").delta_pct.mean().sort_values(ascending=False).index[:8]
    piv = t[t.family.isin(top)].pivot_table(index="family", columns="bucket_start", values="delta_pct").reindex(top)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    vmax = np.nanpercentile(piv.to_numpy(), 98)
    im = ax.imshow(np.clip(piv.to_numpy(), 0, None), aspect="auto", cmap=BLUES, vmin=0, vmax=vmax)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:.1f}" if abs(v) >= 0.05 else "0", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.6 * vmax else INK)
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=0, fontsize=7.5)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_xlabel("start of 30-minute bucket (New York time)")
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% MSE increase when permuted", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "xgb_tod_importance.png", dpi=200)
    plt.close(fig)
    print("wrote", FIG / "xgb_tod_importance.png")


if __name__ == "__main__":
    calibration()
    if (IMP / "xgb_family_permutation_h30.csv").exists():
        family_importance()
        tod_importance()
