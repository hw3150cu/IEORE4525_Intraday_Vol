"""Figures for feature_ablation_signal_decay_report.tex (reads results/ only).

Usage (from the repo root): python regression/validation/make_report_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {5: "#257de0", 15: "#f47230", 30: "#00b894"}          # categorical slots 1-3, validated
MARKER = {5: "o", 15: "s", 30: "^"}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42})


def lofo_dotplot():
    t = pd.read_csv(RES / "feature_review/feature_table.csv")
    feats = ["day_rate", "xasset_logrv_mean", "lrv_60m", "xlogrv_x_session", "lrv_15m", "dist_from_high_15m",
             "l_vol_ratio_15_30", "lrange_5m", "lrv_30m", "l_rv_tod_ratio_30m", "spread_zscore_15m", "tod_cos"]
    t = t[t.feature.isin(feats)].groupby(["feature", "H"]).lofo_dmse_pct.first().unstack()
    t = t.reindex(feats)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(feats))[::-1]
    for k, H in enumerate((5, 15, 30)):
        ax.scatter(t[H], y + (1 - k) * 0.22, s=26, marker=MARKER[H], color=SERIES[H], edgecolor="white",
                   linewidth=0.6, label=f"H = {H}", zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axhline(3.5, color=INK2, lw=0.6, ls=":")
    ax.text(ax.get_xlim()[1] if False else 3.9, 3.62, "core (t > 2 at every H)", ha="right", va="bottom",
            color=INK2, fontsize=7.5)
    ax.text(3.9, 3.38, "no unique value or harmful", ha="right", va="top", color=INK2, fontsize=7.5)
    ax.set_yticks(y, feats)
    ax.set_xlabel("MSE increase when the feature is removed and the Lasso refitted (%)")
    ax.set_xlim(-0.4, 4.0)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=1, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(FIG / "lofo_core.pdf")
    plt.close(fig)


def decay_curves():
    s = pd.read_csv(RES / "diagnostics_lasso/staleness_h15.csv")
    w = s.pivot_table(index="feature", columns="lag", values="ic_mean")
    rel = w.div(w[0], axis=0)
    highlight = {"xasset_logrv_mean": SERIES[5], "day_rate": SERIES[15], "lrange_5m": SERIES[30]}
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    lags = rel.columns.to_numpy()
    for f, r in rel.iterrows():
        if f not in highlight:
            ax.plot(lags, r.to_numpy(), color="#bdbdbd", lw=1.0, zorder=1)
    for (f, c), mk in zip(highlight.items(), ("o", "s", "^")):
        r = rel.loc[f].to_numpy()
        ax.plot(lags, r, color=c, lw=2, marker=mk, ms=4.5, markeredgecolor="white", zorder=3, label=f)
        ax.text(lags[-1] + 1.2, r[-1], f"{f} ({r[-1]:.2f})", va="center", fontsize=7.5, color=INK)
    ax.text(31, 0.975, "gray: the other 9 of the top-12 features", color=INK2, fontsize=7.5)
    ax.set_xlabel("lag of the feature (minutes)")
    ax.set_ylabel("IC at lag / IC at lag 0")
    ax.set_xlim(0, 78)
    ax.set_xticks([0, 5, 15, 30, 60])
    ax.set_ylim(0.82, 1.005)
    ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "signal_decay.pdf")
    plt.close(fig)


def tod_importance():
    b = pd.read_csv(RES / "diagnostics_lasso/ablation_by_bucket_h15.csv")
    b = b[(b["loss"] == "mse") & ~b.group.str.startswith("probe")]
    w = b.pivot_table(index="tod_bucket", columns="group", values="delta_pct")
    groups = {"memory": ("#257de0", "o"), "market": ("#f47230", "s"), "activity": ("#00b894", "^"),
              "return_shape": ("#f2a600", "D")}
    x = 9.5 + 0.5 * w.index.to_numpy()                          # bucket start, hours
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ends = {g: w[g].iloc[-1] for g in groups}
    order = sorted(ends, key=ends.get)
    ypos, last = {}, -np.inf
    for g in order:                                             # nudge end labels apart (>= 0.6 pt)
        ypos[g] = max(ends[g], last + 0.6)
        last = ypos[g]
    for g, (c, mk) in groups.items():
        ax.plot(x, w[g], color=c, lw=2, marker=mk, ms=4, markeredgecolor="white", label=g.replace("_", " "))
        ax.text(x[-1] + 0.12, ypos[g], g.replace("_", " "), va="center", fontsize=7.5, color=INK)
    ax.legend(loc="upper left", ncol=4, fontsize=7.5)
    ax.set_xticks(np.arange(9.5, 16.0, 1.0), ["9:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"])
    ax.set_xlim(9.4, 16.45)
    ax.set_xlabel("30-minute bucket (start, New York time)")
    ax.set_ylabel("MSE increase when\nthe group is permuted (%)")
    fig.tight_layout()
    fig.savefig(FIG / "tod_importance.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    lofo_dotplot()
    decay_curves()
    tod_importance()
    print("figures in", FIG)
