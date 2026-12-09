"""Report figures for section 5.4 from regression/validation/results/v4_analysis/.

Writes report/figures/reg_v4_family_importance.png, reg_v4_lofo.png,
reg_v4_signal_decay.png and reg_v4_tod_importance.png.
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

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "v4_analysis"
FIG = HERE.parents[1] / "report" / "figures"
LOCAL = HERE / "figures"          # PDF copies for feature_ablation_signal_decay_report.tex
HCOL = {5: "#257de0", 15: "#f47230", 30: "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("b", ["#eaf3fe", "#cce3fd", "#7fb6f2", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(LOCAL / f"{name}.pdf")


def hbars(ax, tab, order, value, label_key, cap=None):
    """Horizontal grouped bars, one per horizon; faded when |t| < 2."""
    y = np.arange(len(order))
    h = 0.26
    for i, H in enumerate((5, 15, 30)):
        t = tab[tab.H == H].set_index(label_key).reindex(order)
        v = t[value].to_numpy()
        shown = np.clip(v, None, cap) if cap else v
        alpha = np.where(t.t.abs().to_numpy() >= 2, 1.0, 0.3)
        for k in range(len(order)):
            ax.barh(y[k] + (i - 1) * h, shown[k], height=h - 0.03, color=HCOL[H], alpha=alpha[k], linewidth=0)
            if cap and v[k] > cap:
                ax.text(cap, y[k] + (i - 1) * h, f" {v[k]:.0f}%", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def legend(fig, extra=True):
    hs = [Patch(color=HCOL[H], label=f"H = {H}") for H in (5, 15, 30)]
    if extra:
        hs.append(Patch(color="#9a9a9a", alpha=0.3, label="faded: |t| < 2"))
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False)


def family_importance():
    perm = pd.read_csv(RES / "family_permutation.csv")
    refit = pd.read_csv(RES / "family_refit.csv")
    order = perm[perm.H == 30].sort_values("delta_pct", ascending=False).family.tolist()
    cap = 12
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    hbars(axes[0], perm, order, "delta_pct", "family", cap=cap)
    axes[0].set_title("Permuted (model fixed): how much the model uses it", fontsize=9, color=INK)
    axes[0].set_xlabel("% increase in out-of-sample MSE")
    axes[0].set_xlim(right=cap * 1.25)
    hbars(axes[1], refit, order, "delta_pct", "family")
    axes[1].set_title("Dropped and refitted: what nothing else replaces", fontsize=9, color=INK)
    axes[1].set_xlabel("% increase in out-of-sample MSE")
    legend(fig)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "reg_v4_family_importance")
    plt.close(fig)


def lofo():
    t = pd.read_csv(RES / "lofo.csv")
    piv = t.pivot_table(index="feature", columns="H", values="t")
    core = piv[(piv > 2).all(axis=1)].index.tolist()
    small = t.groupby("feature").delta_pct.min()
    harm = [c for c in piv[(piv < -2).any(axis=1)].index if small[c] <= -0.02]   # visible effects only
    mean_d = t.groupby("feature").delta_pct.mean()
    core = sorted(core, key=lambda c: -mean_d[c])
    harm = sorted(harm, key=lambda c: mean_d[c])
    order = core + harm
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(order) + 1.4))
    hbars(ax, t, order, "delta_pct", "feature")
    if core and harm:
        ax.axhline(len(core) - 0.5, color=MUTED, ls=":", lw=0.8)
    ax.set_xlabel("% increase in out-of-sample MSE when the feature is dropped and the Lasso refitted")
    legend(fig)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "reg_v4_lofo")
    plt.close(fig)
    return core, harm


def signal_decay():
    st = pd.read_csv(RES / "staleness_model.csv")
    fd = pd.read_csv(RES / "staleness_features_h15.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axes[0]
    for H in (5, 15, 30):
        x = st[st.H == H]
        ax.plot(x.lag, x.r2, color=HCOL[H], lw=2, marker="o", ms=4, label=f"H = {H}")
        last = x.iloc[-1]
        ax.annotate(f"{last.r2:.3f}", (last.lag, last.r2), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("age of every feature (minutes); calendar features kept current")
    ax.set_ylabel(r"out-of-sample $R^2$ vs the fresh baseline")
    ax.set_title("Whole model fed stale features", fontsize=9, color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="lower left")
    ax = axes[1]
    strong = fd[(fd.lag == 0) & (fd.ic.abs() >= 0.1)].feature          # ratios of near-zero ICs are noise
    r60 = fd[(fd.lag == 60) & fd.feature.isin(strong)].set_index("feature").ratio.sort_values()
    y = np.arange(len(r60))
    ax.hlines(y, 0, r60.values, color="#cce3fd", lw=2)
    ax.plot(r60.values, y, "o", color="#257de0", ms=5)
    for yi, v in zip(y, r60.values):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, r60.index)
    ax.set_xlim(0, 1.12)
    ax.axvline(1, color=MUTED, ls=":", lw=0.8)
    ax.set_xlabel("IC at 60 minutes old / IC when fresh (H = 15)")
    ax.set_title("Single features: share of rank IC kept after 60 minutes", fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    save(fig, "reg_v4_signal_decay")
    plt.close(fig)


def tod_importance():
    t = pd.read_csv(RES / "tod_permutation_h15.csv")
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
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% MSE increase when permuted", fontsize=8)
    fig.tight_layout()
    save(fig, "reg_v4_tod_importance")
    plt.close(fig)


if __name__ == "__main__":
    family_importance()
    print(lofo())
    signal_decay()
    tod_importance()
