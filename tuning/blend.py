"""Linear-Tree blending and ablation study on dataset-v4 (Mar-Jun 2021).

Implements zero-parameter equal-weight ensembles and causally fitted convex simplex
blends minimizing the exact fold-local All-17 Equal-Weight normalized MSE objective
(1 - Eq-17 OOS R^2) strictly on prior outer months:
  - ``equal_avg_3``:     Fixed (1/3 W4 + 1/3 W3 + 1/3 Lasso), zero fitted parameters
  - ``equal_avg_2``:     Fixed (1/2 W4 + 1/2 Lasso), zero fitted parameters
  - ``blend2_global``:   (Wave 4 XGB, Lasso), global simplex weights
  - ``blend2_regime``:   (Wave 4 XGB, Lasso), intraday regime simplex weights
  - ``blend3_global``:   (Wave 4 XGB, Wave 3 XGB, Lasso), global simplex weights
  - ``blend3_regime``:   (Wave 4 XGB, Wave 3 XGB, Lasso), intraday regime simplex weights
  - ``blend3_affine``:   (Wave 4 XGB, Wave 3 XGB, Lasso) + intercept, trace-scaled Ridge
  - ``causal_selector``: Month-by-month causal variant selection over the 4 learned
                         simplex variants using prior outer months only (March defaults
                         to ``blend2_global``)

Causality scope & lockbox discipline:
  - Weight fitting is strictly causal: month ``2021-03`` uses a fixed neutral 1/K
    prior, and each month k in {2021-04, 2021-05, 2021-06} fits weights and per-asset
    normalizers exclusively on prior outer months {2021-03 .. k-1}.
  - Component membership (Wave 4, Wave 3, Lasso) and intraday regime cutoffs
    (open_60m / midday / close_60m) were informed by March-June validation diagnostics;
    therefore July 2021 (strictly untouched until final freeze) is the only fully
    out-of-design evaluation.
  - Both full Mar-Jun and learned-only Apr-Jun (zero March prior) metrics are reported.
  - Any month outside OUTER_MONTHS (including lockbox months >= 2021-07 or pre-March
    months) raises ValueError.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from intraday_vol.api import read_parquet_robust
from tuning.metrics import evaluate_all_and_liquid
from tuning.splits import LAST_TRAINVAL_MONTH

OUTER_MONTHS: tuple[str, ...] = ("2021-03", "2021-04", "2021-05", "2021-06")
REGIMES: tuple[str, ...] = ("open_60m", "midday", "close_60m")


def assign_intraday_regime(timestamps: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Map timestamps to ET intraday regimes: open_60m (<60m), midday, close_60m (>=330m).

    Matches repo convention (`read_parquet_robust` / `enforce_lockbox_guard`):
    tz-naive timestamps are treated as America/New_York wall-clock times; tz-aware
    timestamps are converted to America/New_York.
    """
    idx = pd.DatetimeIndex(timestamps)
    if idx.tz is None:
        ts_ny = idx.tz_localize("America/New_York")
    else:
        ts_ny = idx.tz_convert("America/New_York")
    mins = (ts_ny.hour - 9) * 60 + (ts_ny.minute - 30)
    return np.where(mins < 60, "open_60m", np.where(mins >= 330, "close_60m", "midday"))


def _validate_outer_months(months_series: pd.Series) -> np.ndarray:
    """Validate string-typed month column against OUTER_MONTHS and lockbox guard."""
    if isinstance(months_series.dtype, pd.PeriodDtype):
        raise ValueError("df['month'] must be string YYYY-MM, not pandas PeriodDtype")
    if months_series.isna().any():
        raise ValueError("df['month'] contains NaN values")
    months = months_series.to_numpy()
    if not all(isinstance(v, str) for v in pd.unique(months)):
        raise ValueError("df['month'] must contain YYYY-MM strings")
    uniq = sorted(set(months.tolist()))
    if any(m > LAST_TRAINVAL_MONTH for m in uniq):
        bad = [m for m in uniq if m > LAST_TRAINVAL_MONTH]
        raise ValueError(f"Lockbox breach: months {bad!r} > {LAST_TRAINVAL_MONTH!r}")
    outside = [m for m in uniq if m not in OUTER_MONTHS]
    if outside:
        raise ValueError(f"Unexpected months outside {OUTER_MONTHS}: {outside!r}")
    return months


def equal17_row_weights(y: np.ndarray, y_base: np.ndarray, assets: np.ndarray) -> np.ndarray:
    """Row weights so sum_i w_i (y_i - p_i)^2 == (1/A) sum_a MSE_a / MSE_base_a == 1 - Eq17 R^2."""
    w = np.empty(len(y), dtype=np.float64)
    uniq = np.unique(assets)
    inv_a = 1.0 / max(len(uniq), 1)
    for asset in uniq:
        mask = assets == asset
        bmse = float(np.mean((y[mask] - y_base[mask]) ** 2))
        w[mask] = inv_a / (max(bmse, 1e-12) * int(mask.sum()))
    return w


def fit_simplex_weights(
    P: np.ndarray,
    y: np.ndarray,
    row_w: np.ndarray,
    *,
    prior: np.ndarray | None = None,
    l2_to_prior: float = 0.0,
) -> np.ndarray:
    """Exact convex QP on the probability simplex (w >= 0, sum(w) == 1)."""
    k = P.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=np.float64) if prior is None else np.asarray(prior, dtype=np.float64)
    Pw = P * row_w[:, None]
    G = P.T @ Pw
    c = Pw.T @ y

    def obj(w: np.ndarray) -> float:
        val = 0.5 * float(w @ G @ w) - float(c @ w)
        if l2_to_prior > 0.0:
            diff = w - w0
            val += 0.5 * l2_to_prior * float(diff @ diff)
        return val

    def grad(w: np.ndarray) -> np.ndarray:
        g = G @ w - c
        if l2_to_prior > 0.0:
            g = g + l2_to_prior * (w - w0)
        return g

    res = minimize(
        obj,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(k)}],
        options={"ftol": 1e-12, "maxiter": 200},
    )
    w = np.clip(res.x, 0.0, 1.0)
    total = float(np.sum(w))
    return w / total if total > 0.0 else np.full(k, 1.0 / k, dtype=np.float64)


def fit_affine_ridge(
    P: np.ndarray,
    y: np.ndarray,
    row_w: np.ndarray,
    *,
    l2_rel: float = 1e-2,
) -> tuple[float, np.ndarray]:
    """Weighted affine stacker with trace-scaled Ridge shrinkage toward equal weights + zero intercept."""
    k = P.shape[1]
    X = np.column_stack([np.ones(len(y), dtype=np.float64), P])
    Xw = X * row_w[:, None]
    G = X.T @ Xw
    c = Xw.T @ y
    prior = np.concatenate([[0.0], np.full(k, 1.0 / k, dtype=np.float64)])
    lam = float(l2_rel * np.trace(G) / (k + 1))
    reg = np.diag([lam] * (k + 1))
    theta = np.linalg.solve(G + reg, c + reg @ prior)
    return float(theta[0]), theta[1:]


def nw_dm_t(diffs: np.ndarray, lags: int = 5) -> float:
    """Newey-West HAC Diebold-Mariano t-statistic on daily loss differences."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mu = float(np.mean(d))
    x = d - mu
    var = float(np.dot(x, x) / n)
    for lag in range(1, min(lags, n - 1) + 1):
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * float(np.dot(x[lag:], x[:-lag]) / n)
    return float(mu / np.sqrt(max(var / n, 1e-30)))


def evaluate_predictions(df: pd.DataFrame, pred: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute All-17 Equal-Weight and All-17 Pooled metrics via canonical tuning.metrics."""
    res = evaluate_all_and_liquid(
        df["y_true"].to_numpy(dtype=np.float64),
        np.asarray(pred, dtype=np.float64),
        df["y_base"].to_numpy(dtype=np.float64),
        df["asset"].to_numpy(),
    )
    return {"equal_17": res["equal_17"], "all_17": res["all_17"]}


def causal_nested_blend(
    df: pd.DataFrame,
    component_cols: Sequence[str],
    *,
    regime_aware: bool = False,
    affine: bool = False,
    fixed_weights: Sequence[float] | None = None,
    l2_to_prior: float = 0.0,
    l2_rel_affine: float = 1e-2,
    march_prior: Sequence[float] | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate causally weighted out-of-sample blend predictions over Mar-Jun 2021.

    Month 2021-03 uses ``march_prior`` (defaults to equal 1/K); each month k > 0
    fits weights strictly on prior outer months ``OUTER_MONTHS[:k]`` using the exact
    fold-local Equal-17 row weights ``rw`` (sliced across regimes when ``regime_aware``
    so regime fits minimize the exact global Eq-17 normalized MSE additively).
    """
    months_col = _validate_outer_months(df["month"])
    P = df[list(component_cols)].to_numpy(dtype=np.float64)
    y = df["y_true"].to_numpy(dtype=np.float64)
    b = df["y_base"].to_numpy(dtype=np.float64)
    assets = df["asset"].to_numpy()
    regimes = df["regime"].to_numpy() if "regime" in df.columns else assign_intraday_regime(df["timestamp"])

    k = P.shape[1]
    if fixed_weights is not None:
        wf = np.asarray(fixed_weights, dtype=np.float64)
        wf = wf / np.sum(wf)
        pred = P @ wf
        if not np.all(np.isfinite(pred)):
            raise RuntimeError("Non-finite predictions in fixed-weight blend")
        w_hist = {mo: [round(float(v), 4) for v in wf] for mo in OUTER_MONTHS if (months_col == mo).any()}
        return pred, w_hist

    prior0 = np.full(k, 1.0 / k, dtype=np.float64) if march_prior is None else np.asarray(march_prior, dtype=np.float64)
    prior0 = prior0 / np.sum(prior0)

    pred = np.full(len(df), np.nan, dtype=np.float64)
    weights_by_month: dict = {}

    for idx, mo in enumerate(OUTER_MONTHS):
        va = months_col == mo
        if not va.any():
            continue
        if idx == 0:
            pred[va] = P[va] @ prior0
            weights_by_month[mo] = (
                {r: [round(float(v), 4) for v in prior0] for r in REGIMES}
                if regime_aware
                else [round(float(v), 4) for v in prior0]
            )
            continue

        pr = np.isin(months_col, OUTER_MONTHS[:idx])
        rw = equal17_row_weights(y[pr], b[pr], assets[pr])
        if affine:
            b0, wa = fit_affine_ridge(P[pr], y[pr], rw, l2_rel=l2_rel_affine)
            pred[va] = b0 + P[va] @ wa
            weights_by_month[mo] = {"intercept": round(b0, 5), "weights": [round(float(v), 4) for v in wa]}
            continue

        wg = fit_simplex_weights(P[pr], y[pr], rw)
        if not regime_aware:
            pred[va] = P[va] @ wg
            weights_by_month[mo] = [round(float(v), 4) for v in wg]
        else:
            P_pr = P[pr]
            y_pr = y[pr]
            reg_pr = regimes[pr]
            reg_dict = {}
            for reg in REGIMES:
                m_pr_r = reg_pr == reg
                va_r = va & (regimes == reg)
                if not va_r.any():
                    continue
                if int(m_pr_r.sum()) < 100:
                    wr = wg
                else:
                    # Slice fold-level Equal-17 weights rw so regime fits minimize exact global Eq-17 MSE
                    wr = fit_simplex_weights(P_pr[m_pr_r], y_pr[m_pr_r], rw[m_pr_r], prior=wg, l2_to_prior=l2_to_prior)
                pred[va_r] = P[va_r] @ wr
                reg_dict[reg] = [round(float(v), 4) for v in wr]
            weights_by_month[mo] = reg_dict

    if not np.all(np.isfinite(pred)):
        raise RuntimeError(f"Blend left {int((~np.isfinite(pred)).sum())} non-finite predictions")
    return pred, weights_by_month


def causal_variant_selector(
    df: pd.DataFrame,
    candidate_preds: dict[str, np.ndarray],
    *,
    march_default: str = "blend2_global",
) -> tuple[np.ndarray, dict[str, str]]:
    """Select among candidate blend variants month-by-month using prior outer months only.

    Month 2021-03 defaults to ``march_default``; each subsequent month k picks the
    candidate with the highest Equal-17 OOS R^2 across prior months OUTER_MONTHS[:k].
    """
    months_col = _validate_outer_months(df["month"])
    pred = np.full(len(df), np.nan, dtype=np.float64)
    chosen: dict[str, str] = {}

    for idx, mo in enumerate(OUTER_MONTHS):
        va = months_col == mo
        if not va.any():
            continue
        if idx == 0:
            pick = march_default
        else:
            pr = np.isin(months_col, OUTER_MONTHS[:idx])
            df_pr = df.loc[pr]
            best_name = march_default
            best_r2 = -np.inf
            for name, p_arr in candidate_preds.items():
                r2 = evaluate_predictions(df_pr, p_arr[pr])["equal_17"]["oos_r2"]
                if r2 > best_r2:
                    best_r2 = r2
                    best_name = name
            pick = best_name
        pred[va] = candidate_preds[pick][va]
        chosen[mo] = pick

    if not np.all(np.isfinite(pred)):
        raise RuntimeError("Causal variant selector left non-finite predictions")
    return pred, chosen


def fit_july_freeze_weights(
    df: pd.DataFrame,
    component_cols: Sequence[str],
    *,
    regime_aware: bool = False,
    l2_to_prior: float = 0.0,
) -> dict:
    """Fit final frozen simplex weights on full Mar-Jun 2021 OOF (exact global Eq-17 objective)."""
    _validate_outer_months(df["month"])
    P = df[list(component_cols)].to_numpy(dtype=np.float64)
    y = df["y_true"].to_numpy(dtype=np.float64)
    b = df["y_base"].to_numpy(dtype=np.float64)
    assets = df["asset"].to_numpy()
    regimes = df["regime"].to_numpy() if "regime" in df.columns else assign_intraday_regime(df["timestamp"])
    rw = equal17_row_weights(y, b, assets)
    wg = fit_simplex_weights(P, y, rw)
    if not regime_aware:
        return {"global": [round(float(v), 4) for v in wg]}
    out = {"global": [round(float(v), 4) for v in wg]}
    for reg in REGIMES:
        m = regimes == reg
        wr = fit_simplex_weights(P[m], y[m], rw[m], prior=wg, l2_to_prior=l2_to_prior)
        out[reg] = [round(float(v), 4) for v in wr]
    return out


def hindsight_regime_ceiling(df: pd.DataFrame, component_cols: Sequence[str]) -> tuple[np.ndarray, dict]:
    """In-sample oracle ceiling (diagnostic ONLY; never reported as an OOS model)."""
    _validate_outer_months(df["month"])
    P = df[list(component_cols)].to_numpy(dtype=np.float64)
    y = df["y_true"].to_numpy(dtype=np.float64)
    b = df["y_base"].to_numpy(dtype=np.float64)
    assets = df["asset"].to_numpy()
    regimes = df["regime"].to_numpy() if "regime" in df.columns else assign_intraday_regime(df["timestamp"])
    rw = equal17_row_weights(y, b, assets)
    pred = np.full(len(df), np.nan, dtype=np.float64)
    weights = {}
    for reg in REGIMES:
        m = regimes == reg
        wr = fit_simplex_weights(P[m], y[m], rw[m])
        pred[m] = P[m] @ wr
        weights[reg] = [round(float(v), 4) for v in wr]
    return pred, weights


def pairwise_dm_summary(df: pd.DataFrame, pred_a: np.ndarray, pred_b: np.ndarray, lags: int = 5) -> dict:
    """Newey-West daily DM stats (positive t => pred_a beats pred_b) + asset/month wins.

    The Eq-17 daily series sums exact Eq-17 normalized-MSE contributions
    ``w_i * ((y_i - pred_b_i)^2 - (y_i - pred_a_i)^2)`` per trading day and scales
    by ``n_days``, so ``mean(day_eq17) == Eq17_R2(pred_a) - Eq17_R2(pred_b)`` exactly.
    """
    y = df["y_true"].to_numpy(dtype=np.float64)
    b = df["y_base"].to_numpy(dtype=np.float64)
    assets = df["asset"].to_numpy()
    dates = df["date"].to_numpy()
    months = df["month"].to_numpy()

    w_eq = equal17_row_weights(y, b, assets)
    d_sq = (y - pred_b) ** 2 - (y - pred_a) ** 2
    d_eq_contrib = w_eq * d_sq

    tmp = pd.DataFrame({"date": dates, "d_sq": d_sq, "d_eq": d_eq_contrib})
    day_eq_sum = tmp.groupby("date")["d_eq"].sum().to_numpy()
    n_days = len(day_eq_sum)
    day_eq17 = day_eq_sum * n_days
    day_pool = tmp.groupby("date")["d_sq"].sum().to_numpy() * (n_days / len(df))

    asset_wins = sum(
        1 for a in np.unique(assets)
        if float(np.mean((y[assets == a] - pred_a[assets == a]) ** 2))
        < float(np.mean((y[assets == a] - pred_b[assets == a]) ** 2))
    )
    month_wins = 0
    for mo in OUTER_MONTHS:
        mm = months == mo
        if not mm.any():
            continue
        r_a = np.mean([
            1.0 - float(np.mean((y[mm & (assets == a)] - pred_a[mm & (assets == a)]) ** 2))
            / float(np.mean((y[mm & (assets == a)] - b[mm & (assets == a)]) ** 2))
            for a in np.unique(assets[mm])
        ])
        r_b = np.mean([
            1.0 - float(np.mean((y[mm & (assets == a)] - pred_b[mm & (assets == a)]) ** 2))
            / float(np.mean((y[mm & (assets == a)] - b[mm & (assets == a)]) ** 2))
            for a in np.unique(assets[mm])
        ])
        if r_a > r_b:
            month_wins += 1

    return {
        "n_days": int(n_days),
        "delta_eq17_r2": float(np.mean(day_eq17)),
        "eq17_dm_t": round(nw_dm_t(day_eq17, lags=lags), 2),
        "pool_dm_t": round(nw_dm_t(day_pool, lags=lags), 2),
        "asset_wins": int(asset_wins),
        "month_wins": int(month_wins),
    }


def resolve_oof_parquet(base_dir: Path, candidates: Sequence[str]) -> Path:
    """Resolve either flat GitHub Release parquet names or nested archive paths."""
    for rel in candidates:
        p = base_dir / rel
        if p.exists():
            return p
    tried = [str(base_dir / rel) for rel in candidates]
    raise FileNotFoundError(f"None of the expected OOF parquets exist: {tried}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lasso-dir", type=Path, required=True, help="Directory with linear-v0 Lasso OOF parquets")
    parser.add_argument("--wave3-dir", type=Path, required=True, help="Directory with models-v1 Wave 3 OOF parquets")
    parser.add_argument("--wave4-dir", type=Path, required=True, help="Directory with models-v2 Wave 4 OOF parquets")
    parser.add_argument("--output-dir", type=Path, default=Path("tuning/results"))
    parser.add_argument("--save-oof-dir", type=Path, default=None)
    parser.add_argument(
        "--save-variants",
        nargs="+",
        default=["equal_avg_3", "blend2_regime", "blend3_regime", "causal_selector"],
        help="Variant names to write as parquet files when --save-oof-dir is set (or 'all')",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_oof_dir is not None:
        args.save_oof_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows: list[dict] = []

    for h in (5, 15, 30):
        dl_path = resolve_oof_parquet(args.lasso_dir, [f"lasso_v4_h{h}_val_mar_jun.parquet"])
        dw3_path = resolve_oof_parquet(
            args.wave3_dir,
            [f"xgb_v1_h{h}_val_mar_jun.parquet", f"h{h}/xgb_w3_h{h}_oof.parquet"],
        )
        dw4_path = resolve_oof_parquet(
            args.wave4_dir,
            [f"xgb_v2_h{h}_val_mar_jun.parquet", f"h{h}/xgb_w4_h{h}_oof.parquet"],
        )
        dl = read_parquet_robust(dl_path)
        dw3 = read_parquet_robust(dw3_path)
        dw4 = read_parquet_robust(dw4_path)

        m = (
            dl[["timestamp", "asset", "month", "y_true", "y_base", "y_pred"]]
            .rename(columns={"y_pred": "lasso"})
            .merge(dw3[["timestamp", "asset", "y_pred"]].rename(columns={"y_pred": "w3"}), on=["timestamp", "asset"])
            .merge(dw4[["timestamp", "asset", "y_pred"]].rename(columns={"y_pred": "w4"}), on=["timestamp", "asset"])
        )
        assert len(m) == len(dl), f"Row mismatch at H={h}"
        _validate_outer_months(m["month"])

        ts_idx = pd.DatetimeIndex(m["timestamp"])
        ts_ny = ts_idx.tz_localize("America/New_York") if ts_idx.tz is None else ts_idx.tz_convert("America/New_York")
        m["date"] = ts_ny.date
        m["regime"] = assign_intraday_regime(m["timestamp"])

        variants = [
            ("equal_avg_3", ["w4", "w3", "lasso"], False, False, [1.0, 1.0, 1.0]),
            ("equal_avg_2", ["w4", "lasso"], False, False, [1.0, 1.0]),
            ("blend2_global", ["w4", "lasso"], False, False, None),
            ("blend2_regime", ["w4", "lasso"], True, False, None),
            ("blend3_global", ["w4", "w3", "lasso"], False, False, None),
            ("blend3_regime", ["w4", "w3", "lasso"], True, False, None),
            ("blend3_affine", ["w4", "w3", "lasso"], False, True, None),
        ]

        no_coin_mask = ~((m["asset"] == "COIN") & (m["month"] == "2021-04"))
        apr_jun_mask = m["month"] != "2021-03"
        m_nc = m.loc[no_coin_mask]
        m_aj = m.loc[apr_jun_mask]

        summary: dict = {
            "horizon": h,
            "n_rows": int(len(m)),
            "lockbox_touched": False,
            "variants": {},
        }

        preds_map: dict[str, np.ndarray] = {
            "lasso": m["lasso"].to_numpy(dtype=np.float64),
            "w3": m["w3"].to_numpy(dtype=np.float64),
            "w4": m["w4"].to_numpy(dtype=np.float64),
        }

        for name, cols, reg_aware, aff, fixed_w in variants:
            pred, w_hist = causal_nested_blend(
                m, cols, regime_aware=reg_aware, affine=aff, fixed_weights=fixed_w, l2_to_prior=0.0
            )
            preds_map[name] = pred
            july_w = (
                {"global": [round(1.0 / len(cols), 4)] * len(cols)}
                if fixed_w is not None
                else (None if aff else fit_july_freeze_weights(m, cols, regime_aware=reg_aware, l2_to_prior=0.0))
            )
            summary["variants"][name] = {
                "components": cols,
                "regime_aware": reg_aware,
                "affine": aff,
                "fixed_weights": fixed_w is not None,
                "weights_by_month": w_hist,
                "july_freeze_weights": july_w,
            }

        # Month-by-month causal selector over the 4 learned simplex variants (March -> blend2_global)
        learned_candidates = {
            k: preds_map[k] for k in ("blend2_global", "blend2_regime", "blend3_global", "blend3_regime")
        }
        sel_pred, sel_hist = causal_variant_selector(m, learned_candidates, march_default="blend2_global")
        preds_map["causal_selector"] = sel_pred
        used_variants = list(sel_hist.values())
        sel_components = [
            c
            for c in ("w4", "w3", "lasso")
            if any(c in summary["variants"][v]["components"] for v in used_variants)
        ]
        sel_components_by_month = {
            mo: list(summary["variants"][v]["components"]) for mo, v in sel_hist.items()
        }
        sel_regime_by_month = {
            mo: bool(summary["variants"][v]["regime_aware"]) for mo, v in sel_hist.items()
        }
        summary["variants"]["causal_selector"] = {
            "components": sel_components,
            "components_by_month": sel_components_by_month,
            "regime_aware": any(sel_regime_by_month.values()),
            "regime_aware_by_month": sel_regime_by_month,
            "affine": False,
            "fixed_weights": False,
            "chosen_variant_by_month": sel_hist,
            "july_freeze_weights": None,
        }

        # Diagnostic in-sample hindsight ceiling (NOT an OOS variant)
        ceil_pred, ceil_w = hindsight_regime_ceiling(m, ["w4", "w3", "lasso"])
        summary["diagnostic_hindsight_regime_ceiling"] = {
            "in_sample_only": True,
            "weights": ceil_w,
            "metrics_mar_jun": evaluate_predictions(m, ceil_pred),
        }

        ordered_names = [v[0] for v in variants] + ["causal_selector"]
        for name in ordered_names:
            pred = preds_map[name]
            met_full = evaluate_predictions(m, pred)
            met_nc = evaluate_predictions(m_nc, pred[no_coin_mask.to_numpy()])
            met_aj = evaluate_predictions(m_aj, pred[apr_jun_mask.to_numpy()])

            dm_vs_w4 = pairwise_dm_summary(m, pred, preds_map["w4"])
            dm_vs_lasso = pairwise_dm_summary(m, pred, preds_map["lasso"])
            dm_vs_b2 = pairwise_dm_summary(m, pred, preds_map["blend2_global"]) if name != "blend2_global" else None
            dm_vs_w4_aj = pairwise_dm_summary(m_aj, pred[apr_jun_mask.to_numpy()], preds_map["w4"][apr_jun_mask.to_numpy()])
            dm_vs_b2_aj = (
                pairwise_dm_summary(
                    m_aj, pred[apr_jun_mask.to_numpy()], preds_map["blend2_global"][apr_jun_mask.to_numpy()]
                )
                if name != "blend2_global"
                else None
            )

            summary["variants"][name].update({
                "metrics_mar_jun": met_full,
                "metrics_no_apr_coin": met_nc,
                "metrics_apr_jun_learned": met_aj,
                "dm_vs_wave4": dm_vs_w4,
                "dm_vs_lasso": dm_vs_lasso,
                "dm_vs_blend2_global": dm_vs_b2,
                "dm_apr_jun_vs_wave4": dm_vs_w4_aj,
                "dm_apr_jun_vs_blend2_global": dm_vs_b2_aj,
            })

            comparison_rows.append({
                "horizon": h,
                "variant": name,
                "n_rows": int(len(m)),
                "eq17_r2": met_full["equal_17"]["oos_r2"],
                "eq17_rmse": met_full["equal_17"]["rmse"],
                "eq17_mae": met_full["equal_17"]["mae"],
                "pool_r2": met_full["all_17"]["oos_r2"],
                "pool_rmse": met_full["all_17"]["rmse"],
                "qlike_median": met_full["all_17"]["qlike_median"],
                "spearman": met_full["all_17"]["spearman"],
                "mz_slope": met_full["all_17"]["mz_slope"],
                "no_apr_coin_eq17_r2": met_nc["equal_17"]["oos_r2"],
                "apr_jun_eq17_r2": met_aj["equal_17"]["oos_r2"],
                "dm_vs_w4_eq17_t": dm_vs_w4["eq17_dm_t"],
                "dm_vs_w4_pool_t": dm_vs_w4["pool_dm_t"],
                "dm_vs_lasso_eq17_t": dm_vs_lasso["eq17_dm_t"],
                "dm_vs_lasso_pool_t": dm_vs_lasso["pool_dm_t"],
                "wins_vs_w4": dm_vs_w4["asset_wins"],
                "wins_vs_lasso": dm_vs_lasso["asset_wins"],
            })

            if args.save_oof_dir is not None and ("all" in args.save_variants or name in args.save_variants):
                import pyarrow as pa
                import pyarrow.parquet as pq
                out_df = m[["timestamp", "asset", "month", "date", "y_true", "y_base"]].copy()
                out_df["y_pred"] = pred
                pq.write_table(
                    pa.Table.from_pandas(out_df, preserve_index=False),
                    args.save_oof_dir / f"{name}_h{h}_val_mar_jun.parquet",
                    compression="snappy",
                )

        (args.output_dir / f"blend_summary_h{h}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote blend_summary_h{h}.json", flush=True)

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(args.output_dir / "blend_comparison_mar_jun.csv", index=False)
    print(
        comp_df[
            ["horizon", "variant", "eq17_r2", "pool_r2", "qlike_median", "spearman", "apr_jun_eq17_r2", "dm_vs_w4_eq17_t", "dm_vs_lasso_eq17_t"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
