"""Score the frozen models on July 2021 for Section 9, or on March-June as the dry run.

Models, always on identical rows:
- Historical-vol baseline (``y_base``);
- Lasso, pipeline (iii) on the 109-column basis: ``linear-v0`` (March-June), ``linear-v1`` (July);
- Wave 3 and Wave 4 XGBoost: ``models-v1`` / ``models-v2`` (March-June), ``models-final`` (July);
- Equal-Weight Blend-3 = (Wave 4 + Wave 3 + Lasso) / 3, the single rule fixed after the March-June
  ablation (``equal_avg_3``; ``july_freeze_weights`` in tuning/results/blend_summary_h{H}.json).

Three modes, from the repository root:

    python -m tuning.july_eval prereg --forecasts DIR [DIR ...]
        Pins, before July is opened, the noise scale each model's top-decile probability uses: the
        pooled RMSE of its published March-June forecasts. Writes tuning/results/july_eval_prereg.json.

    python -m tuning.july_eval dryrun --forecasts DIR [DIR ...] --dataset PATH [--months M ...]
        Scores the published March-June forecasts with this code. On all four months it checks the
        result against the committed numbers: Blend-3 in tuning/results/blend_comparison_mar_jun.csv
        and the baseline classifier in baseline/results/classification.csv (Table 4.2).

    python -m tuning.july_eval july --final-pass --dataset PATH
        Scores build/linear-v1/ and build/models-final/ on July, once. Before July is read it refuses on
        uncommitted changes, a pre-registration other than the pinned one (PREREG_SHA256), a dataset
        other than the dataset-v4 release file, missing/tampered July forecasts, earlier July results,
        or its marker here or on any branch of origin; then it claims tuning/results/JULY_EVAL_SCORED_ONCE.txt.

Outputs: tuning/results/final_eval_<label>_{regression,dm,classification,calibration,per_asset,regime,vol_regime}.csv.
Regression metrics and the Diebold-Mariano tests are the team's (tuning.metrics, tuning.blend).
Classification follows Sections 4.2 and 5.3: the label is RV at or above the asset's 90th percentile
on the training months; the baseline scores backward RV / threshold; a model's probability is
P(y >= log threshold) under a Gaussian error with the pinned scale, flagged at p >= 0.5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from intraday_vol.api import read_parquet_robust
from intraday_vol.evaluation.metrics import calibration_table as compute_calibration_table
from intraday_vol.evaluation.metrics import pr_auc
from intraday_vol.modeling.support import fit_decile_thresholds
from intraday_vol.validation.walk_forward import monthly_walk_forward_splits
from tuning import splits as S
from tuning.blend import assign_intraday_regime, equal17_row_weights, nw_dm_t
from tuning.final_pass import (
    REPO,
    ProtocolError,
    append_marker,
    claim_marker,
    file_identity,
    git,
    now,
    preflight,
    rel_path,
    require,
    require_canonical_dataset,
    sha256_file,
    source_state,
    verify_sha256sums_if_present,
)
from tuning.metrics import TARGET_EPS, compute_metrics_slice, evaluate_all_and_liquid, turbulent_day_residuals

RESULTS = REPO / "tuning/results"
PREREG = RESULTS / "july_eval_prereg.json"
# The committed pre-registration, pinned before July: a changed scale or weight fails the July run
# unless this line changes too, in a visible commit.
PREREG_SHA256 = "9f431903bd7a8211695153922b5509329058725745b3f72f86c7532c620a22b9"
EVAL_MARKER = RESULTS / "JULY_EVAL_SCORED_ONCE.txt"
TABLES = ("regression", "dm", "classification", "calibration", "per_asset", "regime", "vol_regime")
MAR_JUN = ("2021-03", "2021-04", "2021-05", "2021-06")
JULY = ("2021-07",)
MODELS = ("baseline", "lasso", "w3", "w4", "blend3")
NAMES = {
    "baseline": "Historical baseline",
    "lasso": "Lasso (linear-v0/v1)",
    "w3": "Wave 3 XGBoost (models-v1)",
    "w4": "Wave 4 XGBoost (models-v2)",
    "blend3": "Equal-Weight Blend-3",
}
FILES = {
    "mar_jun": {"lasso": "lasso_v4_h{H}_val_mar_jun.parquet",
                "w3": "xgb_v1_h{H}_val_mar_jun.parquet",
                "w4": "xgb_v2_h{H}_val_mar_jun.parquet"},
    "july": {"lasso": "lasso_v4_h{H}_july.parquet",
             "w3": "xgb_v1_h{H}_july.parquet",
             "w4": "xgb_v2_h{H}_july.parquet"},
}
JULY_DIRS = (REPO / "build/linear-v1", REPO / "build/models-final")
DM_PAIRS = (
    ("blend3", "lasso"), ("blend3", "w4"), ("blend3", "w3"),
    ("w4", "lasso"), ("w3", "lasso"), ("w4", "w3"),
    ("lasso", "baseline"), ("w3", "baseline"), ("w4", "baseline"), ("blend3", "baseline"),
)


# --------------------------------------------------------------------------
# forecasts
# --------------------------------------------------------------------------
def find(dirs, name: str) -> Path:
    for d in dirs:
        if (Path(d) / name).exists():
            return Path(d) / name
    raise ProtocolError(f"{name} is in none of {[str(d) for d in dirs]}")


def resolve_forecast_files(dirs, kind: str) -> dict[str, Path]:
    """Locate every component forecast file across all horizons without reading forecast rows."""
    paths: dict[str, Path] = {}
    for H in S.HORIZONS:
        for name in FILES[kind].values():
            p = find(dirs, name.format(H=H))
            paths[p.name] = p
    return paths


def _read(path: Path, months) -> pd.DataFrame:
    f = read_parquet_robust(path, columns=["timestamp", "asset", "month", "date", "y_true", "y_base", "y_pred"])
    f["month"] = f["month"].astype(str)
    f["asset"] = f["asset"].astype(str)
    f = f[f["month"].isin(months)].copy()
    f["timestamp"] = pd.DatetimeIndex(f["timestamp"]).tz_convert("America/New_York").as_unit("ns")
    return f.sort_values(["timestamp", "asset"], kind="stable").reset_index(drop=True)


def load_forecasts(dirs, kind: str, H: int, months, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """The three components on identical rows, plus the baseline and Blend-3."""
    if weights is None:
        w = {"w4": 1.0 / 3.0, "w3": 1.0 / 3.0, "lasso": 1.0 / 3.0}
    else:
        require(set(weights) == {"w4", "w3", "lasso"}, f"unexpected blend weights keys: {sorted(weights)}")
        w = {k: float(weights[k]) for k in ("w4", "w3", "lasso")}
        require(all(np.isclose(w[k], 1.0 / 3.0, rtol=1e-9, atol=1e-12) for k in ("w4", "w3", "lasso")),
                f"blend weights must be equal 1/3 each, got {w}")
    parts = {m: _read(find(dirs, name.format(H=H)), months) for m, name in FILES[kind].items()}
    for m, f in parts.items():
        for c in ("y_true", "y_base", "y_pred"):
            bad = int((~np.isfinite(f[c].to_numpy(np.float64))).sum())
            require(bad == 0, f"H={H}: {m} has {bad} non-finite {c} values")
    ref = parts["w4"]
    require(set(ref["month"]) == set(months), f"H={H}: forecasts cover {sorted(set(ref['month']))}, not {list(months)}")
    for m, f in parts.items():
        same = (len(f) == len(ref) and (f["timestamp"].to_numpy() == ref["timestamp"].to_numpy()).all()
                and (f["asset"].to_numpy() == ref["asset"].to_numpy()).all())
        require(same, f"H={H}: {m} forecasts are not on the same rows as Wave 4's")
        for c in ("y_true", "y_base"):
            gap = float(np.abs(f[c].to_numpy(np.float64) - ref[c].to_numpy(np.float64)).max())
            require(gap < 1e-5, f"H={H}: {m} {c} differs from Wave 4's by {gap:.2e}")
    d = ref[["timestamp", "asset", "month", "date"]].copy()
    d["y_true"] = ref["y_true"].to_numpy(np.float64)
    d["y_base"] = ref["y_base"].to_numpy(np.float64)
    d["baseline"] = d["y_base"]
    for m, f in parts.items():
        d[m] = f["y_pred"].to_numpy(np.float64)
    d["blend3"] = w["w4"] * d["w4"] + w["w3"] * d["w3"] + w["lasso"] * d["lasso"]
    return d


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def regression_table(d: pd.DataFrame, H: int) -> list[dict]:
    y, b, a = d["y_true"].to_numpy(), d["y_base"].to_numpy(), d["asset"].to_numpy()
    rows = []
    for m in MODELS:
        res = evaluate_all_and_liquid(y, d[m].to_numpy(), b, a)
        for sl in ("equal_17", "all_17", "liquid_15"):
            rows.append({"H": H, "model": m, "name": NAMES[m], "slice": sl, **res[sl]})
    return rows


def month_wins(d: pd.DataFrame, a: str, b: str) -> int:
    """Months in ``d`` where ``a`` has the higher Eq-17 R2 than ``b``. pairwise_dm_summary counts only
    March-June, so it would report 0 for July."""
    wins = 0
    for _, g in d.groupby("month", sort=True):
        r2 = {}
        for m in (a, b):
            e = ((g["y_true"] - g[m]) ** 2).groupby(g["asset"]).mean()
            base = ((g["y_true"] - g["y_base"]) ** 2).groupby(g["asset"]).mean()
            r2[m] = float((1.0 - e / base).mean())
        wins += int(r2[a] > r2[b])
    return wins


def dm_table(d: pd.DataFrame, H: int, lags: int = 5) -> list[dict]:
    """Newey-West daily DM tests using exact unrounded t-statistics for finite-sample Student-t p-values."""
    y = d["y_true"].to_numpy(np.float64)
    b = d["y_base"].to_numpy(np.float64)
    assets = d["asset"].to_numpy()
    dates = d["date"].to_numpy()
    w_eq = equal17_row_weights(y, b, assets)
    uniq_assets = np.unique(assets)
    n_months = int(d["month"].nunique())
    rows = []
    for a, b_mod in DM_PAIRS:
        pa, pb = d[a].to_numpy(np.float64), d[b_mod].to_numpy(np.float64)
        d_sq = (y - pb) ** 2 - (y - pa) ** 2
        tmp = pd.DataFrame({"date": dates, "d_sq": d_sq, "d_eq": w_eq * d_sq})
        day_eq_sum = tmp.groupby("date", sort=True)["d_eq"].sum().to_numpy()
        n_days = int(len(day_eq_sum))
        day_eq17 = day_eq_sum * n_days
        day_pool = tmp.groupby("date", sort=True)["d_sq"].sum().to_numpy() * (n_days / len(d))
        eq17_t = float(nw_dm_t(day_eq17, lags=lags))
        pool_t = float(nw_dm_t(day_pool, lags=lags))
        asset_wins = sum(
            1 for ticker in uniq_assets
            if float(np.mean((y[assets == ticker] - pa[assets == ticker]) ** 2))
            < float(np.mean((y[assets == ticker] - pb[assets == ticker]) ** 2))
        )
        df_t = max(n_days - 1, 1)
        rows.append({
            "H": H, "model": a, "vs": b_mod, "n_days": n_days,
            "delta_eq17_r2": float(np.mean(day_eq17)),
            "eq17_dm_t": eq17_t,
            "pool_dm_t": pool_t,
            "asset_wins": int(asset_wins),
            "month_wins": month_wins(d, a, b_mod),
            "months": n_months,
            "eq17_p_t": float(2 * stats.t.sf(abs(eq17_t), df_t)),
            "pool_p_t": float(2 * stats.t.sf(abs(pool_t), df_t)),
        })
    return rows


def per_asset_table(d: pd.DataFrame, H: int) -> list[dict]:
    rows = []
    for asset, g in d.groupby("asset", sort=True):
        y, b = g["y_true"].to_numpy(), g["y_base"].to_numpy()
        for m in MODELS:
            r = compute_metrics_slice(y, g[m].to_numpy(), b)
            rows.append({"H": H, "asset": asset, "model": m, "n": r["n"], "oos_r2": r["oos_r2"], "rmse": r["rmse"],
                         "qlike_median": r["qlike_median"], "bias": r["bias"]})
    return rows


def regime_table(d: pd.DataFrame, H: int) -> list[dict]:
    reg = assign_intraday_regime(d["timestamp"])
    rows = []
    for r in ("open_60m", "midday", "close_60m"):
        g = d[reg == r]
        if g.empty:
            continue
        y, b, a = g["y_true"].to_numpy(), g["y_base"].to_numpy(), g["asset"].to_numpy()
        for m in MODELS:
            res = evaluate_all_and_liquid(y, g[m].to_numpy(), b, a)
            rows.append({"H": H, "regime": r, "model": m, "n": res["all_17"]["n"],
                         "eq17_r2": res["equal_17"]["oos_r2"], "pool_r2": res["all_17"]["oos_r2"],
                         "pool_rmse": res["all_17"]["rmse"]})
    return rows


def vol_regime_table(d: pd.DataFrame, H: int) -> list[dict]:
    """Session-volatility tercile breakdown (calm / normal / turbulent days by Liquid-15 daily mean y_true).

    The days and ``liquid_15_resid`` are exactly ``tuning.metrics.turbulent_day_residuals``'s: the
    mean over the tercile's days of each day's mean Liquid-15 residual ``y_true - y_pred`` (every day
    weighted equally). A positive residual on turbulent days means under-prediction.
    """
    liq = S.liquid_mask(d["asset"])
    if not liq.any():
        return []
    sess = (
        pd.DataFrame({"date": d["date"].to_numpy()[liq], "y": d["y_true"].to_numpy(np.float64)[liq]})
        .groupby("date", sort=True)["y"]
        .mean()
    )
    if len(sess) < 3:
        return []
    q1, q2 = np.quantile(sess.to_numpy(np.float64), [1.0 / 3.0, 2.0 / 3.0])
    day_buckets = {
        "calm": set(sess.index[sess <= q1]),
        "normal": set(sess.index[(sess > q1) & (sess <= q2)]),
        "turbulent": set(sess.index[sess > q2]),
    }
    day_resid = {m: turbulent_day_residuals(d["y_true"].to_numpy(np.float64), d[m].to_numpy(np.float64),
                                            d["date"].to_numpy(), d["asset"].to_numpy()) for m in MODELS}
    rows = []
    dates_col = d["date"]
    for vol_reg, day_set in day_buckets.items():
        if not day_set:
            continue
        g = d[dates_col.isin(day_set)]
        y, b, a = g["y_true"].to_numpy(np.float64), g["y_base"].to_numpy(np.float64), g["asset"].to_numpy()
        for m in MODELS:
            p = g[m].to_numpy(np.float64)
            res = evaluate_all_and_liquid(y, p, b, a)
            liq_resid = day_resid[m][f"{vol_reg}_resid"]
            rows.append({
                "H": H, "vol_regime": vol_reg, "model": m,
                "n_days": len(day_set), "n": res["all_17"]["n"],
                "eq17_r2": res["equal_17"]["oos_r2"],
                "pool_r2": res["all_17"]["oos_r2"],
                "liquid_15_r2": res["liquid_15"]["oos_r2"],
                "liquid_15_rmse": res["liquid_15"]["rmse"],
                "liquid_15_resid": liq_resid,
            })
    return rows


# --------------------------------------------------------------------------
# top-decile classification
# --------------------------------------------------------------------------
def load_labels_frame(dataset: Path, last_month: str) -> pd.DataFrame:
    """The columns the labels need, from dataset-v4, cut at ``last_month`` by the tuning guard."""
    cols = ["timestamp", "asset"]
    for H in S.HORIZONS:
        cols += [f"rv_h{H}", f"target_valid_h{H}", f"rv_{H}m"]
    ds = S.enforce_lockbox_guard(read_parquet_robust(dataset, columns=cols), last_month=last_month)
    ds["asset"] = ds["asset"].astype(str)
    return ds


def label_rows(d: pd.DataFrame, ds: pd.DataFrame, H: int) -> pd.DataFrame:
    """Per scored row: label, log threshold and baseline score, thresholds fitted month by month
    on that month's training rows only (rows before it, 30-minute embargo), as in run_v4.py."""
    key = lambda f: pd.DatetimeIndex(f["timestamp"]).tz_convert("UTC").as_unit("ns").asi8  # noqa: E731
    ds_k = ds.assign(_k=key(ds))
    valid = ds[f"target_valid_h{H}"].eq(True).fillna(False).to_numpy(bool)
    out = []
    for month in sorted(set(d["month"])):
        nxt = (pd.Period(month, "M") + 1).strftime("%Y-%m")
        fold = monthly_walk_forward_splits(pd.DatetimeIndex(ds["timestamp"]), val_months=[month],
                                           test_month=nxt, embargo_minutes=S.EMBARGO_MINUTES)[0]
        thr = fit_decile_thresholds(ds[fold.train_mask & valid], "asset", f"rv_h{H}")
        g = d[d["month"] == month].assign(_k=lambda f: key(f))
        g = g.merge(ds_k[["_k", "asset", f"rv_h{H}", f"rv_{H}m"]], on=["_k", "asset"], how="left", validate="one_to_one")
        require(g[f"rv_h{H}"].notna().all(), f"H={H} {month}: scored rows missing from the dataset")
        require(g[f"rv_{H}m"].notna().all(), f"H={H} {month}: scored rows missing backward rv_{H}m")
        t = g["asset"].map(thr).to_numpy(float)
        g = g[np.isfinite(t)].copy()                               # an asset with no training rows has no label
        t = t[np.isfinite(t)]
        require(bool((t > 0.0).all()), f"H={H} {month}: non-positive decile threshold")
        g["label"] = (g[f"rv_h{H}"].to_numpy(np.float64) >= t).astype(float)
        g["log_thr"] = np.log(t + TARGET_EPS)
        g["base_score"] = g[f"rv_{H}m"].to_numpy(np.float64) / t
        out.append(g)
    return pd.concat(out, ignore_index=True)


def classification_table(lab: pd.DataFrame, H: int, sigma: dict) -> list[dict]:
    rows = []
    liquid = S.liquid_mask(lab["asset"])
    for scope, m in (("all 17", np.ones(len(lab), bool)), ("liquid 15", liquid)):
        g = lab[m]
        y = g["label"].to_numpy()
        s = g["base_score"].to_numpy()
        pos = y == 1
        bflag = s >= 1
        rows.append({"H": H, "scope": scope, "model": "baseline", "n": len(y), "base_rate": y.mean(),
                     "pr_auc": pr_auc(y, s),
                     "recall": float(bflag[pos].mean()) if pos.any() else float("nan"),
                     "precision": float(y[bflag].mean()) if bflag.any() else 0.0,
                     "flag_rate": bflag.mean(), "brier": np.nan, "sigma": np.nan})
        for model in MODELS[1:]:
            sd = float(sigma[str(H)][model])
            p = stats.norm.sf((g["log_thr"].to_numpy() - g[model].to_numpy()) / sd)
            flag = p >= 0.5
            rows.append({"H": H, "scope": scope, "model": model, "n": len(y), "base_rate": y.mean(),
                         "pr_auc": pr_auc(y, p),
                         "recall": float(flag[pos].mean()) if pos.any() else float("nan"),
                         "precision": float(y[flag].mean()) if flag.any() else 0.0, "flag_rate": flag.mean(),
                         "brier": float(np.mean((p - y) ** 2)), "sigma": sd})
    return rows


def calibration_rows(lab: pd.DataFrame, H: int, sigma: dict, n_bins: int = 10) -> list[dict]:
    """10-bin reliability table for each probabilistic model (all 17 and liquid 15)."""
    rows = []
    liquid = S.liquid_mask(lab["asset"])
    for scope, m in (("all 17", np.ones(len(lab), bool)), ("liquid 15", liquid)):
        g = lab[m]
        y = g["label"].to_numpy()
        for model in MODELS[1:]:
            sd = float(sigma[str(H)][model])
            p = stats.norm.sf((g["log_thr"].to_numpy() - g[model].to_numpy()) / sd)
            cal = compute_calibration_table(y, p, n_bins=n_bins)
            for rec in cal.to_dict(orient="records"):
                rows.append({"H": H, "scope": scope, "model": model, **rec})
    return rows


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------
def score(
    dirs,
    kind: str,
    months,
    dataset: Path,
    sigma: dict,
    *,
    weights: dict[str, float] | None = None,
    ds_meta: dict | None = None,
) -> dict[str, pd.DataFrame]:
    ds = load_labels_frame(dataset, max(months))
    if ds_meta is not None:
        ds_meta.update({
            "rows_by_month": {str(k): int(v) for k, v in ds["month"].value_counts().sort_index().items()},
            "assets": int(ds["asset"].nunique()),
        })
    tables = {k: [] for k in TABLES}
    for H in S.HORIZONS:
        d = load_forecasts(dirs, kind, H, months, weights=weights)
        tables["regression"] += regression_table(d, H)
        tables["dm"] += dm_table(d, H)
        tables["per_asset"] += per_asset_table(d, H)
        tables["regime"] += regime_table(d, H)
        tables["vol_regime"] += vol_regime_table(d, H)
        lab = label_rows(d, ds, H)
        tables["classification"] += classification_table(lab, H, sigma)
        tables["calibration"] += calibration_rows(lab, H, sigma)
    return {k: pd.DataFrame(v) for k, v in tables.items()}


def output_paths(label: str) -> list[Path]:
    return [RESULTS / f"final_eval_{label}_{k}.csv" for k in TABLES] + [RESULTS / f"final_eval_{label}_source.json"]


def write_tables(tables: dict[str, pd.DataFrame], label: str) -> None:
    for k, t in tables.items():
        t.to_csv(RESULTS / f"final_eval_{label}_{k}.csv", index=False)


def provenance(dirs, kind: str, dataset: Path, source: dict, ds: dict | None = None) -> dict:
    """What a scoring run read: the commit, the pre-registration, the dataset and every forecast file."""
    inputs = {}
    for H in S.HORIZONS:
        for name in FILES[kind].values():
            p = find(dirs, name.format(H=H))
            inputs[p.name] = sha256_file(p)
    return {"script": "tuning/july_eval.py", **source,
            "prereg": {"file": rel_path(PREREG), "sha256": sha256_file(PREREG)},
            "dataset": ds if ds is not None else file_identity(dataset), "forecasts_sha256": inputs}


def summary(tables: dict[str, pd.DataFrame]) -> str:
    r = tables["regression"]
    eq = r[r["slice"] == "equal_17"].pivot(index="model", columns="H", values="oos_r2").reindex(list(MODELS))
    pool = r[r["slice"] == "all_17"].pivot(index="model", columns="H", values="oos_r2").reindex(list(MODELS))
    c = tables["classification"]
    pr = c[c["scope"] == "all 17"].pivot(index="model", columns="H", values="pr_auc").reindex(list(MODELS))
    return ("Equal-17 OOS R2\n" + eq.round(4).to_string() + "\n\nAll-17 pooled OOS R2\n" + pool.round(4).to_string()
            + "\n\nTop-decile PR-AUC (all 17)\n" + pr.round(3).to_string())


def prereg(dirs) -> int:
    """Pin each model's classification noise scale from its published March-June forecasts."""
    sigma, files = {}, {}
    for H in S.HORIZONS:
        d = load_forecasts(dirs, "mar_jun", H, MAR_JUN)
        y = d["y_true"].to_numpy()
        sigma[str(H)] = {m: float(np.sqrt(np.mean((y - d[m].to_numpy()) ** 2))) for m in MODELS[1:]}
        for name in FILES["mar_jun"].values():
            p = find(dirs, name.format(H=H))
            files[p.name] = sha256_file(p)
    out = {
        "purpose": "Settings of the Section 9 July evaluation, fixed before July 2021 is opened.",
        "blend_rule": "equal_avg_3",
        "blend_weights": {"w4": 1 / 3, "w3": 1 / 3, "lasso": 1 / 3},
        "models": {m: NAMES[m] for m in MODELS},
        "dm_pairs": [list(p) for p in DM_PAIRS],
        "classification": {
            "label": "rv_h{H} >= the asset's 90th percentile on the training months (target-valid rows, "
                     "30-minute embargo), as in Sections 4.2 and 5.3",
            "baseline_score": "rv_{H}m / threshold, flagged at >= 1",
            "model_probability": "P(y >= log(threshold + 1e-5)) under N(forecast, sigma^2), flagged at p >= 0.5",
            "sigma_rule": "pooled RMSE of the model's published March-June forecasts, all 17 assets",
            "sigma": sigma,
        },
        "source_forecasts_sha256": files,
    }
    PREREG.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(sigma, indent=1))
    return 0


def check_against_committed(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """On March-June, this code must reproduce the committed Blend-3 and baseline-classifier numbers."""
    ref = pd.read_csv(RESULTS / "blend_comparison_mar_jun.csv")
    ref = ref[ref["variant"] == "equal_avg_3"].set_index("horizon")
    base = pd.read_csv(REPO / "baseline/results/classification.csv").set_index("H")
    r, dm, c = tables["regression"], tables["dm"], tables["classification"]
    rows = []

    def add(what, H, ours, theirs, tol):
        rows.append({"check": what, "H": H, "ours": ours, "committed": theirs,
                     "ok": bool(abs(ours - theirs) <= tol)})

    for H in S.HORIZONS:
        b3 = r[(r.H == H) & (r.model == "blend3")].set_index("slice")
        add("Blend-3 Eq-17 R2", H, b3.loc["equal_17", "oos_r2"], ref.loc[H, "eq17_r2"], 1e-6)
        add("Blend-3 pooled R2", H, b3.loc["all_17", "oos_r2"], ref.loc[H, "pool_r2"], 1e-6)
        add("Blend-3 Eq-17 RMSE", H, b3.loc["equal_17", "rmse"], ref.loc[H, "eq17_rmse"], 1e-6)
        row = dm[(dm.H == H) & (dm.model == "blend3") & (dm.vs == "lasso")].iloc[0]
        add("Blend-3 vs Lasso Eq-17 DM t", H, round(float(row["eq17_dm_t"]), 2), ref.loc[H, "dm_vs_lasso_eq17_t"], 1e-9)
        row = dm[(dm.H == H) & (dm.model == "blend3") & (dm.vs == "w4")].iloc[0]
        add("Blend-3 vs Wave 4 Eq-17 DM t", H, round(float(row["eq17_dm_t"]), 2), ref.loc[H, "dm_vs_w4_eq17_t"], 1e-9)
        cb = c[(c.H == H) & (c.model == "baseline") & (c.scope == "all 17")].iloc[0]
        add("baseline classification n", H, cb["n"], base.loc[H, "n"], 0)
        for ours, theirs in (("pr_auc", "PR_AUC"), ("recall", "recall"), ("precision", "precision")):
            add(f"baseline classification {ours}", H, cb[ours], base.loc[H, theirs], 1e-9)
    return pd.DataFrame(rows)


def dryrun(dirs, dataset: Path, months) -> int:
    require(set(months) <= set(MAR_JUN), f"the dry run scores March-June months only, not {months}")
    require(PREREG.exists(), f"{PREREG.relative_to(REPO)} is missing: run the prereg mode first")
    source = source_state()
    pre = json.loads(PREREG.read_text())
    ds_ident = file_identity(dataset)
    coverage: dict = {}
    tables = score(dirs, "mar_jun", sorted(months), dataset, pre["classification"]["sigma"],
                   weights=pre["blend_weights"], ds_meta=coverage)
    label = "dryrun_mar_jun" if tuple(sorted(months)) == MAR_JUN else "dryrun_" + "_".join(m.replace("-", "") for m in sorted(months))
    write_tables(tables, label)
    (RESULTS / f"final_eval_{label}_source.json").write_text(
        json.dumps(provenance(dirs, "mar_jun", dataset, source, {**ds_ident, **coverage}), indent=1) + "\n")
    print(summary(tables))
    if tuple(sorted(months)) == MAR_JUN:
        checks = check_against_committed(tables)
        checks.to_csv(RESULTS / f"final_eval_{label}_checks.csv", index=False)
        print("\n" + checks.to_string(index=False))
        if not checks["ok"].all():
            print("dry run FAILED: this code does not reproduce the committed March-June numbers")
            return 1
        print("dry run passed: the committed March-June numbers are reproduced")
    return 0


def july(final_pass: bool, dataset: Path) -> int:
    """Score July once. Before July is read: committed code, the pinned pre-registration, the pinned
    dataset, present/verified July forecasts, no marker here or on any branch, no earlier July results;
    then the marker is claimed."""
    if not final_pass:
        sys.exit("Refusing to score July without --final-pass (tuning/july_eval.py docstring).")
    source = source_state()
    preflight(source, EVAL_MARKER, output_paths("july"), release=None)
    require(git("ls-files", "--error-unmatch", rel_path(PREREG)).returncode == 0,
            f"{rel_path(PREREG)} must be committed before July is scored")
    pre_sha = sha256_file(PREREG)
    require(pre_sha == PREREG_SHA256, f"{PREREG.name} is not the pinned pre-registration (sha256 {pre_sha})")
    pre = json.loads(PREREG.read_text())
    ds_ident = require_canonical_dataset(dataset)
    forecast_files = resolve_forecast_files(JULY_DIRS, "july")
    verify_sha256sums_if_present(forecast_files.values())
    claim_marker(EVAL_MARKER, f"STARTED {now()}: July 2021 scoring (tuning/july_eval.py), commit {source['commit']}, "
                              f"pre-registration sha256 {pre_sha}. Without a COMPLETED line below, the scoring "
                              "stopped after July may have been read: do not rerun it without a team decision.\n")
    try:
        coverage: dict = {}
        tables = score(JULY_DIRS, "july", JULY, dataset, pre["classification"]["sigma"],
                       weights=pre["blend_weights"], ds_meta=coverage)
        write_tables(tables, "july")
        (RESULTS / "final_eval_july_source.json").write_text(
            json.dumps(provenance(JULY_DIRS, "july", dataset, source, {**ds_ident, **coverage}), indent=1) + "\n")
    except BaseException as exc:                                     # incl. Ctrl-C: the marker records it
        append_marker(EVAL_MARKER, f"FAILED {now()}: {type(exc).__name__}: {exc}. Do not rerun without a team decision.")
        raise
    append_marker(EVAL_MARKER, f"COMPLETED {now()}: tuning/results/final_eval_july_*.csv written.")
    print(summary(tables))
    print("July scored. Commit tuning/results/JULY_EVAL_SCORED_ONCE.txt and final_eval_july_* for Section 9 at once.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("prereg", "dryrun", "july"))
    ap.add_argument("--final-pass", action="store_true", help="required to score July")
    ap.add_argument("--forecasts", type=Path, nargs="+", help="folders with the published March-June forecasts")
    ap.add_argument("--dataset", type=Path, help="dataset-v4 parquet (labels for the classification)")
    ap.add_argument("--months", nargs="+", default=list(MAR_JUN), help="dry run: months to score")
    args = ap.parse_args(argv)
    try:
        if args.mode == "prereg":
            require(bool(args.forecasts), "--forecasts is required")
            return prereg(args.forecasts)
        require(args.dataset is not None and args.dataset.exists(), "--dataset must point to the dataset-v4 parquet")
        if args.mode == "dryrun":
            require(bool(args.forecasts), "--forecasts is required")
            return dryrun(args.forecasts, args.dataset, args.months)
        return july(args.final_pass, args.dataset)
    except ProtocolError as exc:
        sys.exit(f"Stopped by a protocol check: {exc}")


if __name__ == "__main__":
    sys.exit(main())
