"""Feature diagnostics after a regression run.

This is the glue between a model and the two diagnostic modules:
- ``intraday_vol.evaluation.ablation``: is each feature group signal or noise?
- ``intraday_vol.evaluation.signal_decay``: where (asset / horizon / time of day) and for how long
  is each feature predictive, and how does the model's accuracy vary by
  slice?

Plug in any model through ``fit_fn(X_train, y_train) -> predict``. Ridge,
lasso and XGBoost all fit that shape. ``ridge_fit`` below is the example.

Features, targets, folds and metrics all come from the ``intraday_vol``
package:
- features: ``intraday_vol.features.intraday`` (4.1-4.3) and
  ``intraday_vol.features.cross_asset`` (calendar + 4.4), assembled exactly
  as ``scripts/build_feature_dataset.py`` does;
- targets: ``intraday_vol.targets.forward_rv.build_targets``;
- folds: ``intraday_vol.validation.walk_forward.monthly_walk_forward_splits``
  with explicit validation months and ``test_month="2021-07"``, so July stays
  untouched (spec 6);
- slice metrics: ``intraday_vol.evaluation.metrics.metrics_by_group``.

In code::

    from intraday_vol.evaluation import diagnostics as D
    X, targets, meta, index, baseline = D.prepare(D.load_feature_frame(path), horizon=15)
    report = D.diagnose(my_fit_fn, X, targets[15], meta, index, baseline=baseline,
                        targets_for_map=targets)

Command line: ``scripts/run_feature_diagnostics.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from intraday_vol.evaluation import ablation as FA
from intraday_vol.evaluation import signal_decay as SD
from intraday_vol.targets.forward_rv import TARGET_EPS
from intraday_vol.validation.walk_forward import monthly_walk_forward_splits

FitFn = Callable[[pd.DataFrame, np.ndarray], FA.Predict]
VAL_MONTHS = ("2021-03", "2021-04", "2021-05", "2021-06")
TEST_MONTH = "2021-07"
HORIZONS = (5, 15, 30)
STALE_COLUMNS = ("Trade Stale Indicator", "Bid-Ask Stale Indicator")
TARGET_COLUMN = re.compile(r"^(rv_h|target_h|target_valid_h)\d+$")


# --------------------------------------------------------------------------
# example model: ridge with train-only standardization
# --------------------------------------------------------------------------
def ridge_fit(alpha: float = 10.0, clip: float = 10.0) -> FitFn:
    """Ridge with train-fold mean/std scaling, mean imputation and z-clipping."""
    def fit(X: pd.DataFrame, y: np.ndarray) -> FA.Predict:
        A = X.to_numpy(np.float64)
        mu, sd = np.nanmean(A, 0), np.nanstd(A, 0)
        sd = np.where(sd > 0, sd, 1.0)
        mu = np.where(np.isfinite(mu), mu, 0.0)

        def transform(Z: pd.DataFrame) -> np.ndarray:
            return np.clip(np.nan_to_num((Z.to_numpy(np.float64) - mu) / sd), -clip, clip)

        Zt = transform(X)
        ym = float(np.mean(y))
        w = np.linalg.solve(Zt.T @ Zt + alpha * np.eye(Zt.shape[1]), Zt.T @ (y - ym))
        return lambda Z: transform(Z[X.columns]) @ w + ym
    return fit


# --------------------------------------------------------------------------
# folds
# --------------------------------------------------------------------------
def make_folds(index: pd.DatetimeIndex, val_months: Sequence[str] = VAL_MONTHS,
               test_month: str = TEST_MONTH) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """(train_mask, val_mask, label) per fold. July and later are never used."""
    folds = monthly_walk_forward_splits(index, val_months=list(val_months), test_month=test_month)
    return [(f.train_mask, f.val_mask, str(val_months[f.fold - 1])) for f in folds]


# --------------------------------------------------------------------------
# data: the intraday_vol feature set
# --------------------------------------------------------------------------
def build_feature_frame(data_dir: str | Path) -> pd.DataFrame:
    """Pooled frame (asset, calendar, intraday, cross-asset, targets), as in
    ``scripts/build_feature_dataset.py`` but without the float32 cast."""
    from intraday_vol.data.cleaning import clean_stock, discover_stocks
    from intraday_vol.features.cross_asset import build_calendar_features, build_cross_asset_features
    from intraday_vol.features.intraday import build_intraday_features
    from intraday_vol.targets.forward_rv import build_targets

    panels = {s: clean_stock(s, data_dir=data_dir) for s in discover_stocks(data_dir)}
    xasset = build_cross_asset_features(panels)
    frames = []
    for asset, panel in panels.items():
        stale = panel[list(STALE_COLUMNS)].astype("boolean")  # V4 cleaning flags, as in the build script
        out = pd.concat([build_calendar_features(panel.index), stale, build_intraday_features(panel),
                         xasset[asset], build_targets(panel, horizons=HORIZONS)], axis=1)
        out.insert(0, "asset", asset)
        frames.append(out)
    return pd.concat(frames)


def load_feature_frame(path: str | Path) -> pd.DataFrame:
    """Read the parquet written by ``scripts/build_feature_dataset.py``."""
    frame = pd.read_parquet(path)
    return frame.set_index(pd.DatetimeIndex(frame.pop("timestamp")).tz_convert(FA.TIMEZONE))


def prepare(frame: pd.DataFrame, horizon: int):
    """Split the pooled frame into model inputs.

    Returns:
        X: Every feature column as float64 (the V4 stale indicators become
            0/1, NaN where missing). ``day_of_week`` is one-hot encoded
            (``dow_0`` .. ``dow_4``), as the cross_asset docstring asks for
            linear models; nullable Int64 columns become float with NaN.
        targets: horizon -> log forward RV. Rows with an invalid window or
            zero forward RV are NaN; a flat window maps to log(TARGET_EPS), an
            outlier that would dominate squared error.
        meta: ``ablation.make_meta`` output.
        index: The timestamps, aligned with the rows.
        baseline: Persistence forecast log(rv_{H}m + TARGET_EPS), i.e. the
            backward RV over the last H minutes on the target's scale (spec
            model 1; equal to ``evaluation.metrics.historical_vol_baseline``).
    """
    index = pd.DatetimeIndex(frame.index)
    features = frame.drop(columns=["asset"] + [c for c in frame if TARGET_COLUMN.match(c)])
    dow = features.pop("day_of_week").astype(int)
    for d in range(5):
        features[f"dow_{d}"] = (dow == d).astype(float)
    X = features.astype("float64").reset_index(drop=True)

    def target(h: int) -> np.ndarray:
        valid = frame[f"target_valid_h{h}"].fillna(False).astype(bool) & (frame[f"rv_h{h}"] > 0)
        return frame[f"target_h{h}"].where(valid).to_numpy(float)

    targets = {h: target(h) for h in HORIZONS}
    meta = FA.make_meta(index, frame["asset"].to_numpy())
    baseline = np.log(frame[f"rv_{horizon}m"].to_numpy(float) + TARGET_EPS)
    return X, targets, meta, index, baseline


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
@dataclass
class Diagnostics:
    ablation: pd.DataFrame          # group verdicts (both losses), pooled over folds
    ablation_by_bucket: pd.DataFrame  # group contribution per time-of-day bucket
    probe_false_positive_rate: float
    signal_map: pd.DataFrame        # feature x horizon x slice rank-IC
    staleness: pd.DataFrame         # IC vs lag and half-life, top features
    model_slices: dict[str, pd.DataFrame]  # model accuracy by asset / bucket


def diagnose(fit_fn: FitFn, X: pd.DataFrame, y: np.ndarray, meta: pd.DataFrame,
             index: pd.DatetimeIndex, baseline: np.ndarray | None = None,
             targets_for_map: dict[int, np.ndarray] | None = None,
             groups: dict[str, list[str]] | None = None, n_repeats: int = 2,
             n_probes: int = 3, probe_mimic: Sequence[str] = ("rv_15m",),
             staleness_top: int = 12, val_months: Sequence[str] = VAL_MONTHS) -> Diagnostics:
    """Fit per fold, then run every diagnostic on the validation rows only.

    Args:
        fit_fn: ``(X_train, y_train) -> predict``. It is refit on each fold.
        X, y, meta, index: Pooled rows (all assets), aligned; ``meta`` comes
            from ``ablation.make_meta``.
        baseline: Historical-volatility baseline per row, for ``model_slices``
            R² vs baseline. Optional.
        targets_for_map: horizon -> target, for the signal map. Defaults to
            ``{H: y}``.
        n_probes: Gaussian probe columns added for false-positive calibration.
            Each name in ``probe_mimic`` also gets a conditionally permuted
            copy. The probes are added to training, so the model must cope
            with them.
    """
    X = FA.add_probe_features(X, meta, n_noise=n_probes,
                              mimic=[c for c in probe_mimic if c in X.columns])
    runs, preds = [], np.full(len(y), np.nan)
    for train, val, _ in make_folds(index, val_months):
        fit_rows = train & np.isfinite(y)
        predict = fit_fn(X.loc[fit_rows], y[fit_rows])
        Xv = X.loc[val].reset_index(drop=True)
        mv = meta.loc[val].reset_index(drop=True)
        clip = tuple(np.quantile(y[fit_rows], [0.001, 0.999]))  # plausible range, training rows only
        runs.append(FA.FoldRun(predict, Xv, y[val], mv, clip))
        preds[val] = np.clip(predict(Xv), *clip)
    groups = groups or FA.default_feature_groups(X.columns)

    ablation = FA.cross_fold_permutation_ablation(runs, groups, n_repeats=n_repeats)
    by_bucket = FA.cross_fold_permutation_ablation(runs, groups, n_repeats=1, by=["tod_bucket"])
    fpr = FA.probe_false_positive_rate(ablation)

    validated = np.isfinite(preds)
    real = [c for c in X.columns if not c.startswith("probe_")]
    Xval, mval = X.loc[validated, real].reset_index(drop=True), meta.loc[validated].reset_index(drop=True)
    targets = {h: np.asarray(t)[validated] for h, t in (targets_for_map or {0: y}).items()}
    smap = SD.signal_map(Xval, targets, mval)
    # residual view: what the model leaves unexplained, by slice
    resid = {f"resid": y[validated] - preds[validated]}
    smap_resid = SD.signal_map(Xval, resid, mval, levels=("pooled",)).assign(target="residual")
    smap = pd.concat([smap.assign(target="y"), smap_resid], ignore_index=True)

    pooled = smap[(smap.target == "y") & (smap.level == "pooled") & (smap.by == "all")]
    top = pooled.reindex(pooled["ic_mean"].abs().sort_values(ascending=False).index)["feature"].unique()[:staleness_top]
    staleness = SD.staleness_decay(Xval[list(top)], y[validated], mval)

    slices = SD.model_slices(y[validated], preds[validated],
                             np.asarray(baseline)[validated] if baseline is not None else np.full(validated.sum(), np.nan),
                             mval)
    return Diagnostics(ablation, by_bucket, fpr, smap, staleness, slices)
