#!/usr/bin/env python3
"""Train-only screening of log / normalised features and a February inner fold.

SAMPLE DISCIPLINE (binding)
---------------------------
Only January-February 2021 rows are ever analysed. March-June 2021 are the
walk-forward validation months and July 2021 is the untouched lockbox test
month, so the script filters the input to ``[2021-01-01, 2021-03-01)``
America/New_York *immediately after loading* and asserts that the retained
minimum timestamp is at or after 2021-01-01 and the maximum is strictly before
2021-03-01 before it computes any statistic. The inner diagnostic split below
lives entirely inside that window (train = January, eval = February).

What it writes (both under ``analysis/`` by default)
----------------------------------------------------
``log_norm_screen_janfeb.csv``
    One row per screened feature/kind on the Jan-Feb sample: NaN rate,
    population skewness and excess kurtosis, pooled Pearson/Spearman against
    ``target_h{5,15,30}``, the median per-asset H=15 Pearson/Spearman, and the
    number of valid H=15 rows. Kinds:

    * ``log_norm`` -- the 53 new log / normalised features defined below.
    * ``raw`` -- the raw-scale counterpart of every log feature (the quantity
      the log transform is applied to), plus ``rv_day_so_far`` itself because
      it is one of the per-asset keys and is not the counterpart of a log
      feature.
    * ``per_asset_demean`` / ``per_asset_robust`` -- the 17 key level/activity/
      log features centred by each asset's Jan-Feb mean, or standardised as
      ``(x - median_a) / iqr_a`` with a mean/std fallback when the per-asset
      IQR is zero or missing.

    ``base_feature`` names the raw-scale quantity a row is derived from, so a
    ``log_norm`` row and its ``raw`` counterpart share it. Spearman is the
    Pearson correlation of average ranks and every moment is a population
    moment on finite values, so SciPy is not required here. A correlation is
    reported only when at least 200 usable, non-constant rows are available.

``log_norm_inner_ridge_janfeb.csv``
    A strictly leakage-free diagnostic split *inside* Jan-Feb: train on
    January 2021, embargo the 30 minutes before the first February timestamp
    with :func:`intraday_vol.validation.walk_forward.monthly_walk_forward_splits`
    (``val_months=["2021-02"]``), and evaluate on February 2021. Six regimes
    are compared at H = 5/15/30 and at three fixed Ridge penalties
    (10/100/1000, all reported -- nothing is tuned on February):

    1. ``hist_vol_anchor`` -- Ridge on ``log_rv_{H}m`` plus an intercept, i.e.
       the recalibrated historical-volatility baseline.
    2. ``raw_pooled`` -- all 98 dataset-v3 features.
    3. ``raw_pooled_dummies`` -- the 98 raw features plus asset dummies.
    4. ``log_norm_pooled`` -- the 53 log features plus retained raw
       bounded/calendar/stale features.
    5. ``log_norm_per_asset_dummies`` -- regime 4 with every continuous
       non-calendar/non-binary feature demeaned by its January-only per-asset
       mean via :func:`intraday_vol.modeling.normalization.fit_asset_normalizer`
       (pooled January fallback for assets with fewer than 200 January rows),
       plus asset dummies.
    6. ``log_norm_selective_asset_dummies`` -- regime 4 with per-asset
       demeaning applied ONLY to the cross-asset-incomparable activity and
       liquidity level features (log ticks/volume/value/trade-size, log spread,
       log realized Amihud), keeping volatility/range features in target-aligned
       log-RV units so level forecasts transfer zero-shot to newly listed /
       held-out assets, plus asset dummies.

    Preprocessing (median imputation, robust scaling, quantile clipping,
    missing-value indicators, ``day_of_week`` one-hot encoding) is fitted on
    January rows only. The Ridge solve is plain NumPy:
    ``(X'X + alpha * P) beta = X'y`` with ``P = diag(0, 1, ..., 1)`` so the
    intercept is never penalised. ``n_features`` counts the design width
    *including* the intercept. The historical-volatility baseline is
    ``log(rv_{H}m + 1e-5)`` on the same February rows; the scored row mask is
    ``target_valid_h{H}`` AND finite ``target_h{H}``, ``rv_h{H}`` (forward) and
    ``rv_{H}m`` (backward, so the baseline is defined everywhere). That exact
    mask is shared by every regime and alpha.

Metrics come from :mod:`intraday_vol.evaluation.metrics` (``regression_metrics``
for RMSE/MAE/relative R2/Spearman) so their definitions match the repo;
``qlike_median`` is the median of the per-observation QLIKE loss that
:func:`intraday_vol.evaluation.metrics.qlike` averages.

PORTABILITY
-----------
Parquet loading delegates directly to
:func:`intraday_vol.api.read_parquet_robust`, the canonical pandas-2/3-safe
tz-aware parquet reader.

Usage::

    python scripts/screen_log_normalized_features.py path/to/feature_dataset.parquet
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # running as a script puts scripts/ on the path
    sys.path.insert(0, str(REPO_ROOT))

from intraday_vol.api import read_parquet_robust  # noqa: E402
from intraday_vol.evaluation.metrics import regression_metrics  # noqa: E402
from intraday_vol.modeling.normalization import fit_asset_normalizer  # noqa: E402
from intraday_vol.modeling.preprocessing import fit_preprocessor  # noqa: E402
from intraday_vol.modeling.support import encode_asset_ids  # noqa: E402
from intraday_vol.modeling.transforms import (  # noqa: E402
    DEFAULT_TRANSFORM_COLUMNS,
    EPS,
    TRANSFORM_GROUPS,
    add_log_normalized_features,
)
from intraday_vol.validation.walk_forward import (  # noqa: E402
    monthly_walk_forward_splits,
)

# Binding sample window: train-only, half-open [start, end).
SAMPLE_START = pd.Timestamp("2021-01-01", tz="America/New_York")
SAMPLE_END = pd.Timestamp("2021-03-01", tz="America/New_York")
FEB_START = pd.Timestamp("2021-02-01", tz="America/New_York")

# Cross-asset-incomparable activity/liquidity level features for selective
# per-asset normalization (excludes already scale-free log_volume_tod_ratio).
SELECTIVE_ASSET_NORM_COLS = tuple(
    col
    for col in (TRANSFORM_GROUPS["log_activity"] + TRANSFORM_GROUPS["log_liquidity"])
    if col != "log_volume_tod_ratio"
)

HORIZONS = (5, 15, 30)
ALPHAS = (10.0, 100.0, 1000.0)
EMBARGO_MINUTES = 30
# A correlation is reported only with this many usable, non-constant rows.
MIN_OBS = 200
# January rows per asset below which the per-asset mean falls back to pooled.
MIN_ASSET_ROWS = 200

KEY_COLUMNS = ("timestamp", "asset")
TARGET_PREFIXES = ("rv_h", "target_h", "target_valid_h")

SCREEN_COLUMNS = [
    "feature",
    "kind",
    "base_feature",
    "nan_rate",
    "skewness",
    "excess_kurtosis",
    "pearson_h5",
    "spearman_h5",
    "pearson_h15",
    "spearman_h15",
    "per_asset_median_pearson_h15",
    "per_asset_median_spearman_h15",
    "pearson_h30",
    "spearman_h30",
    "n_valid_h15",
]

RIDGE_COLUMNS = [
    "horizon",
    "regime",
    "alpha",
    "n_train",
    "n_val",
    "n_features",
    "rmse",
    "mae",
    "r2_vs_baseline",
    "spearman",
    "qlike_median",
]

CALENDAR_FEATURES = (
    "minutes_since_open",
    "day_of_week",
    "tod_sin",
    "tod_cos",
    "tod_sin2",
    "tod_cos2",
    "tod_sin3",
    "tod_cos3",
)

# The 17 key level/activity/log features that get per-asset normalisation.
KEY_FEATURES = [
    "rv_15m",
    "log_rv_15m",
    "rv_30m",
    "log_rv_30m",
    "rv_day_so_far",
    "log_rv_day_rate",
    "range_15m",
    "log_range_15m",
    "ticks_sum_15m",
    "log1p_ticks_sum_15m",
    "volume_sum_15m",
    "log1p_volume_sum_15m",
    "value_sum_15m",
    "log1p_value_sum_15m",
    "spread_mean_15m",
    "log_spread_mean_15m",
    "log_realized_amihud_15m",
]

# Raw bounded / calendar / stale features retained in the log-norm design.
RETAINED_RAW = [
    "minutes_since_open",
    "day_of_week",
    "tod_sin",
    "tod_cos",
    "tod_sin2",
    "tod_cos2",
    "tod_sin3",
    "tod_cos3",
    "Trade Stale Indicator",
    "Bid-Ask Stale Indicator",
    "ret_1m",
    "ret_5m",
    "ret_15m",
    "ret_30m",
    "mid_ret_1m",
    "mid_ret_5m",
    "mid_ret_15m",
    "dist_from_high_5m",
    "dist_from_low_5m",
    "dist_from_high_15m",
    "dist_from_low_15m",
    "dist_from_high_30m",
    "dist_from_low_30m",
    "volume_accel_5m",
    "volume_accel_15m",
    "volume_accel_30m",
    "spread_chg_1m",
    "spread_chg_5m",
    "qa_volume_imbalance",
    "qa_ticks_imbalance",
    "qa_volume_imbalance_mean_5m",
    "qa_volume_imbalance_mean_15m",
    "qa_volume_imbalance_mean_30m",
    "qa_ticks_imbalance_mean_5m",
    "qa_ticks_imbalance_mean_15m",
    "qa_ticks_imbalance_mean_30m",
    "ret1m_autocorr_15m",
    "ret1m_autocorr_30m",
    "rskew_15m",
    "rkurt_15m",
    "rskew_30m",
    "rkurt_30m",
    "spread_zscore_15m",
    "spread_zscore_30m",
    "xasset_ret_mean",
    "xasset_logrv_mean",
    "xasset_ret_dispersion",
    "xasset_logrv_dispersion",
]


# ---------------------------------------------------------------------------
# Feature specification: (log_name, raw_counterpart_name, transform)
# ---------------------------------------------------------------------------
def _build_specs() -> list[tuple[str, str, str]]:
    """Return the 53 log/normalised features in specification order.

    Each entry is ``(feature, raw_counterpart, family)``. ``raw_counterpart``
    is the raw-scale quantity the feature is built from, so the pair shares a
    ``base_feature`` in the screen CSV; ``family`` documents the transform and
    is not used to compute values (see :func:`log_feature_values`).
    """
    specs: list[tuple[str, str, str]] = []

    for w in (5, 15, 30, 60):
        specs.append((f"log_rv_{w}m", f"rv_{w}m", "log"))
    for w in (5, 15, 30):
        specs.append((f"log_rv{w}m_lag1d", f"rv{w}m_lag1d", "log"))
    specs.append(("log_rv_day_rate", "rv_day_rate", "log"))
    for w in (5, 15, 30):
        specs.append((f"log_range_{w}m", f"range_{w}m", "log"))
    for w in (5, 15, 30):
        specs.append((f"log_range_to_rv_{w}m", f"range_to_rv_{w}m", "log"))
    for w in (5, 15, 30):
        specs.append((f"log_rv_tod_ratio_{w}m", f"rv_tod_ratio_{w}m", "ratio_log"))
    for a, b in ((5, 15), (5, 30), (15, 30)):
        specs.append((f"log_vol_ratio_{a}_{b}", f"vol_ratio_{a}_{b}", "log"))
    specs.append(("log_rv_rel_market_15m", "rv_rel_market_15m", "log"))
    specs.append(
        ("xasset_logrv_mean_x_session", "xasset_logrv_mean", "session_scale")
    )
    for w in (5, 15, 30):
        specs.append((f"log1p_ticks_sum_{w}m", f"ticks_sum_{w}m", "log1p"))
    for w in (5, 15, 30):
        specs.append((f"log1p_volume_sum_{w}m", f"volume_sum_{w}m", "log1p"))
    for w in (5, 15, 30):
        specs.append((f"log1p_value_sum_{w}m", f"value_sum_{w}m", "log1p"))
    specs.append(("log_volume_tod_ratio", "volume_tod_ratio", "ratio_log"))
    for w in (5, 15, 30):
        specs.append(
            (
                f"log1p_avg_trade_size_mean_{w}m",
                f"avg_trade_size_mean_{w}m",
                "log1p",
            )
        )
    specs.append(("log_spread", "spread", "log"))
    for w in (5, 15, 30):
        specs.append((f"log_spread_mean_{w}m", f"spread_mean_{w}m", "log"))
    for w in (5, 15, 30):
        specs.append((f"log_spread_std_{w}m", f"spread_std_{w}m", "log"))
    for w in (5, 15, 30):
        specs.append(
            (f"log_realized_amihud_{w}m", f"realized_amihud_{w}m", "log")
        )
    for w in (1, 5, 15, 30):
        specs.append((f"log_abs_ret_{w}m", f"abs_ret_{w}m", "log"))
    specs.append(("log_abs_overnight_gap", "abs_overnight_gap", "log"))
    for w in (5, 15, 30):
        specs.append((f"neg_ret_{w}m", f"ret_{w}m", "neg"))
    return specs


SPECS = _build_specs()
LOG_NORM_FEATURES = [spec[0] for spec in SPECS]
RAW_COUNTERPART_FEATURES = [spec[1] for spec in SPECS]


# ---------------------------------------------------------------------------
# Portability: canonical pandas-2/3-safe parquet loader
# ---------------------------------------------------------------------------
def read_feature_frame(path: Path) -> pd.DataFrame:
    """Read the feature parquet through :func:`intraday_vol.api.read_parquet_robust`."""
    return read_parquet_robust(path)


def load_train_sample(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read the feature parquet and return only the Jan-Feb 2021 rows."""
    frame = read_feature_frame(path)
    if "timestamp" in frame.columns:
        timestamps = pd.to_datetime(frame["timestamp"]).reset_index(drop=True)
    else:  # tolerate an index-backed artifact
        timestamps = pd.to_datetime(pd.Series(frame.index))
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("America/New_York")
    else:
        timestamps = timestamps.dt.tz_convert("America/New_York")

    mask = ((timestamps >= SAMPLE_START) & (timestamps < SAMPLE_END)).to_numpy()
    sample = frame.loc[mask].reset_index(drop=True)
    sample_ts = timestamps[mask].reset_index(drop=True)

    # Hard guard: nothing outside the training window may be analysed.
    if len(sample_ts) and (
        sample_ts.min() < SAMPLE_START or sample_ts.max() >= SAMPLE_END
    ):
        raise SystemExit("sample discipline violated: rows outside Jan-Feb 2021")
    if sample_ts.empty:
        raise SystemExit("no rows in the Jan-Feb 2021 window")
    return sample, sample_ts


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """All v3 columns except the keys and the nine target/validity columns."""
    return [
        column
        for column in frame.columns
        if column not in KEY_COLUMNS
        and not column.startswith(TARGET_PREFIXES)
    ]


# ---------------------------------------------------------------------------
# Part 1: log / normalised features
# ---------------------------------------------------------------------------
def _finite_or_nan(values: object) -> np.ndarray:
    """Return a float64 copy with non-finite entries replaced by NaN."""
    out = np.asarray(values, dtype=np.float64).copy()
    out[~np.isfinite(out)] = np.nan
    return out


def _non_negative(values: object) -> np.ndarray:
    """Return a float64 copy with negatives and non-finite entries as NaN."""
    out = _finite_or_nan(values)
    out[out < 0.0] = np.nan
    return out


def raw_feature_values(sample: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute every raw-scale counterpart (and the raw key features).

    Domain violations (``< 0`` where the log requires a non-negative input) and
    non-finite inputs become NaN, so no ``+/-inf`` can reach a statistic.
    """

    def column(name: str) -> np.ndarray:
        return _finite_or_nan(sample[name].to_numpy(dtype=np.float64))

    raw: dict[str, np.ndarray] = {}

    for w in (5, 15, 30, 60):
        raw[f"rv_{w}m"] = _non_negative(column(f"rv_{w}m"))
    for w in (5, 15, 30):
        raw[f"rv{w}m_lag1d"] = _non_negative(column(f"rv{w}m_lag1d"))

    # log_rv_day_rate = log(rv_day_so_far + EPS) - 0.5 log(minutes_since_open)
    minutes = column("minutes_since_open")
    rv_day = _non_negative(column("rv_day_so_far"))
    rate = np.full(len(sample), np.nan)
    usable = np.isfinite(minutes) & (minutes >= 1.0)
    rate[usable] = (rv_day[usable] + EPS) / np.sqrt(minutes[usable])
    raw["rv_day_rate"] = _finite_or_nan(rate)
    raw["rv_day_so_far"] = rv_day

    for w in (5, 15, 30):
        raw[f"range_{w}m"] = _non_negative(column(f"range_{w}m"))
    for w in (5, 15, 30):
        raw[f"range_to_rv_{w}m"] = _finite_or_nan(
            (raw[f"range_{w}m"] + EPS) / (raw[f"rv_{w}m"] + EPS)
        )
    for w in (5, 15, 30):
        raw[f"rv_tod_ratio_{w}m"] = _non_negative(column(f"rv_tod_ratio_{w}m"))
    for a, b in ((5, 15), (5, 30), (15, 30)):
        raw[f"vol_ratio_{a}_{b}"] = _non_negative(column(f"vol_ratio_{a}_{b}"))

    market = column("xasset_logrv_mean")
    with np.errstate(over="ignore", invalid="ignore"):
        raw["rv_rel_market_15m"] = _finite_or_nan(
            (raw["rv_15m"] + EPS) * np.exp(-market)
        )
    raw["xasset_logrv_mean"] = market

    for w in (5, 15, 30):
        raw[f"ticks_sum_{w}m"] = _non_negative(column(f"ticks_sum_{w}m"))
        raw[f"volume_sum_{w}m"] = _non_negative(column(f"volume_sum_{w}m"))
        raw[f"value_sum_{w}m"] = _non_negative(column(f"value_sum_{w}m"))
    raw["volume_tod_ratio"] = _non_negative(column("volume_tod_ratio"))
    for w in (5, 15, 30):
        raw[f"avg_trade_size_mean_{w}m"] = _non_negative(
            column(f"avg_trade_size_mean_{w}m")
        )

    raw["spread"] = _non_negative(column("spread"))
    for w in (5, 15, 30):
        raw[f"spread_mean_{w}m"] = _non_negative(column(f"spread_mean_{w}m"))
        raw[f"spread_std_{w}m"] = _non_negative(column(f"spread_std_{w}m"))

    # log_realized_amihud = log(rv + EPS) - log1p(value_sum)
    for w in (5, 15, 30):
        raw[f"realized_amihud_{w}m"] = _finite_or_nan(
            (raw[f"rv_{w}m"] + EPS) / (1.0 + raw[f"value_sum_{w}m"])
        )

    for w in (1, 5, 15, 30):
        raw[f"abs_ret_{w}m"] = _non_negative(np.abs(column(f"ret_{w}m")))
    raw["abs_overnight_gap"] = _non_negative(
        np.abs(column("overnight_gap_ret"))
    )
    for w in (5, 15, 30):
        raw[f"ret_{w}m"] = column(f"ret_{w}m")
    return raw


def build_feature_frame(
    sample: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build the 53 canonical log features via ``intraday_vol.modeling.transforms``."""
    raw = raw_feature_values(sample)
    augmented, added_cols = add_log_normalized_features(sample)
    if tuple(added_cols) != DEFAULT_TRANSFORM_COLUMNS:  # pragma: no cover
        raise ValueError("canonical transform column mismatch")
    log = {name: augmented[name].to_numpy(np.float64) for name in LOG_NORM_FEATURES}

    columns: dict[str, np.ndarray] = {}
    for name in LOG_NORM_FEATURES:
        columns[name] = log[name]
    for name in RAW_COUNTERPART_FEATURES:
        columns.setdefault(name, raw[name])
    for name in RETAINED_RAW:
        if name not in columns:
            columns[name] = _finite_or_nan(sample[name].to_numpy(np.float64))
    for name in KEY_FEATURES:
        if name not in columns:
            columns[name] = _finite_or_nan(sample[name].to_numpy(np.float64))
    return pd.DataFrame(columns, index=sample.index), raw, log


# ---------------------------------------------------------------------------
# Part 2: univariate screening
# ---------------------------------------------------------------------------
def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation on finite arrays, NaN when under-powered/constant."""
    if x.size < MIN_OBS:
        return float("nan")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("_pearson requires finite inputs")
    if x.std() == 0.0 or y.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman as Pearson on average ranks (no SciPy dependency)."""
    if x.size < MIN_OBS:
        return float("nan")
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    return _pearson(xr, yr)


def _moments(values: np.ndarray) -> tuple[float, float]:
    """Population skewness and excess kurtosis on finite values."""
    finite = values[np.isfinite(values)]
    if finite.size < 3:
        return float("nan"), float("nan")
    deviation = finite - finite.mean()
    second = float(np.mean(deviation * deviation))
    if not np.isfinite(second) or second <= 0.0:
        return float("nan"), float("nan")
    skewness = float(np.mean(deviation**3) / second**1.5)
    kurtosis = float(np.mean(deviation**4) / second**2 - 3.0)
    return skewness, kurtosis


def _screen_row(
    feature: str,
    kind: str,
    base_feature: str,
    values: np.ndarray,
    targets: dict[int, np.ndarray],
    valid: dict[int, np.ndarray],
    asset_positions: list[np.ndarray],
) -> dict[str, object]:
    """One row of the screening CSV."""
    finite = np.isfinite(values)
    record: dict[str, object] = {
        "feature": feature,
        "kind": kind,
        "base_feature": base_feature,
        "nan_rate": float(1.0 - finite.mean()),
    }
    skewness, kurtosis = _moments(values)
    record["skewness"] = skewness
    record["excess_kurtosis"] = kurtosis

    for horizon in HORIZONS:
        mask = valid[horizon] & finite
        x = values[mask]
        y = targets[horizon][mask]
        record[f"pearson_h{horizon}"] = _pearson(x, y)
        record[f"spearman_h{horizon}"] = _spearman(x, y)

    mask15 = valid[15] & finite
    record["n_valid_h15"] = int(mask15.sum())

    per_asset_pearson: list[float] = []
    per_asset_spearman: list[float] = []
    for positions in asset_positions:
        selected = positions[mask15[positions]]
        if selected.size < MIN_OBS:
            continue
        pearson = _pearson(values[selected], targets[15][selected])
        spearman = _spearman(values[selected], targets[15][selected])
        if np.isfinite(pearson):
            per_asset_pearson.append(pearson)
        if np.isfinite(spearman):
            per_asset_spearman.append(spearman)
    record["per_asset_median_pearson_h15"] = (
        float(np.median(per_asset_pearson)) if per_asset_pearson else float("nan")
    )
    record["per_asset_median_spearman_h15"] = (
        float(np.median(per_asset_spearman))
        if per_asset_spearman
        else float("nan")
    )
    return record


def screen_features(
    sample: pd.DataFrame, features: pd.DataFrame, raw: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Build the full screening table (log, raw and per-asset variants)."""
    targets = {
        horizon: _finite_or_nan(sample[f"target_h{horizon}"].to_numpy(np.float64))
        for horizon in HORIZONS
    }
    valid = {
        horizon: sample[f"target_valid_h{horizon}"]
        .fillna(False)
        .to_numpy(dtype=bool)
        & np.isfinite(targets[horizon])
        for horizon in HORIZONS
    }
    asset_codes, assets = pd.factorize(sample["asset"], sort=True)
    asset_positions = [
        np.flatnonzero(asset_codes == code) for code in range(len(assets))
    ]

    records: list[dict[str, object]] = []
    for log_name, raw_name, _ in SPECS:
        records.append(
            _screen_row(
                log_name,
                "log_norm",
                raw_name,
                features[log_name].to_numpy(np.float64),
                targets,
                valid,
                asset_positions,
            )
        )
        records.append(
            _screen_row(
                raw_name,
                "raw",
                raw_name,
                raw[raw_name],
                targets,
                valid,
                asset_positions,
            )
        )
    # rv_day_so_far is a per-asset key but not a log counterpart; add it raw so
    # every key has a pooled baseline to compare the per-asset variants with.
    records.append(
        _screen_row(
            "rv_day_so_far",
            "raw",
            "rv_day_so_far",
            features["rv_day_so_far"].to_numpy(np.float64),
            targets,
            valid,
            asset_positions,
        )
    )

    norm_input = features[KEY_FEATURES].copy()
    norm_input["asset"] = sample["asset"].to_numpy()
    for mode, kind in (
        ("demean", "per_asset_demean"),
        ("robust", "per_asset_robust"),
    ):
        normalizer = fit_asset_normalizer(
            norm_input,
            KEY_FEATURES,
            asset_col="asset",
            method=mode,
            min_asset_rows=MIN_OBS,
            clip_quantiles=None,
            unseen_fallback="pooled",
        )
        normalized_df = normalizer.transform(norm_input)
        for key in KEY_FEATURES:
            records.append(
                _screen_row(
                    key,
                    kind,
                    key,
                    normalized_df[key].to_numpy(np.float64),
                    targets,
                    valid,
                    asset_positions,
                )
            )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Part 3: strictly inner Jan -> Feb Ridge diagnostic
# ---------------------------------------------------------------------------
def _add_intercept(matrix: np.ndarray) -> np.ndarray:
    """Prepend a column of ones to a design matrix."""
    return np.hstack(
        [np.ones((matrix.shape[0], 1), dtype=np.float64), matrix]
    )


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge solve with an unpenalised intercept in column 0."""
    n_features = X.shape[1]
    penalty = np.ones(n_features, dtype=np.float64)
    penalty[0] = 0.0
    gram = X.T @ X
    gram += alpha * np.diag(penalty)
    rhs = X.T @ y
    try:
        return np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:  # pragma: no cover - alpha > 0 protects this
        return np.linalg.lstsq(gram, rhs, rcond=None)[0]


def _is_binary(values: np.ndarray) -> bool:
    """True when every observed training value is exactly 0.0 or 1.0."""
    observed = values[np.isfinite(values)]
    if observed.size == 0:
        return False
    unique = np.unique(observed)
    return bool(np.isin(unique, (0.0, 1.0)).all())


def _per_asset_demean_design(
    feature_frame: pd.DataFrame,
    feature_names: list[str],
    assets: pd.Series,
    train_mask: np.ndarray,
    *,
    columns_to_normalize: Sequence[str] | None = None,
) -> np.ndarray:
    """Demean selected features by January means via ``fit_asset_normalizer``.

    When ``columns_to_normalize`` is ``None``, every continuous non-calendar /
    non-binary feature in ``feature_names`` is demeaned. Otherwise only the
    named subset is demeaned, leaving all other features (such as target-aligned
    ``log_rv_*``) untouched so level forecasts transfer to unseen assets.
    """
    if columns_to_normalize is None:
        norm_cols = [
            name
            for name in feature_names
            if name not in CALENDAR_FEATURES
            and not _is_binary(feature_frame[name].to_numpy(np.float64)[train_mask])
        ]
    else:
        norm_cols = [name for name in columns_to_normalize if name in feature_names]

    work = feature_frame[feature_names].copy()
    work["__asset__"] = assets.to_numpy()
    normalizer = fit_asset_normalizer(
        work.loc[train_mask],
        norm_cols,
        asset_col="__asset__",
        method="demean",
        min_asset_rows=MIN_ASSET_ROWS,
        clip_quantiles=None,
        unseen_fallback="pooled",
    )
    transformed = normalizer.transform(work, asset_col="__asset__")
    return transformed[feature_names].to_numpy(dtype=np.float64)


def run_inner_ridge(
    sample: pd.DataFrame,
    features: pd.DataFrame,
    timestamps: pd.Series,
    raw_columns: list[str],
) -> pd.DataFrame:
    """Run the Jan -> Feb inner-fold Ridge comparison."""
    log_norm_names = LOG_NORM_FEATURES + RETAINED_RAW
    records: list[dict[str, object]] = []

    for horizon in HORIZONS:
        target = _finite_or_nan(
            sample[f"target_h{horizon}"].to_numpy(np.float64)
        )
        forward_rv = _finite_or_nan(
            sample[f"rv_h{horizon}"].to_numpy(np.float64)
        )
        backward_rv = _finite_or_nan(
            sample[f"rv_{horizon}m"].to_numpy(np.float64)
        )
        valid = (
            sample[f"target_valid_h{horizon}"]
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        # One row mask for every regime and alpha: the target is valid, the
        # forward RV exists, and the backward RV (the baseline input) exists.
        mask = (
            valid
            & np.isfinite(target)
            & np.isfinite(forward_rv)
            & np.isfinite(backward_rv)
        )
        sub = sample.loc[mask].reset_index(drop=True)
        sub_features = features.loc[mask].reset_index(drop=True)
        sub_ts = timestamps[mask].reset_index(drop=True)

        folds = monthly_walk_forward_splits(
            pd.DatetimeIndex(sub_ts),
            val_months=["2021-02"],
            embargo_minutes=EMBARGO_MINUTES,
        )
        if len(folds) != 1:
            raise SystemExit(
                f"H={horizon}: expected one February fold, got {len(folds)}"
            )
        fold = folds[0]
        train_mask = fold.train_mask
        val_mask = fold.val_mask
        if not (train_mask.any() and val_mask.any()):
            raise SystemExit(f"H={horizon}: empty train or validation fold")
        if sub_ts[train_mask].max() >= FEB_START:
            raise SystemExit(f"H={horizon}: training rows reach February")
        if sub_ts[val_mask].min() < FEB_START or sub_ts[val_mask].max() >= SAMPLE_END:
            raise SystemExit(f"H={horizon}: validation rows outside February")

        y = target[mask]
        y_train = y[train_mask]
        y_val = y[val_mask]
        baseline = np.log(backward_rv[mask] + 1e-5)
        baseline_val = baseline[val_mask]
        if not np.isfinite(baseline_val).all():
            raise SystemExit(f"H={horizon}: baseline is not finite on all rows")

        assets = sub["asset"]
        january_assets = sorted(set(assets.to_numpy()[train_mask].tolist()))
        dummies = encode_asset_ids(
            assets, drop_first=True, categories=january_assets
        )
        dummy_values = dummies.to_numpy(dtype=np.float64)
        dummy_names = list(dummies.columns)

        raw_design = sub[raw_columns].to_numpy(dtype=np.float64)
        log_design = sub_features[log_norm_names].to_numpy(dtype=np.float64)
        demeaned = _per_asset_demean_design(
            sub_features, log_norm_names, assets, train_mask
        )
        selective_demeaned = _per_asset_demean_design(
            sub_features,
            log_norm_names,
            assets,
            train_mask,
            columns_to_normalize=SELECTIVE_ASSET_NORM_COLS,
        )

        # (name, matrix, feature_names, needs_preprocessor)
        designs: list[tuple[str, np.ndarray, list[str], bool]] = []
        anchor = sub_features[f"log_rv_{horizon}m"].to_numpy(np.float64)
        anchor_median = float(np.nanmedian(anchor[train_mask]))
        anchor = np.where(np.isfinite(anchor), anchor, anchor_median)
        designs.append(
            (
                "hist_vol_anchor",
                anchor.reshape(-1, 1),
                [f"log_rv_{horizon}m"],
                False,
            )
        )
        designs.append(("raw_pooled", raw_design, list(raw_columns), True))
        designs.append(
            (
                "raw_pooled_dummies",
                np.hstack([raw_design, dummy_values]),
                list(raw_columns) + dummy_names,
                True,
            )
        )
        designs.append(
            ("log_norm_pooled", log_design, list(log_norm_names), True)
        )
        designs.append(
            (
                "log_norm_per_asset_dummies",
                np.hstack([demeaned, dummy_values]),
                list(log_norm_names) + dummy_names,
                True,
            )
        )
        designs.append(
            (
                "log_norm_selective_asset_dummies",
                np.hstack([selective_demeaned, dummy_values]),
                list(log_norm_names) + dummy_names,
                True,
            )
        )

        for regime, matrix, names, needs_preprocessor in designs:
            if needs_preprocessor:
                preprocessor = fit_preprocessor(
                    matrix[train_mask], names, scaler="robust"
                )
                X_train = np.asarray(
                    preprocessor.transform(matrix[train_mask]), dtype=np.float64
                )
                X_val = np.asarray(
                    preprocessor.transform(matrix[val_mask]), dtype=np.float64
                )
            else:
                X_train = matrix[train_mask]
                X_val = matrix[val_mask]
            X_train = _add_intercept(X_train)
            X_val = _add_intercept(X_val)

            for alpha in ALPHAS:
                beta = _fit_ridge(X_train, y_train, alpha)
                prediction = X_val @ beta
                metrics = regression_metrics(y_val, prediction, baseline_val)
                difference = y_val - prediction
                with np.errstate(over="ignore", invalid="ignore"):
                    losses = np.exp(2.0 * difference) - 2.0 * difference - 1.0
                finite_losses = losses[np.isfinite(losses)]
                records.append(
                    {
                        "horizon": horizon,
                        "regime": regime,
                        "alpha": alpha,
                        "n_train": int(train_mask.sum()),
                        "n_val": int(val_mask.sum()),
                        "n_features": int(X_train.shape[1]),
                        "rmse": float(metrics["rmse"]),
                        "mae": float(metrics["mae"]),
                        "r2_vs_baseline": float(metrics["oos_r2"]),
                        "spearman": float(metrics["rank_corr"]),
                        "qlike_median": (
                            float(np.median(finite_losses))
                            if finite_losses.size
                            else float("nan")
                        ),
                    }
                )
            del X_train, X_val
        del designs
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _format_float(value: object) -> str:
    """Format a numeric cell for the console summary."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "      nan"
    if not np.isfinite(number):
        return "      nan"
    return f"{number:+.3f}"


def print_screen_summary(screen: pd.DataFrame) -> None:
    """Print raw -> log_norm and raw -> per-asset improvements."""
    indexed = screen.set_index(["feature", "kind"])
    pairs = []
    for log_name, raw_name, _ in SPECS:
        log_row = indexed.loc[(log_name, "log_norm")]
        raw_row = indexed.loc[(raw_name, "raw")]
        raw_r = float(raw_row["pearson_h15"])
        log_r = float(log_row["pearson_h15"])
        pairs.append(
            {
                "base": raw_name,
                "raw_r": raw_r,
                "log_r": log_r,
                "r_gain": abs(log_r) - abs(raw_r),
                "raw_skew": float(raw_row["skewness"]),
                "log_skew": float(log_row["skewness"]),
                "raw_kurt": float(raw_row["excess_kurtosis"]),
                "log_kurt": float(log_row["excess_kurtosis"]),
            }
        )
    table = pd.DataFrame(pairs)
    table = table[np.isfinite(table["r_gain"])]
    print("\nBiggest Pearson |r| improvements at H=15, raw -> log_norm")
    print(
        f"  {'base_feature':28s} {'raw r':>7s} {'log r':>7s} {'gain':>7s} "
        f"{'raw skew':>9s} {'log skew':>9s} {'raw kurt':>9s} {'log kurt':>9s}"
    )
    for row in table.nlargest(10, "r_gain").to_dict("records"):
        print(
            f"  {row['base'][:28]:28s} {row['raw_r']:+7.3f} {row['log_r']:+7.3f} "
            f"{row['r_gain']:+7.3f} {row['raw_skew']:+9.2f} "
            f"{row['log_skew']:+9.2f} {row['raw_kurt']:+9.2f} "
            f"{row['log_kurt']:+9.2f}"
        )

    table["skew_gain"] = table["raw_skew"].abs() - table["log_skew"].abs()
    table["kurt_gain"] = table["raw_kurt"].abs() - table["log_kurt"].abs()
    print("\nBiggest |skewness| reductions at H=15, raw -> log_norm")
    for row in table.nlargest(5, "skew_gain").to_dict("records"):
        print(
            f"  {row['base'][:28]:28s} {row['raw_skew']:+9.2f} -> "
            f"{row['log_skew']:+9.2f}  (gain {row['skew_gain']:+8.2f})"
        )
    print("\nBiggest |excess kurtosis| reductions at H=15, raw -> log_norm")
    for row in table.nlargest(5, "kurt_gain").to_dict("records"):
        print(
            f"  {row['base'][:28]:28s} {row['raw_kurt']:+9.2f} -> "
            f"{row['log_kurt']:+9.2f}  (gain {row['kurt_gain']:+8.2f})"
        )

    print("\nBiggest pooled Spearman IC (H=15) jumps from the pooled feature "
          "to its per-asset versions")
    print(
        f"  {'feature':28s} {'pooled':>8s} {'demean':>8s} {'robust':>8s} "
        f"{'best gain':>10s}"
    )
    jumps = []
    for key in KEY_FEATURES:
        pooled_kind = "log_norm" if key in LOG_NORM_FEATURES else "raw"
        pooled = float(indexed.loc[(key, pooled_kind)]["spearman_h15"])
        demean = float(indexed.loc[(key, "per_asset_demean")]["spearman_h15"])
        robust = float(indexed.loc[(key, "per_asset_robust")]["spearman_h15"])
        best = max(
            abs(demean) - abs(pooled),
            abs(robust) - abs(pooled),
        )
        jumps.append(
            {
                "feature": key,
                "pooled": pooled,
                "demean": demean,
                "robust": robust,
                "best_gain": best,
            }
        )
    for row in sorted(
        jumps, key=lambda item: item["best_gain"], reverse=True
    )[:10]:
        print(
            f"  {row['feature'][:28]:28s} {_format_float(row['pooled'])} "
            f"{_format_float(row['demean'])} {_format_float(row['robust'])} "
            f"{row['best_gain']:+10.3f}"
        )


def print_ridge_summary(ridge: pd.DataFrame) -> None:
    """Print RMSE and relative R2 for every horizon, regime and alpha."""
    print(
        "\nFebruary inner-fold Ridge (train = Jan 2021, eval = Feb 2021, "
        f"{EMBARGO_MINUTES}-minute embargo)"
    )
    for horizon in HORIZONS:
        block = ridge[ridge["horizon"] == horizon]
        n_train = int(block["n_train"].iloc[0])
        n_val = int(block["n_val"].iloc[0])
        print(f"\nH={horizon}  n_train={n_train:,}  n_val={n_val:,}")
        print(
            f"  {'regime':30s} {'alpha':>7s} {'n_feat':>7s} {'rmse':>8s} "
            f"{'r2_vs_base':>11s} {'spearman':>9s} {'qlike_med':>10s}"
        )
        for row in block.to_dict("records"):
            print(
                f"  {row['regime']:30s} {row['alpha']:7.0f} "
                f"{row['n_features']:7d} {row['rmse']:8.4f} "
                f"{row['r2_vs_baseline']:+11.4f} {row['spearman']:+9.4f} "
                f"{row['qlike_median']:10.5f}"
            )


def _assert_no_infinities(frame: pd.DataFrame, label: str) -> None:
    """Fail loudly if any numeric cell is +inf or -inf."""
    numeric = frame.select_dtypes(include=[np.number])
    values = numeric.to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise SystemExit(f"{label} contains +/-inf")
    if frame.empty:
        raise SystemExit(f"{label} is empty")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="dataset-v3 feature parquet")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "analysis",
        help="where to write the two CSVs (default: <repo>/analysis)",
    )
    args = parser.parse_args(argv)

    sample, sample_ts = load_train_sample(args.parquet)
    # Assert the sample window before computing any statistic.
    assert sample_ts.min() >= SAMPLE_START
    assert sample_ts.max() < SAMPLE_END
    raw_columns = feature_columns(sample)
    if len(raw_columns) != 98:
        raise SystemExit(
            f"expected 98 raw dataset-v3 features, found {len(raw_columns)}"
        )
    if len(LOG_NORM_FEATURES) != 53:
        raise SystemExit(
            f"expected 53 log/normalised features, found {len(LOG_NORM_FEATURES)}"
        )
    print(
        f"train-only sample: {len(sample):,} rows x {len(raw_columns)} raw "
        f"features, {sample_ts.min()} -> {sample_ts.max()}, "
        f"{sample['asset'].nunique()} assets",
        flush=True,
    )
    print(
        f"sample discipline OK: min >= {SAMPLE_START.date()}, "
        f"max < {SAMPLE_END.date()}"
    )

    features, raw, log = build_feature_frame(sample)
    print(
        f"built {len(LOG_NORM_FEATURES)} log/normalised features "
        f"(+{len(RAW_COUNTERPART_FEATURES)} raw counterparts); "
        f"feature frame {features.shape[0]:,} x {features.shape[1]}",
        flush=True,
    )

    screen = screen_features(sample, features, raw)
    screen = screen[SCREEN_COLUMNS]
    _assert_no_infinities(screen, "log_norm_screen_janfeb.csv")

    ridge = run_inner_ridge(sample, features, sample_ts, raw_columns)
    ridge = ridge[RIDGE_COLUMNS]
    _assert_no_infinities(ridge, "log_norm_inner_ridge_janfeb.csv")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    screen_path = out_dir / "log_norm_screen_janfeb.csv"
    ridge_path = out_dir / "log_norm_inner_ridge_janfeb.csv"
    screen.to_csv(screen_path, index=False, float_format="%.6g")
    ridge.to_csv(ridge_path, index=False, float_format="%.6g")

    print(
        f"\nscreen rows: {len(screen):,} ("
        + ", ".join(
            f"{kind}={int(count)}"
            for kind, count in screen["kind"].value_counts().items()
        )
        + ")"
    )
    print_screen_summary(screen)
    print_ridge_summary(ridge)

    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    print(f"\npeak RSS: {peak_gib:.2f} GiB (limit 4.5 GiB)")
    print(f"wrote {screen_path}\nwrote {ridge_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
