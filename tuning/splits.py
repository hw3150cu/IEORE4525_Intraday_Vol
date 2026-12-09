"""Walk-forward splits, lockbox guards, and feature-set definitions for dataset-v4 tuning.

Strict invariants:
- July 2021 (and anything after) is NEVER loaded during tuning. The only exception is the
  single July pass of the frozen models (``tuning/july_trees.py``), which asks for it
  explicitly with ``last_month="2021-07"``; August and later are never loaded.
- Scored rows match regression/v4 exactly (target_valid_h{H} == True,
  finite target_h{H}, and finite backward rv_{H}m).
- Embargo is 30 minutes (>= H for all H in {5, 15, 30}), matching
  intraday_vol.validation.walk_forward and regression/v4.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from intraday_vol import api
from intraday_vol.validation.walk_forward import Fold, monthly_walk_forward_splits

HORIZONS: tuple[int, ...] = (5, 15, 30)
ILLIQUID_ASSETS: tuple[str, ...] = ("TGP", "USX")
LAST_TRAINVAL_MONTH: str = "2021-06"
LOCKBOX_MONTH: str = "2021-07"
ALLOWED_LAST_MONTHS: tuple[str, ...] = (LAST_TRAINVAL_MONTH, LOCKBOX_MONTH)  # never August or later
OUTER_MONTHS: tuple[str, ...] = ("2021-03", "2021-04", "2021-05", "2021-06")
INNER_POOL_MONTHS: tuple[str, ...] = ("2021-02", "2021-03", "2021-04", "2021-05")
EMBARGO_MINUTES: int = 30
STAGED_PARQUET: Path = Path("/tmp/dataset_v4_trainval.parquet")
STAGED_PARQUET_173: Path = Path("/tmp/dataset_v4_trainval_173.parquet")

# Additional 50 causal numeric dataset-v4 columns outside api.CANDIDATE_FEATURE_COLUMNS
# (including signed overnight_gap_ret, arithmetic xasset_rv_mean*, rv_day_so_far,
# vol_ratio_* term-structure ratios, xasset_count, and raw un-logged scales).
ALL_173_EXTRA_COLUMNS: tuple[str, ...] = (
    "rv_5m",
    "rv_15m",
    "rv_30m",
    "rv_60m",
    "rv_day_so_far",
    "rv_tod_ratio_5m",
    "rv_tod_ratio_15m",
    "rv_tod_ratio_30m",
    "rv5m_lag1d",
    "rv15m_lag1d",
    "rv30m_lag1d",
    "range_5m",
    "range_15m",
    "range_30m",
    "vol_ratio_5_15",
    "vol_ratio_5_30",
    "vol_ratio_15_30",
    "volume_sum_5m",
    "volume_mean_5m",
    "value_sum_5m",
    "value_mean_5m",
    "ticks_sum_5m",
    "ticks_mean_5m",
    "volume_sum_15m",
    "volume_mean_15m",
    "value_sum_15m",
    "value_mean_15m",
    "ticks_sum_15m",
    "ticks_mean_15m",
    "volume_sum_30m",
    "volume_mean_30m",
    "value_sum_30m",
    "value_mean_30m",
    "ticks_sum_30m",
    "ticks_mean_30m",
    "volume_tod_ratio",
    "spread",
    "spread_mean_5m",
    "spread_std_5m",
    "spread_mean_15m",
    "spread_std_15m",
    "spread_mean_30m",
    "spread_std_30m",
    "overnight_gap_ret",
    "avg_trade_size_mean_5m",
    "avg_trade_size_mean_15m",
    "avg_trade_size_mean_30m",
    "xasset_rv_mean",
    "xasset_rv_mean_x_session",
    "xasset_count",
)

# Prefixes/tokens of the 5 zero-value linear families from Report Section 5.4
# (downside/upside variance, higher moments, jumps, overnight gap, order-flow
# imbalance) plus the two harmful single columns (log_rv_20d_mean, log_rv_tod_ratio_*).
_PRUNE_PREFIXES: tuple[str, ...] = (
    "neg_ret_",
    "log_rs_",
    "signed_sv_ratio_",
    "rskew_",
    "rkurt_",
    "ret1m_autocorr_",
    "log_jump_ratio_",
    "log_abs_overnight_gap",
    "qa_",
    "log_rv_tod_ratio_",
)
_PRUNE_EXACT: frozenset[str] = frozenset({"log_rv_20d_mean"})

FULL_FEATURE_COLUMNS: tuple[str, ...] = api.CANDIDATE_FEATURE_COLUMNS
ALL_173_FEATURE_COLUMNS: tuple[str, ...] = FULL_FEATURE_COLUMNS + ALL_173_EXTRA_COLUMNS
PRUNED_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    col
    for col in api.CANDIDATE_FEATURE_COLUMNS
    if col not in _PRUNE_EXACT and not col.startswith(_PRUNE_PREFIXES)
)


def feature_columns_for_set(feature_set: str) -> tuple[str, ...]:
    """Return ordered dataset-v4 feature columns for a named candidate pool."""
    if feature_set == "all_173":
        return ALL_173_FEATURE_COLUMNS
    if feature_set == "full_123":
        return FULL_FEATURE_COLUMNS
    if feature_set == "pruned_no_zero_fams":
        return PRUNED_FEATURE_COLUMNS
    raise ValueError(
        f"Unknown feature_set {feature_set!r}; choose 'all_173', 'full_123', or 'pruned_no_zero_fams'."
    )


def _next_month(month: str) -> str:
    return (pd.Period(month, "M") + 1).strftime("%Y-%m")


def enforce_lockbox_guard(df: pd.DataFrame, last_month: str = LAST_TRAINVAL_MONTH) -> pd.DataFrame:
    """Keep rows up to ``last_month`` (June by default), add NY date/month columns, check the cut-off.

    ``last_month="2021-07"`` is for the single July pass of the frozen models only. Every check
    raises explicitly, so ``python -O`` cannot remove it.
    """
    if last_month not in ALLOWED_LAST_MONTHS:
        raise ValueError(f"Lockbox breach: last_month must be one of {ALLOWED_LAST_MONTHS}, not {last_month!r}")
    if "timestamp" not in df.columns:
        df = df.reset_index()
    ts = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]))
    local = ts.tz_convert("America/New_York") if ts.tz is not None else ts.tz_localize("America/New_York")
    cutoff = pd.Timestamp(f"{_next_month(last_month)}-01", tz="America/New_York")
    keep = np.asarray(local < cutoff)
    out = df.loc[keep].copy()
    out["timestamp"] = local[keep]
    out = out.sort_values(["timestamp", "asset"], kind="stable").reset_index(drop=True)
    local_out = pd.DatetimeIndex(out["timestamp"]).tz_convert("America/New_York")
    out["date"] = local_out.date
    out["month"] = local_out.strftime("%Y-%m")
    if len(out) == 0:
        raise ValueError(f"No rows remain after lockbox filtering (<= {last_month}).")
    max_month = str(out["month"].max())
    if max_month > last_month:
        raise ValueError(f"Lockbox breach: found month {max_month!r} > {last_month!r}")
    return out


def load_trainval_dataset(
    parquet_path: str | Path | None = None,
    columns: Sequence[str] | None = None,
    *,
    include_all_173: bool = False,
    last_month: str = LAST_TRAINVAL_MONTH,
) -> pd.DataFrame:
    """Load frozen dataset-v4 rows for Jan-Jun 2021 (July lockbox strictly excluded).

    Resolution order:
    1. Explicit ``parquet_path`` (read with ``api.read_parquet_robust``).
    2. Staged worker parquet (``/tmp/dataset_v4_trainval_173.parquet`` when
       ``include_all_173=True``, else ``/tmp/dataset_v4_trainval.parquet``) if present.
    3. Canonical ``intraday_vol.api.load_dataset(release="dataset-v4")``.

    ``last_month="2021-07"`` (the single July pass only) needs an explicit ``parquet_path`` or the
    canonical loader: the staged worker files hold January-June only.
    """
    if last_month != LAST_TRAINVAL_MONTH and parquet_path is None:
        staged = STAGED_PARQUET_173 if include_all_173 else STAGED_PARQUET
        if staged.exists():
            raise ValueError(
                f"last_month={last_month!r} needs an explicit parquet_path: the staged {staged} is January-June only"
            )
    if columns is None:
        base_feats = ALL_173_FEATURE_COLUMNS if include_all_173 else FULL_FEATURE_COLUMNS
        req_cols = list(
            dict.fromkeys(
                [*base_feats, "rv_5m", "rv_15m", "rv_30m", *api.TARGET_COLUMNS]
            )
        )
    else:
        req_cols = list(dict.fromkeys(columns))

    default_path = STAGED_PARQUET_173 if include_all_173 else STAGED_PARQUET
    path = Path(parquet_path) if parquet_path is not None else default_path
    if path.exists():
        read_cols = list(dict.fromkeys(["timestamp", "asset", *req_cols]))
        df = api.read_parquet_robust(path, columns=read_cols)
    elif parquet_path is not None:
        raise FileNotFoundError(f"Explicit parquet_path does not exist: {path}")
    else:
        api_cols = [c for c in req_cols if c not in ("timestamp", "asset")]
        df = api.load_dataset(release=api.FEATURE_RELEASE, columns=api_cols).reset_index()

    return enforce_lockbox_guard(df, last_month=last_month)


def scored_mask(df: pd.DataFrame, horizon: int) -> np.ndarray:
    """Boolean mask of rows scored by baseline and regression/v4 at ``horizon``."""
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}, got {horizon!r}")
    valid = df[f"target_valid_h{horizon}"].eq(True).fillna(False).to_numpy(dtype=bool)
    target = df[f"target_h{horizon}"].to_numpy(dtype=np.float64)
    back = df[f"rv_{horizon}m"].to_numpy(dtype=np.float64)
    return valid & np.isfinite(target) & np.isfinite(back)


def liquid_mask(assets: pd.Series | np.ndarray) -> np.ndarray:
    """Boolean mask for the 15 liquid assets (excluding TGP and USX)."""
    arr = np.asarray(assets)
    return ~np.isin(arr, ILLIQUID_ASSETS)


def make_walk_forward_folds(
    df: pd.DataFrame,
    horizon: int,
    val_months: Sequence[str],
    *,
    embargo_minutes: int = EMBARGO_MINUTES,
) -> list[tuple[str, Fold]]:
    """Build scored expanding monthly folds strictly before the July lockbox.

    Every fold's train_mask and val_mask are intersected with ``scored_mask(df, horizon)``
    so training and scoring match ``regression/v4`` row-for-row.
    """
    if any(m >= LOCKBOX_MONTH for m in val_months):
        raise ValueError(f"Lockbox breach: val_months {val_months!r} includes >= {LOCKBOX_MONTH}")
    return _scored_folds(df, horizon, val_months, LOCKBOX_MONTH, embargo_minutes)


def make_final_fold(
    df: pd.DataFrame,
    horizon: int,
    month: str,
    *,
    embargo_minutes: int = EMBARGO_MINUTES,
) -> Fold:
    """The single scored fold of a final pass: train on every month before ``month``, score ``month``.

    ``month="2021-06"`` is the dry run and gives exactly the March-June run's Fold 4;
    ``month="2021-07"`` is the single July pass. Same code either way.
    """
    if month not in ALLOWED_LAST_MONTHS:
        raise ValueError(f"Lockbox breach: a final pass scores {ALLOWED_LAST_MONTHS}, not {month!r}")
    folds = _scored_folds(df, horizon, [month], _next_month(month), embargo_minutes)
    if len(folds) != 1 or folds[0][0] != month:
        raise ValueError(f"H={horizon}: no scored rows for a {month} fold")
    return folds[0][1]


def _scored_folds(
    df: pd.DataFrame,
    horizon: int,
    val_months: Sequence[str],
    test_month: str,
    embargo_minutes: int,
) -> list[tuple[str, Fold]]:
    ts = pd.DatetimeIndex(df["timestamp"])
    raw_folds = monthly_walk_forward_splits(
        ts,
        embargo_minutes=embargo_minutes,
        val_months=list(val_months),
        test_month=test_month,
    )
    ok = scored_mask(df, horizon)
    out: list[tuple[str, Fold]] = []
    for fold in raw_folds:
        month = fold.val_start.tz_convert("America/New_York").strftime("%Y-%m")
        tr = fold.train_mask & ok
        va = fold.val_mask & ok
        if not tr.any() or not va.any():
            continue
        out.append(
            (
                month,
                Fold(
                    train_mask=tr,
                    val_mask=va,
                    train_start=fold.train_start,
                    train_end=fold.train_end,
                    val_start=fold.val_start,
                    val_end=fold.val_end,
                    fold=fold.fold,
                ),
            )
        )
    return out


def make_outer_splits(df: pd.DataFrame, horizon: int) -> list[tuple[str, Fold]]:
    """Outer March-June walk-forward folds."""
    return make_walk_forward_folds(df, horizon, OUTER_MONTHS)


def make_inner_splits(
    df: pd.DataFrame,
    outer_month: str,
    horizon: int,
) -> list[tuple[str, Fold]]:
    """Strict nested inner folds strictly earlier than ``outer_month``."""
    inner_months = [m for m in INNER_POOL_MONTHS if m < outer_month]
    if not inner_months:
        raise ValueError(f"No inner validation months strictly before {outer_month!r}")
    return make_walk_forward_folds(df, horizon, inner_months)


def make_chronological_inner_split(
    df: pd.DataFrame,
    outer_fold: Fold,
    horizon: int,
    *,
    val_frac: float = 0.20,
    embargo_minutes: int = EMBARGO_MINUTES,
) -> list[tuple[str, Fold]]:
    """Split an outer fold's training period chronologically into (1 - val_frac) / val_frac.

    Operates strictly inside ``outer_fold.train_mask`` on unique NY timestamps so all
    assets split at the exact same clock boundary, with an ``embargo_minutes`` gap
    separating the end of inner-train from the start of inner-val.
    """
    if not (0.05 <= val_frac <= 0.50):
        raise ValueError(f"val_frac must be in [0.05, 0.50], got {val_frac!r}")

    base_mask = np.asarray(outer_fold.train_mask, dtype=bool) & scored_mask(df, horizon)
    if not base_mask.any():
        raise ValueError("Outer fold train_mask has no scored rows.")

    ts = pd.DatetimeIndex(df["timestamp"])
    ts_scored = ts[base_mask]
    if len(ts_scored.unique()) < 2:
        raise ValueError("Need at least 2 unique timestamps to create chronological inner split.")

    # Use row-weighted chronological quantile snapped to a timestamp boundary so
    # inner-val is ~val_frac of scored rows while splitting all assets at one clock time.
    ts_sorted = ts_scored.sort_values()
    split_pos = int(np.floor(len(ts_sorted) * (1.0 - val_frac)))
    split_pos = max(1, min(len(ts_sorted) - 1, split_pos))
    val_start = ts_sorted[split_pos]
    train_cutoff = val_start - pd.Timedelta(minutes=embargo_minutes)

    in_tr = base_mask & np.asarray(ts < train_cutoff)
    in_va = base_mask & np.asarray(ts >= val_start)
    if not in_tr.any() or not in_va.any():
        raise ValueError(
            f"Chronological inner split produced empty partition (val_frac={val_frac}, embargo={embargo_minutes}m)."
        )
    assert not (in_tr & in_va).any(), "Chronological inner train and val masks overlap."
    gap = ts[in_va].min() - ts[in_tr].max()
    assert gap >= pd.Timedelta(minutes=embargo_minutes), (
        f"Chronological inner embargo violated: gap={gap} < {embargo_minutes}m"
    )

    label = f"chrono_{int(round((1.0 - val_frac) * 100))}_{int(round(val_frac * 100))}"
    return [
        (
            label,
            Fold(
                train_mask=in_tr,
                val_mask=in_va,
                train_start=ts[in_tr].min(),
                train_end=ts[in_tr].max(),
                val_start=ts[in_va].min(),
                val_end=ts[in_va].max(),
                fold=0,
            ),
        )
    ]
