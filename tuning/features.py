"""Zero-leakage fold-local feature and target preprocessing for tree tuning.

Every statistic (per-asset target mean, per-asset feature mean/std, ticker
vocabulary) is fitted exclusively on training rows of the fold. Unseen
validation tickers (e.g. COIN in April) fall back cleanly to pooled training
statistics (and all-zero one-hot indicators or NaN native category).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

PASSTHROUGH_COLUMNS: frozenset[str] = frozenset(
    {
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
    }
)
MIN_ASSET_ROWS: int = 2000
Z_SUFFIX: str = "_z_by_ticker"


@dataclass(frozen=True)
class FoldDesign:
    """Fold-local training and validation matrices ready for XGBoost/LightGBM."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val_raw: np.ndarray
    val_offset: np.ndarray  # added back to model predictions to recover raw log-RV
    enable_categorical: bool


def _fit_target_offsets(
    train_y: np.ndarray,
    train_assets: np.ndarray,
    val_assets: np.ndarray,
    *,
    min_asset_rows: int = MIN_ASSET_ROWS,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-asset training target means with pooled fallback for thin/unseen tickers."""
    pooled = float(np.mean(train_y))
    df_tr = pd.DataFrame({"asset": train_assets, "y": train_y})
    stats = df_tr.groupby("asset", sort=False)["y"].agg(["count", "mean"])
    mean_map = {
        asset: float(row["mean"]) if int(row["count"]) >= min_asset_rows else pooled
        for asset, row in stats.iterrows()
    }
    tr_off = np.fromiter((mean_map.get(a, pooled) for a in train_assets), dtype=np.float64, count=len(train_assets))
    va_off = np.fromiter((mean_map.get(a, pooled) for a in val_assets), dtype=np.float64, count=len(val_assets))
    return tr_off, va_off


def _append_per_ticker_zscores(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_assets: np.ndarray,
    val_assets: np.ndarray,
    feature_cols: Sequence[str],
    *,
    min_asset_rows: int = MIN_ASSET_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append fold-local per-ticker z-scores (float32) strictly from training rows."""
    cont = [c for c in feature_cols if c not in PASSTHROUGH_COLUMNS]
    if not cont:
        return train_df, val_df

    tr_vals = train_df[cont].to_numpy(dtype=np.float64, copy=False)
    va_vals = val_df[cont].to_numpy(dtype=np.float64, copy=False)

    # Pooled fallback statistics across training rows
    with np.errstate(invalid="ignore"):
        pooled_mean = np.nanmean(tr_vals, axis=0)
        pooled_std = np.nanstd(tr_vals, axis=0, ddof=0)
    pooled_mean = np.where(np.isfinite(pooled_mean), pooled_mean, 0.0)
    pooled_std = np.where(np.isfinite(pooled_std) & (pooled_std > 1e-12), pooled_std, np.nan)

    unique_tr = np.unique(train_assets)
    means_by_asset: dict[str, np.ndarray] = {}
    stds_by_asset: dict[str, np.ndarray] = {}
    for asset in unique_tr:
        m = train_assets == asset
        if int(m.sum()) < min_asset_rows:
            means_by_asset[str(asset)] = pooled_mean
            stds_by_asset[str(asset)] = pooled_std
        else:
            sub = tr_vals[m]
            with np.errstate(invalid="ignore"):
                mu = np.nanmean(sub, axis=0)
                sd = np.nanstd(sub, axis=0, ddof=0)
            mu = np.where(np.isfinite(mu), mu, pooled_mean)
            sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, np.nan)
            means_by_asset[str(asset)] = mu
            stds_by_asset[str(asset)] = sd

    def transform(vals: np.ndarray, assets: np.ndarray) -> np.ndarray:
        out = np.empty(vals.shape, dtype=np.float32)
        for asset in np.unique(assets):
            m = assets == asset
            mu = means_by_asset.get(str(asset), pooled_mean)
            sd = stds_by_asset.get(str(asset), pooled_std)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[m] = ((vals[m] - mu) / sd).astype(np.float32)
        return out

    z_cols = [f"{c}{Z_SUFFIX}" for c in cont]
    tr_z = pd.DataFrame(transform(tr_vals, train_assets), columns=z_cols, index=train_df.index)
    va_z = pd.DataFrame(transform(va_vals, val_assets), columns=z_cols, index=val_df.index)
    return (
        pd.concat([train_df, tr_z], axis=1),
        pd.concat([val_df, va_z], axis=1),
    )


def _append_ticker_encoding(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    train_assets: np.ndarray,
    val_assets: np.ndarray,
    ticker_encoding: str,
    *,
    ticker_dropout: float = 0.0,
    dropout_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Attach fold-local ticker encoding without pandas deprecation warnings.

    When ``ticker_dropout > 0`` (training rows only), a deterministic random
    fraction of training ticker identities are masked (``NaN`` for ``native_cat``,
    all-zeros for ``onehot``) so the tree's missing-ticker branch learns a
    calibrated generic cross-asset forecast for unseen listings (e.g., April COIN)
    and leave-one-asset-out evaluation. Validation rows are never masked.
    """
    if not (0.0 <= ticker_dropout < 1.0):
        raise ValueError(f"ticker_dropout must be in [0.0, 1.0), got {ticker_dropout!r}")
    if ticker_encoding == "none":
        return X_train, X_val, False

    vocab = sorted({str(a) for a in train_assets})
    drop_mask = (
        np.random.default_rng(dropout_seed).random(len(train_assets)) < ticker_dropout
        if ticker_dropout > 0.0
        else None
    )
    if ticker_encoding == "onehot":
        cols = [f"ticker_{a}" for a in vocab]
        tr_dum = pd.get_dummies(pd.Series(train_assets, index=X_train.index), prefix="ticker", dtype=np.uint8)
        va_dum = pd.get_dummies(pd.Series(val_assets, index=X_val.index), prefix="ticker", dtype=np.uint8)
        tr_dum = tr_dum.reindex(columns=cols, fill_value=np.uint8(0))
        va_dum = va_dum.reindex(columns=cols, fill_value=np.uint8(0))
        if drop_mask is not None:
            tr_dum.loc[drop_mask, :] = np.uint8(0)
        return pd.concat([X_train, tr_dum], axis=1), pd.concat([X_val, va_dum], axis=1), False

    if ticker_encoding == "native_cat":
        cat_type = pd.CategoricalDtype(categories=vocab, ordered=False)
        if drop_mask is not None:
            tr_clean = [
                None if (drop_mask[i] or str(a) not in vocab) else str(a)
                for i, a in enumerate(train_assets)
            ]
        else:
            tr_clean = [str(a) if str(a) in vocab else None for a in train_assets]
        va_clean = [str(a) if str(a) in vocab else None for a in val_assets]
        X_train = X_train.copy()
        X_val = X_val.copy()
        X_train["asset_cat"] = pd.Series(tr_clean, index=X_train.index, dtype=cat_type)
        X_val["asset_cat"] = pd.Series(va_clean, index=X_val.index, dtype=cat_type)
        return X_train, X_val, True

    raise ValueError(
        f"Unknown ticker_encoding {ticker_encoding!r}; choose 'none', 'onehot', or 'native_cat'."
    )


TARGET_MODES: tuple[str, ...] = ("log_rv", "raw", "within")


def normalize_target_mode(target_mode: str) -> str:
    """Normalize target_mode to canonical names ('log_rv' or 'within').

    In dataset-v4, ``target_h{H}`` is already ``log(RV_{t,t+H} + 1e-5)``.
    ``"log_rv"`` (previously aliased as ``"raw"``) trains directly on this
    stored log-RV target without per-asset demeaning, on the exact same
    ``log(RV + 1e-5)`` scale used by ``baseline/`` and ``regression/v4/``.
    ``"within"`` subtracts fold-local per-asset training means and adds them
    back at prediction time.
    """
    if target_mode in ("log_rv", "raw"):
        return "log_rv"
    if target_mode == "within":
        return "within"
    raise ValueError(
        f"Unknown target_mode {target_mode!r}; choose 'log_rv' (alias 'raw') or 'within'."
    )


def build_fold_design(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    horizon: int,
    feature_cols: Sequence[str],
    *,
    target_mode: str = "log_rv",
    representation: str = "v4_raw",
    ticker_encoding: str = "none",
    ticker_dropout: float = 0.0,
    dropout_seed: int = 42,
    min_asset_rows: int = MIN_ASSET_ROWS,
) -> FoldDesign:
    """Build leak-free float32 training and validation matrices for one fold."""
    mode = normalize_target_mode(target_mode)
    if representation not in ("v4_raw", "v4_raw_plus_z"):
        raise ValueError(f"Unknown representation {representation!r}; choose 'v4_raw' or 'v4_raw_plus_z'.")

    cols = list(feature_cols)
    target_col = f"target_h{horizon}"

    tr_idx = np.flatnonzero(train_mask)
    va_idx = np.flatnonzero(val_mask)
    train_assets = df["asset"].iloc[tr_idx].to_numpy()
    val_assets = df["asset"].iloc[va_idx].to_numpy()

    X_train = df.iloc[tr_idx][cols].astype(np.float32).reset_index(drop=True)
    X_val = df.iloc[va_idx][cols].astype(np.float32).reset_index(drop=True)

    if representation == "v4_raw_plus_z":
        X_train, X_val = _append_per_ticker_zscores(
            X_train,
            X_val,
            train_assets,
            val_assets,
            cols,
            min_asset_rows=min_asset_rows,
        )

    X_train, X_val, enable_cat = _append_ticker_encoding(
        X_train,
        X_val,
        train_assets,
        val_assets,
        ticker_encoding,
        ticker_dropout=ticker_dropout,
        dropout_seed=dropout_seed,
    )

    y_train_raw = df[target_col].iloc[tr_idx].to_numpy(dtype=np.float64)
    y_val_raw = df[target_col].iloc[va_idx].to_numpy(dtype=np.float64)

    if mode == "within":
        tr_off, va_off = _fit_target_offsets(
            y_train_raw, train_assets, val_assets, min_asset_rows=min_asset_rows
        )
        y_train = (y_train_raw - tr_off).astype(np.float32)
        val_offset = va_off
    else:
        y_train = y_train_raw.astype(np.float32)
        val_offset = np.zeros(len(y_val_raw), dtype=np.float64)

    return FoldDesign(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val_raw=y_val_raw,
        val_offset=val_offset,
        enable_categorical=enable_cat,
    )
