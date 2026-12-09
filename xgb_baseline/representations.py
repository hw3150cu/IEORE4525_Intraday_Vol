"""Fold-specific feature representations for the pooled XGBoost experiments."""

from collections.abc import Iterator

import numpy as np
import pandas as pd


# Calendar encodings, the number of available peer tickers, and staleness flags keep their units.
PASSTHROUGH = {
    "minutes_since_open", "day_of_week", "tod_sin", "tod_cos", "tod_sin2",
    "tod_cos2", "tod_sin3", "tod_cos3", "xasset_count",
    "Trade Stale Indicator", "Bid-Ask Stale Indicator",
}
Z_SUFFIX = "_z_by_ticker"


def ticker_indicators(
    train_index: pd.MultiIndex, val_index: pd.MultiIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode observed training tickers in both splits. Unseen validation tickers get all zeros."""
    train_assets = train_index.get_level_values("asset")
    val_assets = val_index.get_level_values("asset")
    if train_assets.hasnans or val_assets.hasnans:
        raise ValueError("Ticker indicators require a nonmissing asset on every row.")
    columns = [f"ticker_{asset}" for asset in sorted(train_assets.unique().tolist())]

    def encode(assets: pd.Index, index: pd.MultiIndex) -> pd.DataFrame:
        indicators = pd.get_dummies(pd.Series(assets, index=index), prefix="ticker", dtype=np.uint8)
        return indicators.reindex(columns=columns, fill_value=np.uint8(0))

    return encode(train_assets, train_index), encode(val_assets, val_index)


def _z_scores(frame: pd.DataFrame, means: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    tickers = frame.index.get_level_values("asset")
    ticker_positions = means.index.get_indexer(tickers)
    if tickers.hasnans or (ticker_positions < 0).any():
        raise ValueError("Every predictor row needs a ticker with fitted or pooled training statistics.")
    scores = np.empty((len(frame), len(means.columns)), dtype=np.float32, order="F")
    # Transform a column at a time to avoid expanding two full matrices of statistics.
    for i, name in enumerate(means.columns):
        values = frame[name].to_numpy(dtype=np.float64, na_value=np.nan)
        centers = means[name].to_numpy()[ticker_positions]
        divisors = scales[name].to_numpy()[ticker_positions]
        np.divide(values - centers, divisors, out=scores[:, i])
    return pd.DataFrame(scores, index=frame.index, columns=means.columns)


def _replace_with_scores(frame: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    columns = {}
    for name in frame:
        if name in scores:
            columns[name + Z_SUFFIX] = scores[name]
        else:
            columns[name] = frame[name]
    return pd.DataFrame(columns, index=frame.index, copy=False)


def iter_feature_representations(
    train_x: pd.DataFrame, val_x: pd.DataFrame,
) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield raw, per-ticker normalized, and combined predictors for a single fold.

    Estimate means and population standard deviations on training rows. An unseen
    validation ticker uses pooled training statistics. A zero or missing training
    scale produces a missing z-score. The asset index is used only for lookups.
    """
    if not train_x.columns.equals(val_x.columns):
        raise ValueError("Training and validation predictor columns must match in order.")
    yield "raw", train_x, val_x

    continuous = [name for name in train_x.select_dtypes(include="floating") if name not in PASSTHROUGH]
    grouped = train_x.groupby(level="asset", sort=False, observed=True)[continuous]
    means = grouped.mean()
    scales = grouped.std(ddof=0)
    unseen = val_x.index.get_level_values("asset").unique().difference(means.index)
    if len(unseen):
        # Use training rows across all tickers, weighted equally by row.
        pooled_mean = {}
        pooled_std = {}
        for name in continuous:
            values = train_x[name].astype("float64")
            pooled_mean[name] = values.mean()
            pooled_std[name] = values.std(ddof=0)
        for ticker in unseen:
            means.loc[ticker] = pooled_mean
            scales.loc[ticker] = pooled_std

    scales = scales.mask(scales == 0)
    train_z = _z_scores(train_x, means, scales)
    val_z = _z_scores(val_x, means, scales)
    yield "normalized", _replace_with_scores(train_x, train_z), _replace_with_scores(val_x, val_z)

    yield (
        "raw_plus_normalized",
        pd.concat([train_x, train_z.add_suffix(Z_SUFFIX)], axis=1),
        pd.concat([val_x, val_z.add_suffix(Z_SUFFIX)], axis=1),
    )
