"""Fit separate ticker models and assemble one forecast for a validation fold."""

import logging

import pandas as pd

from xgb_baseline.model_cache import load_or_train_model
from xgb_baseline.training import predict


logger = logging.getLogger(__name__)


def predict_per_ticker(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    *,
    horizon: int,
    fold_number: int,
    include_quotes: bool,
    representation: str,
) -> pd.Series:
    """Predict each validation row with a model fitted only on its ticker's training rows."""
    if not train_x.index.equals(train_y.index):
        raise ValueError("Training features and targets must have identical rows in the same order.")
    if train_x.index.get_level_values("asset").hasnans or val_x.index.get_level_values("asset").hasnans:
        raise ValueError("Every row needs an asset for per-ticker prediction.")
    train_groups = train_x.groupby(level="asset", sort=False, observed=True).indices
    val_groups = val_x.groupby(level="asset", sort=False, observed=True).indices
    unseen = val_groups.keys() - train_groups.keys()
    if unseen:
        raise ValueError(f"Validation tickers without training rows: {sorted(unseen)}")
    if not val_groups:
        return pd.Series(index=val_x.index, dtype="float32", name="predicted_log_rv")

    forecasts = []
    for count, (ticker, val_positions) in enumerate(val_groups.items(), start=1):
        logger.info("Fold %d | %s | per-ticker model %d/%d (%s)",
                    fold_number, representation, count, len(val_groups), ticker)
        train_positions = train_groups[ticker]
        model, _, _ = load_or_train_model(
            train_x.iloc[train_positions], train_y.iloc[train_positions],
            horizon=horizon, fold_number=fold_number, include_quotes=include_quotes,
            representation=representation, ticker=str(ticker),
        )
        forecasts.append(predict(model, val_x.iloc[val_positions]))

    return pd.concat(forecasts, verify_integrity=True).loc[val_x.index]
