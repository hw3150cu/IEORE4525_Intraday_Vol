"""Refit the locked XGBoost winner for each requested horizon and score July 2021."""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# Support running this file directly from an IDE or the command line.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xgb_baseline.evaluation import matched_forecasts, score_matched_forecasts
from intraday_vol import api
from xgb_baseline.graphic_tables import results_directory
from xgb_baseline.inputs import RELEASES, feature_columns, load_panel, prepare_inputs
from xgb_baseline.model_cache import load_or_train_model
from xgb_baseline.representations import iter_feature_representations, ticker_indicators
from xgb_baseline.training import MODEL_PARAMS, predict
from intraday_vol.validation.walk_forward import monthly_walk_forward_splits


TEST_MONTH = "2021-07"
REPRESENTATION = "raw_plus_normalized"
LOCKED_TICKER_IDS = {5: True, 15: False, 30: False}
LOCKED_PARAMS = {
    "objective": "reg:squarederror",
    "max_depth": 3,
    "n_estimators": 250,
    "learning_rate": 0.05,
    "min_child_weight": 20,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "random_state": 42,
    "tree_method": "hist",
    "device": "cpu",
}


def main(horizon: int = 15, *, release: str = api.FEATURE_RELEASE) -> None:
    """Score one locked winner and its same-horizon historical baseline on matched July rows."""
    if horizon not in LOCKED_TICKER_IDS:
        raise ValueError(f"No locked July model for horizon {horizon}.")
    if MODEL_PARAMS != LOCKED_PARAMS:
        raise ValueError("Training parameters have changed since the July model was locked.")
    include_ids = LOCKED_TICKER_IDS[horizon]
    target = f"target_h{horizon}"
    forecast_name = f"Pooled XGBoost (raw + normalized, with quotes, ID {'on' if include_ids else 'off'})"
    logging.info("Loading %s target rows and quote-inclusive predictors for %d minutes...", release, horizon)
    panel = prepare_inputs(load_panel(release=release), horizon=horizon, include_quotes=True, release=release)
    splits = monthly_walk_forward_splits(
        panel.index.get_level_values("timestamp"), val_months=[TEST_MONTH], embargo_minutes=horizon,
    )
    if len(splits) != 1:
        raise ValueError("Both pre-July training history and July target rows are required.")
    split = splits[0]
    columns = list(feature_columns(release=release, include_quotes=True))
    train_x = panel.loc[split.train_mask, columns]
    train_y = panel.loc[split.train_mask, target]
    test_x = panel.loc[split.val_mask, columns]
    actual = panel.loc[split.val_mask, target]
    trailing_rv = panel.loc[split.val_mask, f"rv_{horizon}m"]
    del panel
    logging.info("Training on %s rows (%s through %s), testing on %s eligible rows (%s through %s).",
                 f"{len(train_y):,}", split.train_start, split.train_end,
                 f"{len(actual):,}", split.val_start, split.val_end)
    logging.info("Fitting per-ticker normalization from the training rows...")
    variants = iter_feature_representations(train_x, test_x)
    train_features, test_features = next((x, v) for name, x, v in variants if name == REPRESENTATION)
    variants.close()
    del train_x, test_x
    if include_ids:
        train_ids, test_ids = ticker_indicators(train_features.index, test_features.index)
        train_features = pd.concat([train_features, train_ids], axis=1)
        test_features = pd.concat([test_features, test_ids], axis=1)
    model, model_path, cache_hit = load_or_train_model(
        train_features, train_y, horizon=horizon, final_test_month=TEST_MONTH, include_quotes=True,
        representation=REPRESENTATION, include_ticker_ids=include_ids,
    )
    del train_features
    logging.info("%s final model with %d predictors. Forecasting July...", "Loaded" if cache_hit else "Fitted",
                 test_features.shape[1])
    forecast = predict(model, test_features)
    matched = matched_forecasts(actual, {forecast_name: forecast}, trailing_rv)
    scores = score_matched_forecasts(matched)
    scores.insert(0, "period", TEST_MONTH)
    results = results_directory(release)
    results.mkdir(parents=True, exist_ok=True)
    prefix = f"holdout_{TEST_MONTH}_h{horizon}"
    matched.to_parquet(results / f"{prefix}_predictions.parquet")
    scores.to_csv(results / f"{prefix}_metrics.csv", index=False)
    print(f"\n{horizon}-minute July holdout on {len(matched):,} matched rows across "
          f"{matched.index.get_level_values('asset').nunique()} tickers")
    print(scores.to_string(index=False, float_format="{:.6f}".format))
    print(f"\nFinal model saved to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, nargs="+", choices=sorted(LOCKED_TICKER_IDS), default=[15])
    parser.add_argument("--release", choices=RELEASES, default=api.FEATURE_RELEASE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    for horizon in args.horizon:
        main(horizon, release=args.release)
