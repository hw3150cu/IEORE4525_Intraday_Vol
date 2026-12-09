from __future__ import annotations

import sys

import pandas as pd
from tqdm import tqdm

try:
    from xgboost import XGBRegressor
    from xgboost.callback import TrainingCallback
except ModuleNotFoundError:
    def XGBRegressor(*args, **kwargs):  # type: ignore[no-redef]
        raise ModuleNotFoundError("Install xgboost (pip install -r xgb_baseline/requirements.txt) to train models.")

    TrainingCallback = object  # type: ignore[assignment]


MODEL_PARAMS = {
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


class _RoundProgress(TrainingCallback):
    def __init__(self, bar):
        self.bar = bar

    def after_iteration(self, model, epoch, evals_log):
        self.bar.update(1)
        return False


def _fit_with_progress(model, features, targets):
    rounds = model.get_num_boosting_rounds()
    with tqdm(
        total=rounds, desc="Boosting", unit="round", file=sys.stdout,
        miniters=max(1, (rounds + 9) // 10), mininterval=0, ascii=True,
    ) as bar:
        original_callbacks = model.callbacks
        model.callbacks = [*(original_callbacks or ()), _RoundProgress(bar)]
        try:
            return model.fit(features, targets)
        finally:
            # Keep the live console stream out of the estimator and its pickle.
            model.callbacks = original_callbacks


def train_model(train_features: pd.DataFrame, train_targets: pd.Series) -> XGBRegressor:
    """Fit a fresh pooled regressor on one fold's aligned predictors and log-RV labels."""
    if not train_features.index.equals(train_targets.index):
        raise ValueError("Training features and targets must have identical rows in the same order.")
    if train_features.columns.str.startswith(("target_", "rv_h")).any():
        raise ValueError("Remove forward targets, realized outcomes, and validity flags from the predictors.")

    model = XGBRegressor(**MODEL_PARAMS)
    return _fit_with_progress(model, train_features, train_targets)


def predict(model: XGBRegressor, features: pd.DataFrame) -> pd.Series:
    """Predict log realized volatility with the training columns and retain the input row index."""
    predictions = model.predict(features, validate_features=True)
    return pd.Series(predictions, index=features.index, name="predicted_log_rv")
