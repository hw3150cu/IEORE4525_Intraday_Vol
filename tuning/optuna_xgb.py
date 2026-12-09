"""Reproducible strict-nested Optuna XGBoost tuner on frozen dataset-v4.

Design invariants:
- July 2021 is NEVER loaded (enforced by ``tuning.splits.load_trainval_dataset``).
- Strict nested walk-forward: for each outer month k in {Mar, Apr, May, Jun},
  Optuna tunes ONLY on expanding inner folds strictly before k (< k).
- Primary objective: minimize Liquid-15 RMSE on log-RV (monotonically identical
  to maximizing Liquid-15 OOS R^2 vs the historical-volatility baseline).
- Continuous & log-scaled Optuna search space:
  - Continuous log-scale: min_child_weight, gamma, reg_alpha, reg_lambda, learning_rate
  - Continuous linear-scale: colsample_bytree, colsample_bylevel, colsample_bynode,
    subsample, huber_slope
  - Integer / discrete: max_depth, max_leaves (log), max_bin ({128, 256, 512})
- Two-level early stopping:
  1. XGBoost early_stopping_rounds=100 (configurable) on inner validation Liquid-15 RMSE.
  2. Optuna MedianPruner + NoImprovementStopper(patience, min_delta).
- Reproducibility: deterministic TPESampler(seed=...), XGBoost random_state, SQLite
  study persistence (supports resuming a 50-trial pilot into 100+ trials seamlessly).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import resource
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import optuna
import pandas as pd
from xgboost import XGBRegressor
from xgboost.callback import LearningRateScheduler

from intraday_vol.validation.walk_forward import Fold
from tuning.features import (
    TARGET_MODES,
    FoldDesign,
    build_fold_design,
    normalize_target_mode,
)
from tuning.metrics import (
    baseline_log_rv,
    diebold_mariano,
    equal_asset_oos_r2,
    equal_asset_r2_weights,
    evaluate_all_and_liquid,
    turbulent_day_residuals,
)
from tuning.splits import (
    ALL_173_FEATURE_COLUMNS,
    FULL_FEATURE_COLUMNS,
    HORIZONS,
    PRUNED_FEATURE_COLUMNS,
    feature_columns_for_set,
    liquid_mask,
    load_trainval_dataset,
    make_chronological_inner_split,
    make_inner_splits,
    make_outer_splits,
)

MAX_CORES: int = 6
OBJECTIVE_SLICES: tuple[str, ...] = ("equal_17", "all_17", "liquid_15")
INNER_SPLIT_MODES: tuple[str, ...] = ("expanding_monthly", "chrono_80_20")
FEATURE_SET_MODES: tuple[str, ...] = ("auto", "all_173", "full_123", "pruned_no_zero_fams")
SEARCH_SPACES: tuple[str, ...] = ("wave3", "wave4")
TRAIN_WEIGHT_MODES: tuple[str, ...] = ("uniform", "equal_17")
LR_SCHEDULES: tuple[str, ...] = ("constant", "cosine", "exponential")
_NON_XGB_PARAM_KEYS: frozenset[str] = frozenset({"lr_schedule", "lr_end_ratio", "schedule_rounds"})


class NoImprovementStopper:
    """Optuna study callback that stops once ``patience`` completed trials fail to improve.

    If ``min_trials > 0``, stopping is deferred until at least ``min_trials``
    completed trials exist in the study (so warm-up/startup trials never cause
    premature termination under tighter patience values such as 15).
    """

    def __init__(self, patience: int = 25, min_delta: float = 1e-4, min_trials: int = 0) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.min_trials = int(min_trials)
        self.best_value: float | None = None
        self.stalled_trials: int = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if self.patience <= 0 or trial.state != optuna.trial.TrialState.COMPLETE:
            return
        val = float(trial.value)
        if self.best_value is None or val < (self.best_value - self.min_delta):
            self.best_value = val
            self.stalled_trials = 0
        else:
            self.stalled_trials += 1
            completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
            if completed >= self.min_trials and self.stalled_trials >= self.patience:
                study.stop()


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_lr_callbacks(xgb_params: dict[str, Any]) -> list[LearningRateScheduler]:
    """Build an XGBoost LearningRateScheduler callback if lr_schedule != 'constant'.

    The decay curve is anchored to ``schedule_rounds`` (the sampled nominal
    ``n_estimators`` budget) so refitting on 100% of Outer Train for ``n_trees``
    replays the exact same per-round learning-rate trajectory seen during inner CV.
    """
    schedule = str(xgb_params.get("lr_schedule", "constant"))
    if schedule == "constant":
        return []
    lr_start = float(xgb_params["learning_rate"])
    lr_end_ratio = float(xgb_params.get("lr_end_ratio", 0.3))
    total_rounds = max(2, int(xgb_params.get("schedule_rounds", xgb_params.get("n_estimators", 500))))
    lr_end = lr_start * lr_end_ratio

    if schedule == "cosine":
        def lr_fn(epoch: int) -> float:
            progress = min(1.0, max(0.0, epoch / float(total_rounds - 1)))
            return float(lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * progress)))
    elif schedule == "exponential":
        def lr_fn(epoch: int) -> float:
            progress = min(1.0, max(0.0, epoch / float(total_rounds - 1)))
            return float(lr_start * (lr_end_ratio ** progress))
    else:
        raise ValueError(f"Unknown lr_schedule {schedule!r}; choose from {LR_SCHEDULES}.")

    return [LearningRateScheduler(lr_fn)]


def _prepare_xgb_fit_kwargs(
    xgb_params: dict[str, Any],
    *,
    n_estimators: int,
    n_jobs: int,
    seed: int,
    enable_categorical: bool,
    early_stopping_rounds: int | None = None,
) -> dict[str, Any]:
    """Strip non-XGBoost meta keys, attach LR scheduler callbacks, and return XGBRegressor kwargs."""
    callbacks = build_lr_callbacks(xgb_params)
    fit_params = {k: v for k, v in xgb_params.items() if k not in _NON_XGB_PARAM_KEYS}
    fit_params["n_estimators"] = int(n_estimators)
    fit_params["n_jobs"] = int(n_jobs)
    fit_params["random_state"] = int(seed)
    fit_params["enable_categorical"] = bool(enable_categorical)
    if early_stopping_rounds is not None:
        fit_params["early_stopping_rounds"] = int(early_stopping_rounds)
        fit_params["eval_metric"] = "rmse"
    if callbacks:
        fit_params["callbacks"] = callbacks
    return fit_params


def suggest_xgb_params(
    trial: optuna.Trial,
    *,
    search_space: str = "wave3",
    allow_huber: bool = True,
    allow_pruned: bool = True,
    feature_set_mode: str = "auto",
    n_estimators_min: int | None = None,
    n_estimators_max: int | None = None,
    n_estimators_step: int | None = None,
    lr_min: float | None = None,
    lr_max: float | None = None,
    allow_lr_decay: bool = False,
) -> tuple[dict[str, Any], str]:
    """Sample continuous + log-scaled XGBoost hyperparameters and feature-set choice."""
    if feature_set_mode not in FEATURE_SET_MODES:
        raise ValueError(f"Unknown feature_set_mode {feature_set_mode!r}; choose from {FEATURE_SET_MODES}.")
    if search_space not in SEARCH_SPACES:
        raise ValueError(f"Unknown search_space {search_space!r}; choose from {SEARCH_SPACES}.")

    if search_space == "wave4":
        depth_hi = 12
        leaves_hi = 384
        mcw_lo, mcw_hi = 20.0, 1500.0
        col_tree_lo, col_tree_hi = 0.12, 0.65
        col_lvl_lo = 0.25
        lam_hi = 300.0
        max_bin_choices = [64, 128, 256, 512]
        n_est_lo = 1000 if n_estimators_min is None else int(n_estimators_min)
        n_est_hi = 2500 if n_estimators_max is None else int(n_estimators_max)
        n_est_step = 100 if n_estimators_step is None else int(n_estimators_step)
        eff_lr_min = 0.003 if lr_min is None else float(lr_min)
        eff_lr_max = 0.04 if lr_max is None else float(lr_max)
        eff_allow_huber = False
    else:
        depth_hi = 10
        leaves_hi = 256
        mcw_lo, mcw_hi = 10.0, 500.0
        col_tree_lo, col_tree_hi = 0.25, 0.90
        col_lvl_lo = 0.40
        lam_hi = 100.0
        max_bin_choices = [128, 256, 512]
        n_est_lo = 250 if n_estimators_min is None else int(n_estimators_min)
        n_est_hi = 1000 if n_estimators_max is None else int(n_estimators_max)
        n_est_step = 50 if n_estimators_step is None else int(n_estimators_step)
        eff_lr_min = 0.01 if lr_min is None else float(lr_min)
        eff_lr_max = 0.08 if lr_max is None else float(lr_max)
        eff_allow_huber = bool(allow_huber)

    grow_policy = trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"])
    if grow_policy == "depthwise":
        max_depth = trial.suggest_int("max_depth", 3, depth_hi)
        max_leaves = 0
    else:
        max_depth = 0
        max_leaves = trial.suggest_int("max_leaves", 16, leaves_hi, log=True)

    objective = (
        trial.suggest_categorical("objective", ["reg:squarederror", "reg:pseudohubererror"])
        if eff_allow_huber
        else "reg:squarederror"
    )

    n_est = trial.suggest_int("n_estimators", n_est_lo, n_est_hi, step=n_est_step)
    params: dict[str, Any] = {
        "objective": objective,
        "grow_policy": grow_policy,
        "max_depth": max_depth,
        "max_leaves": max_leaves,
        "n_estimators": n_est,
        "min_child_weight": trial.suggest_float("min_child_weight", mcw_lo, mcw_hi, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 2.0, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", col_tree_lo, col_tree_hi),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", col_lvl_lo, 1.0),
        "colsample_bynode": trial.suggest_float("colsample_bynode", 0.40, 1.0),
        "subsample": trial.suggest_float("subsample", 0.55, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 20.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, lam_hi, log=True),
        "learning_rate": trial.suggest_float("learning_rate", eff_lr_min, eff_lr_max, log=True),
        "max_bin": trial.suggest_categorical("max_bin", max_bin_choices),
        "tree_method": "hist",
        "device": "cpu",
    }
    if objective == "reg:pseudohubererror":
        params["huber_slope"] = trial.suggest_float("huber_slope", 0.5, 2.0)

    if allow_lr_decay:
        lr_schedule = trial.suggest_categorical("lr_schedule", list(LR_SCHEDULES))
        params["lr_schedule"] = lr_schedule
        params["schedule_rounds"] = int(n_est)
        if lr_schedule != "constant":
            params["lr_end_ratio"] = trial.suggest_float("lr_end_ratio", 0.15, 0.70)

    if feature_set_mode == "auto":
        feature_set = (
            trial.suggest_categorical("feature_set", ["full_123", "pruned_no_zero_fams"])
            if allow_pruned
            else "full_123"
        )
    else:
        feature_set = feature_set_mode
    return params, feature_set


def params_from_trial_dict(
    trial_params: dict[str, Any],
    *,
    default_feature_set: str = "full_123",
) -> tuple[dict[str, Any], str]:
    """Reconstruct XGBRegressor kwargs and feature_set from a saved Optuna trial params dict."""
    grow_policy = trial_params["grow_policy"]
    objective = trial_params.get("objective", "reg:squarederror")
    n_est = int(trial_params.get("n_estimators", 500))
    params: dict[str, Any] = {
        "objective": objective,
        "grow_policy": grow_policy,
        "max_depth": int(trial_params["max_depth"]) if grow_policy == "depthwise" else 0,
        "max_leaves": int(trial_params["max_leaves"]) if grow_policy == "lossguide" else 0,
        "n_estimators": n_est,
        "min_child_weight": float(trial_params["min_child_weight"]),
        "gamma": float(trial_params["gamma"]),
        "colsample_bytree": float(trial_params["colsample_bytree"]),
        "colsample_bylevel": float(trial_params["colsample_bylevel"]),
        "colsample_bynode": float(trial_params["colsample_bynode"]),
        "subsample": float(trial_params["subsample"]),
        "reg_alpha": float(trial_params["reg_alpha"]),
        "reg_lambda": float(trial_params["reg_lambda"]),
        "learning_rate": float(trial_params["learning_rate"]),
        "max_bin": int(trial_params["max_bin"]),
        "tree_method": "hist",
        "device": "cpu",
    }
    if objective == "reg:pseudohubererror":
        params["huber_slope"] = float(trial_params["huber_slope"])
    if "lr_schedule" in trial_params:
        lr_schedule = str(trial_params["lr_schedule"])
        params["lr_schedule"] = lr_schedule
        params["schedule_rounds"] = n_est
        if lr_schedule != "constant":
            params["lr_end_ratio"] = float(trial_params["lr_end_ratio"])
    feature_set = str(trial_params.get("feature_set", default_feature_set))
    return params, feature_set


def _slice_design_columns(design: FoldDesign, feature_set: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select full, 173, or pruned columns from a cached FoldDesign without duplicating data."""
    if feature_set in ("full_123", "all_173"):
        return design.X_train, design.X_val
    keep_base = set(PRUNED_FEATURE_COLUMNS)
    keep_cols = [
        c
        for c in design.X_train.columns
        if c in keep_base
        or (c.endswith("_z_by_ticker") and c[: -len("_z_by_ticker")] in keep_base)
        or c.startswith("ticker_")
        or c == "asset_cat"
    ]
    return design.X_train[keep_cols], design.X_val[keep_cols]


def _compute_train_weights(
    df: pd.DataFrame,
    tr_mask: np.ndarray,
    horizon: int,
    train_weight_mode: str,
) -> np.ndarray | None:
    """Compute fold-local training sample weights strictly from training rows."""
    if train_weight_mode == "uniform":
        return None
    if train_weight_mode == "equal_17":
        tr_y = df.loc[tr_mask, f"target_h{horizon}"].to_numpy(dtype=np.float64)
        tr_base = baseline_log_rv(df.loc[tr_mask, f"rv_{horizon}m"])
        tr_assets = df.loc[tr_mask, "asset"].to_numpy()
        return equal_asset_r2_weights(tr_y, tr_base, tr_assets)
    raise ValueError(
        f"Unknown train_weight_mode {train_weight_mode!r}; choose from {TRAIN_WEIGHT_MODES}."
    )


def run_outer_fold_study(
    df: pd.DataFrame,
    horizon: int,
    outer_month: str,
    *,
    outer_fold: Fold | None = None,
    inner_split_mode: str = "expanding_monthly",
    inner_val_frac: float = 0.20,
    objective_slice: str = "equal_17",
    search_space: str = "wave3",
    train_weight_mode: str = "uniform",
    target_mode: str,
    representation: str,
    ticker_encoding: str,
    ticker_dropout: float = 0.0,
    train_liquid_only: bool,
    n_trials: int,
    max_estimators: int,
    n_estimators_min: int | None = None,
    n_estimators_max: int | None = None,
    n_estimators_step: int | None = None,
    early_stopping_rounds: int,
    patience: int,
    min_trials: int = 0,
    min_delta: float,
    seed: int,
    n_jobs: int,
    allow_huber: bool,
    allow_pruned: bool,
    feature_set_mode: str = "auto",
    lr_min: float | None = None,
    lr_max: float | None = None,
    allow_lr_decay: bool = False,
    storage_url: str | None,
    warm_start_params: list[dict[str, Any]] | None = None,
) -> tuple[optuna.Study, dict[str, Any], int]:
    """Tune XGBoost strictly inside the outer fold's training period and return (study, best_params, n_trees)."""
    if objective_slice not in OBJECTIVE_SLICES:
        raise ValueError(f"Unknown objective_slice {objective_slice!r}; choose from {OBJECTIVE_SLICES}.")
    if inner_split_mode not in INNER_SPLIT_MODES:
        raise ValueError(f"Unknown inner_split_mode {inner_split_mode!r}; choose from {INNER_SPLIT_MODES}.")
    if feature_set_mode not in FEATURE_SET_MODES:
        raise ValueError(f"Unknown feature_set_mode {feature_set_mode!r}; choose from {FEATURE_SET_MODES}.")
    if search_space not in SEARCH_SPACES:
        raise ValueError(f"Unknown search_space {search_space!r}; choose from {SEARCH_SPACES}.")
    if train_weight_mode not in TRAIN_WEIGHT_MODES:
        raise ValueError(f"Unknown train_weight_mode {train_weight_mode!r}; choose from {TRAIN_WEIGHT_MODES}.")

    canon_target_mode = normalize_target_mode(target_mode)
    if inner_split_mode == "chrono_80_20":
        if outer_fold is None:
            raise ValueError("outer_fold is required when inner_split_mode='chrono_80_20'.")
        inner_folds = make_chronological_inner_split(df, outer_fold, horizon, val_frac=inner_val_frac)
    else:
        inner_folds = make_inner_splits(df, outer_month, horizon)

    base_feature_cols = (
        ALL_173_FEATURE_COLUMNS
        if feature_set_mode == "all_173"
        else (feature_columns_for_set(feature_set_mode) if feature_set_mode != "auto" else FULL_FEATURE_COLUMNS)
    )

    # Pre-build inner fold designs once to avoid repeated DataFrame copies inside Optuna.
    cached_inner: list[
        tuple[str, FoldDesign, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for in_month, in_fold in inner_folds:
        tr_mask = in_fold.train_mask & (liquid_mask(df["asset"]) if train_liquid_only else True)
        design = build_fold_design(
            df,
            tr_mask,
            in_fold.val_mask,
            horizon,
            base_feature_cols,
            target_mode=canon_target_mode,
            representation=representation,
            ticker_encoding=ticker_encoding,
            ticker_dropout=ticker_dropout,
            dropout_seed=seed,
        )
        tr_weights = _compute_train_weights(df, tr_mask, horizon, train_weight_mode)
        va_assets = df.loc[in_fold.val_mask, "asset"].to_numpy()
        va_base = baseline_log_rv(df.loc[in_fold.val_mask, f"rv_{horizon}m"])
        va_liq = liquid_mask(va_assets)
        y_val_target = (design.y_val_raw - design.val_offset).astype(np.float32)
        cached_inner.append((in_month, design, tr_weights, va_assets, va_base, va_liq, y_val_target))

    study_name = (
        f"xgb_h{horizon}_{outer_month}_{objective_slice}_{search_space}_{train_weight_mode}_"
        f"{inner_split_mode}_{feature_set_mode}_{canon_target_mode}_{representation}_{ticker_encoding}"
    )
    sampler = optuna.samplers.TPESampler(seed=1000 + horizon * 10 + seed, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage=storage_url,
        load_if_exists=True,
    )

    # Warm-start from prior outer fold's top trials if this study is brand-new.
    if warm_start_params and len(study.trials) == 0:
        for wp in warm_start_params:
            study.enqueue_trial(wp)

    def objective(trial: optuna.Trial) -> float:
        xgb_params, feature_set = suggest_xgb_params(
            trial,
            search_space=search_space,
            allow_huber=allow_huber,
            allow_pruned=allow_pruned,
            feature_set_mode=feature_set_mode,
            n_estimators_min=n_estimators_min,
            n_estimators_max=n_estimators_max,
            n_estimators_step=n_estimators_step,
            lr_min=lr_min,
            lr_max=lr_max,
            allow_lr_decay=allow_lr_decay,
        )
        sse_pool = 0.0
        n_pool = 0
        y_all_inner: list[np.ndarray] = []
        p_all_inner: list[np.ndarray] = []
        b_all_inner: list[np.ndarray] = []
        a_all_inner: list[np.ndarray] = []
        best_iters: list[int] = []

        for step, (_, design, tr_weights, va_assets, va_base, va_liq, y_val_target) in enumerate(cached_inner):
            X_tr, X_va = _slice_design_columns(design, feature_set)
            trial_n_est = min(int(max_estimators), int(xgb_params["n_estimators"]))
            fit_params = _prepare_xgb_fit_kwargs(
                xgb_params,
                n_estimators=trial_n_est,
                n_jobs=n_jobs,
                seed=seed,
                enable_categorical=design.enable_categorical,
                early_stopping_rounds=early_stopping_rounds,
            )

            model = XGBRegressor(**fit_params)
            if objective_slice == "liquid_15":
                model.fit(
                    X_tr,
                    design.y_train,
                    sample_weight=tr_weights,
                    eval_set=[(X_va.loc[va_liq], y_val_target[va_liq])],
                    verbose=False,
                )
            elif objective_slice == "equal_17":
                model.fit(
                    X_tr,
                    design.y_train,
                    sample_weight=tr_weights,
                    eval_set=[(X_va, y_val_target)],
                    sample_weight_eval_set=[equal_asset_r2_weights(design.y_val_raw, va_base, va_assets)],
                    verbose=False,
                )
            else:
                model.fit(
                    X_tr,
                    design.y_train,
                    sample_weight=tr_weights,
                    eval_set=[(X_va, y_val_target)],
                    verbose=False,
                )
            best_it = int(getattr(model, "best_iteration", trial_n_est - 1)) + 1
            best_iters.append(best_it)

            if objective_slice == "liquid_15":
                pred_raw = design.val_offset[va_liq] + model.predict(X_va.loc[va_liq]).astype(np.float64)
                err = design.y_val_raw[va_liq] - pred_raw
                sse_pool += float(np.sum(err ** 2))
                n_pool += int(len(err))
                running_obj = float(np.sqrt(sse_pool / n_pool))
            elif objective_slice == "all_17":
                pred_raw = design.val_offset + model.predict(X_va).astype(np.float64)
                err = design.y_val_raw - pred_raw
                sse_pool += float(np.sum(err ** 2))
                n_pool += int(len(err))
                running_obj = float(np.sqrt(sse_pool / n_pool))
            else:
                # Minimize (1 - Equal-17 OOS R^2) == Maximize Equal-17 OOS R^2 (scale-free 1/17 per stock).
                pred_raw = design.val_offset + model.predict(X_va).astype(np.float64)
                y_all_inner.append(design.y_val_raw)
                p_all_inner.append(pred_raw)
                b_all_inner.append(va_base)
                a_all_inner.append(va_assets)
                eq17_r2 = equal_asset_oos_r2(
                    np.concatenate(y_all_inner),
                    np.concatenate(p_all_inner),
                    np.concatenate(b_all_inner),
                    np.concatenate(a_all_inner),
                )
                running_obj = 1.0 - eq17_r2
            del model

            trial.report(running_obj, step=step)
            if len(cached_inner) > 1 and trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("best_iters", best_iters)
        trial.set_user_attr("median_trees", int(round(float(np.median(best_iters)))))
        return running_obj

    existing_complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    remaining = max(0, n_trials - existing_complete)
    if remaining > 0:
        stopper = NoImprovementStopper(patience=patience, min_delta=min_delta, min_trials=min_trials)
        study.optimize(objective, n_trials=remaining, callbacks=[stopper], gc_after_trial=True)

    best_trial = study.best_trial
    best_iters = best_trial.user_attrs.get("best_iters") or [250]
    chosen_trees = max(25, int(round(float(np.median(best_iters)))))

    del cached_inner
    gc.collect()
    return study, dict(best_trial.params), chosen_trees


def fit_and_predict_outer_fold(
    df: pd.DataFrame,
    horizon: int,
    fold_mask_train: np.ndarray,
    fold_mask_val: np.ndarray,
    trial_params: dict[str, Any],
    n_trees: int,
    *,
    target_mode: str,
    representation: str,
    ticker_encoding: str,
    train_liquid_only: bool,
    seed: int,
    n_jobs: int,
    default_feature_set: str = "full_123",
    train_weight_mode: str = "uniform",
    ticker_dropout: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Refit on 100% of Outer Train using inner-selected params/trees and predict Outer Val."""
    canon_target_mode = normalize_target_mode(target_mode)
    xgb_params, feature_set = params_from_trial_dict(
        trial_params, default_feature_set=default_feature_set
    )
    feature_cols = feature_columns_for_set(feature_set)
    tr_mask = fold_mask_train & (liquid_mask(df["asset"]) if train_liquid_only else True)

    design = build_fold_design(
        df,
        tr_mask,
        fold_mask_val,
        horizon,
        feature_cols,
        target_mode=canon_target_mode,
        representation=representation,
        ticker_encoding=ticker_encoding,
        ticker_dropout=ticker_dropout,
        dropout_seed=seed,
    )
    tr_weights = _compute_train_weights(df, tr_mask, horizon, train_weight_mode)
    fit_params = _prepare_xgb_fit_kwargs(
        xgb_params,
        n_estimators=int(n_trees),
        n_jobs=n_jobs,
        seed=seed,
        enable_categorical=design.enable_categorical,
    )

    model = XGBRegressor(**fit_params)
    model.fit(design.X_train, design.y_train, sample_weight=tr_weights, verbose=False)
    pred_raw = design.val_offset + model.predict(design.X_val).astype(np.float64)
    y_val_raw = design.y_val_raw.copy()

    del model, design
    gc.collect()
    return y_val_raw, pred_raw


def run_nested_optuna(
    df: pd.DataFrame,
    horizon: int,
    *,
    objective_slice: str = "equal_17",
    search_space: str = "wave3",
    train_weight_mode: str = "uniform",
    inner_split_mode: str = "expanding_monthly",
    inner_val_frac: float = 0.20,
    feature_set_mode: str = "auto",
    target_mode: str = "log_rv",
    representation: str = "v4_raw",
    ticker_encoding: str = "none",
    ticker_dropout: float = 0.0,
    train_liquid_only: bool = False,
    n_trials: int = 50,
    max_estimators: int = 3000,
    n_estimators_min: int | None = None,
    n_estimators_max: int | None = None,
    n_estimators_step: int | None = None,
    early_stopping_rounds: int = 100,
    patience: int = 25,
    min_trials: int = 0,
    min_delta: float = 1e-4,
    lr_min: float | None = None,
    lr_max: float | None = None,
    allow_lr_decay: bool = False,
    seed: int = 42,
    verify_seeds: tuple[int, ...] = (42, 137, 2026),
    n_jobs: int = 4,
    allow_huber: bool = True,
    allow_pruned: bool = True,
    study_dir: Path | None = Path("tuning/studies"),
    output_dir: Path = Path("tuning/results"),
    tag: str = "pilot50",
    save_oof_parquet: Path | None = None,
) -> dict[str, Any]:
    """Run full strict-nested Optuna tuning over March-June + multi-seed stability check."""
    canon_target_mode = normalize_target_mode(target_mode)
    default_fset = "full_123" if feature_set_mode == "auto" else feature_set_mode
    outer_folds = make_outer_splits(df, horizon)
    output_dir.mkdir(parents=True, exist_ok=True)
    if study_dir is not None:
        study_dir.mkdir(parents=True, exist_ok=True)
        storage_url = f"sqlite:///{(study_dir / f'xgb_h{horizon}_{tag}.db').resolve()}"
    else:
        storage_url = None

    trial_log_rows: list[dict[str, Any]] = []
    fold_summary_rows: list[dict[str, Any]] = []
    chosen_by_month: dict[str, tuple[dict[str, Any], int]] = {}
    warm_starts: list[dict[str, Any]] = []

    y_true_all, y_pred_all, y_base_all, assets_all, dates_all = [], [], [], [], []
    ts_all, months_all = [], []
    t_total = perf_counter()

    for month, fold in outer_folds:
        t_fold = perf_counter()
        print(
            f"[Optuna H={horizon} | Outer {month}] Starting study (obj={objective_slice}, "
            f"space={search_space}, tw={train_weight_mode}, inner={inner_split_mode}, "
            f"fset={feature_set_mode}, max {n_trials} trials, es={early_stopping_rounds}, "
            f"patience={patience}, min_trials={min_trials}, n_jobs={n_jobs})...",
            flush=True,
        )
        study, best_params, n_trees = run_outer_fold_study(
            df,
            horizon,
            month,
            outer_fold=fold,
            inner_split_mode=inner_split_mode,
            inner_val_frac=inner_val_frac,
            objective_slice=objective_slice,
            search_space=search_space,
            train_weight_mode=train_weight_mode,
            target_mode=canon_target_mode,
            representation=representation,
            ticker_encoding=ticker_encoding,
            ticker_dropout=ticker_dropout,
            train_liquid_only=train_liquid_only,
            n_trials=n_trials,
            max_estimators=max_estimators,
            n_estimators_min=n_estimators_min,
            n_estimators_max=n_estimators_max,
            n_estimators_step=n_estimators_step,
            early_stopping_rounds=early_stopping_rounds,
            patience=patience,
            min_trials=min_trials,
            min_delta=min_delta,
            seed=seed,
            n_jobs=n_jobs,
            allow_huber=allow_huber,
            allow_pruned=allow_pruned,
            feature_set_mode=feature_set_mode,
            lr_min=lr_min,
            lr_max=lr_max,
            allow_lr_decay=allow_lr_decay,
            storage_url=storage_url,
            warm_start_params=warm_starts,
        )
        chosen_by_month[month] = (best_params, n_trees)

        # Keep top 5 completed trials as warm-starts for the next outer month.
        completed = sorted(
            [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
            key=lambda t: float(t.value),
        )
        warm_starts = [dict(t.params) for t in completed[:5]]

        for t in study.trials:
            trial_log_rows.append(
                {
                    "horizon": horizon,
                    "outer_month": month,
                    "objective_slice": objective_slice,
                    "search_space": search_space,
                    "train_weight_mode": train_weight_mode,
                    "inner_split_mode": inner_split_mode,
                    "feature_set_mode": feature_set_mode,
                    "trial_number": t.number,
                    "state": t.state.name,
                    "inner_obj_rmse": float(t.value) if t.value is not None else float("nan"),
                    "median_trees": t.user_attrs.get("median_trees", -1),
                    **t.params,
                }
            )

        y_val_raw, pred_raw = fit_and_predict_outer_fold(
            df,
            horizon,
            fold.train_mask,
            fold.val_mask,
            best_params,
            n_trees,
            target_mode=canon_target_mode,
            representation=representation,
            ticker_encoding=ticker_encoding,
            ticker_dropout=ticker_dropout,
            train_liquid_only=train_liquid_only,
            seed=seed,
            n_jobs=n_jobs,
            default_feature_set=default_fset,
            train_weight_mode=train_weight_mode,
        )
        val_assets = df.loc[fold.val_mask, "asset"].to_numpy()
        val_dates = df.loc[fold.val_mask, "date"].to_numpy()
        val_ts = df.loc[fold.val_mask, "timestamp"].reset_index(drop=True)
        val_months = df.loc[fold.val_mask, "month"].to_numpy()
        val_base = baseline_log_rv(df.loc[fold.val_mask, f"rv_{horizon}m"])
        f_metrics = evaluate_all_and_liquid(y_val_raw, pred_raw, val_base, val_assets)

        fold_elapsed = perf_counter() - t_fold
        print(
            f"  -> Outer {month}: inner_best={study.best_value:.5f} | "
            f"eq17 R2={f_metrics['equal_17']['oos_r2']:.5f} | "
            f"all17 R2={f_metrics['all_17']['oos_r2']:.5f} | "
            f"liq15 R2={f_metrics['liquid_15']['oos_r2']:.5f} | trees={n_trees} | "
            f"trials={len(completed)}/{len(study.trials)} | {fold_elapsed:.1f}s (RSS {peak_rss_mb():.0f} MiB)",
            flush=True,
        )
        fold_summary_rows.append(
            {
                "horizon": horizon,
                "outer_month": month,
                "objective_slice": objective_slice,
                "inner_split_mode": inner_split_mode,
                "feature_set_mode": feature_set_mode,
                "inner_best_rmse": float(study.best_value),
                "completed_trials": len(completed),
                "total_trials": len(study.trials),
                "chosen_trees": n_trees,
                "elapsed_sec": round(fold_elapsed, 2),
                **{f"eq17_{k}": v for k, v in f_metrics["equal_17"].items()},
                **{f"liq15_{k}": v for k, v in f_metrics["liquid_15"].items()},
                **{f"all17_{k}": v for k, v in f_metrics["all_17"].items()},
                "best_params_json": json.dumps(best_params, sort_keys=True),
            }
        )

        y_true_all.append(y_val_raw)
        y_pred_all.append(pred_raw)
        y_base_all.append(val_base)
        assets_all.append(val_assets)
        dates_all.append(val_dates)
        ts_all.append(val_ts)
        months_all.append(val_months)

    y_t = np.concatenate(y_true_all)
    y_p = np.concatenate(y_pred_all)
    y_b = np.concatenate(y_base_all)
    a_all = np.concatenate(assets_all)
    d_all = np.concatenate(dates_all)
    liq = liquid_mask(a_all)

    nested_summary = evaluate_all_and_liquid(y_t, y_p, y_b, a_all)
    dm_base = diebold_mariano(y_t[liq], y_p[liq], y_b[liq], d_all[liq])
    regime = turbulent_day_residuals(y_t, y_p, d_all, a_all)

    # Multi-seed stability & bagged ensemble check on the chosen nested configs.
    seed_preds: dict[int, np.ndarray] = {seed: y_p}
    seed_rows: list[dict[str, Any]] = [
        {
            "seed": str(seed),
            **{f"eq17_{k}": v for k, v in nested_summary["equal_17"].items()},
            **{f"liq15_{k}": v for k, v in nested_summary["liquid_15"].items()},
            **{f"all17_{k}": v for k, v in nested_summary["all_17"].items()},
        }
    ]
    for extra_seed in verify_seeds:
        if extra_seed == seed:
            continue
        preds_s = []
        for month, fold in outer_folds:
            bp, nt = chosen_by_month[month]
            _, pr = fit_and_predict_outer_fold(
                df,
                horizon,
                fold.train_mask,
                fold.val_mask,
                bp,
                nt,
                target_mode=canon_target_mode,
                representation=representation,
                ticker_encoding=ticker_encoding,
                train_liquid_only=train_liquid_only,
                seed=extra_seed,
                n_jobs=n_jobs,
                default_feature_set=default_fset,
                train_weight_mode=train_weight_mode,
                ticker_dropout=ticker_dropout,
            )
            preds_s.append(pr)
        p_s = np.concatenate(preds_s)
        seed_preds[extra_seed] = p_s
        m_s = evaluate_all_and_liquid(y_t, p_s, y_b, a_all)
        seed_rows.append(
            {
                "seed": str(extra_seed),
                **{f"eq17_{k}": v for k, v in m_s["equal_17"].items()},
                **{f"liq15_{k}": v for k, v in m_s["liquid_15"].items()},
                **{f"all17_{k}": v for k, v in m_s["all_17"].items()},
            }
        )

    bag_pred = y_p
    bag_metrics: dict[str, Any] | None = None
    if len(seed_preds) > 1:
        bag_pred = np.mean(np.vstack(list(seed_preds.values())), axis=0)
        bag_metrics = evaluate_all_and_liquid(y_t, bag_pred, y_b, a_all)
        seed_rows.append(
            {
                "seed": f"bag_{len(seed_preds)}seeds",
                **{f"eq17_{k}": v for k, v in bag_metrics["equal_17"].items()},
                **{f"liq15_{k}": v for k, v in bag_metrics["liquid_15"].items()},
                **{f"all17_{k}": v for k, v in bag_metrics["all_17"].items()},
            }
        )

    if save_oof_parquet is not None:
        save_oof_parquet.parent.mkdir(parents=True, exist_ok=True)
        oof_df = pd.DataFrame(
            {
                "timestamp": pd.concat(ts_all, ignore_index=True),
                "asset": a_all,
                "month": np.concatenate(months_all),
                "date": d_all,
                "y_true": y_t,
                "y_base": y_b,
                "y_pred_seed": y_p,
                "y_pred": bag_pred,
            }
        )
        oof_df.to_parquet(save_oof_parquet, index=False, compression="snappy")

    # Save artifacts
    pd.DataFrame(trial_log_rows).to_csv(output_dir / f"optuna_trials_h{horizon}_{tag}.csv", index=False)
    pd.DataFrame(fold_summary_rows).to_csv(output_dir / f"optuna_folds_h{horizon}_{tag}.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(output_dir / f"optuna_seeds_h{horizon}_{tag}.csv", index=False)

    final_report = {
        "horizon": horizon,
        "tag": tag,
        "objective_slice": objective_slice,
        "search_space": search_space,
        "train_weight_mode": train_weight_mode,
        "inner_split_mode": inner_split_mode,
        "inner_val_frac": inner_val_frac if inner_split_mode == "chrono_80_20" else None,
        "feature_set_mode": feature_set_mode,
        "target_mode": canon_target_mode,
        "target_scale": "log(RV + 1e-5)",
        "representation": representation,
        "ticker_encoding": ticker_encoding,
        "ticker_dropout": ticker_dropout,
        "train_liquid_only": train_liquid_only,
        "n_trials_target": n_trials,
        "n_estimators_min": n_estimators_min,
        "n_estimators_max": n_estimators_max,
        "n_estimators_step": n_estimators_step,
        "lr_range": [lr_min, lr_max],
        "allow_lr_decay": allow_lr_decay,
        "early_stopping_rounds": early_stopping_rounds,
        "patience": patience,
        "min_trials": min_trials,
        "n_jobs": n_jobs,
        "elapsed_sec": round(perf_counter() - t_total, 2),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "nested_metrics": nested_summary,
        "bag_metrics": bag_metrics,
        "dm_vs_baseline_liq15": dm_base,
        "turbulent_day_residuals": regime,
        "chosen_by_month": {m: {"params": bp, "n_trees": nt} for m, (bp, nt) in chosen_by_month.items()},
    }
    summary_path = output_dir / f"optuna_summary_h{horizon}_{tag}.json"
    summary_path.write_text(json.dumps(final_report, indent=2, default=str) + "\n", encoding="utf-8")

    print(
        f"\n[DONE H={horizon} {tag}] Nested Mar-Jun: "
        f"eq17 R2={nested_summary['equal_17']['oos_r2']:.5f} RMSE={nested_summary['equal_17']['rmse']:.5f} "
        f"MAE={nested_summary['equal_17']['mae']:.5f} | "
        f"all17 R2={nested_summary['all_17']['oos_r2']:.5f} RMSE={nested_summary['all_17']['rmse']:.5f} "
        f"QLIKE_med={nested_summary['all_17']['qlike_median']:.5f} Spearman={nested_summary['all_17']['spearman']:.5f} | "
        f"turb_resid={regime['turbulent_resid']:+.4f} | total {final_report['elapsed_sec']:.1f}s",
        flush=True,
    )
    return final_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, choices=HORIZONS, required=True)
    parser.add_argument("--objective-slice", choices=OBJECTIVE_SLICES, default="equal_17")
    parser.add_argument("--search-space", choices=SEARCH_SPACES, default="wave3")
    parser.add_argument("--train-weight-mode", choices=TRAIN_WEIGHT_MODES, default="uniform")
    parser.add_argument("--inner-split-mode", choices=INNER_SPLIT_MODES, default="expanding_monthly")
    parser.add_argument("--inner-val-frac", type=float, default=0.20)
    parser.add_argument("--feature-set", choices=FEATURE_SET_MODES, default="auto")
    parser.add_argument("--target-mode", choices=TARGET_MODES, default="log_rv")
    parser.add_argument("--representation", choices=("v4_raw", "v4_raw_plus_z"), default="v4_raw")
    parser.add_argument("--ticker-encoding", choices=("none", "onehot", "native_cat"), default="none")
    parser.add_argument("--ticker-dropout", type=float, default=0.0)
    parser.add_argument("--train-liquid-only", action="store_true")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--max-estimators", type=int, default=3000)
    parser.add_argument("--n-estimators-min", type=int, default=None)
    parser.add_argument("--n-estimators-max", type=int, default=None)
    parser.add_argument("--n-estimators-step", type=int, default=None)
    parser.add_argument("--lr-min", type=float, default=None)
    parser.add_argument("--lr-max", type=float, default=None)
    parser.add_argument("--lr-decay", action="store_true")
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--min-trials", type=int, default=0)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-seeds", type=int, nargs="*", default=[42, 137, 2026])
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--allow-high-cores", action="store_true")
    parser.add_argument("--no-huber", action="store_true")
    parser.add_argument("--no-pruned", action="store_true")
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--study-dir", type=Path, default=Path("tuning/studies"))
    parser.add_argument("--output-dir", type=Path, default=Path("tuning/results"))
    parser.add_argument("--save-oof-parquet", type=Path, default=None)
    parser.add_argument("--tag", type=str, default="pilot50")
    args = parser.parse_args(argv)

    if args.n_jobs > MAX_CORES and not args.allow_high_cores:
        raise SystemExit(
            f"Refusing --n-jobs {args.n_jobs} > MAX_CORES ({MAX_CORES}). "
            "Verify thermals at 4-6 cores first or pass --allow-high-cores explicitly."
        )

    df = load_trainval_dataset(args.parquet, include_all_173=(args.feature_set == "all_173"))
    run_nested_optuna(
        df,
        args.horizon,
        objective_slice=args.objective_slice,
        search_space=args.search_space,
        train_weight_mode=args.train_weight_mode,
        inner_split_mode=args.inner_split_mode,
        inner_val_frac=args.inner_val_frac,
        feature_set_mode=args.feature_set,
        target_mode=args.target_mode,
        representation=args.representation,
        ticker_encoding=args.ticker_encoding,
        ticker_dropout=args.ticker_dropout,
        train_liquid_only=args.train_liquid_only,
        n_trials=args.n_trials,
        max_estimators=args.max_estimators,
        n_estimators_min=args.n_estimators_min,
        n_estimators_max=args.n_estimators_max,
        n_estimators_step=args.n_estimators_step,
        early_stopping_rounds=args.early_stopping_rounds,
        patience=args.patience,
        min_trials=args.min_trials,
        min_delta=args.min_delta,
        lr_min=args.lr_min,
        lr_max=args.lr_max,
        allow_lr_decay=args.lr_decay,
        seed=args.seed,
        verify_seeds=tuple(args.verify_seeds),
        n_jobs=args.n_jobs,
        allow_huber=not args.no_huber,
        allow_pruned=not args.no_pruned,
        study_dir=args.study_dir,
        output_dir=args.output_dir,
        tag=args.tag,
        save_oof_parquet=args.save_oof_parquet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
