"""Unit tests for the dataset-v4 tuning harness (tuning/)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

from intraday_vol import api
from intraday_vol.evaluation.metrics import regression_metrics
from tuning.features import build_fold_design, normalize_target_mode
from tuning.metrics import (
    baseline_log_rv,
    compute_metrics_slice,
    diebold_mariano,
    evaluate_all_and_liquid,
    turbulent_day_residuals,
)
from tuning.optuna_xgb import (
    NoImprovementStopper,
    build_lr_callbacks,
    fit_and_predict_outer_fold,
    params_from_trial_dict,
    run_nested_optuna,
    suggest_xgb_params,
)
from tuning.splits import (
    ALL_173_EXTRA_COLUMNS,
    ALL_173_FEATURE_COLUMNS,
    FULL_FEATURE_COLUMNS,
    PRUNED_FEATURE_COLUMNS,
    enforce_lockbox_guard,
    make_chronological_inner_split,
    make_inner_splits,
    make_outer_splits,
    scored_mask,
)


def _synthetic_v4_frame(n_per_asset: int = 420, seed: int = 7) -> pd.DataFrame:
    """Synthetic Jan-Jul 2021 dataset-v4 panel across liquid + illiquid + late-IPO assets."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", "2021-07-30")
    frames = []
    for k, (asset, start_day) in enumerate(
        [("AAA", "2021-01-04"), ("BBB", "2021-01-04"), ("TGP", "2021-01-04"), ("COIN", "2021-04-14")]
    ):
        a_days = days[days >= pd.Timestamp(start_day)]
        grid = (
            a_days.to_numpy()[:, None]
            + np.timedelta64(570, "m")
            + np.arange(120).astype("timedelta64[m]")[None, :]
        ).ravel()
        n = min(n_per_asset, len(grid))
        ts = pd.DatetimeIndex(np.sort(rng.choice(grid, n, replace=False))).tz_localize("America/New_York")
        f = pd.DataFrame(
            rng.standard_normal((n, len(ALL_173_FEATURE_COLUMNS))).astype(np.float32),
            columns=list(ALL_173_FEATURE_COLUMNS),
        )
        f["Trade Stale Indicator"] = (rng.random(n) < 0.1).astype(np.float32)
        f["Bid-Ask Stale Indicator"] = (rng.random(n) < 0.1).astype(np.float32)
        f["xasset_count"] = np.int64(17)
        f.loc[:10, "log_rv_60m"] = np.nan
        f.insert(0, "asset", asset)
        f.insert(0, "timestamp", ts)
        for h in (5, 15, 30):
            signal = 0.6 * f["log_rv_5m"].to_numpy() + 0.3 * f["log_rv_day_rate"].to_numpy() + 0.4 * k
            y = signal + 0.25 * rng.standard_normal(n)
            f[f"target_h{h}"] = y.astype(np.float32)
            f[f"rv_h{h}"] = np.exp(y).astype(np.float32)
            f[f"target_valid_h{h}"] = True
            f[f"rv_{h}m"] = np.exp(f["log_rv_5m"].to_numpy()).astype(np.float32)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def test_lockbox_guard_drops_july_and_rejects_lockbox_val():
    raw = _synthetic_v4_frame()
    assert (pd.DatetimeIndex(raw["timestamp"]).month == 7).any()
    clean = enforce_lockbox_guard(raw)
    assert clean["month"].max() == "2021-06"
    with pytest.raises(ValueError, match="Lockbox breach"):
        from tuning.splits import make_walk_forward_folds

        make_walk_forward_folds(clean, 15, ["2021-07"])


def test_pruned_feature_set_is_strict_subset_of_123():
    assert len(FULL_FEATURE_COLUMNS) == 123
    assert len(ALL_173_EXTRA_COLUMNS) == 50
    assert len(ALL_173_FEATURE_COLUMNS) == 173
    assert len(set(ALL_173_FEATURE_COLUMNS)) == 173
    assert set(FULL_FEATURE_COLUMNS) < set(ALL_173_FEATURE_COLUMNS)
    assert "overnight_gap_ret" in ALL_173_FEATURE_COLUMNS
    assert "xasset_rv_mean" in ALL_173_FEATURE_COLUMNS
    assert set(PRUNED_FEATURE_COLUMNS) < set(FULL_FEATURE_COLUMNS)
    assert "log_rv_day_rate" in PRUNED_FEATURE_COLUMNS
    assert "log_mid_rv_30m" in PRUNED_FEATURE_COLUMNS
    assert "log_rv_5d_mean" in PRUNED_FEATURE_COLUMNS
    assert "log_rv_20d_mean" not in PRUNED_FEATURE_COLUMNS
    assert "log_jump_ratio_15m" not in PRUNED_FEATURE_COLUMNS
    assert "qa_volume_imbalance" not in PRUNED_FEATURE_COLUMNS


def test_target_mode_alias_and_chronological_80_20_inner_split():
    assert normalize_target_mode("raw") == "log_rv"
    assert normalize_target_mode("log_rv") == "log_rv"
    assert normalize_target_mode("within") == "within"
    with pytest.raises(ValueError, match="Unknown target_mode"):
        normalize_target_mode("bad")

    df = enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=23))
    outer = dict(make_outer_splits(df, 15))
    for month, ofold in outer.items():
        inner = make_chronological_inner_split(df, ofold, 15, val_frac=0.20, embargo_minutes=30)
        assert len(inner) == 1
        label, ifold = inner[0]
        assert label == "chrono_80_20"
        assert (ifold.train_mask | ifold.val_mask).sum() <= ofold.train_mask.sum()
        assert not (ifold.train_mask & ifold.val_mask).any()
        assert not (ifold.train_mask & ofold.val_mask).any()
        assert not (ifold.val_mask & ofold.val_mask).any()
        assert (ifold.val_start - ifold.train_end) >= pd.Timedelta(minutes=30)
        val_ratio = ifold.val_mask.sum() / (ifold.train_mask.sum() + ifold.val_mask.sum())
        assert 0.14 <= val_ratio <= 0.26, f"Unexpected val_ratio={val_ratio:.3f} on {month}"


def test_wave3_all173_chrono_lr_decay_and_oof_export(tmp_path: Path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=9))
    trial = study.ask()
    params, fset = suggest_xgb_params(
        trial,
        feature_set_mode="all_173",
        n_estimators_max=1500,
        lr_min=0.005,
        lr_max=0.05,
        allow_lr_decay=True,
    )
    assert fset == "all_173"
    assert "feature_set" not in trial.params
    assert trial.distributions["learning_rate"].low == pytest.approx(0.005)
    assert trial.distributions["learning_rate"].high == pytest.approx(0.05)
    assert trial.distributions["n_estimators"].high == 1500
    assert "lr_schedule" in trial.params
    recon, recon_fset = params_from_trial_dict(trial.params, default_feature_set="all_173")
    assert recon == params and recon_fset == "all_173"

    # Verify LR scheduler callbacks across all 3 schedules
    assert build_lr_callbacks({"learning_rate": 0.04, "lr_schedule": "constant", "n_estimators": 100}) == []
    for sched in ("cosine", "exponential"):
        cbs = build_lr_callbacks(
            {"learning_rate": 0.04, "lr_schedule": sched, "lr_end_ratio": 0.25, "schedule_rounds": 101}
        )
        assert len(cbs) == 1
        fn = cbs[0].learning_rates
        assert fn(0) == pytest.approx(0.04)
        assert fn(100) == pytest.approx(0.01)
        assert 0.01 < fn(50) < 0.04

    df = enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=29))
    oof_path = tmp_path / "oof_h15.parquet"
    res = run_nested_optuna(
        df,
        15,
        objective_slice="equal_17",
        inner_split_mode="chrono_80_20",
        inner_val_frac=0.20,
        feature_set_mode="all_173",
        target_mode="log_rv",
        representation="v4_raw",
        ticker_encoding="native_cat",
        ticker_dropout=0.05,
        n_trials=2,
        max_estimators=30,
        n_estimators_max=1500,
        lr_min=0.005,
        lr_max=0.05,
        allow_lr_decay=True,
        early_stopping_rounds=10,
        patience=10,
        seed=42,
        verify_seeds=(42, 137),
        n_jobs=2,
        study_dir=tmp_path / "studies_w3",
        output_dir=tmp_path / "out_w3",
        tag="w3smoke",
        save_oof_parquet=oof_path,
    )
    assert res["target_mode"] == "log_rv"
    assert res["target_scale"] == "log(RV + 1e-5)"
    assert res["inner_split_mode"] == "chrono_80_20"
    assert res["feature_set_mode"] == "all_173"
    assert res["bag_metrics"] is not None
    assert oof_path.exists()
    oof_df = api.read_parquet_robust(oof_path)
    assert {"timestamp", "asset", "month", "date", "y_true", "y_base", "y_pred_seed", "y_pred"} <= set(oof_df.columns)
    assert (oof_df["month"] <= "2021-06").all()
    seeds_df = pd.read_csv(tmp_path / "out_w3" / "optuna_seeds_h15_w3smoke.csv")
    assert "eq17_oos_r2" in seeds_df.columns
    assert "bag_2seeds" in set(seeds_df["seed"])


def test_fold_design_zero_leakage_and_unseen_ticker_fallback():
    df = enforce_lockbox_guard(_synthetic_v4_frame())
    outer = dict(make_outer_splits(df, 15))
    apr = outer["2021-04"]

    # COIN appears in April val but not Jan-Mar train
    assert "COIN" not in set(df.loc[apr.train_mask, "asset"])
    assert "COIN" in set(df.loc[apr.val_mask, "asset"])

    for enc in ("none", "onehot", "native_cat"):
        d1 = build_fold_design(
            df,
            apr.train_mask,
            apr.val_mask,
            15,
            FULL_FEATURE_COLUMNS,
            target_mode="within",
            representation="v4_raw_plus_z",
            ticker_encoding=enc,
            min_asset_rows=10,
        )
        df_wrecked = df.copy()
        df_wrecked.loc[apr.val_mask, "log_rv_5m"] = 999.0
        df_wrecked.loc[apr.val_mask, "target_h15"] = -999.0
        d2 = build_fold_design(
            df_wrecked,
            apr.train_mask,
            apr.val_mask,
            15,
            FULL_FEATURE_COLUMNS,
            target_mode="within",
            representation="v4_raw_plus_z",
            ticker_encoding=enc,
            min_asset_rows=10,
        )
        pd.testing.assert_frame_equal(d1.X_train, d2.X_train)
        np.testing.assert_array_equal(d1.y_train, d2.y_train)
        np.testing.assert_array_equal(d1.val_offset, d2.val_offset)
        if enc == "onehot":
            coin_rows = df.loc[apr.val_mask, "asset"].to_numpy() == "COIN"
            tcols = [c for c in d1.X_val.columns if c.startswith("ticker_")]
            assert (d1.X_val.loc[coin_rows, tcols].to_numpy() == 0).all()
        if enc == "native_cat":
            coin_rows = df.loc[apr.val_mask, "asset"].to_numpy() == "COIN"
            assert d1.X_val.loc[coin_rows, "asset_cat"].isna().all()


def test_metrics_align_with_canonical_and_ols_lib():
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "regression" / "OLS"))
    import ols_lib as L  # noqa: E402

    rng = np.random.default_rng(11)
    n = 300
    y = rng.standard_normal(n)
    pred = y + 0.4 * rng.standard_normal(n)
    base = y + 0.7 * rng.standard_normal(n)
    dates = np.repeat(np.arange(15), 20)
    assets = np.array(["AAA"] * 200 + ["TGP"] * 100)

    got = compute_metrics_slice(y, pred, base)
    canon = regression_metrics(y, pred, base)
    ols = L.forecast_metrics(y, pred, base)

    assert np.isclose(got["mae"], canon["mae"])
    assert np.isclose(got["rmse"], canon["rmse"])
    assert np.isclose(got["oos_r2"], canon["oos_r2"])
    assert np.isclose(got["qlike_mean"], canon["qlike"])
    assert np.isclose(got["spearman"], canon["rank_corr"])
    assert np.isclose(got["qlike_median"], ols["qlike_median"])
    assert np.isclose(got["bias"], ols["bias"])
    assert np.isclose(got["mz_slope"], ols["mz_slope"])

    both = evaluate_all_and_liquid(y, pred, base, assets)
    assert both["liquid_15"]["n"] == 200 and both["all_17"]["n"] == 300
    assert both["equal_17"]["n_assets"] == 2 and np.isfinite(both["equal_17"]["rmse"])

    dm1 = diebold_mariano(y, pred, base, dates, lags=3)
    dm2 = L.diebold_mariano(y, pred, base, dates, lags=3)
    assert np.isclose(dm1["t_stat"], dm2["t_stat"])
    assert np.isclose(dm1["p_value_t"], dm2["p_value_t"])

    reg = turbulent_day_residuals(y, pred, dates, assets)
    assert all(np.isfinite(v) for v in reg.values())


def test_no_improvement_stopper():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1))
    stopper = NoImprovementStopper(patience=3, min_delta=1e-3)
    vals = [1.0, 0.9, 0.9, 0.9, 0.9, 0.5, 0.4]

    def obj(trial: optuna.Trial) -> float:
        return vals[trial.number]

    study.optimize(obj, n_trials=len(vals), callbacks=[stopper])
    # Trial 0 (1.0, best), Trial 1 (0.9, best), Trials 2,3,4 (stalled x3 -> stops at 5 trials)
    assert len(study.trials) == 5

    # With min_trials=6, stopper defers termination at trial 4 -> trial 5 improves (0.5) -> runs all 7
    study2 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1))
    stopper2 = NoImprovementStopper(patience=3, min_delta=1e-3, min_trials=6)
    study2.optimize(obj, n_trials=len(vals), callbacks=[stopper2])
    assert len(study2.trials) == 7

    # When trial 5 also stalls, min_trials=6 stops cleanly right at 6 completed trials
    vals_flat = [1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.5]
    study3 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1))
    stopper3 = NoImprovementStopper(patience=3, min_delta=1e-3, min_trials=6)
    study3.optimize(lambda tr: vals_flat[tr.number], n_trials=len(vals_flat), callbacks=[stopper3])
    assert len(study3.trials) == 6


def test_wave4_search_space_bounds_and_equal17_train_weights(tmp_path: Path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=17))
    trial = study.ask()
    params, fset = suggest_xgb_params(
        trial,
        search_space="wave4",
        feature_set_mode="all_173",
        allow_lr_decay=True,
    )
    dists = trial.distributions
    assert fset == "all_173"
    assert params["objective"] == "reg:squarederror"
    assert "objective" not in trial.params
    assert (dists["n_estimators"].low, dists["n_estimators"].high, dists["n_estimators"].step) == (1000, 2500, 100)
    assert dists["learning_rate"].low == pytest.approx(0.003)
    assert dists["learning_rate"].high == pytest.approx(0.04)
    assert dists["min_child_weight"].low == pytest.approx(20.0)
    assert dists["min_child_weight"].high == pytest.approx(1500.0)
    assert dists["colsample_bytree"].low == pytest.approx(0.12)
    assert dists["colsample_bytree"].high == pytest.approx(0.65)
    assert dists["colsample_bylevel"].low == pytest.approx(0.25)
    assert dists["reg_lambda"].high == pytest.approx(300.0)
    assert dists["max_bin"].choices == (64, 128, 256, 512)
    if params["grow_policy"] == "depthwise":
        assert dists["max_depth"].high == 12
    else:
        assert dists["max_leaves"].high == 384

    df = enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=31))
    res = run_nested_optuna(
        df,
        15,
        objective_slice="equal_17",
        search_space="wave4",
        train_weight_mode="equal_17",
        inner_split_mode="chrono_80_20",
        inner_val_frac=0.20,
        feature_set_mode="all_173",
        target_mode="log_rv",
        representation="v4_raw",
        ticker_encoding="native_cat",
        ticker_dropout=0.05,
        n_trials=2,
        max_estimators=25,
        early_stopping_rounds=10,
        patience=15,
        min_trials=25,
        allow_lr_decay=True,
        seed=42,
        verify_seeds=(42, 137),
        n_jobs=2,
        study_dir=tmp_path / "studies_w4",
        output_dir=tmp_path / "out_w4",
        tag="w4smoke",
    )
    assert res["search_space"] == "wave4"
    assert res["train_weight_mode"] == "equal_17"
    assert res["ticker_dropout"] == pytest.approx(0.05)
    assert res["min_trials"] == 25
    assert np.isfinite(res["nested_metrics"]["equal_17"]["oos_r2"])
    assert res["bag_metrics"] is not None

    # Verify ticker_dropout masks only training rows (never validation in-vocab tickers)
    outer = dict(make_outer_splits(df, 15))
    apr = outer["2021-04"]
    d_drop = build_fold_design(
        df,
        apr.train_mask,
        apr.val_mask,
        15,
        FULL_FEATURE_COLUMNS,
        target_mode="log_rv",
        representation="v4_raw",
        ticker_encoding="native_cat",
        ticker_dropout=0.10,
        dropout_seed=42,
    )
    tr_na = float(d_drop.X_train["asset_cat"].isna().mean())
    assert 0.05 <= tr_na <= 0.16, f"Expected ~10% training ticker dropout, got {tr_na:.3f}"
    va_assets = df.loc[apr.val_mask, "asset"].to_numpy()
    assert not d_drop.X_val.loc[va_assets != "COIN", "asset_cat"].isna().any()
    assert d_drop.X_val.loc[va_assets == "COIN", "asset_cat"].isna().all()


def test_per_asset_benchmark_handles_coin_cold_start(tmp_path: Path):
    from tuning.per_asset_xgb import run_per_asset_benchmark

    df = enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=41))
    sample_params = {
        "grow_policy": "depthwise",
        "max_depth": 4,
        "objective": "reg:squarederror",
        "n_estimators": 30,
        "min_child_weight": 10.0,
        "gamma": 1e-3,
        "colsample_bytree": 0.5,
        "colsample_bylevel": 0.8,
        "colsample_bynode": 0.8,
        "subsample": 0.8,
        "reg_alpha": 0.01,
        "reg_lambda": 1.0,
        "learning_rate": 0.05,
        "max_bin": 128,
    }
    chosen = {m: {"params": sample_params, "n_trees": 25} for m in ("2021-03", "2021-04", "2021-05", "2021-06")}
    summary = run_per_asset_benchmark(
        df,
        15,
        chosen,
        feature_set="all_173",
        max_estimators=30,
        early_stopping_rounds=10,
        min_asset_rows=10,
        seed=42,
        n_jobs=2,
        output_dir=tmp_path,
        tag="smoke",
    )
    assert summary["pipeline"] == "per_asset"
    assert summary["fallback_rows"] > 0  # April COIN has 0 training rows
    assert np.isfinite(summary["full_panel_with_fallback"]["equal_17"]["oos_r2"])
    assert np.isfinite(summary["matched_no_fallback"]["equal_17"]["oos_r2"])
    assert (tmp_path / "per_asset_folds_h15_smoke.csv").exists()
    assert (tmp_path / "per_asset_summary_h15_smoke.json").exists()


def test_optuna_search_space_distributions_and_reproducible_smoke(tmp_path: Path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    trial = study.ask()
    params, fset = suggest_xgb_params(trial)
    dists = trial.distributions
    assert isinstance(dists["min_child_weight"], optuna.distributions.FloatDistribution) and dists["min_child_weight"].log
    assert isinstance(dists["gamma"], optuna.distributions.FloatDistribution) and dists["gamma"].log
    assert isinstance(dists["reg_alpha"], optuna.distributions.FloatDistribution) and dists["reg_alpha"].log
    assert isinstance(dists["reg_lambda"], optuna.distributions.FloatDistribution) and dists["reg_lambda"].log
    assert isinstance(dists["learning_rate"], optuna.distributions.FloatDistribution) and dists["learning_rate"].log
    assert isinstance(dists["colsample_bytree"], optuna.distributions.FloatDistribution) and not dists["colsample_bytree"].log
    assert isinstance(dists["subsample"], optuna.distributions.FloatDistribution) and not dists["subsample"].log
    assert isinstance(dists["max_bin"], optuna.distributions.CategoricalDistribution)
    assert isinstance(dists["n_estimators"], optuna.distributions.IntDistribution)
    assert (dists["n_estimators"].low, dists["n_estimators"].high, dists["n_estimators"].step) == (250, 1000, 50)
    recon, recon_fset = params_from_trial_dict(trial.params)
    assert recon == params and recon_fset == fset

    df = enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=19))
    assert scored_mask(df, 15).all()
    assert len(make_inner_splits(df, "2021-06", 15)) == 4

    for slice_name in ("equal_17", "all_17", "liquid_15"):
        r1 = run_nested_optuna(
            df,
            15,
            objective_slice=slice_name,
            target_mode="raw",
            representation="v4_raw",
            ticker_encoding="none",
            n_trials=2,
            max_estimators=30,
            early_stopping_rounds=10,
            patience=10,
            seed=42,
            verify_seeds=(42,),
            n_jobs=2,
            study_dir=tmp_path / f"s1_{slice_name}",
            output_dir=tmp_path / f"o1_{slice_name}",
            tag="smoke",
        )
        assert r1["objective_slice"] == slice_name
        assert np.isfinite(r1["nested_metrics"]["equal_17"]["rmse"])
        if slice_name == "equal_17":
            r2 = run_nested_optuna(
                df,
                15,
                objective_slice="equal_17",
                target_mode="raw",
                representation="v4_raw",
                ticker_encoding="none",
                n_trials=2,
                max_estimators=30,
                early_stopping_rounds=10,
                patience=10,
                seed=42,
                verify_seeds=(42,),
                n_jobs=2,
                study_dir=tmp_path / "s2_equal_17",
                output_dir=tmp_path / "o2_equal_17",
                tag="smoke",
            )
            assert r1["nested_metrics"]["equal_17"]["rmse"] == pytest.approx(
                r2["nested_metrics"]["equal_17"]["rmse"], rel=0, abs=1e-12
            )
            assert r1["chosen_by_month"] == r2["chosen_by_month"]
            assert (tmp_path / "o1_equal_17" / "optuna_trials_h15_smoke.csv").exists()
            assert (tmp_path / "o1_equal_17" / "optuna_folds_h15_smoke.csv").exists()
            assert (tmp_path / "o1_equal_17" / "optuna_seeds_h15_smoke.csv").exists()


def test_causal_nested_blend_zero_lookahead_and_simplex():
    from tuning.blend import (
        REGIMES,
        assign_intraday_regime,
        causal_nested_blend,
        fit_july_freeze_weights,
    )

    rng = np.random.default_rng(7)
    rows = []
    for mo_idx, mo in enumerate(("2021-03", "2021-04", "2021-05", "2021-06")):
        base_day = pd.Timestamp(f"{mo}-03 09:30:00", tz="America/New_York")
        for asset in ("AAA", "BBB"):
            for minute in (15, 180, 360):  # open_60m, midday, close_60m
                for rep in range(30):
                    ts = base_day + pd.Timedelta(days=rep % 15, minutes=minute + (rep // 15))
                    y_true = float(rng.normal(-5.0, 0.5))
                    y_base = y_true + float(rng.normal(0.0, 0.4))
                    # Make w4 better at open/close, lasso better at midday
                    w4_noise = 0.08 if minute != 180 else 0.30
                    la_noise = 0.30 if minute != 180 else 0.08
                    rows.append({
                        "timestamp": ts,
                        "asset": asset,
                        "month": mo,
                        "y_true": y_true,
                        "y_base": y_base,
                        "w4": y_true + float(rng.normal(0.0, w4_noise)),
                        "w3": y_true + float(rng.normal(0.0, 0.20)),
                        "lasso": y_true + float(rng.normal(0.0, la_noise)),
                    })
    df = pd.DataFrame(rows)
    regs = assign_intraday_regime(df["timestamp"])
    assert set(regs) == set(REGIMES)

    pred_a, w_a = causal_nested_blend(df, ["w4", "w3", "lasso"], regime_aware=True)
    # Perturb June targets dramatically -> March/April/May predictions and weights must be bit-identical
    df_perturbed = df.copy()
    jun_mask = (df_perturbed["month"] == "2021-06").to_numpy()
    df_perturbed.loc[jun_mask, "y_true"] += 50.0
    pred_b, w_b = causal_nested_blend(df_perturbed, ["w4", "w3", "lasso"], regime_aware=True)

    pre_jun = ~jun_mask
    assert np.array_equal(pred_a[pre_jun], pred_b[pre_jun])
    for mo in ("2021-03", "2021-04", "2021-05", "2021-06"):
        assert w_a[mo] == w_b[mo]
        for reg in REGIMES:
            ws = w_a[mo][reg]
            assert all(0.0 <= v <= 1.0 for v in ws)
            assert sum(ws) == pytest.approx(1.0, abs=1e-3)

    # Learned regime weights should favor w4 at open/close and lasso at midday
    assert w_a["2021-06"]["open_60m"][0] > w_a["2021-06"]["midday"][0]
    assert w_a["2021-06"]["midday"][2] > w_a["2021-06"]["open_60m"][2]

    # July freeze weights respect simplex and lockbox guard rejects July rows
    fz = fit_july_freeze_weights(df, ["w4", "w3", "lasso"], regime_aware=True)
    assert set(fz.keys()) == {"global", *REGIMES}
    df_july = df.copy()
    df_july.loc[0, "month"] = "2021-07"
    with pytest.raises(ValueError, match="Lockbox breach"):
        causal_nested_blend(df_july, ["w4", "w3", "lasso"])


def test_blend_invariants_timestamps_dm_bias_and_guards(tmp_path: Path):
    from tuning.blend import (
        assign_intraday_regime,
        causal_nested_blend,
        causal_variant_selector,
        evaluate_predictions,
        pairwise_dm_summary,
        resolve_oof_parquet,
    )
    from tuning.metrics import evaluate_all_and_liquid

    # 1. Naive NY timestamps & DatetimeIndex parity with aware NY/UTC timestamps
    naive_ny = pd.Series(pd.to_datetime(["2021-03-03 09:45:00", "2021-03-03 12:30:00", "2021-03-03 15:40:00"]))
    aware_ny = naive_ny.dt.tz_localize("America/New_York")
    aware_utc = aware_ny.dt.tz_convert("UTC")
    expected = np.array(["open_60m", "midday", "close_60m"])
    assert np.array_equal(assign_intraday_regime(naive_ny), expected)
    assert np.array_equal(assign_intraday_regime(aware_ny), expected)
    assert np.array_equal(assign_intraday_regime(aware_utc), expected)
    assert np.array_equal(assign_intraday_regime(pd.DatetimeIndex(naive_ny)), expected)
    assert np.array_equal(assign_intraday_regime(pd.DatetimeIndex(aware_utc)), expected)

    # 2. Month guards: PeriodDtype & pre-March months raise ValueError
    rng = np.random.default_rng(19)
    rows = []
    for mo in ("2021-03", "2021-04", "2021-05", "2021-06"):
        base_day = pd.Timestamp(f"{mo}-03 09:30:00", tz="America/New_York")
        for asset in ("AAA", "BBB"):
            for d in range(8):
                for minute in (20, 180, 355):
                    ts = base_day + pd.Timedelta(days=d, minutes=minute)
                    y_t = float(rng.normal(-5.0, 0.5))
                    y_b = y_t + float(rng.normal(0.0, 0.4))
                    rows.append({
                        "timestamp": ts,
                        "date": ts.date(),
                        "asset": asset,
                        "month": mo,
                        "y_true": y_t,
                        "y_base": y_b,
                        "w4": y_t + 0.05 + float(rng.normal(0.0, 0.12)),
                        "w3": y_t + 0.03 + float(rng.normal(0.0, 0.15)),
                        "lasso": y_t - 0.04 + float(rng.normal(0.0, 0.18)),
                    })
    df = pd.DataFrame(rows)

    df_period = df.copy()
    df_period["month"] = pd.PeriodIndex(df_period["month"], freq="M")
    with pytest.raises(ValueError, match="PeriodDtype"):
        causal_nested_blend(df_period, ["w4", "lasso"])

    df_feb = df.copy()
    df_feb.loc[0, "month"] = "2021-02"
    with pytest.raises(ValueError, match="Unexpected months"):
        causal_nested_blend(df_feb, ["w4", "lasso"])

    # 3. Metric parity (including bias = mean(y_pred - y_true)) with canonical tuning.metrics
    p_w4 = df["w4"].to_numpy()
    p_la = df["lasso"].to_numpy()
    m_blend = evaluate_predictions(df, p_w4)
    m_canon = evaluate_all_and_liquid(df["y_true"].to_numpy(), p_w4, df["y_base"].to_numpy(), df["asset"].to_numpy())
    for sl in ("equal_17", "all_17"):
        for k in ("oos_r2", "rmse", "mae", "qlike_median", "spearman", "bias", "mz_slope"):
            assert m_blend[sl][k] == pytest.approx(m_canon[sl][k], abs=1e-12)
    assert m_blend["all_17"]["bias"] > 0.0  # w4 was shifted +0.05 above y_true

    # 4. Exact Eq-17 & Pooled DM series: verify exact daily grouping and Newey-West HAC t-stats
    df_unbal = df.loc[~((df["asset"] == "BBB") & (df["month"] == "2021-03"))].reset_index(drop=True)
    dm = pairwise_dm_summary(df_unbal, df_unbal["w4"].to_numpy(), df_unbal["lasso"].to_numpy())
    r2_a = evaluate_predictions(df_unbal, df_unbal["w4"].to_numpy())["equal_17"]["oos_r2"]
    r2_b = evaluate_predictions(df_unbal, df_unbal["lasso"].to_numpy())["equal_17"]["oos_r2"]
    assert dm["delta_eq17_r2"] == pytest.approx(r2_a - r2_b, abs=1e-12)

    from tuning.blend import equal17_row_weights, nw_dm_t

    y_u = df_unbal["y_true"].to_numpy(dtype=np.float64)
    b_u = df_unbal["y_base"].to_numpy(dtype=np.float64)
    a_u = df_unbal["asset"].to_numpy()
    d_sq_u = (y_u - df_unbal["lasso"].to_numpy(dtype=np.float64)) ** 2 - (y_u - df_unbal["w4"].to_numpy(dtype=np.float64)) ** 2
    w_eq_u = equal17_row_weights(y_u, b_u, a_u)
    uniq_dates = sorted(df_unbal["date"].unique())
    n_days_u = len(uniq_dates)
    ref_day_eq17 = np.array(
        [float(np.sum(w_eq_u[df_unbal["date"].to_numpy() == d] * d_sq_u[df_unbal["date"].to_numpy() == d])) * n_days_u for d in uniq_dates]
    )
    ref_day_pool = np.array(
        [float(np.sum(d_sq_u[df_unbal["date"].to_numpy() == d])) * (n_days_u / len(df_unbal)) for d in uniq_dates]
    )
    assert dm["n_days"] == n_days_u
    assert dm["eq17_dm_t"] == round(nw_dm_t(ref_day_eq17, lags=5), 2)
    assert dm["pool_dm_t"] == round(nw_dm_t(ref_day_pool, lags=5), 2)
    # Confirm a wrong grouping (modulo 3 instead of trading date) yields a distinct t-statistic
    wrong_grp = np.array([float(np.sum((w_eq_u * d_sq_u)[np.arange(len(df_unbal)) % 3 == g])) * 3 for g in range(3)])
    assert round(nw_dm_t(wrong_grp, lags=5), 2) != dm["eq17_dm_t"]

    # 5. Causal variant selector zero-lookahead check (catches both current-month and full-sample lookahead)
    p1, _ = causal_nested_blend(df, ["w4", "lasso"], regime_aware=False)
    p2, _ = causal_nested_blend(df, ["w4", "w3", "lasso"], regime_aware=True)
    # Add an unchosen candidate that is weak in Mar-May but huge-margin perfect on June in df_p
    jun = (df["month"] == "2021-06").to_numpy()
    p_jun_trap = np.where(jun, p1 + 5.0, p1 + 0.35)
    cands = {"blend2_global": p1, "blend3_regime": p2, "june_trap": p_jun_trap}
    sel_a, hist_a = causal_variant_selector(df, cands)
    assert hist_a["2021-06"] != "june_trap"

    df_p = df.copy()
    df_p.loc[jun, "y_true"] = p_jun_trap[jun]
    # Verify trap genuinely dominates BOTH on June alone AND across all of Mar-Jun in df_p
    chosen_jun = hist_a["2021-06"]
    assert (
        evaluate_predictions(df_p.loc[jun], p_jun_trap[jun])["equal_17"]["oos_r2"]
        > evaluate_predictions(df_p.loc[jun], cands[chosen_jun][jun])["equal_17"]["oos_r2"]
    )
    assert (
        evaluate_predictions(df_p, p_jun_trap)["equal_17"]["oos_r2"]
        > evaluate_predictions(df_p, cands[chosen_jun])["equal_17"]["oos_r2"]
    )
    sel_b, hist_b = causal_variant_selector(df_p, cands)
    assert np.array_equal(sel_a[~jun], sel_b[~jun])
    assert hist_a == hist_b

    # 6. Regime fits must slice one global fold-level Equal-17 weight vector rw (not ones or per-regime rw)
    rng_rw = np.random.default_rng(101)
    rw_rows = []
    for mo in ("2021-03", "2021-04"):
        base_day = pd.Timestamp(f"{mo}-03 09:30:00", tz="America/New_York")
        for asset in ("AAA", "BBB"):
            for minute in (15, 180, 360):
                n_rep = 80 if (asset == "AAA" and minute == 15) else 120
                for rep in range(n_rep):
                    ts = base_day + pd.Timedelta(days=rep % 10, minutes=minute + (rep // 10))
                    y_t = float(rng_rw.normal(-5.0, 0.5))
                    # Make BBB have small baseline MSE in open_60m but huge baseline MSE in midday/close_60m,
                    # so global Eq-17 rw weights AAA heavily in open_60m whereas per-regime rw & uniform ones do not.
                    if asset == "AAA":
                        base_sd = 0.20 if minute == 15 else 0.20
                        w4_pred = y_t + float(rng_rw.normal(0.0, 0.05))
                        la_pred = y_t + float(rng_rw.normal(0.0, 0.50))
                    else:
                        base_sd = 0.12 if minute == 15 else 2.50
                        w4_pred = y_t + float(rng_rw.normal(0.0, 0.50))
                        la_pred = y_t + float(rng_rw.normal(0.0, 0.05))
                    rw_rows.append({
                        "timestamp": ts,
                        "asset": asset,
                        "month": mo,
                        "y_true": y_t,
                        "y_base": y_t + float(rng_rw.normal(0.0, base_sd)),
                        "w4": w4_pred,
                        "lasso": la_pred,
                    })
    df_rw = pd.DataFrame(rw_rows)
    _, w_rw = causal_nested_blend(df_rw, ["w4", "lasso"], regime_aware=True)
    pr_m = (df_rw["month"] == "2021-03").to_numpy()
    reg_m = assign_intraday_regime(df_rw["timestamp"])
    open_pr = pr_m & (reg_m == "open_60m")

    y_pr_all = df_rw.loc[pr_m, "y_true"].to_numpy(dtype=np.float64)
    b_pr_all = df_rw.loc[pr_m, "y_base"].to_numpy(dtype=np.float64)
    a_pr_all = df_rw.loc[pr_m, "asset"].to_numpy()
    rw_global_slice = equal17_row_weights(y_pr_all, b_pr_all, a_pr_all)[reg_m[pr_m] == "open_60m"]
    rw_per_regime = equal17_row_weights(
        df_rw.loc[open_pr, "y_true"].to_numpy(dtype=np.float64),
        df_rw.loc[open_pr, "y_base"].to_numpy(dtype=np.float64),
        df_rw.loc[open_pr, "asset"].to_numpy(),
    )
    P_open = df_rw.loc[open_pr, ["w4", "lasso"]].to_numpy(dtype=np.float64)
    y_open = df_rw.loc[open_pr, "y_true"].to_numpy(dtype=np.float64)
    grid = np.linspace(0.0, 1.0, 2001)

    def _brute_w4(weights_vec: np.ndarray) -> float:
        preds = grid[:, None] * P_open[:, 0][None, :] + (1.0 - grid)[:, None] * P_open[:, 1][None, :]
        losses = ((preds - y_open[None, :]) ** 2) @ weights_vec
        return float(grid[int(np.argmin(losses))])

    w4_exact_global = _brute_w4(rw_global_slice)
    w4_wrong_ones = _brute_w4(np.ones_like(rw_global_slice))
    w4_wrong_per_reg = _brute_w4(rw_per_regime)
    assert abs(w4_exact_global - w4_wrong_ones) > 0.10
    assert abs(w4_exact_global - w4_wrong_per_reg) > 0.10
    assert w_rw["2021-04"]["open_60m"][0] == pytest.approx(w4_exact_global, abs=1e-3)

    # 7. Release filename resolution: flat name, nested fallback, and FileNotFoundError
    d_flat = tmp_path / "flat"
    d_flat.mkdir()
    (d_flat / "xgb_v2_h5_val_mar_jun.parquet").write_bytes(b"ok")
    assert (
        resolve_oof_parquet(d_flat, ["xgb_v2_h5_val_mar_jun.parquet", "h5/xgb_w4_h5_oof.parquet"])
        == d_flat / "xgb_v2_h5_val_mar_jun.parquet"
    )
    d_fallback = tmp_path / "fallback"
    (d_fallback / "h5").mkdir(parents=True)
    (d_fallback / "h5" / "xgb_w4_h5_oof.parquet").write_bytes(b"ok")
    assert (
        resolve_oof_parquet(d_fallback, ["xgb_v2_h5_val_mar_jun.parquet", "h5/xgb_w4_h5_oof.parquet"])
        == d_fallback / "h5" / "xgb_w4_h5_oof.parquet"
    )
    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    with pytest.raises(FileNotFoundError, match="None of the expected OOF parquets exist"):
        resolve_oof_parquet(d_empty, ["xgb_v2_h5_val_mar_jun.parquet", "h5/xgb_w4_h5_oof.parquet"])
