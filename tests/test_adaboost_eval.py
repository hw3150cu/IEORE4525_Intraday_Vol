"""Tests for tuning/score_adaboost.py: March-June lockbox guard, canonical labels, and matched-row parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_tuning import _synthetic_v4_frame

from tuning import final_pass as F
from tuning import july_eval as E
from tuning import score_adaboost as A
from tuning import splits as S
from tuning.metrics import baseline_log_rv


def _write_mar_jun_forecasts(folder: Path, df: pd.DataFrame, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    for H in S.HORIZONS:
        ok = S.scored_mask(df, H) & df["month"].isin(E.MAR_JUN).to_numpy()
        g = df.loc[ok]
        base = pd.DataFrame({
            "timestamp": pd.DatetimeIndex(g["timestamp"]).tz_convert("America/New_York"),
            "asset": g["asset"].astype(str).to_numpy(),
            "month": g["month"].astype(str).to_numpy(),
            "date": g["date"].to_numpy(),
            "y_true": g[f"target_h{H}"].to_numpy(np.float64),
            "y_base": baseline_log_rv(g[f"rv_{H}m"]),
        })
        for name in E.FILES["mar_jun"].values():
            f = base.assign(y_pred=base["y_true"] + rng.normal(0, 0.3, len(base)))
            pq.write_table(pa.Table.from_pandas(f, preserve_index=False), folder / name.format(H=H))


def _make_adaboost_frame(df: pd.DataFrame, *, keep_frac: float = 1.0, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for H in S.HORIZONS:
        ok = S.scored_mask(df, H) & df["month"].isin(E.MAR_JUN).to_numpy()
        g = df.loc[ok]
        if keep_frac < 1.0:
            keep = rng.random(len(g)) < keep_frac
            g = g.loc[keep]
        parts.append(pd.DataFrame({
            "timestamp": pd.DatetimeIndex(g["timestamp"]).tz_convert("America/New_York"),
            "asset": g["asset"].astype(str).to_numpy(),
            "month": g["month"].astype(str).to_numpy(),
            "H": H,
            "p": rng.uniform(0.01, 0.99, len(g)),
        }))
    return pd.concat(parts, ignore_index=True)


def test_adaboost_loader_refuses_july_and_invalid_inputs(tmp_path):
    raw = _synthetic_v4_frame(n_per_asset=420, seed=5)
    df_july = S.enforce_lockbox_guard(raw, last_month="2021-07")
    ok_j = S.scored_mask(df_july, 15) & (df_july["month"] == "2021-07").to_numpy()
    g = df_july.loc[ok_j]
    bad_july = pd.DataFrame({
        "timestamp": g["timestamp"],
        "asset": g["asset"].astype(str),
        "month": "2021-07",
        "H": 15,
        "p": np.full(len(g), 0.2),
    })
    p_july = tmp_path / "ada_july.parquet"
    bad_july.to_parquet(p_july, index=False)
    with pytest.raises(F.ProtocolError, match="Lockbox breach"):
        A.load_adaboost_predictions(p_july)

    df_jun = S.enforce_lockbox_guard(raw, last_month="2021-06")
    good = _make_adaboost_frame(df_jun)

    # Out-of-range probability
    bad_p = good.copy()
    bad_p.loc[0, "p"] = 1.05
    p_oob = tmp_path / "ada_oob.parquet"
    bad_p.to_parquet(p_oob, index=False)
    with pytest.raises(F.ProtocolError, match=r"\[0, 1\]"):
        A.load_adaboost_predictions(p_oob)

    # NaN probability
    bad_nan = good.copy()
    bad_nan.loc[0, "p"] = np.nan
    p_nan = tmp_path / "ada_nan.parquet"
    bad_nan.to_parquet(p_nan, index=False)
    with pytest.raises(F.ProtocolError, match="non-finite"):
        A.load_adaboost_predictions(p_nan)

    # Duplicate (H, timestamp, asset)
    bad_dup = pd.concat([good, good.iloc[[0]]], ignore_index=True)
    p_dup = tmp_path / "ada_dup.parquet"
    bad_dup.to_parquet(p_dup, index=False)
    with pytest.raises(F.ProtocolError, match="duplicate"):
        A.load_adaboost_predictions(p_dup)

    # Mismatched month label vs NY timestamp
    bad_mo = good.copy()
    bad_mo.loc[0, "month"] = "2021-06" if bad_mo.loc[0, "month"] != "2021-06" else "2021-03"
    p_mo = tmp_path / "ada_mo.parquet"
    bad_mo.to_parquet(p_mo, index=False)
    with pytest.raises(F.ProtocolError, match="disagrees with NY timestamp"):
        A.load_adaboost_predictions(p_mo)


def test_adaboost_full_coverage_matches_july_eval_classification_exactly(tmp_path):
    raw = _synthetic_v4_frame(n_per_asset=400, seed=13)
    ds_path = tmp_path / "ds.parquet"
    raw.to_parquet(ds_path, index=False)
    df = S.enforce_lockbox_guard(raw, last_month="2021-06")
    df["asset"] = df["asset"].astype(str)
    _write_mar_jun_forecasts(tmp_path, df, seed=3)

    ada_df = _make_adaboost_frame(df, keep_frac=1.0, seed=9)
    ada_path = tmp_path / "adaboost.parquet"
    ada_df.to_parquet(ada_path, index=False)

    ada_loaded = A.load_adaboost_predictions(ada_path)
    ds_loaded = A.load_mar_jun_dataset(ds_path)
    cls_df, cal_df, cov = A.score_adaboost(ada_loaded, ds_loaded, forecast_dirs=[tmp_path])

    pre = json.loads(E.PREREG.read_text())
    ref = E.score([tmp_path], "mar_jun", E.MAR_JUN, ds_path, pre["classification"]["sigma"],
                  weights=pre["blend_weights"])["classification"]

    assert set(cls_df["model"]) == set(E.MODELS) | {"adaboost"}
    for H in S.HORIZONS:
        assert cov[str(H)]["coverage_frac"] == pytest.approx(1.0)
        assert cov[str(H)]["matched_rows_scope"] == "full_canonical"
        for scope in ("all 17", "liquid 15"):
            sub = cls_df[(cls_df.H == H) & (cls_df.scope == scope)].set_index("model")
            ref_sub = ref[(ref.H == H) & (ref.scope == scope)].set_index("model")
            assert len(set(sub["n"])) == 1
            for m in E.MODELS:
                assert sub.loc[m, "pr_auc"] == pytest.approx(ref_sub.loc[m, "pr_auc"], rel=1e-12)
                assert sub.loc[m, "recall"] == pytest.approx(ref_sub.loc[m, "recall"], rel=1e-12)
            # Calibration bin counts sum to n for every probabilistic model including adaboost
            for m in (*E.MODELS[1:], "adaboost"):
                cal_m = cal_df[(cal_df.H == H) & (cal_df.scope == scope) & (cal_df.model == m)]
                assert int(cal_m["count"].sum()) == int(sub.loc[m, "n"])


def test_adaboost_partial_coverage_scores_all_models_on_identical_matched_rows(tmp_path):
    raw = _synthetic_v4_frame(n_per_asset=400, seed=19)
    ds_path = tmp_path / "ds.parquet"
    raw.to_parquet(ds_path, index=False)
    df = S.enforce_lockbox_guard(raw, last_month="2021-06")
    df["asset"] = df["asset"].astype(str)
    _write_mar_jun_forecasts(tmp_path, df, seed=5)

    # Simulate AdaBoost dropna() keeping ~70% of rows
    ada_df = _make_adaboost_frame(df, keep_frac=0.70, seed=21)
    ada_path = tmp_path / "adaboost_partial.parquet"
    ada_df.to_parquet(ada_path, index=False)

    out_dir = tmp_path / "out"
    rc = A.main([
        "--adaboost", str(ada_path),
        "--dataset", str(ds_path),
        "--forecasts", str(tmp_path),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    cls_df = pd.read_csv(out_dir / "mar_jun_classification_with_adaboost.csv")
    src = json.loads((out_dir / "mar_jun_adaboost_source.json").read_text())
    assert src["lockbox_touched"] is False
    assert set(src["dataset"]["rows_by_month"]) <= {"2021-01", "2021-02", "2021-03", "2021-04", "2021-05", "2021-06"}

    for H in S.HORIZONS:
        assert 0.5 < src["coverage"][str(H)]["coverage_frac"] < 0.9
        assert src["coverage"][str(H)]["matched_rows_scope"] == "adaboost_matched_subset"
        for scope in ("all 17", "liquid 15"):
            sub = cls_df[(cls_df.H == H) & (cls_df.scope == scope)]
            assert sub["n"].nunique() == 1
            assert sub["base_rate"].nunique() == 1
            assert set(sub["model"]) == set(E.MODELS) | {"adaboost"}


def test_adaboost_standalone_drops_unlabelled_coldstart_ticker_and_handles_naive_timestamps(tmp_path):
    raw = _synthetic_v4_frame(n_per_asset=400, seed=23)
    # Remove one asset from Jan-Feb so it has no training rows in March (like COIN in April)
    ts = pd.DatetimeIndex(raw["timestamp"])
    raw = raw[~((raw["asset"] == "TSLA") & (ts.month < 3))].reset_index(drop=True)
    ds_path = tmp_path / "ds_cold.parquet"
    raw.to_parquet(ds_path, index=False)
    df = S.enforce_lockbox_guard(raw, last_month="2021-06")
    df["asset"] = df["asset"].astype(str)

    ada_df = _make_adaboost_frame(df, keep_frac=1.0, seed=29)
    # Convert timestamps to tz-naive NY wall clock (common notebook output)
    ada_df["timestamp"] = pd.DatetimeIndex(ada_df["timestamp"]).tz_localize(None)
    ada_path = tmp_path / "ada_naive.parquet"
    ada_df.to_parquet(ada_path, index=False)

    ada_loaded = A.load_adaboost_predictions(ada_path, horizons=(15,))
    ds_loaded = A.load_mar_jun_dataset(ds_path)
    cls_df, cal_df, cov = A.score_adaboost(ada_loaded, ds_loaded, forecast_dirs=None, horizons=(15,))
    assert set(cls_df["model"]) == {"adaboost"}
    assert cov["15"]["unmatched_adaboost_rows"] > 0
    assert cov["15"]["coverage_frac"] == pytest.approx(1.0)
    assert int(cal_df[cal_df["scope"] == "all 17"]["count"].sum()) == int(
        cls_df[cls_df["scope"] == "all 17"]["n"].iloc[0]
    )


def test_adaboost_missing_whole_month_reports_partial_coverage_against_all_mar_jun(tmp_path):
    raw = _synthetic_v4_frame(n_per_asset=400, seed=31)
    ds_path = tmp_path / "ds.parquet"
    raw.to_parquet(ds_path, index=False)
    df = S.enforce_lockbox_guard(raw, last_month="2021-06")
    df["asset"] = df["asset"].astype(str)
    _write_mar_jun_forecasts(tmp_path, df, seed=7)

    # Drop the entire month of June from AdaBoost predictions
    ada_df = _make_adaboost_frame(df, keep_frac=1.0, seed=13)
    ada_df = ada_df[ada_df["month"] != "2021-06"].reset_index(drop=True)
    ada_path = tmp_path / "ada_no_june.parquet"
    ada_df.to_parquet(ada_path, index=False)

    ada_loaded = A.load_adaboost_predictions(ada_path)
    ds_loaded = A.load_mar_jun_dataset(ds_path)
    cls_df, _, cov = A.score_adaboost(ada_loaded, ds_loaded, forecast_dirs=[tmp_path])

    for H in S.HORIZONS:
        assert cov[str(H)]["months"] == list(E.MAR_JUN)
        assert cov[str(H)]["missing_months"] == ["2021-06"]
        assert cov[str(H)]["coverage_frac"] < 0.85
        assert cov[str(H)]["matched_rows_scope"] == "adaboost_matched_subset"
        sub = cls_df[(cls_df.H == H) & (cls_df.scope == "all 17")]
        assert (sub["matched_rows_scope"] == "adaboost_matched_subset").all()
        assert (sub["n"] < sub["canonical_n"]).all()
        assert sub["n"].nunique() == 1
