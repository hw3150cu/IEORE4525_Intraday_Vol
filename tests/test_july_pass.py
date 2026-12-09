"""The July 2021 final pass: loader cut-off, final fold, frozen settings, refit, run-once guard, scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_tuning import _synthetic_v4_frame

from intraday_vol.api import read_parquet_robust
from intraday_vol.modeling.support import fit_decile_thresholds
from tuning import final_pass as F
from tuning import july_eval as E
from tuning import july_trees as T
from tuning import splits as S
from tuning.metrics import baseline_log_rv
from tuning.optuna_xgb import fit_and_predict_outer_fold


def _with_august(raw: pd.DataFrame) -> pd.DataFrame:
    aug = raw[pd.DatetimeIndex(raw["timestamp"]).month == 7].copy()
    aug["timestamp"] = pd.DatetimeIndex(aug["timestamp"]) + pd.Timedelta(days=31)
    return pd.concat([raw, aug], ignore_index=True)


# --------------------------------------------------------------------------
# loader and folds
# --------------------------------------------------------------------------
def test_lockbox_guard_cuts_at_june_by_default_and_july_only_when_asked():
    raw = _with_august(_synthetic_v4_frame())
    june = S.enforce_lockbox_guard(raw)
    july = S.enforce_lockbox_guard(raw, last_month="2021-07")
    assert june["month"].max() == "2021-06"
    assert july["month"].max() == "2021-07" and "2021-08" not in set(july["month"])
    for bad in ("2021-05", "2021-08"):
        with pytest.raises(ValueError, match="Lockbox breach"):
            S.enforce_lockbox_guard(raw, last_month=bad)


def test_july_load_refuses_the_june_only_staged_file(tmp_path, monkeypatch):
    staged = tmp_path / "staged.parquet"
    staged.write_bytes(b"")
    monkeypatch.setattr(S, "STAGED_PARQUET_173", staged)
    with pytest.raises(ValueError, match="explicit parquet_path"):
        S.load_trainval_dataset(include_all_173=True, last_month="2021-07")


@pytest.mark.parametrize("horizon", [5, 15, 30])
def test_final_fold_for_june_is_exactly_the_outer_fold_4(horizon):
    df = S.enforce_lockbox_guard(_synthetic_v4_frame())
    fold = S.make_final_fold(df, horizon, "2021-06")
    outer = dict(S.make_outer_splits(df, horizon))["2021-06"]
    assert np.array_equal(fold.train_mask, outer.train_mask)
    assert np.array_equal(fold.val_mask, outer.val_mask)


def test_final_fold_for_july_trains_on_january_to_june_only():
    df = S.enforce_lockbox_guard(_with_august(_synthetic_v4_frame()), last_month="2021-07")
    fold = S.make_final_fold(df, 15, "2021-07")
    m = df["month"].to_numpy()
    assert m[fold.train_mask].max() == "2021-06" and set(m[fold.val_mask]) == {"2021-07"}
    first_july = pd.DatetimeIndex(df.loc[fold.val_mask, "timestamp"]).min()
    last_train = pd.DatetimeIndex(df.loc[fold.train_mask, "timestamp"]).max()
    assert first_july - last_train >= pd.Timedelta(minutes=S.EMBARGO_MINUTES)
    with pytest.raises(ValueError, match="Lockbox breach"):
        S.make_final_fold(df, 15, "2021-05")


# --------------------------------------------------------------------------
# frozen settings and refit
# --------------------------------------------------------------------------
# June (Fold 4) tree counts and learning rates from the models-v1 / models-v2 release manifests.
MANIFEST_JUNE = {
    (3, 5): (1097, 0.007587600127282627), (3, 15): (1032, 0.014078135617035172), (3, 30): (1243, 0.015258179835265335),
    (4, 5): (2400, 0.007340588361213802), (4, 15): (825, 0.023002075185875315), (4, 30): (1996, 0.004753447208181725),
}


@pytest.mark.parametrize("wave,horizon", sorted(MANIFEST_JUNE))
def test_frozen_settings_are_the_published_june_settings(wave, horizon):
    cfg = T.wave_config(wave, horizon)
    n_trees, lr = MANIFEST_JUNE[(wave, horizon)]
    assert cfg["n_trees"] == n_trees and cfg["params"]["learning_rate"] == lr
    assert cfg["feature_set"] == "all_173" and cfg["representation"] == "v4_raw"
    assert cfg["ticker_encoding"] == "native_cat" and cfg["target_mode"] == "log_rv"
    if wave == 4:
        assert cfg["train_weight_mode"] == "equal_17" and cfg["ticker_dropout"] == 0.05
    else:
        assert cfg["train_weight_mode"] == "uniform" and cfg["ticker_dropout"] == 0.0
    assert T.SEEDS == (42, 137, 2026, 777, 9999)


def test_refit_month_is_the_optuna_refit_averaged_over_seeds():
    df = S.enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=3))
    cfg = dict(T.wave_config(4, 15), n_trees=6)
    seeds = (42, 137)
    frame, per_seed = T.refit_month(df, cfg, "2021-06", seeds, n_jobs=1)
    fold = S.make_final_fold(df, 15, "2021-06")
    direct = []
    for seed in seeds:
        y, p = fit_and_predict_outer_fold(
            df, 15, fold.train_mask, fold.val_mask, cfg["params"], 6, target_mode="log_rv",
            representation="v4_raw", ticker_encoding="native_cat", train_liquid_only=False, seed=seed,
            n_jobs=1, default_feature_set="all_173", train_weight_mode="equal_17", ticker_dropout=0.05)
        direct.append(p)
    assert len(frame) == int(fold.val_mask.sum()) and set(frame["month"]) == {"2021-06"}
    assert np.array_equal(frame["y_pred"].to_numpy(), np.mean(np.vstack(direct), axis=0))
    assert np.array_equal(per_seed["y_pred_seed137"].to_numpy(), direct[1])
    assert np.allclose(frame["y_base"], baseline_log_rv(df.loc[fold.val_mask, "rv_15m"]))
    assert np.array_equal(frame["y_true"].to_numpy(), y)


# --------------------------------------------------------------------------
# run-once guard
# --------------------------------------------------------------------------
def test_marker_is_claimed_once(tmp_path):
    marker = tmp_path / "MARKER.txt"
    F.claim_marker(marker, "STARTED\n")
    with pytest.raises(F.ProtocolError):
        F.claim_marker(marker, "STARTED again\n")
    assert marker.read_text() == "STARTED\n"


def test_july_trees_needs_final_pass_and_records_a_failed_pass(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        T.july(False, tmp_path, list(T.PAIRS), 1, None, None)
    monkeypatch.setattr(T, "MARKER_DIR", tmp_path / "markers")
    monkeypatch.setattr(T, "JULY_DIR", tmp_path / "models-final")
    monkeypatch.setattr(T, "source_state", lambda: {"commit": "abc", "tracked_changes": [], "clean": True})
    monkeypatch.setattr(T, "preflight", lambda source, markers, outputs, release, receipt=None:
                        F.local_checks(source, markers, outputs))        # offline: the local checks only
    monkeypatch.setattr(T, "require_canonical_dataset", lambda path: {"sha256": F.DATASET_V4_SHA256})
    seen = []

    def interrupted(parquet, month):
        seen.append(sorted(p.name for p in T.MARKER_DIR.iterdir()))     # markers exist before July is read
        raise KeyboardInterrupt

    monkeypatch.setattr(T, "load_frame", interrupted)
    with pytest.raises(KeyboardInterrupt):
        T.july(True, tmp_path, list(T.PAIRS), 1, None, "test")
    assert len(seen[0]) == len(T.PAIRS)
    for pair in T.PAIRS:
        text = T.marker_path(*pair).read_text()
        assert text.startswith("STARTED") and "FAILED" in text
    with pytest.raises(F.ProtocolError, match="already opened"):
        T.july(True, tmp_path, [(4, 5)], 1, None, "test")


def test_july_trees_refuses_a_dataset_that_is_not_the_release_file(tmp_path):
    fake = tmp_path / "feature_dataset_all.parquet"
    fake.write_bytes(b"not the release")
    with pytest.raises(F.ProtocolError, match="not the dataset-v4 release file"):
        F.require_canonical_dataset(fake)


def test_pairs_parse_and_reject_unknown_ones():
    assert T.parse_pairs(None) == list(T.PAIRS)
    assert T.parse_pairs(["w4h5", "W3H30"]) == [(4, 5), (3, 30)]
    for bad in (["w5h5"], ["w4h10"], ["w4h5", "w4h5"]):
        with pytest.raises(F.ProtocolError):
            T.parse_pairs(bad)


def _fake_pair(out_dir, wave, H, month, record):
    cfg = T.wave_config(wave, H)
    frame = pd.DataFrame({"timestamp": pd.DatetimeIndex(["2021-06-01 10:00"]).tz_localize("America/New_York"),
                          "asset": ["AAA"], "month": [month], "date": [pd.Timestamp("2021-06-01").date()],
                          "y_true": [0.0], "y_base": [0.0], "y_pred": [0.0]})
    seeds = frame[["timestamp", "asset"]].assign(**{f"y_pred_seed{s}": 0.0 for s in T.SEEDS})
    T.write_pair(out_dir, cfg, month, frame, seeds, record)


def test_dry_run_pairs_assemble_into_one_report(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "DRYRUN_DIR", tmp_path / "dry")
    monkeypatch.setattr(T, "DRYRUN_REPORT", tmp_path / "july_trees_dryrun.csv")
    for w, H in T.PAIRS:
        _fake_pair(T.DRYRUN_DIR, w, H, "2021-06", {"source": {"commit": "abc"}, "dataset": {"sha256": "x"},
                   "comparison": {"wave": w, "H": H, "reproduced": True}, "machine": f"node{w}{H}"})
    assert T.assemble("2021-06") == 0
    assert len(pd.read_csv(tmp_path / "july_trees_dryrun.csv")) == len(T.PAIRS)
    _fake_pair(T.DRYRUN_DIR, 4, 5, "2021-06", {"source": {"commit": "abc"}, "dataset": {"sha256": "x"},
               "comparison": {"wave": 4, "H": 5, "reproduced": False}})
    assert T.assemble("2021-06") == 1
    T.pair_outputs(T.DRYRUN_DIR, T.wave_config(4, 5), "2021-06")[2].unlink()
    assert T.assemble("2021-06") == 1


def test_july_assemble_needs_all_pairs_one_commit_the_pinned_dataset_and_completed_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "JULY_DIR", tmp_path / "models-final")
    monkeypatch.setattr(T, "MARKER_DIR", tmp_path / "markers")
    T.MARKER_DIR.mkdir()
    rec = {"status": "frozen_july_single_pass", "source": {"commit": "abc", "clean": True},
           "dataset": {"sha256": F.DATASET_V4_SHA256}}
    for w, H in T.PAIRS:
        _fake_pair(T.JULY_DIR, w, H, "2021-07", rec)
        T.marker_path(w, H).write_text("STARTED commit abc\nCOMPLETED\n")
    (T.JULY_DIR / "stray.json").write_text("{}\n")
    assert T.assemble("2021-07") == 0
    assert json.loads((T.JULY_DIR / "models_final_manifest.json").read_text())["source"]["commit"] == "abc"
    assert "stray.json" not in (T.JULY_DIR / "SHA256SUMS.txt").read_text()
    # Tampered prediction parquet is refused
    pred_p = T.pair_outputs(T.JULY_DIR, T.wave_config(4, 5), "2021-07")[0]
    orig_pred = pred_p.read_bytes()
    pred_p.write_bytes(orig_pred + b"x")
    with pytest.raises(F.ProtocolError, match="changed"):
        T.assemble("2021-07")
    pred_p.write_bytes(orig_pred)
    # Missing seeds parquet is refused
    seeds_p = T.pair_outputs(T.JULY_DIR, T.wave_config(4, 5), "2021-07")[1]
    orig_seeds = seeds_p.read_bytes()
    seeds_p.unlink()
    with pytest.raises(F.ProtocolError, match="missing"):
        T.assemble("2021-07")
    seeds_p.write_bytes(orig_seeds)
    # Failed marker / mismatched commit marker are refused
    T.marker_path(3, 15).write_text("STARTED commit abc\nFAILED\n")
    with pytest.raises(F.ProtocolError, match="not COMPLETED"):
        T.assemble("2021-07")
    T.marker_path(3, 15).write_text("STARTED commit zzz\nCOMPLETED\n")
    with pytest.raises(F.ProtocolError, match="does not match commit"):
        T.assemble("2021-07")
    T.marker_path(3, 15).write_text("STARTED commit abc\nCOMPLETED\n")
    # Dirty source, wrong status, different commit, or wrong dataset are refused
    _fake_pair(T.JULY_DIR, 3, 30, "2021-07", {**rec, "source": {"commit": "abc", "clean": False}})
    with pytest.raises(F.ProtocolError, match="dirty"):
        T.assemble("2021-07")
    _fake_pair(T.JULY_DIR, 3, 30, "2021-07", {**rec, "status": "dryrun_june"})
    with pytest.raises(F.ProtocolError, match="frozen July"):
        T.assemble("2021-07")
    _fake_pair(T.JULY_DIR, 3, 30, "2021-07", {**rec, "source": {"commit": "def", "clean": True}})
    with pytest.raises(F.ProtocolError, match="different commits"):
        T.assemble("2021-07")
    _fake_pair(T.JULY_DIR, 3, 30, "2021-07", {**rec, "dataset": {"sha256": "other"}})
    with pytest.raises(F.ProtocolError, match="another dataset"):
        T.assemble("2021-07")


def test_receipt_stands_in_for_the_network_checks_on_an_offline_machine(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "network_checks", lambda markers, release: None)
    source = {"commit": "abc", "tracked_changes": [], "clean": True}
    markers = [T.marker_path(*p) for p in T.PAIRS]
    path = tmp_path / "receipt.json"
    F.write_receipt(path, source, markers, "models-final")
    F.check_receipt(path, source, markers[:2], "models-final")
    r = json.loads(path.read_text())
    # Small NTP skew (10s ahead) is tolerated; large future timestamp is rejected
    path.write_text(json.dumps(dict(r, checked_at=r["checked_at"] + 10)))
    F.check_receipt(path, source, markers[:2], "models-final")
    path.write_text(json.dumps(dict(r, checked_at=r["checked_at"] + F.RECEIPT_SKEW_S + 30)))
    with pytest.raises(F.ProtocolError, match="old"):
        F.check_receipt(path, source, markers, "models-final")
    path.write_text(json.dumps(r))
    with pytest.raises(F.ProtocolError, match="commit"):
        F.check_receipt(path, dict(source, commit="def"), markers, "models-final")
    with pytest.raises(F.ProtocolError, match="release"):
        F.check_receipt(path, source, markers, "models-v4")
    path.write_text(json.dumps(dict(r, checked_at=r["checked_at"] - F.RECEIPT_MAX_AGE_S - 60)))
    with pytest.raises(F.ProtocolError, match="old"):
        F.check_receipt(path, source, markers, "models-final")


def test_preflight_refuses_a_dirty_tree(tmp_path):
    source = {"commit": "abc", "tracked_changes": [" M tuning/july_trees.py"], "clean": False}
    with pytest.raises(F.ProtocolError, match="uncommitted"):
        F.preflight(source, tmp_path / "m.txt", tmp_path / "out", "models-final")
    clean = dict(source, tracked_changes=[], clean=True)
    (tmp_path / "out").write_text("earlier results")
    with pytest.raises(F.ProtocolError, match="already exists"):
        F.local_checks(clean, tmp_path / "m.txt", [tmp_path / "out"])


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def _write_forecasts(folder: Path, df: pd.DataFrame, H: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    ok = S.scored_mask(df, H) & df["month"].isin(E.MAR_JUN).to_numpy()
    g = df.loc[ok]
    base = pd.DataFrame({
        "timestamp": pd.DatetimeIndex(g["timestamp"]).tz_convert("America/New_York"),
        "asset": g["asset"].astype(str).to_numpy(), "month": g["month"].to_numpy(), "date": g["date"].to_numpy(),
        "y_true": g[f"target_h{H}"].to_numpy(np.float64),
        "y_base": baseline_log_rv(g[f"rv_{H}m"]),
    })
    for name in E.FILES["mar_jun"].values():
        f = base.assign(y_pred=base["y_true"] + rng.normal(0, 0.3, len(base)))
        pq.write_table(pa.Table.from_pandas(f, preserve_index=False), folder / name.format(H=H))


def test_scoring_aligns_rows_and_blends_with_equal_weights(tmp_path):
    df = S.enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=5))
    _write_forecasts(tmp_path, df, 15, seed=1)
    d = E.load_forecasts([tmp_path], "mar_jun", 15, E.MAR_JUN)
    assert np.allclose(d["blend3"], (d["w4"] + d["w3"] + d["lasso"]) / 3)
    assert np.array_equal(d["baseline"], d["y_base"])
    reg = pd.DataFrame(E.regression_table(d, 15))
    assert reg.loc[(reg.model == "baseline") & (reg.slice == "all_17"), "oos_r2"].iloc[0] == pytest.approx(0.0)
    dm = pd.DataFrame(E.dm_table(d, 15))
    assert len(dm) == len(E.DM_PAIRS) and dm["eq17_p_t"].between(0, 1).all()
    lasso = tmp_path / "lasso_v4_h15_val_mar_jun.parquet"
    t = pq.read_table(lasso).slice(1)                           # drop one row: no longer aligned
    pq.write_table(t, lasso)
    with pytest.raises(F.ProtocolError, match="same rows"):
        E.load_forecasts([tmp_path], "mar_jun", 15, E.MAR_JUN)


def test_classification_thresholds_come_from_the_training_months_only(tmp_path):
    raw = _synthetic_v4_frame(n_per_asset=400, seed=9)
    june = pd.DatetimeIndex(raw["timestamp"]).month == 6
    raw.loc[june, "rv_h15"] = raw.loc[june, "rv_h15"] * 50     # June is far more volatile than January-May
    ds = S.enforce_lockbox_guard(raw)
    ds["asset"] = ds["asset"].astype(str)
    _write_forecasts(tmp_path, ds, 15, seed=2)
    d = E.load_forecasts([tmp_path], "mar_jun", 15, ("2021-06",))
    lab = E.label_rows(d, ds, 15)
    before = ds[(ds["month"] < "2021-06") & ds["target_valid_h15"].to_numpy(bool)]
    thr = fit_decile_thresholds(before, "asset", "rv_h15")
    assert np.allclose(lab["log_thr"], np.log(lab["asset"].map(thr).to_numpy(float) + 1e-5))
    assert lab["label"].mean() > 0.5                            # June's own quantile would give about 10%
    sigma = {"15": {m: 0.3 for m in E.MODELS[1:]}}
    c = pd.DataFrame(E.classification_table(lab, 15, sigma))
    assert set(c["model"]) == set(E.MODELS) and c["pr_auc"].between(0, 1).all()


def test_prereg_pins_weights_and_noise_scales(tmp_path, monkeypatch):
    df = S.enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=11))
    for H in S.HORIZONS:
        _write_forecasts(tmp_path, df, H, seed=H)
    monkeypatch.setattr(E, "PREREG", tmp_path / "prereg.json")
    E.prereg([tmp_path])
    pre = json.loads((tmp_path / "prereg.json").read_text())
    assert pre["blend_weights"] == {"w4": 1 / 3, "w3": 1 / 3, "lasso": 1 / 3}
    assert set(pre["classification"]["sigma"]) == {"5", "15", "30"}
    assert all(v > 0 for s in pre["classification"]["sigma"].values() for v in s.values())


def test_july_scoring_needs_final_pass(tmp_path):
    with pytest.raises(SystemExit):
        E.july(False, tmp_path)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_scoring_rejects_non_finite_values(tmp_path, bad):
    df = S.enforce_lockbox_guard(_synthetic_v4_frame(n_per_asset=360, seed=13))
    _write_forecasts(tmp_path, df, 15, seed=3)
    path = tmp_path / "xgb_v1_h15_val_mar_jun.parquet"
    f = read_parquet_robust(path)
    f.loc[f.index[7], "y_pred"] = bad
    pq.write_table(pa.Table.from_pandas(f, preserve_index=False), path)
    with pytest.raises(F.ProtocolError, match="non-finite y_pred"):
        E.load_forecasts([tmp_path], "mar_jun", 15, E.MAR_JUN)


def test_month_wins_counts_the_months_scored_including_july():
    raw = _synthetic_v4_frame(n_per_asset=420, seed=17)
    df = S.enforce_lockbox_guard(raw, last_month="2021-07")
    g = df[S.scored_mask(df, 15) & (df["month"] == "2021-07").to_numpy()]
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"timestamp": g["timestamp"].to_numpy(), "asset": g["asset"].astype(str).to_numpy(),
                      "month": g["month"].to_numpy(), "date": g["date"].to_numpy(),
                      "y_true": g["target_h15"].to_numpy(np.float64), "y_base": baseline_log_rv(g["rv_15m"])})
    d["baseline"] = d["y_base"]
    for m, sd in (("lasso", 0.6), ("w3", 0.6), ("w4", 0.6)):
        d[m] = d["y_true"] + rng.normal(0, sd, len(d))
    d["blend3"] = d["y_true"] + rng.normal(0, 0.05, len(d))   # far better than the others in July
    dm = pd.DataFrame(E.dm_table(d, 15)).set_index(["model", "vs"])
    assert dm.loc[("blend3", "lasso"), "month_wins"] == 1 and dm.loc[("blend3", "lasso"), "months"] == 1
    assert dm.loc[("lasso", "baseline"), "month_wins"] in (0, 1)


def test_july_scoring_runs_once_and_claims_its_marker_before_reading_july(tmp_path, monkeypatch):
    pre = tmp_path / "prereg.json"
    pre.write_text(E.PREREG.read_text())
    fdir = tmp_path / "forecasts"
    fdir.mkdir()
    for H in S.HORIZONS:
        for name in E.FILES["july"].values():
            (fdir / name.format(H=H)).write_bytes(b"placeholder")
    monkeypatch.setattr(E, "PREREG", pre)
    monkeypatch.setattr(E, "PREREG_SHA256", F.sha256_file(pre))
    monkeypatch.setattr(E, "RESULTS", tmp_path)
    monkeypatch.setattr(E, "EVAL_MARKER", tmp_path / "JULY_EVAL_SCORED_ONCE.txt")
    monkeypatch.setattr(E, "JULY_DIRS", (fdir,))
    monkeypatch.setattr(E, "source_state", lambda: {"commit": "abc", "tracked_changes": [], "clean": True})
    monkeypatch.setattr(E, "preflight", lambda source, markers, outputs, release=None:
                        F.local_checks(source, markers, outputs))
    monkeypatch.setattr(E, "git", lambda *a: type("R", (), {"returncode": 0})())
    monkeypatch.setattr(E, "require_canonical_dataset", lambda path: {"sha256": F.DATASET_V4_SHA256})
    seen = []

    def interrupted(*a, **k):
        seen.append(E.EVAL_MARKER.exists())
        raise KeyboardInterrupt

    monkeypatch.setattr(E, "score", interrupted)
    with pytest.raises(KeyboardInterrupt):
        E.july(True, tmp_path)
    assert seen == [True]
    text = E.EVAL_MARKER.read_text()
    assert text.startswith("STARTED") and "FAILED" in text
    with pytest.raises(F.ProtocolError, match="already opened"):
        E.july(True, tmp_path)
    E.EVAL_MARKER.unlink()
    (tmp_path / "final_eval_july_regression.csv").write_text("earlier results")
    with pytest.raises(F.ProtocolError, match="already exists"):
        E.july(True, tmp_path)
    (tmp_path / "final_eval_july_regression.csv").unlink()
    pre.write_text(pre.read_text().replace('"blend_rule"', '"blend_rule_changed"'))
    with pytest.raises(F.ProtocolError, match="not the pinned pre-registration"):
        E.july(True, tmp_path)


def test_july_scoring_refuses_missing_or_tampered_forecasts_before_claiming_marker(tmp_path, monkeypatch):
    pre = tmp_path / "prereg.json"
    pre.write_text(E.PREREG.read_text())
    fdir = tmp_path / "forecasts"
    fdir.mkdir()
    monkeypatch.setattr(E, "PREREG", pre)
    monkeypatch.setattr(E, "PREREG_SHA256", F.sha256_file(pre))
    monkeypatch.setattr(E, "RESULTS", tmp_path)
    monkeypatch.setattr(E, "EVAL_MARKER", tmp_path / "JULY_EVAL_SCORED_ONCE.txt")
    monkeypatch.setattr(E, "JULY_DIRS", (fdir,))
    monkeypatch.setattr(E, "source_state", lambda: {"commit": "abc", "tracked_changes": [], "clean": True})
    monkeypatch.setattr(E, "preflight", lambda source, markers, outputs, release=None:
                        F.local_checks(source, markers, outputs))
    monkeypatch.setattr(E, "git", lambda *a: type("R", (), {"returncode": 0})())
    monkeypatch.setattr(E, "require_canonical_dataset", lambda path: {"sha256": F.DATASET_V4_SHA256})
    with pytest.raises(F.ProtocolError, match="in none of"):
        E.july(True, tmp_path)
    assert not E.EVAL_MARKER.exists()
    # Now create files plus a mismatched SHA256SUMS.txt: still must fail before claiming marker
    sums = []
    for H in S.HORIZONS:
        for name in E.FILES["july"].values():
            p = fdir / name.format(H=H)
            p.write_bytes(b"placeholder")
            sums.append(f"{'0' * 64}  {p.name}")
    (fdir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    with pytest.raises(F.ProtocolError, match="does not match"):
        E.july(True, tmp_path)
    assert not E.EVAL_MARKER.exists()


def test_dm_table_uses_unrounded_t_for_student_t_pvalues():
    from scipy import stats
    raw = _synthetic_v4_frame(n_per_asset=420, seed=21)
    df = S.enforce_lockbox_guard(raw, last_month="2021-07")
    g = df[S.scored_mask(df, 15) & (df["month"] == "2021-07").to_numpy()]
    rng = np.random.default_rng(7)
    d = pd.DataFrame({
        "timestamp": g["timestamp"].to_numpy(), "asset": g["asset"].astype(str).to_numpy(),
        "month": g["month"].to_numpy(), "date": g["date"].to_numpy(),
        "y_true": g["target_h15"].to_numpy(np.float64), "y_base": baseline_log_rv(g["rv_15m"]),
    })
    d["baseline"] = d["y_base"]
    for m, sd in (("lasso", 0.35), ("w3", 0.33), ("w4", 0.31)):
        d[m] = d["y_true"] + rng.normal(0, sd, len(d))
    d["blend3"] = (d["w4"] + d["w3"] + d["lasso"]) / 3.0
    dm = pd.DataFrame(E.dm_table(d, 15))
    # Verify unrounded t-stat precision and exact Student-t p-value match
    assert any(abs(t - round(t, 2)) > 1e-4 for t in dm["eq17_dm_t"])
    for _, row in dm.iterrows():
        df_t = max(int(row["n_days"]) - 1, 1)
        assert row["eq17_p_t"] == pytest.approx(float(2 * stats.t.sf(abs(row["eq17_dm_t"]), df_t)), rel=1e-12)
        assert row["pool_p_t"] == pytest.approx(float(2 * stats.t.sf(abs(row["pool_dm_t"]), df_t)), rel=1e-12)


def test_july_scoring_happy_path_writes_all_tables_and_completed_marker(tmp_path, monkeypatch):
    raw = _synthetic_v4_frame(n_per_asset=420, seed=29)
    ts = pd.DatetimeIndex(raw["timestamp"])
    raw["timestamp"] = ts + pd.to_timedelta((np.arange(len(raw)) % 3) * 180, unit="m")
    ds_path = tmp_path / "dataset.parquet"
    raw.to_parquet(ds_path, index=False)
    df = S.enforce_lockbox_guard(raw, last_month="2021-07")
    lin_dir, tree_dir = tmp_path / "linear-v1", tmp_path / "models-final"
    lin_dir.mkdir()
    tree_dir.mkdir()
    rng = np.random.default_rng(11)
    for H in S.HORIZONS:
        fold = S.make_final_fold(df, H, "2021-07")
        val = df.loc[fold.val_mask]
        base_f = pd.DataFrame({
            "timestamp": val["timestamp"].to_numpy(),
            "asset": val["asset"].astype(str).to_numpy(),
            "month": val["month"].astype(str).to_numpy(),
            "date": val["date"].to_numpy(),
            "y_true": val[f"target_h{H}"].to_numpy(np.float64),
            "y_base": baseline_log_rv(val[f"rv_{H}m"]),
        })
        for model, fname, target_dir in (
            ("lasso", f"lasso_v4_h{H}_july.parquet", lin_dir),
            ("w3", f"xgb_v1_h{H}_july.parquet", tree_dir),
            ("w4", f"xgb_v2_h{H}_july.parquet", tree_dir),
        ):
            f = base_f.assign(y_pred=base_f["y_true"] + rng.normal(0, 0.25, len(base_f)))
            pq.write_table(T._to_table(f), target_dir / fname)
    for d_out in (lin_dir, tree_dir):
        sums = [f"{F.sha256_file(p)}  {p.name}" for p in sorted(d_out.glob("*.parquet"))]
        (d_out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")

    pre = tmp_path / "prereg.json"
    pre.write_text(E.PREREG.read_text())
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    monkeypatch.setattr(E, "PREREG", pre)
    monkeypatch.setattr(E, "PREREG_SHA256", F.sha256_file(pre))
    monkeypatch.setattr(E, "RESULTS", out_dir)
    monkeypatch.setattr(E, "EVAL_MARKER", out_dir / "JULY_EVAL_SCORED_ONCE.txt")
    monkeypatch.setattr(E, "JULY_DIRS", (lin_dir, tree_dir))
    monkeypatch.setattr(E, "source_state", lambda: {"commit": "abc", "tracked_changes": [], "clean": True})
    monkeypatch.setattr(E, "preflight", lambda source, markers, outputs, release=None:
                        F.local_checks(source, markers, outputs))
    monkeypatch.setattr(E, "git", lambda *a: type("R", (), {"returncode": 0})())
    monkeypatch.setattr(E, "require_canonical_dataset", lambda path: F.file_identity(path))

    assert E.july(True, ds_path) == 0
    marker_text = E.EVAL_MARKER.read_text()
    assert marker_text.startswith("STARTED") and "COMPLETED" in marker_text and "FAILED" not in marker_text
    for k in E.TABLES:
        assert (out_dir / f"final_eval_july_{k}.csv").exists()
    src = json.loads((out_dir / "final_eval_july_source.json").read_text())
    assert "2021-07" in src["dataset"]["rows_by_month"] and src["dataset"]["assets"] == df["asset"].nunique()
    cal = pd.read_csv(out_dir / "final_eval_july_calibration.csv")
    cls = pd.read_csv(out_dir / "final_eval_july_classification.csv")
    # Calibration bin counts sum to n for every (H, scope, model)
    for (H, scope, model), g in cal.groupby(["H", "scope", "model"]):
        n_cls = int(cls[(cls.H == H) & (cls.scope == scope) & (cls.model == model)]["n"].iloc[0])
        assert int(g["count"].sum()) == n_cls
    vr = pd.read_csv(out_dir / "final_eval_july_vol_regime.csv")
    assert set(vr["vol_regime"]) == {"calm", "normal", "turbulent"}
    for H in S.HORIZONS:
        sub = vr[(vr.H == H) & (vr.model == "blend3")]
        expected_days = df[S.scored_mask(df, H) & (df["month"] == "2021-07")]["date"].nunique()
        assert int(sub["n_days"].sum()) == expected_days


def test_july_trees_happy_path_writes_pair_and_completed_marker(tmp_path, monkeypatch):
    raw = _synthetic_v4_frame(n_per_asset=360, seed=31)
    ds_path = tmp_path / "dataset.parquet"
    raw.to_parquet(ds_path, index=False)
    monkeypatch.setattr(T, "MARKER_DIR", tmp_path / "markers")
    monkeypatch.setattr(T, "JULY_DIR", tmp_path / "models-final")
    monkeypatch.setattr(T, "SEEDS", (42,))
    monkeypatch.setattr(T, "source_state", lambda: {"commit": "abc", "tracked_changes": [], "clean": True})
    monkeypatch.setattr(T, "preflight", lambda source, markers, outputs, release, receipt=None:
                        F.local_checks(source, markers, outputs))
    monkeypatch.setattr(T, "require_canonical_dataset", lambda path: F.file_identity(path))
    orig_wc = T.wave_config
    monkeypatch.setattr(T, "wave_config", lambda w, H: dict(orig_wc(w, H), n_trees=4))
    assert T.july(True, ds_path, [(4, 15)], 1, None, "test-node") == 0
    text = T.marker_path(4, 15).read_text()
    assert "STARTED" in text and "commit abc" in text and "COMPLETED" in text and "FAILED" not in text
    rec = json.loads(T.pair_outputs(T.JULY_DIR, orig_wc(4, 15), "2021-07")[2].read_text())
    assert "seed_predictions_sha256" in rec and rec["status"] == "frozen_july_single_pass"


def test_the_pinned_pre_registration_is_the_committed_file():
    assert F.sha256_file(E.PREREG) == E.PREREG_SHA256


def test_vol_regime_residuals_are_the_day_weighted_turbulent_day_residuals():
    from tuning.metrics import turbulent_day_residuals
    raw = _synthetic_v4_frame(n_per_asset=420, seed=21)
    df = S.enforce_lockbox_guard(raw)
    g = df[S.scored_mask(df, 15) & df["month"].isin(E.MAR_JUN).to_numpy()]
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"timestamp": g["timestamp"].to_numpy(), "asset": g["asset"].astype(str).to_numpy(),
                      "month": g["month"].to_numpy(), "date": g["date"].to_numpy(),
                      "y_true": g["target_h15"].to_numpy(np.float64), "y_base": baseline_log_rv(g["rv_15m"])})
    d["baseline"] = d["y_base"]
    for m in ("lasso", "w3", "w4", "blend3"):
        d[m] = d["y_true"] + rng.normal(0.1, 0.4, len(d))
    vr = pd.DataFrame(E.vol_regime_table(d, 15)).set_index(["vol_regime", "model"])
    for m in E.MODELS:
        ref = turbulent_day_residuals(d["y_true"].to_numpy(), d[m].to_numpy(), d["date"].to_numpy(), d["asset"].to_numpy())
        for k in ("calm", "normal", "turbulent"):
            assert vr.loc[(k, m), "liquid_15_resid"] == pytest.approx(ref[f"{k}_resid"], abs=1e-15)
