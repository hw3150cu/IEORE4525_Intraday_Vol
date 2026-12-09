"""Synthetic checks that the ablation and signal-decay diagnostics measure what they claim."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday_vol.evaluation import ablation as FA
from intraday_vol.evaluation import diagnostics as R
from intraday_vol.evaluation import signal_decay as SD

TZ = "America/New_York"


@pytest.fixture(scope="module")
def data():
    """y = diurnal(minute) + day_level + 0.6*signal + noise, over 3 assets x 60 sessions."""
    rng = np.random.default_rng(0)
    rows = []
    for asset in ("A", "B", "C"):
        for day in pd.bdate_range("2021-02-01", periods=60):
            idx = pd.date_range(day + pd.Timedelta("09:30:00"), periods=391, freq="min", tz=TZ)
            minute = np.arange(391)
            diurnal = 1.5 * ((minute - 195) / 195) ** 2
            day_level = rng.normal(0, 0.5)
            # persistent signal: AR(1) with phi = 0.97 (half-life ~ 23 min)
            s = np.zeros(391)
            for t in range(1, 391):
                s[t] = 0.97 * s[t - 1] + rng.normal(0, 0.25)
            y = diurnal + day_level + 0.6 * s + rng.normal(0, 0.3, 391)
            rows.append(pd.DataFrame({"ts": idx, "asset": asset, "y": y, "signal": s,
                                      "noise": rng.normal(0, 1, 391), "diurnal_only": diurnal,
                                      "day_feature": day_level + rng.normal(0, 0.1)}))
    frame = pd.concat(rows, ignore_index=True)
    meta = FA.make_meta(pd.DatetimeIndex(frame["ts"]), frame["asset"].to_numpy())
    return frame, meta


def _ols_predict(frame, columns):
    X = np.column_stack([np.ones(len(frame))] + [frame[c] for c in columns])
    beta = np.linalg.lstsq(X, frame["y"].to_numpy(), rcond=None)[0]
    return lambda Z: np.column_stack([np.ones(len(Z))] + [Z[c].to_numpy() for c in columns]).dot(beta)


def test_conditional_permutation_keeps_asset_and_minute(data):
    _, meta = data
    perm = FA.conditional_permutation_index(meta, np.random.default_rng(1))
    assert (meta["asset"].to_numpy()[perm] == meta["asset"].to_numpy()).all()
    assert (meta["minute"].to_numpy()[perm] == meta["minute"].to_numpy()).all()
    assert (meta["session"].to_numpy()[perm] != meta["session"].to_numpy()).mean() > 0.9


def _split(frame, meta):
    """Fit on the first 40 sessions, evaluate on the last 20: the test needs out-of-sample rows."""
    cutoff = np.sort(meta["session"].unique())[40]
    train = (meta["session"] < cutoff).to_numpy()
    return train, ~train


def test_ablation_separates_signal_noise_and_time_of_day(data):
    frame, meta = data
    columns = ["signal", "noise", "diurnal_only", "day_feature"]
    train, val = _split(frame, meta)
    predict = _ols_predict(frame[train], columns)
    report = FA.permutation_ablation(predict, frame.loc[val, columns], frame.loc[val, "y"].to_numpy(),
                                     meta[val].reset_index(drop=True),
                                     groups=FA.singleton_groups(columns), n_repeats=2)
    verdict = report[report.loss == "mse"].set_index("group")["verdict"]
    assert verdict["signal"] == "SIGNAL"
    assert verdict["day_feature"] == "SIGNAL"
    assert verdict["noise"] == "NOISE"
    # carries only time-of-day information, so the conditional permutation is a no-op
    assert verdict["diurnal_only"] == "NOISE"


def test_probes_are_not_called_signal(data):
    frame, meta = data
    X = FA.add_probe_features(frame[["signal", "day_feature"]], meta, n_noise=3, mimic=["signal"])
    train, val = _split(frame, meta)
    predict = _ols_predict(pd.concat([X, frame["y"]], axis=1)[train], list(X.columns))
    report = FA.permutation_ablation(predict, X[val], frame.loc[val, "y"].to_numpy(),
                                     meta[val].reset_index(drop=True))
    assert FA.probe_false_positive_rate(report) == 0.0
    assert report.query("loss == 'mse' and group == 'signal'")["verdict"].item() == "SIGNAL"


def _synthetic_panels(n_assets=6, n_days=3, seed=0):
    """Cleaned-style panels: full 09:30-16:00 grid, random-walk prices, positive activity."""
    rng = np.random.default_rng(seed)
    panels = {}
    for i in range(n_assets):
        idx = pd.DatetimeIndex(np.concatenate([
            pd.date_range(d + pd.Timedelta("09:30:00"), d + pd.Timedelta("16:00:00"), freq="min", tz=TZ)
            for d in pd.bdate_range("2021-03-01", periods=n_days)]))
        close = 50 * (i + 1) * np.exp(np.cumsum(rng.normal(0, 1e-3, len(idx))))
        ones = rng.integers(1, 20, len(idx)).astype(float)
        panels[f"S{i}"] = pd.DataFrame({
            "Trade Close": close, "Trade Open": close, "Trade High": close * 1.0005, "Trade Low": close * 0.9995,
            "Trade Volume": ones * 100, "Trade Value": ones * 100 * close, "Trade Number Ticks": ones,
            "Bid Close": close - 0.01, "Ask Close": close + 0.01, "Bid Volume": ones, "Ask Volume": ones[::-1],
            "Bid Number Ticks": ones, "Ask Number Ticks": ones[::-1]}, index=idx)
    return panels


@pytest.fixture(scope="module")
def package_frame():
    """The pooled frame diagnostics.build_feature_frame builds, on synthetic panels."""
    from intraday_vol.features.cross_asset import build_calendar_features, build_cross_asset_features
    from intraday_vol.features.intraday import build_intraday_features
    from intraday_vol.targets.forward_rv import build_targets
    panels = _synthetic_panels()
    xasset = build_cross_asset_features(panels)
    frames = []
    for asset, panel in panels.items():
        stale = pd.DataFrame({c: panel["Trade Number Ticks"].eq(0) for c in R.STALE_COLUMNS}).astype("boolean")
        out = pd.concat([build_calendar_features(panel.index), stale, build_intraday_features(panel),
                         xasset[asset], build_targets(panel, horizons=(5, 15, 30))], axis=1)
        out.insert(0, "asset", asset)
        frames.append(out)
    return pd.concat(frames)


def test_default_groups_cover_every_package_feature(package_frame):
    X, *_ = R.prepare(package_frame, 15)
    groups = FA.default_feature_groups(list(X.columns) + ["probe_noise_0", "probe_noise_1"])
    lookup = {c: g for g, cols in groups.items() for c in cols}
    named = {g for g, _ in FA.GROUP_RULES}
    unmatched = [c for c in X.columns if lookup[c] not in named]
    assert not unmatched, f"features without a group: {unmatched}"
    assert lookup["rv_5m"] == lookup["rv_60m"] == "rv_level"
    assert lookup["rv15m_lag1d"] == "rv_lag1d" and lookup["rv_tod_ratio_30m"] == "rv_tod_ratio"
    assert lookup["spread_zscore_30m"] == lookup["spread_chg_1m"] == "spread"
    assert lookup["xasset_rv_mean_x_session"] == lookup["xasset_count"] == "market"
    assert lookup["dow_0"] == lookup["tod_sin3"] == lookup["minutes_since_open"] == "calendar"
    assert lookup["avg_trade_size_mean_5m"] == lookup["volume_accel_30m"] == "activity"
    assert lookup["Trade Stale Indicator"] == lookup["Bid-Ask Stale Indicator"] == "staleness"
    assert lookup["probe_noise_0"] != lookup["probe_noise_1"]


def test_prepare_has_no_target_columns_and_aligned_rows(package_frame):
    X, targets, meta, index, baseline = R.prepare(package_frame, 15)
    assert len(X) == len(meta) == len(index) == len(baseline) == len(package_frame)
    assert not any(R.TARGET_COLUMN.match(c) for c in X.columns)
    assert "day_of_week" not in X and X.filter(like="dow_").sum(axis=1).eq(1).all()
    assert all(dtype == np.float64 for dtype in X.dtypes)
    # target and baseline on one scale: baseline at t is the target at t - H
    a = package_frame["asset"].to_numpy() == "S0"
    y, b = targets[15][a], baseline[a]
    ok = np.isfinite(y[:-15]) & np.isfinite(b[15:])
    assert ok.sum() > 100 and np.allclose(y[:-15][ok], b[15:][ok])


def test_signal_map_levels(data):
    frame, meta = data
    X = frame[["signal", "noise", "day_feature"]]
    smap = SD.signal_map(X, {15: frame["y"].to_numpy()}, meta, bys=[(), ("asset",)])
    pooled = smap[smap["by"] == "all"].set_index(["level", "feature"])["ic_mean"]
    assert pooled[("pooled", "signal")] > 0.3
    assert abs(pooled[("pooled", "noise")]) < 0.05
    # deseasonalized x and y, pooled over sessions: the day level is visible here too
    assert pooled[("pooled", "day_feature")] > 0.3
    assert pooled[("daily", "day_feature")] > 0.5  # day-level feature shows up at the daily level


def test_staleness_decay_half_life(data):
    frame, meta = data
    decay = SD.staleness_decay(frame[["signal"]], frame["y"].to_numpy(), meta, lags=(0, 5, 15, 30, 60, 90))
    ic = decay.set_index("lag")["ic_mean"]
    assert ic[0] > ic[5] > ic[15] > ic[30] > 0
    # true AR(1) half-life of the signal is ln(0.5)/ln(0.97) = 22.8 min
    assert 10 < decay["half_life_min"].iloc[0] < 40


def test_pooled_ic_reports_coverage_for_warmup_nans(data):
    frame, meta = data
    X = frame[["signal"]].assign(warm=frame["signal"].where(meta["session"] > meta["session"].min()))
    cells = SD.pooled_ic(X, frame["y"].to_numpy(), meta)
    cov = cells.groupby("feature")["coverage"].mean()
    assert cov["signal"] == 1.0 and 0.95 < cov["warm"] < 1.0     # one of 60 sessions missing
    smap = SD.signal_map(X, {15: frame["y"].to_numpy()}, meta, bys=[()], levels=("pooled",))
    assert "coverage_mean" in smap and smap.set_index("feature").loc["warm", "coverage_mean"] < 1.0


def test_ablation_effect_uses_session_weighting():
    session = np.array([0] * 9 + [1] * 1 + [2] * 5 + [3] * 5)
    delta = np.r_[np.full(9, 1.0), 10.0, np.full(5, 2.0), np.full(5, 3.0)]
    mean, t, *_ = FA._clustered_test(delta, session)
    assert np.isclose(mean, (1 + 10 + 2 + 3) / 4)               # mean of session means, not of rows
    assert np.isclose(t, mean / (np.std([1, 10, 2, 3], ddof=1) / 2))
