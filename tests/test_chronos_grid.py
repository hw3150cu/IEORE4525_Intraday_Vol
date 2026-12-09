"""Tests for the Chronos full-grid experiment (no PyTorch needed): clock grid, contexts and scoring."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / "chronos" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("run_grid")
SC = _load("score_grid")


def _minutes(times):
    return pd.Series(pd.to_datetime([f"2021-04-01 {t}" for t in times]).tz_localize("America/New_York"))


def test_clock_grid_runs_from_open_plus_h_to_close_minus_h():
    ok = _minutes(["09:45", "10:00", "12:30", "15:45"])
    bad = _minutes(["09:30", "09:46", "15:50", "16:00"])
    assert G.clock_grid_mask(ok, 15).all()
    assert not G.clock_grid_mask(bad, 15).any()
    assert G.clock_grid_mask(_minutes(["09:35", "15:55"]), 5).all()
    assert G.clock_grid_mask(_minutes(["10:00", "15:30"]), 30).all()
    assert not G.clock_grid_mask(_minutes(["09:30", "15:45"]), 30).any()


def test_context_window_ends_at_the_origin():
    assert G.context_window(500, 385, 32) == (116, 501)
    assert G.context_window(40, 385, 32) == (0, 41)
    assert G.context_window(20, 385, 32) is None


def _toy_frame(H=15, days=3):
    rows = []
    for d in pd.bdate_range("2021-03-01", periods=days):
        for k in range(1, (390 // H) + 1):  # through the 16:00 close
            t = pd.Timestamp(d) + pd.Timedelta(minutes=570 + k * H)
            for a in ("AAA", "BBB"):
                rows.append({"timestamp": t.tz_localize("America/New_York"), "asset": a, f"rv_{H}m": 1e-3 * (1 + k % 3),
                             f"target_h{H}": -6.0, "minutes_since_open": k * H, **{c: 0.0 for c in G.six_covariates(H)[1:]}})
    return pd.DataFrame(rows)


def test_pooled_items_share_one_timestamp_and_never_look_ahead():
    H = 15
    df = _toy_frame(H)
    series = G.build_series(df, H, G.six_covariates(H))
    t = df.timestamp.iloc[len(df) // 2]
    items, meta = G.items_at(t, series, H, G.six_covariates(H), context=40, min_context=5)
    assert {m["asset"] for m in meta} == {"AAA", "BBB"}
    for it, m in zip(items, meta):
        assert m["context_end"] == t                         # every context ends at the same minute
        s = series[m["asset"]]
        i = s["ts"].get_loc(t)
        assert np.array_equal(it["target"], s["logrv"][i - len(it["target"]) + 1:i + 1])  # nothing after t
        assert it["future_covariates"]["minutes_since_open"][0] == s["cov"]["minutes_since_open"][i] + H


def test_blend_gain_is_zero_when_chronos_equals_blend3_and_positive_when_it_adds_information():
    rng = np.random.default_rng(0)
    n = 4000
    f = pd.DataFrame({"asset": np.repeat(["A", "B", "C", "D"], n // 4), "y_true": rng.normal(0, 1, n)})
    f["y_base"] = f.y_true + rng.normal(0, 1.0, n)
    common = rng.normal(0, 0.5, n)
    f["blend3"] = f.y_true + common + rng.normal(0, 0.3, n)
    f["chronos"] = f.blend3
    assert SC.blend_gain(f) == pytest.approx(0.0, abs=1e-9)
    f["chronos"] = f.y_true + rng.normal(0, 0.6, n)          # independent errors: diversification helps
    assert SC.blend_gain(f) > 0
    assert SC.eq17(f.y_true.to_numpy(), f.y_base.to_numpy(), f.y_base.to_numpy(), f.asset.to_numpy()) == pytest.approx(0.0)


def test_context_series_keeps_the_close_but_it_is_never_a_forecast_time():
    H = 30
    df = _toy_frame(H, days=3)
    keep = G.series_grid_mask(df.timestamp, H)
    origin = G.clock_grid_mask(df.timestamp, H)
    hm = df.timestamp.dt.strftime("%H:%M")
    assert keep[hm == "16:00"].all() and not origin[hm == "16:00"].any()
    assert origin[hm == "15:30"].all()
    series = G.build_series(df[keep], H, G.six_covariates(H))
    t = df.timestamp[(hm == "15:30")].iloc[-1]                    # last day's 15:30 forecast
    items, meta = G.items_at(t, series, H, G.six_covariates(H), context=40, min_context=5)
    s = series[meta[0]["asset"]]
    i = s["ts"].get_loc(t)
    ctx_times = s["ts"][i - len(items[0]["target"]) + 1:i + 1]
    assert (pd.DatetimeIndex(ctx_times).strftime("%H:%M") == "16:00").sum() >= 1   # earlier days' closes are in
    assert ctx_times.max() == t                                                       # nothing after 15:30 today
