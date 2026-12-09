"""Unit tests for the regression track (regression/OLS/ols_lib.py, regression/penalized_lib.py,
regression/v4/v4_lib.py). Synthetic data only, so they run in seconds without the dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "regression", ROOT / "regression" / "OLS", ROOT / "regression" / "v4"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ols_lib as L  # noqa: E402
import penalized_lib as P  # noqa: E402
import v4_lib as V  # noqa: E402


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _regression_problem(n=400, p=12, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, p))
    Z[:, 1] = 0.9 * Z[:, 0] + 0.1 * Z[:, 1]           # correlated pair
    beta = np.r_[1.0, 0.0, -0.5, np.zeros(p - 3)]
    y = Z @ beta + 0.3 * rng.standard_normal(n)
    return Z, y


def _synthetic_frame(n_per_asset=3000, assets=("AAA", "BBB", "TGP"), seed=1):
    """A frame with the v4 columns: Jan-Aug 2021 minutes, NaN warm-ups, two assets' levels."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", "2021-08-31")
    frames = []
    for k, a in enumerate(assets):
        grid = (days.to_numpy()[:, None] + np.timedelta64(570, "m")
                + np.arange(390).astype("timedelta64[m]")[None, :]).ravel()   # 09:30-15:59 session minutes
        ts = pd.DatetimeIndex(np.sort(rng.choice(grid, n_per_asset, replace=False))).tz_localize("America/New_York")
        f = pd.DataFrame(rng.standard_normal((n_per_asset, len(V.LINEAR_BASIS))).astype(np.float32),
                         columns=list(V.LINEAR_BASIS))
        f["Trade Stale Indicator"] = (rng.random(n_per_asset) < 0.1).astype(np.float32)
        f.loc[:30, ["log_rv_60m", "log_rv_20d_mean"]] = np.nan            # same warm-up pattern
        f.insert(0, "asset", a)
        f.insert(0, "timestamp", ts)
        for H in L.HORIZONS:
            f[f"target_h{H}"] = 0.5 * f["log_rv_5m"] + k + 0.1 * rng.standard_normal(n_per_asset)
            f[f"rv_h{H}"] = np.exp(f[f"target_h{H}"])
            f[f"target_valid_h{H}"] = True
            f[f"rv_{H}m"] = np.exp(f["log_rv_5m"])
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# solvers
# --------------------------------------------------------------------------
def test_gram_ols_matches_lstsq():
    Z, y = _regression_problem()
    d = V.Design("m", 5, "pooled", [], np.ones(Z.shape[1]), Z.T @ Z, Z.T @ y, float(y @ y), len(y),
                 Z.astype(np.float32), np.zeros(len(y)), np.arange(len(y)), y, y, None, None, None)
    B, _ = V.path("lasso", d, np.array([0.0]))
    assert np.allclose(B[0], np.linalg.lstsq(Z, y, rcond=None)[0], atol=1e-10)


def test_ridge_matches_closed_form_and_sklearn():
    from sklearn.linear_model import Ridge
    Z, y = _regression_problem()
    n, lam = len(y), 0.3
    d = V.Design("m", 5, "pooled", [], np.ones(Z.shape[1]), Z.T @ Z, Z.T @ y, float(y @ y), n,
                 Z.astype(np.float32), np.zeros(n), np.arange(n), y, y, None, None, None)
    B, _ = V.path("ridge", d, np.array([lam]))
    sk = Ridge(alpha=n * lam, fit_intercept=False).fit(Z, y).coef_
    assert np.allclose(B[0], sk, atol=1e-10)


def test_lasso_cd_matches_sklearn_and_python_solver():
    from sklearn.linear_model import Lasso
    Z, y = _regression_problem()
    n = len(y)
    Q, c = Z.T @ Z / n, Z.T @ y / n
    for lam in (0.2, 0.02, 0.002):
        mine, ok = V.lasso_cd(Q, c, float(y @ y) / n, lam, np.zeros(Z.shape[1]))
        assert ok
        sk = Lasso(alpha=lam, fit_intercept=False, tol=1e-12, max_iter=1_000_000).fit(Z, y).coef_
        py, ok_py = P._lasso_cd(Q, c, lam, np.zeros(Z.shape[1]))
        assert ok_py
        assert np.allclose(mine, sk, atol=1e-6)
        assert np.allclose(mine, py, atol=1e-6)
    big, _ = V.lasso_cd(Q, c, float(y @ y) / n, 10.0, np.zeros(Z.shape[1]))
    assert np.all(big == 0)                                   # lambda above max|c| -> all zero


def test_train_rmse_from_gram_matches_direct():
    Z, y = _regression_problem()
    d = V.Design("m", 5, "pooled", [], np.ones(Z.shape[1]), Z.T @ Z, Z.T @ y, float(y @ y), len(y),
                 Z.astype(np.float32), np.zeros(len(y)), np.arange(len(y)), y, y, None, None, None)
    beta = np.linalg.lstsq(Z, y, rcond=None)[0] * 0.8
    assert np.isclose(V.train_rmse(d, beta), np.sqrt(np.mean((y - Z @ beta) ** 2)))


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------
def _fold(df, train_months=("2021-01", "2021-02"), val_month="2021-03"):
    df = V.drop_lockbox(df)
    tr = df.month.isin(train_months).to_numpy()
    va = (df.month == val_month).to_numpy()
    return df, tr, va


def test_design_uses_training_rows_only():
    df, tr, va = _fold(_synthetic_frame())
    X = V.feature_matrix(df)
    d1 = V.fit_design(df, X, tr, va, 5, "within")
    X2 = X.copy()
    X2[va] = X2[va] * 100 + 7                                  # wreck the validation rows
    df2 = df.copy()
    df2.loc[va, "target_h5"] = 1e6
    d2 = V.fit_design(df2, X2, tr, va, 5, "within")
    assert np.array_equal(d1.G, d2.G) and np.array_equal(d1.b, d2.b)
    assert np.array_equal(d1.sd, d2.sd) and np.array_equal(d1.mu_y_v, d2.mu_y_v)


def test_missing_indicators_deduplicated_across_columns():
    df, tr, va = _fold(_synthetic_frame())
    d = V.fit_design(df, V.feature_matrix(df), tr, va, 5, "pooled")
    flags = [c for c in d.cols if c.endswith("__nan")]
    assert flags == ["log_rv_60m__nan"] and d.flags_dropped == 1   # log_rv_20d_mean has the same pattern


def test_within_mode_demeans_by_asset_and_pooled_mode_does_not():
    df, tr, va = _fold(_synthetic_frame())
    X = V.feature_matrix(df)
    within = V.fit_design(df, X, tr, va, 5, "within", min_unit_rows=10)
    pooled = V.fit_design(df, X, tr, va, 5, "pooled")
    y = df["target_h5"].to_numpy()
    for a in ("AAA", "BBB", "TGP"):
        m_tr = tr & (df.asset == a).to_numpy()
        rows = within.asset_v == a
        assert np.allclose(within.mu_y_v[rows], y[m_tr].mean())
    assert np.allclose(pooled.mu_y_v, y[tr].mean())
    assert pooled.liquid_v.sum() < len(pooled.liquid_v)         # TGP is flagged illiquid


def test_loao_mean_rows_set_the_held_out_asset_mean():
    df, tr0, va0 = _fold(_synthetic_frame())
    X = V.feature_matrix(df)
    held = (df.asset == "BBB").to_numpy()
    tr, va = tr0 & ~held, va0 & held
    own_past = tr0 & held
    d = V.fit_design(df, X, tr, va, 5, "within", mean_rows=own_past, min_unit_rows=10)
    assert np.allclose(d.mu_y_v, df["target_h5"].to_numpy()[own_past].mean())
    assert not np.any(tr & va)


# --------------------------------------------------------------------------
# lockbox guard
# --------------------------------------------------------------------------
def test_v4_loader_never_returns_july(tmp_path=None):
    import tempfile
    df = _synthetic_frame()
    assert (pd.DatetimeIndex(df.timestamp).month >= 7).any()
    out = V.drop_lockbox(df)
    assert out.month.max() == "2021-06"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v4.parquet"
        df.to_parquet(path, index=False)
        assert V.load_v4(parquet_path=path).month.max() == "2021-06"


def test_july_pass_loader_cuts_at_the_requested_month():
    """july_v4.load_through runs V.load_v4's own cut-off: June keeps no July, July keeps no August."""
    import tempfile
    import july_v4 as J
    df = _synthetic_frame()
    assert (pd.DatetimeIndex(df.timestamp).month == 8).any()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v4.parquet"
        df.to_parquet(path, index=False)
        june = J.load_through("2021-06", parquet_path=path)
        july = J.load_through("2021-07", parquet_path=path)
        assert june.month.max() == "2021-06" and "2021-07" not in set(june.month)
        assert july.month.max() == "2021-07" and "2021-08" not in set(july.month)
        assert june.equals(V.load_v4(parquet_path=path))          # the dry run sees what run_v4.py sees
        for bad in ("2021-05", "2021-08"):
            try:
                J.load_through(bad, parquet_path=path)
            except J.ProtocolError:
                pass
            else:
                raise AssertionError(f"load_through accepted {bad}")
        try:
            V.drop_lockbox(df, "2021-08")                         # v4_lib refuses it on its own too
        except RuntimeError:
            pass
        else:
            raise AssertionError("drop_lockbox accepted August")


def test_july_marker_is_claimed_once():
    import tempfile
    import july_v4 as J
    with tempfile.TemporaryDirectory() as tmp:
        marker = Path(tmp) / "JULY_V4_SCORED_ONCE.txt"
        J.claim_marker(marker, "STARTED\n")
        try:
            J.claim_marker(marker, "STARTED again\n")
        except J.ProtocolError:
            pass
        else:
            raise AssertionError("a second claim succeeded")
        assert marker.read_text() == "STARTED\n"


def test_july_penalties_are_the_frozen_grid_values():
    import july_v4 as J
    lam = J.frozen_lambdas()
    assert all(lam[H] in set(P.GRIDS["lasso"]) for H in J.HORIZONS)
    try:
        J.on_grid(0.0315)                                          # the rounded manifest value
    except J.ProtocolError:
        pass
    else:
        raise AssertionError("an off-grid penalty was accepted")


def test_v3_loader_keeps_july_only_with_open_lockbox():
    import tempfile
    df = _synthetic_frame()[["timestamp", "asset", "log_rv_5m"]]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v3.parquet"
        df.to_parquet(path, index=False)
        assert L.load_frame(ROOT, parquet_path=path).month.max() == "2021-06"
        assert L.load_frame(ROOT, open_lockbox=True, parquet_path=path).month.max() == "2021-07"


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def test_forecast_metrics_by_hand():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    pred = np.array([0.5, 1.0, 1.5, 3.5])
    base = np.array([1.0, 1.0, 1.0, 1.0])
    m = L.forecast_metrics(y, pred, base)
    assert np.isclose(m["mae"], 0.375)
    assert np.isclose(m["rmse"], np.sqrt(0.75 / 4))
    assert np.isclose(m["r2_oos"], 1 - 0.75 / 6.0)
    assert np.isclose(m["bias"], 0.125)                        # mean(pred - y)


def test_diebold_mariano_by_hand():
    rng = np.random.default_rng(3)
    dates = np.repeat(np.arange(21), 50)
    y = rng.standard_normal(len(dates))
    pred = y + 0.5 * rng.standard_normal(len(dates))
    base = y + 0.6 * rng.standard_normal(len(dates))
    r = L.diebold_mariano(y, pred, base, dates, lags=0)
    diff = pd.Series((y - base) ** 2 - (y - pred) ** 2).groupby(dates).mean().to_numpy()
    t = diff.mean() / np.sqrt(diff.var(ddof=0) / len(diff))
    assert np.isclose(r["t_stat"], t) and r["days"] == 21
    assert r["p_value_t"] > r["p_value"]                        # t(20) has fatter tails


def test_high_vol_probability_flags_at_threshold():
    pred = np.array([-1.0, 0.0, 1.0])
    p = V.high_vol_probability(pred, np.zeros(3), 0.5)
    assert np.isclose(p[1], 0.5) and p[0] < 0.5 < p[2]
    assert np.isclose(V.brier(np.array([0, 1]), np.array([0.0, 1.0])), 0.0)


def test_feature_list_is_the_109_column_basis():
    assert len(V.LINEAR_BASIS) == 109 and len(set(V.LINEAR_BASIS)) == 109
    assert V.check_feature_list() in (True, None)


if __name__ == "__main__":                                       # runs without pytest
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:                            # noqa: BLE001
                failed += 1
                print("FAIL", name, type(exc).__name__, exc)
    print(f"{failed} failed")
    raise SystemExit(1 if failed else 0)
