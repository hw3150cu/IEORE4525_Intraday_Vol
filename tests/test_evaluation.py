"""Tests for evaluation.py with hand-computed expected values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import intraday_vol.evaluation.metrics as evaluation

TZ = "America/New_York"
# Mirrors targets.TARGET_EPS; the baseline and the forward target must agree.
TARGET_EPS = 1e-5
ONE_MINUTE = np.timedelta64(1, "m")


def _make_session(
    date: str, returns: list[float], start: str = "09:30", base: float = 100.0
) -> pd.Series:
    """Build a one-minute price path from a list of log returns."""
    index = pd.date_range(
        f"{date} {start}", periods=len(returns) + 1, freq="1min", tz=TZ
    )
    prices = base * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))
    return pd.Series(prices, index=index, name="Trade Close")


def _one_minute_log_return(panel: pd.DataFrame) -> pd.Series:
    """Log returns defined only between consecutive minutes of one session."""
    price = panel["Trade Close"].astype(float)
    index = price.index.to_series()
    previous_index = index.shift(1)
    same_session = ((index - previous_index) == ONE_MINUTE) & (
        index.dt.normalize() == previous_index.dt.normalize()
    )
    ratio = price.div(price.shift(1).where(price.shift(1) > 0))
    return np.log(ratio.where(same_session & (price > 0)))


def _forward_vol_target(
    panel: pd.DataFrame, horizon: int, eps: float = TARGET_EPS
) -> pd.Series:
    """Forward H-minute realized-volatility target, mirroring targets.py.

    ``y = log(sqrt(sum(r[t+1]**2, ..., r[t+H]**2)) + eps)`` with NaN when the
    window leaves the session or runs past the end of the data.
    """
    squared = _one_minute_log_return(panel).pow(2)
    forward = squared.shift(-1)
    next_h = forward.iloc[::-1].rolling(horizon, min_periods=horizon).sum().iloc[::-1]
    return np.log(np.sqrt(next_h) + eps)


def _expanding_vol_forecast(panel: pd.DataFrame, eps: float = TARGET_EPS) -> pd.Series:
    """Causal forecast: expanding mean squared return so far in the session."""
    squared = _one_minute_log_return(panel).pow(2)
    mean_square = squared.groupby(panel.index.normalize()).transform(
        lambda values: values.expanding(min_periods=1).mean()
    )
    return np.log(np.sqrt(mean_square) + eps)


def _tod_bucket(index: pd.DatetimeIndex) -> pd.Series:
    """Half-hour time-of-day bucket, 0 = 09:30-09:59."""
    minutes = index.hour * 60 + index.minute
    return pd.Series((minutes - (9 * 60 + 30)) // 30, index=index, dtype=int)


def test_perfect_predictions() -> None:
    y_true = np.array([0.5, 1.0, 1.5, 2.0])
    y_baseline = np.array([0.4, 0.8, 1.6, 2.3])
    y_pred = y_true.copy()

    assert evaluation.mae(y_true, y_pred) == 0.0
    assert evaluation.rmse(y_true, y_pred) == 0.0
    assert evaluation.oos_r2_vs_baseline(y_true, y_pred, y_baseline) == 1.0
    # Normalized QLIKE is exactly zero at a perfect forecast.
    assert evaluation.qlike(y_true, y_pred) == 0.0
    assert evaluation.qlike(y_true, y_pred) < evaluation.qlike(y_true, y_pred + 0.1)


def test_qlike_hand_computed() -> None:
    y_true = np.array([-1.0, 0.5, 2.0])
    y_pred = np.array([-0.8, 0.7, 1.5])
    differences = y_true - y_pred  # [-0.2, -0.2, 0.5]
    expected = np.mean(np.exp(2.0 * differences) - 2.0 * differences - 1.0)

    assert evaluation.qlike(y_true, y_pred) == pytest.approx(expected, rel=1e-12)
    assert evaluation.qlike(y_true, y_pred) == pytest.approx(
        (
            (math.exp(-0.4) + 0.4 - 1.0)
            + (math.exp(-0.4) + 0.4 - 1.0)
            + (math.exp(1.0) - 1.0 - 1.0)
        )
        / 3.0,
        rel=1e-12,
    )


def test_qlike_is_nonnegative_and_level_invariant() -> None:
    y_true = np.array([-1.0, 0.5, 2.0])
    y_pred = np.array([-0.8, 0.7, 1.5])
    loss = evaluation.qlike(y_true, y_pred)

    assert loss >= 0.0
    assert evaluation.qlike(y_true, y_true) == 0.0
    # Adding the same level to both series leaves the loss unchanged, so values
    # from assets, horizons and regimes with different volatility levels are
    # directly comparable.
    for shift in (-6.0, -1.0, 0.0, 2.5, 8.0):
        assert evaluation.qlike(y_true + shift, y_pred + shift) == pytest.approx(
            loss, rel=1e-12, abs=1e-15
        )


def test_spearman_rank_corr() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, 4.0, 9.0, 16.0, 25.0])

    assert evaluation.spearman_rank_corr(y_true, y_pred) == pytest.approx(1.0)
    assert evaluation.spearman_rank_corr(y_true, y_pred[::-1]) == pytest.approx(-1.0)


def test_oos_r2_sign() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_baseline = y_true + 0.1
    y_worse = y_true + 0.5

    assert evaluation.oos_r2_vs_baseline(y_true, y_worse, y_baseline) < 0.0
    assert evaluation.oos_r2_vs_baseline(y_true, y_baseline, y_baseline) == 0.0


def test_regression_metrics_nan_rows() -> None:
    y_true = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    y_pred = np.array([1.1, 2.1, 3.1, np.nan, 5.1, 6.1])
    y_baseline = np.array([1.2, np.nan, 3.2, 4.2, np.nan, 6.2])

    metrics = evaluation.regression_metrics(y_true, y_pred, y_baseline)

    # Rows 0, 1, 4 and 5 have a target and a forecast; rows 0 and 5 also have
    # a baseline.
    assert metrics["n"] == 4
    assert metrics["n_baseline"] == 2
    assert metrics["mae"] == pytest.approx(0.1)
    assert metrics["rmse"] == pytest.approx(0.1)
    assert metrics["qlike"] == pytest.approx(
        math.exp(-0.2) + 0.2 - 1.0, rel=1e-12
    )
    # Model SSE 0.02 versus baseline SSE 0.08.
    assert metrics["oos_r2"] == pytest.approx(0.75)
    assert metrics["rank_corr"] == pytest.approx(1.0)
    assert set(metrics) == {
        "mae",
        "rmse",
        "oos_r2",
        "qlike",
        "rank_corr",
        "n",
        "n_baseline",
    }


def test_regression_metrics_keeps_rows_without_baseline() -> None:
    y_true = np.array([0.0, 1.0, 2.0, 3.0])
    y_pred = np.array([0.1, 0.9, 2.2, 2.9])
    y_baseline = np.array([np.nan, np.nan, 1.5, 3.5])

    metrics = evaluation.regression_metrics(y_true, y_pred, y_baseline)

    # The first two rows have no baseline but still count for the other metrics.
    assert metrics["n"] == 4
    assert metrics["n_baseline"] == 2
    assert metrics["mae"] == pytest.approx(0.125)
    assert metrics["rmse"] == pytest.approx(math.sqrt(0.0175))
    # Model SSE 0.05 versus baseline SSE 0.5 on the two baseline rows.
    assert metrics["oos_r2"] == pytest.approx(0.9)


def test_regression_metrics_all_baseline_missing() -> None:
    y_true = np.array([0.0, 1.0, 2.0])
    y_pred = np.array([0.1, 0.9, 2.2])
    y_baseline = np.array([np.nan, np.nan, np.nan])

    metrics = evaluation.regression_metrics(y_true, y_pred, y_baseline)

    assert metrics["n"] == 3
    assert metrics["n_baseline"] == 0
    assert np.isnan(metrics["oos_r2"])
    assert metrics["mae"] == pytest.approx(0.4 / 3.0)


def test_metric_guards() -> None:
    with pytest.raises(ValueError):
        evaluation.mae([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        evaluation.rmse([], [])
    with pytest.raises(ValueError):
        evaluation.mae([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError):
        evaluation.oos_r2_vs_baseline([1.0, 2.0], [1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        evaluation.regression_metrics([np.nan], [np.nan], [np.nan])


def test_baseline_eps_matches_target_constant() -> None:
    # targets.py defines TARGET_EPS = 1e-5; the baseline must mirror it or the
    # two log-RV series sit on different scales.
    assert evaluation.BASELINE_EPS == TARGET_EPS


def test_historical_vol_baseline_hand_computed() -> None:
    returns = [0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.03, -0.025, 0.005, 0.0]
    panel = _make_session("2024-01-02", returns).to_frame()

    baseline = evaluation.historical_vol_baseline(panel, horizon=5)

    assert baseline.index.equals(panel.index)
    assert baseline.iloc[:5].isna().all()
    expected_at_0935 = math.log(math.sqrt(sum(r * r for r in returns[0:5])) + 1e-5)
    expected_at_0936 = math.log(math.sqrt(sum(r * r for r in returns[1:6])) + 1e-5)
    assert baseline.iloc[5] == pytest.approx(expected_at_0935, rel=1e-12)
    assert baseline.iloc[6] == pytest.approx(expected_at_0936, rel=1e-12)


def test_historical_vol_baseline_stays_within_session() -> None:
    day_one_returns = [
        0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.03, -0.025, 0.005, 0.0
    ]
    day_two_returns = [
        0.02, 0.01, -0.03, 0.005, 0.015, -0.02, 0.025, 0.01, -0.005, 0.0
    ]
    day_one = _make_session("2024-01-02", day_one_returns)
    day_two = _make_session("2024-01-03", day_two_returns)
    panel = pd.concat([day_one, day_two]).to_frame()

    baseline = evaluation.historical_vol_baseline(panel, horizon=5)

    day_two_start = len(day_one)
    assert baseline.iloc[day_two_start : day_two_start + 5].isna().all()
    expected = math.log(
        math.sqrt(sum(r * r for r in day_two_returns[0:5])) + 1e-5
    )
    assert baseline.iloc[day_two_start + 5] == pytest.approx(expected, rel=1e-12)
    leaky = math.log(
        math.sqrt(
            sum(r * r for r in day_two_returns[0:5])
            + sum(r * r for r in day_one_returns[-5:])
        )
        + 1e-5
    )
    assert baseline.iloc[day_two_start + 5] != pytest.approx(leaky)


def test_historical_vol_baseline_rejects_pooled_or_malformed_input() -> None:
    panel = _make_session("2024-01-02", [0.01, -0.01, 0.02]).to_frame()

    duplicated = pd.concat([panel, panel.iloc[[1]]]).sort_index()
    with pytest.raises(ValueError, match="duplicate"):
        evaluation.historical_vol_baseline(duplicated, horizon=2)

    naive = panel.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        evaluation.historical_vol_baseline(naive, horizon=2)

    unsorted = panel.iloc[::-1]
    with pytest.raises(ValueError, match="increasing order"):
        evaluation.historical_vol_baseline(unsorted, horizon=2)

    with pytest.raises(TypeError):
        evaluation.historical_vol_baseline(panel.reset_index(drop=True), horizon=2)


def test_classification_metrics_hand_computed() -> None:
    labels = np.array([1, 0, 1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.4, 0.2, 0.1])

    assert evaluation.recall_at_threshold(
        labels, scores, 0.5
    ) == pytest.approx(2.0 / 3.0)
    metrics = evaluation.classification_metrics(labels, scores, threshold=0.5)
    assert metrics["recall"] == pytest.approx(2.0 / 3.0)
    assert metrics["precision"] == pytest.approx(2.0 / 3.0)
    assert metrics["pr_auc"] == pytest.approx((1.0 + 2.0 / 3.0 + 3.0 / 5.0) / 3.0)
    assert metrics["n"] == 6
    assert metrics["base_rate"] == pytest.approx(0.5)


def test_pr_auc_perfect_ranking() -> None:
    labels = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.4, 0.2, 0.1])

    assert evaluation.pr_auc(labels, scores) == pytest.approx(1.0)


def test_calibration_table() -> None:
    labels = np.array([1, 0, 1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.4, 0.2, 0.1])

    table = evaluation.calibration_table(labels, scores, n_bins=10)

    assert list(table.columns) == [
        "bin_left",
        "bin_right",
        "count",
        "mean_predicted",
        "empirical_rate",
    ]
    assert len(table) == 6
    assert table["count"].tolist() == [1, 1, 1, 1, 1, 1]
    assert table["bin_left"].iloc[0] == pytest.approx(0.1)
    assert table["bin_right"].iloc[0] == pytest.approx(0.2)
    assert table["bin_left"].iloc[-1] == pytest.approx(0.9)
    assert table["bin_right"].iloc[-1] == pytest.approx(1.0)
    assert table["mean_predicted"].iloc[0] == pytest.approx(0.1)
    assert table["empirical_rate"].iloc[0] == pytest.approx(0.0)


def test_metrics_by_group() -> None:
    frame = pd.DataFrame(
        {
            "asset": ["A", "A", "A", "B", "B", "B"],
            "y_true": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            "y_pred": [1.1, 2.1, 3.1, 1.5, 2.5, 3.5],
            "y_baseline": [1.2, 2.2, 3.2, 1.2, 2.2, 3.2],
        }
    )

    table = evaluation.metrics_by_group(
        frame,
        ["asset"],
        "y_true",
        "y_pred",
        "y_baseline",
    )

    assert list(table.columns) == [
        "asset",
        "mae",
        "rmse",
        "oos_r2",
        "qlike",
        "rank_corr",
        "n",
        "n_baseline",
    ]
    assert len(table) == 2
    group_a = table[table["asset"] == "A"].iloc[0]
    group_b = table[table["asset"] == "B"].iloc[0]
    assert group_a["mae"] == pytest.approx(
        evaluation.mae([1.0, 2.0, 3.0], [1.1, 2.1, 3.1])
    )
    assert group_b["mae"] == pytest.approx(
        evaluation.mae([1.0, 2.0, 3.0], [1.5, 2.5, 3.5])
    )
    assert group_a["mae"] == pytest.approx(0.1)
    assert group_b["mae"] == pytest.approx(0.5)
    assert group_a["n"] == 3
    assert group_b["n"] == 3
    assert group_a["n_baseline"] == 3
    assert group_b["n_baseline"] == 3


def test_metrics_by_group_empty_group_is_nan_not_error() -> None:
    frame = pd.DataFrame(
        {
            "asset": ["A", "A", "B", "B"],
            "y_true": [np.nan, np.nan, 1.0, 2.0],
            "y_pred": [np.nan, np.nan, 1.1, 2.1],
            "y_baseline": [np.nan, np.nan, 1.2, 2.2],
        }
    )

    table = evaluation.metrics_by_group(
        frame, ["asset"], "y_true", "y_pred", "y_baseline"
    )

    assert table["asset"].tolist() == ["A", "B"]
    empty = table[table["asset"] == "A"].iloc[0]
    assert empty["n"] == 0
    assert empty["n_baseline"] == 0
    for column in ("mae", "rmse", "oos_r2", "qlike", "rank_corr"):
        assert np.isnan(empty[column])
    assert table[table["asset"] == "B"].iloc[0]["n"] == 2


def test_report_h30_first_bucket_is_present_not_empty() -> None:
    """Reproduce the section-7 crash on H=30 data.

    The baseline is NaN for the first 30 minutes of each session, so the old
    code dropped every row of the 09:30-09:59 time-of-day bucket and then
    raised from ``metrics_by_group``. The report must keep the bucket and
    compute every metric that does not need the baseline; only ``oos_r2`` is
    undefined there.
    """
    rng = np.random.default_rng(20240102)
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04"]
    frames = []
    for asset, base in (("AAA", 100.0), ("BBB", 250.0)):
        for day in sessions:
            returns = rng.normal(0.0, 0.0015, size=390).tolist()
            panel = _make_session(day, returns, base=base).to_frame()
            frames.append(
                pd.DataFrame(
                    {
                        "asset": asset,
                        "bucket": _tod_bucket(panel.index),
                        "y_true": _forward_vol_target(panel, horizon=30),
                        "y_pred": _expanding_vol_forecast(panel),
                        "y_baseline": evaluation.historical_vol_baseline(
                            panel, horizon=30
                        ),
                    }
                )
            )
    frame = pd.concat(frames)

    report = evaluation.metrics_by_group(
        frame, ["asset", "bucket"], "y_true", "y_pred", "y_baseline"
    )

    # 14 half-hour buckets (09:30 through 16:00) for each of the two assets.
    assert len(report) == 28

    first = report[report["bucket"] == 0]
    assert len(first) == 2  # the bucket is present, not silently dropped
    for _, row in first.iterrows():
        # 29 of the 30 minutes per session (the first has no return yet),
        # over the three sessions of the fixture.
        assert row["n"] == 87
        assert row["n_baseline"] == 0
        assert np.isnan(row["oos_r2"])
        assert np.isfinite(row["mae"])
        assert np.isfinite(row["rmse"])
        assert np.isfinite(row["qlike"])
        assert np.isfinite(row["rank_corr"])

    second = report[report["bucket"] == 1]
    assert (second["n_baseline"] == 90).all()
    assert second["oos_r2"].notna().all()
