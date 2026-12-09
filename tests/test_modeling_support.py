"""Synthetic-data tests for the modeling support helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday_vol.modeling.support import (
    AssetNormalizer,
    decile_threshold,
    encode_asset_ids,
    fit_decile_thresholds,
    high_vol_labels,
    high_vol_labels_per_asset,
    time_of_day_bucket,
    vol_regime_labels,
)


def test_decile_labels_use_hand_computed_threshold() -> None:
    """A known ten-point series gives the hand-computed 0.9 quantile labels."""
    rv = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    threshold = decile_threshold(rv)

    assert threshold == pytest.approx(9.1)
    labels = high_vol_labels(rv, threshold)
    assert labels.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    assert labels.index.equals(rv.index)

    assert high_vol_labels(pd.Series([1.0, 2.0, 3.0]), 2.0).tolist() == [0, 1, 1]


def test_decile_labels_preserve_nan() -> None:
    """Missing observations stay missing and are ignored by the threshold."""
    rv = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, np.nan])
    threshold = decile_threshold(rv)

    assert threshold == pytest.approx(9.1)
    labels = high_vol_labels(rv, threshold)
    assert labels.iloc[:10].tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    assert np.isnan(labels.iloc[10])
    assert np.isnan(decile_threshold(pd.Series([np.nan, np.nan])))


def test_encode_asset_ids_sorted_and_drop_first() -> None:
    """One-hot columns are sorted, integer-valued, and honor drop_first."""
    assets = pd.Series(
        ["MSFT", "AAPL", "TSLA", "AAPL", "MSFT"], index=list("abcde")
    )
    expected = pd.DataFrame(
        {
            "asset_AAPL": [0, 1, 0, 1, 0],
            "asset_MSFT": [1, 0, 0, 0, 1],
            "asset_TSLA": [0, 0, 1, 0, 0],
        },
        index=assets.index,
    )

    encoded = encode_asset_ids(assets, drop_first=False)
    assert list(encoded.columns) == ["asset_AAPL", "asset_MSFT", "asset_TSLA"]
    pd.testing.assert_frame_equal(encoded, expected)
    assert all(
        pd.api.types.is_integer_dtype(encoded[column]) for column in encoded.columns
    )

    dropped = encode_asset_ids(assets)
    assert list(dropped.columns) == ["asset_MSFT", "asset_TSLA"]
    pd.testing.assert_frame_equal(dropped, expected[["asset_MSFT", "asset_TSLA"]])

    single = encode_asset_ids(pd.Series(["AAPL", "AAPL"]))
    assert single.shape == (2, 0)


def test_encode_asset_ids_fixed_categories_share_schema() -> None:
    """A fixed category list gives identical columns for differing inputs."""
    categories = ["TSLA", "AAPL", "MSFT"]  # unsorted on purpose
    train_assets = pd.Series(["MSFT", "AAPL", "MSFT"], index=[0, 1, 2])
    validation_assets = pd.Series(
        ["TSLA", "NVDA", "AAPL"], index=[10, 11, 12]
    )

    train_encoded = encode_asset_ids(train_assets, categories=categories)
    validation_encoded = encode_asset_ids(
        validation_assets, categories=categories
    )

    expected_columns = ["asset_MSFT", "asset_TSLA"]
    assert list(train_encoded.columns) == expected_columns
    assert list(validation_encoded.columns) == expected_columns
    assert list(validation_encoded.index) == [10, 11, 12]
    assert validation_encoded.loc[11].tolist() == [0, 0]  # held-out asset
    assert validation_encoded.loc[10].tolist() == [0, 1]
    assert validation_encoded.loc[12].tolist() == [0, 0]  # reference asset

    only_reference = encode_asset_ids(
        pd.Series(["AAPL"]), categories=categories
    )
    assert list(only_reference.columns) == expected_columns
    assert only_reference.iloc[0].tolist() == [0, 0]

    full = encode_asset_ids(
        pd.Series(["AAPL"]), categories=categories, drop_first=False
    )
    assert list(full.columns) == ["asset_AAPL", "asset_MSFT", "asset_TSLA"]
    assert full.iloc[0].tolist() == [1, 0, 0]

    with pytest.raises(ValueError):
        encode_asset_ids(pd.Series(["AAPL"]), categories=["AAPL", "AAPL"])
    with pytest.raises(ValueError):
        encode_asset_ids(pd.Series(["AAPL"]), categories=["AAPL", None])


def _two_asset_skewed_vol_frame(
    n_per_asset: int = 1000, seed: int = 7
) -> pd.DataFrame:
    """Asset A is calm and asset B is volatile, so pooled labels fail."""
    rng = np.random.default_rng(seed)
    calm = rng.lognormal(mean=0.0, sigma=0.35, size=n_per_asset)
    volatile = rng.lognormal(mean=3.0, sigma=0.35, size=n_per_asset)
    return pd.DataFrame(
        {
            "asset": ["A"] * n_per_asset + ["B"] * n_per_asset,
            "rv_h5": np.concatenate([calm, volatile]),
        }
    )


def test_per_asset_thresholds_give_decile_rate_within_each_asset() -> None:
    """Per-asset thresholds label ~10% of each asset, unlike one pooled cut."""
    frame = _two_asset_skewed_vol_frame()
    thresholds = fit_decile_thresholds(frame, "asset", "rv_h5")

    assert list(thresholds.index) == ["A", "B"]
    assert thresholds.index.name == "asset"
    assert thresholds.name == "threshold"
    assert thresholds.loc["A"] < thresholds.loc["B"]

    labels = high_vol_labels_per_asset(frame, "asset", "rv_h5", thresholds)
    assert labels.name == "high_vol"
    rates = labels.groupby(frame["asset"]).mean()
    assert rates.loc["A"] == pytest.approx(0.1, abs=0.03)
    assert rates.loc["B"] == pytest.approx(0.1, abs=0.03)

    pooled_threshold = decile_threshold(frame["rv_h5"])
    pooled = high_vol_labels(frame["rv_h5"], pooled_threshold)
    pooled_rates = pooled.groupby(frame["asset"]).mean()
    assert pooled_rates.loc["A"] < 0.02
    assert pooled_rates.loc["B"] > 0.15


def test_per_asset_labels_use_frozen_thresholds_and_nan_unseen() -> None:
    """Frozen thresholds label known assets; unseen or missing rows are NaN."""
    train = _two_asset_skewed_vol_frame(n_per_asset=500, seed=3)
    thresholds = fit_decile_thresholds(train, "asset", "rv_h5")

    rows = pd.DataFrame(
        {
            "asset": ["A", "B", "C", "A"],
            "rv_h5": [thresholds["A"], thresholds["B"] * 2.0, 5.0, np.nan],
        },
        index=[4, 5, 6, 7],
    )
    labels = high_vol_labels_per_asset(rows, "asset", "rv_h5", thresholds)

    assert labels.loc[4] == 1.0
    assert labels.loc[5] == 1.0
    assert np.isnan(labels.loc[6])  # asset C was unseen at fit time
    assert np.isnan(labels.loc[7])  # missing RV
    assert list(labels.index) == [4, 5, 6, 7]

    from_mapping = high_vol_labels_per_asset(
        rows, "asset", "rv_h5", thresholds.to_dict()
    )
    pd.testing.assert_series_equal(from_mapping, labels)


def test_fit_decile_thresholds_all_missing_asset_yields_nan() -> None:
    """An asset with no training RV gets a NaN threshold and no labels."""
    frame = pd.DataFrame(
        {"asset": ["A", "A", "B"], "rv_h5": [1.0, 2.0, np.nan]}
    )
    thresholds = fit_decile_thresholds(frame, "asset", "rv_h5")

    assert np.isnan(thresholds.loc["B"])
    labels = high_vol_labels_per_asset(frame, "asset", "rv_h5", thresholds)
    assert labels.iloc[:2].tolist() == [0.0, 1.0]
    assert np.isnan(labels.iloc[2])

    with pytest.raises(ValueError):
        fit_decile_thresholds(frame, "asset", "rv_h5", quantile=1.5)


def _two_asset_training_frame() -> pd.DataFrame:
    """Asset A has mean 0/std 1 and asset B has mean 100/std 10 on x."""
    return pd.DataFrame(
        {
            "asset": ["A", "A", "B", "B"],
            "x": [-1.0, 1.0, 90.0, 110.0],
            "constant": [5.0, 5.0, 7.0, 7.0],
            "counts": [10, 20, 30, 40],
            "flag": [True, False, True, False],
        }
    )


def test_asset_normalizer_uses_frozen_fit_statistics() -> None:
    """Transform applies fit-time per-asset statistics to shifted test rows."""
    train = _two_asset_training_frame()
    normalizer = AssetNormalizer()
    normalizer.fit(train, "asset")

    assert normalizer.feature_columns_ == ["x", "constant"]
    assert normalizer.means_.loc["A", "x"] == 0.0
    assert normalizer.means_.loc["B", "x"] == 100.0
    assert normalizer.stds_.loc["A", "x"] == 1.0
    assert normalizer.stds_.loc["B", "x"] == 10.0
    assert normalizer.stds_.loc["A", "constant"] == 0.0
    assert normalizer.stds_.loc["B", "constant"] == 0.0

    rows = pd.DataFrame(
        {
            "asset": ["A", "A", "B", "B", "A", "B"],
            "x": [-1.0, 1.0, 90.0, 110.0, 2.0, 95.0],
            "constant": [5.0, 5.0, 7.0, 7.0, 9.0, 9.0],
            "counts": [11, 21, 31, 41, 51, 61],
            "flag": [False, True, False, True, False, True],
        }
    )
    original = rows.copy()
    transformed = normalizer.transform(rows, "asset")

    np.testing.assert_allclose(
        transformed["x"].to_numpy(), [-1.0, 1.0, -1.0, 1.0, 2.0, -0.5]
    )
    assert transformed.loc[3, "x"] == pytest.approx(1.0)
    assert transformed.loc[5, "x"] == pytest.approx(-0.5)

    assert transformed["constant"].isna().all()
    assert not np.isinf(transformed["constant"].to_numpy()).any()
    assert transformed["counts"].tolist() == rows["counts"].tolist()
    assert transformed["flag"].tolist() == rows["flag"].tolist()
    assert list(transformed.columns) == list(rows.columns)
    pd.testing.assert_frame_equal(rows, original)


def test_fit_transform_matches_fit_then_transform() -> None:
    """The convenience method is exactly fit followed by transform."""
    train = _two_asset_training_frame()
    fitted = AssetNormalizer().fit(train, "asset")
    expected = fitted.transform(train, "asset")

    pd.testing.assert_frame_equal(
        AssetNormalizer().fit_transform(train, "asset"), expected
    )


def test_asset_normalizer_unseen_asset_yields_nan() -> None:
    """An asset absent at fit time gets NaN normalized features, not an error."""
    normalizer = AssetNormalizer().fit(_two_asset_training_frame(), "asset")
    unseen = pd.DataFrame(
        {
            "asset": ["C"],
            "x": [100.0],
            "constant": [1.0],
            "counts": [7],
            "flag": [True],
        }
    )
    transformed = normalizer.transform(unseen, "asset")

    assert np.isnan(transformed.loc[0, "x"])
    assert np.isnan(transformed.loc[0, "constant"])
    assert not np.isinf(transformed.loc[0, "x"])
    assert transformed.loc[0, "counts"] == 7
    assert bool(transformed.loc[0, "flag"]) is True


def test_asset_normalizer_delegates_to_per_asset_normalizer() -> None:
    """Legacy AssetNormalizer delegates internally to PerAssetNormalizer."""
    from intraday_vol.modeling.normalization import PerAssetNormalizer

    train = _two_asset_training_frame()
    normalizer = AssetNormalizer().fit(train, "asset")
    assert isinstance(normalizer._normalizer_, PerAssetNormalizer)
    assert normalizer._normalizer_.method == "standard"
    assert normalizer._normalizer_.unseen_fallback == "nan"


def test_time_of_day_bucket_hand_computed_edges() -> None:
    """30-minute buckets start at 09:30 and end with the 16:00 bucket."""
    minutes = pd.Series([0.0, 29.0, 30.0, 59.0, 60.0, 389.0, 390.0, np.nan])
    buckets = time_of_day_bucket(minutes)

    np.testing.assert_allclose(buckets.to_numpy()[:7], [0, 0, 1, 1, 2, 12, 13])
    assert np.isnan(buckets.iloc[7])
    assert buckets.index.equals(minutes.index)


def test_vol_regime_labels_quantile_bins() -> None:
    """Nine monotone values split into three ordered regimes, NaN preserved."""
    market_rv = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
    labels = vol_regime_labels(market_rv)

    assert labels.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]

    with_nan = pd.Series(
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, np.nan]
    )
    labels_with_nan = vol_regime_labels(with_nan)
    assert labels_with_nan.iloc[:9].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert np.isnan(labels_with_nan.iloc[9])

    with pytest.raises(ValueError):
        vol_regime_labels(market_rv, n_regimes=1)


def test_build_design_matrix_validity_column_order_and_meta():
    import intraday_vol.modeling.support as ms
    idx = pd.date_range("2024-01-08 09:30", periods=100, freq="min", tz="America/New_York")
    df = pd.DataFrame({
        "asset": "A", "f1": np.arange(100.0), "f2": np.arange(100.0) * 2,
        "target_h15": np.arange(100.0) + 0.5,
        "target_valid_h15": [True] * 90 + [False] * 10,
    }, index=idx)
    X, y, meta = ms.build_design_matrix(df, ["f1", "f2"], 15)
    assert X.shape == (90, 2) and y.shape == (90,) and len(meta) == 90
    assert X.dtype == np.float32 and y.dtype == np.float32
    assert np.allclose(X[:, 1], X[:, 0] * 2)
    assert meta.iloc[-1]["timestamp"] == idx[89]
    X2, _, _ = ms.build_design_matrix(df, ["f2", "f1"], 15)
    assert np.allclose(X2[:, 0], X[:, 1])
    X3, _, _ = ms.build_design_matrix(df, ["f1"], 15, valid_only=False)
    assert X3.shape[0] == 100


def test_build_design_matrix_missing_column_raises():
    import intraday_vol.modeling.support as ms
    idx = pd.date_range("2024-01-08 09:30", periods=10, freq="min", tz="America/New_York")
    df = pd.DataFrame({"asset": "A", "f1": 1.0, "target_h15": 1.0}, index=idx)
    with pytest.raises(KeyError):
        ms.build_design_matrix(df, ["does_not_exist"], 15)
