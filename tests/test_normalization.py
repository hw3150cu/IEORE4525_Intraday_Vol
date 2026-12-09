"""Synthetic-data tests for the fold-safe per-asset normalizer."""

from __future__ import annotations

import dataclasses
import textwrap
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

import intraday_vol.modeling.normalization as normalization_module
from intraday_vol.modeling.normalization import (
    PerAssetNormalizer,
    fit_asset_normalizer,
)


def _assert_bitwise_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert identical dtype, shape, and bit patterns (NaN-safe)."""
    actual = np.ascontiguousarray(actual)
    expected = np.ascontiguousarray(expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _two_asset_frame() -> pd.DataFrame:
    """Two assets whose features live six orders of magnitude apart."""
    return pd.DataFrame(
        {
            "asset": ["AAA"] * 4 + ["BBB"] * 4,
            "f_fast": [
                0.001,
                0.002,
                0.003,
                0.004,
                1000.0,
                2000.0,
                3000.0,
                4000.0,
            ],
            "f_slow": [10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0],
        }
    )


# ---------------------------------------------------------------------------
# Defaults, state description, and output column names
# ---------------------------------------------------------------------------


def test_module_constants_and_defaults_match_the_specification() -> None:
    """The public modes and default clipping pair are fixed constants."""
    assert normalization_module._METHODS == ("robust", "standard", "demean")
    assert normalization_module._UNSEEN_FALLBACKS == ("pooled", "nan")
    assert normalization_module._DEFAULT_CLIP_QUANTILES == (0.001, 0.999)

    frame = _two_asset_frame()
    fitted = fit_asset_normalizer(frame, ["f_fast", "f_slow"], min_asset_rows=4)

    assert isinstance(fitted, PerAssetNormalizer)
    assert fitted.method == "robust"
    assert fitted.min_asset_rows == 4
    assert fitted.clip_quantiles == (0.001, 0.999)
    assert fitted.unseen_fallback == "pooled"
    assert fitted.suffix is None
    assert fitted.asset_col_ == "asset"
    assert fitted.feature_cols_ == ("f_fast", "f_slow")
    assert fitted.output_cols == ("f_fast", "f_slow")
    assert fitted.assets_ == ("AAA", "BBB")
    assert fitted.fitted_assets_ == ("AAA", "BBB")
    assert fitted.fallback_assets_ == ()
    assert dict(fitted.asset_row_counts_) == {"AAA": 4, "BBB": 4}

    suffixed = fit_asset_normalizer(
        frame, ["f_fast", "f_slow"], min_asset_rows=4, suffix="_anorm"
    )
    assert suffixed.suffix == "_anorm"
    assert suffixed.output_cols == ("f_fast_anorm", "f_slow_anorm")


# ---------------------------------------------------------------------------
# 1. Exact numerical output for each method across very different scales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["robust", "standard", "demean"])
def test_exact_numerical_output_for_each_method(method: str) -> None:
    """Each asset is centered/scaled by its own hand-computed statistics.

    The two assets carry the same relative pattern at wildly different scales
    (0.001-0.004 versus 1000-4000). Under robust and standard scaling their
    normalized values must therefore coincide, which is the property Pipeline 3
    relies on when it pools them.
    """
    frame = _two_asset_frame()
    fitted = fit_asset_normalizer(
        frame,
        ["f_fast", "f_slow"],
        method=method,
        min_asset_rows=4,
        clip_quantiles=None,
    )

    for asset, rows in (("AAA", slice(0, 4)), ("BBB", slice(4, 8))):
        block = frame.iloc[rows][["f_fast", "f_slow"]].to_numpy(dtype=np.float64)
        if method == "demean":
            expected_centers = np.nanmean(block, axis=0)
            expected_scales = np.ones(2, dtype=np.float64)
        elif method == "standard":
            expected_centers = np.nanmean(block, axis=0)
            expected_scales = np.nanstd(block, axis=0, ddof=0)
        else:
            expected_centers = np.nanmedian(block, axis=0)
            quartiles = np.nanquantile(block, (0.25, 0.75), axis=0)
            expected_scales = quartiles[1] - quartiles[0]
        np.testing.assert_allclose(
            fitted.asset_centers_[asset], expected_centers, rtol=1e-15
        )
        np.testing.assert_allclose(
            fitted.asset_scales_[asset], expected_scales, rtol=1e-15
        )

    centers_by_row = np.vstack(
        [fitted.asset_centers_[asset] for asset in frame["asset"]]
    )
    scales_by_row = np.vstack([fitted.asset_scales_[asset] for asset in frame["asset"]])
    raw = frame[["f_fast", "f_slow"]].to_numpy(dtype=np.float64)
    expected = (raw - centers_by_row) / scales_by_row

    transformed = fitted.transform(frame)
    np.testing.assert_allclose(
        transformed[["f_fast", "f_slow"]].to_numpy(), expected, rtol=1e-14
    )
    assert transformed["f_fast"].dtype == np.float64
    assert transformed["f_slow"].dtype == np.float64

    if method != "demean":
        # Same shape of the distribution -> same z-scores across assets.
        np.testing.assert_allclose(
            transformed.loc[:3, "f_fast"].to_numpy(),
            transformed.loc[4:, "f_fast"].to_numpy(),
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            transformed.loc[:3, "f_slow"].to_numpy(),
            transformed.loc[4:, "f_slow"].to_numpy(),
            rtol=1e-14,
        )
    else:
        assert fitted.pooled_scales_.tolist() == [1.0, 1.0]
        for asset in fitted.fitted_assets_:
            assert fitted.asset_scales_[asset].tolist() == [1.0, 1.0]


# ---------------------------------------------------------------------------
# 2. Robust zero-IQR sparse fallback to per-asset mean/std
# ---------------------------------------------------------------------------


def test_robust_zero_iqr_sparse_feature_falls_back_to_mean_std() -> None:
    """A sparse zero-inflated column is scaled, not passed through unscaled."""
    frame = pd.DataFrame({"asset": ["AAA"] * 5, "x": [1.0, 1.0, 1.0, 1.0, 5.0]})
    fitted = fit_asset_normalizer(frame, ["x"], min_asset_rows=5, clip_quantiles=None)

    # IQR is zero, std is 1.6: the fallback uses the mean/std pair.
    assert fitted.asset_centers_["AAA"][0] == pytest.approx(1.8)
    assert fitted.asset_scales_["AAA"][0] == pytest.approx(1.6)
    assert any(
        "zero training IQR" in note and "mean/std" in note for note in fitted.notes
    )

    # The pooled column is the same sparse column, so it falls back too.
    assert fitted.pooled_centers_[0] == pytest.approx(1.8)
    assert fitted.pooled_scales_[0] == pytest.approx(1.6)
    assert any(
        "pooled feature" in note and "zero training IQR" in note
        for note in fitted.notes
    )

    transformed = fitted.transform(frame)
    np.testing.assert_allclose(
        transformed["x"].to_numpy(),
        np.array([-0.5, -0.5, -0.5, -0.5, 2.0]),
        rtol=1e-14,
    )


# ---------------------------------------------------------------------------
# 3. Constant and all-missing columns never produce inf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["robust", "standard", "demean"])
def test_constant_and_all_missing_columns_never_produce_inf(method: str) -> None:
    """Zero/NaN scales yield NaN (or 0 under demean), never ``inf``."""
    frame = pd.DataFrame(
        {
            "asset": ["AAA"] * 4 + ["BBB"] * 4,
            "per_asset_const": [5.0] * 4 + [1.0, 2.0, 3.0, 4.0],
            "all_const": [7.0] * 8,
            "dead": [np.nan] * 8,
        }
    )
    fitted = fit_asset_normalizer(
        frame,
        ["per_asset_const", "all_const", "dead"],
        method=method,
        min_asset_rows=4,
        clip_quantiles=None,
    )

    transformed = fitted.transform(frame)
    values = transformed[["per_asset_const", "all_const", "dead"]].to_numpy(
        dtype=np.float64
    )
    assert not np.isinf(values).any()

    # The per-asset constant is centered to exactly zero: its pooled spread is
    # finite, so the fallback scale is usable.
    assert (
        transformed.loc[transformed["asset"] == "AAA", "per_asset_const"].eq(0.0).all()
    )
    assert transformed["dead"].isna().all()

    if method == "demean":
        assert transformed["all_const"].eq(0.0).all()
        assert np.isfinite(fitted.pooled_scales_).all()
    else:
        assert transformed["all_const"].isna().all()
        assert np.isnan(fitted.pooled_scales_[1])

    assert any("constant" in note for note in fitted.notes)
    assert any("no finite training values" in note for note in fitted.notes)


# ---------------------------------------------------------------------------
# 4. min_asset_rows: whole-asset and per-feature sparse fallbacks
# ---------------------------------------------------------------------------


def test_min_asset_rows_routes_a_sparse_asset_to_the_fallback() -> None:
    """An asset below the row threshold is recorded, not fitted."""
    frame = pd.DataFrame(
        {
            "asset": ["AAA"] * 4 + ["BBB"] * 4 + ["CCC"] * 2,
            "x": [0.0, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0, 100.0, 200.0],
        }
    )
    fitted = fit_asset_normalizer(frame, ["x"], min_asset_rows=4, clip_quantiles=None)

    assert fitted.assets_ == ("AAA", "BBB", "CCC")
    assert fitted.fitted_assets_ == ("AAA", "BBB")
    assert fitted.fallback_assets_ == ("CCC",)
    assert dict(fitted.asset_row_counts_) == {"AAA": 4, "BBB": 4, "CCC": 2}
    assert set(fitted.asset_centers_) == {"AAA", "BBB"}
    assert set(fitted.asset_scales_) == {"AAA", "BBB"}
    assert any(
        "CCC" in note and "min_asset_rows" in note and "pooled" in note
        for note in fitted.notes
    )

    pooled = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0, 100.0, 200.0])
    pooled_center = np.nanmedian(pooled)
    quartiles = np.nanquantile(pooled, (0.25, 0.75))
    pooled_scale = quartiles[1] - quartiles[0]
    assert fitted.pooled_centers_[0] == pytest.approx(pooled_center)
    assert fitted.pooled_scales_[0] == pytest.approx(pooled_scale)

    transformed = fitted.transform(frame)
    expected = (np.array([100.0, 200.0]) - pooled_center) / pooled_scale
    np.testing.assert_allclose(
        transformed.loc[transformed["asset"] == "CCC", "x"].to_numpy(),
        expected,
        rtol=1e-14,
    )

    strict = fit_asset_normalizer(
        frame,
        ["x"],
        min_asset_rows=4,
        clip_quantiles=None,
        unseen_fallback="nan",
    )
    assert strict.transform(frame).loc[8:, "x"].isna().all()


def test_every_asset_below_the_threshold_still_transforms() -> None:
    """When no asset is fitted, every row uses the pooled fallback."""
    frame = pd.DataFrame(
        {"asset": ["AAA"] * 2 + ["BBB"] * 2, "x": [1.0, 2.0, 3.0, 4.0]}
    )
    fitted = fit_asset_normalizer(frame, ["x"], min_asset_rows=10, clip_quantiles=None)

    assert fitted.fitted_assets_ == ()
    assert fitted.fallback_assets_ == ("AAA", "BBB")
    assert dict(fitted.asset_centers_) == {}
    assert dict(fitted.asset_scales_) == {}

    pooled_center = fitted.pooled_centers_[0]
    pooled_scale = fitted.pooled_scales_[0]
    expected = (frame["x"].to_numpy() - pooled_center) / pooled_scale
    np.testing.assert_allclose(
        fitted.transform(frame)["x"].to_numpy(), expected, rtol=1e-14
    )

    strict = fit_asset_normalizer(
        frame,
        ["x"],
        min_asset_rows=10,
        clip_quantiles=None,
        unseen_fallback="nan",
    )
    assert strict.transform(frame)["x"].isna().all()


def test_min_asset_rows_applies_per_feature_inside_a_fitted_asset() -> None:
    """A NaN-heavy feature falls back for that asset without discarding it."""
    frame = pd.DataFrame(
        {
            "asset": ["AAA"] * 6 + ["BBB"] * 6,
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] + [np.nan] * 5 + [10.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] + [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    fitted = fit_asset_normalizer(
        frame, ["x", "y"], min_asset_rows=4, clip_quantiles=None
    )

    assert "BBB" in fitted.fitted_assets_
    # Only one finite x observation for BBB: that entry uses the pooled pair.
    assert fitted.asset_centers_["BBB"][0] == pytest.approx(fitted.pooled_centers_[0])
    assert fitted.asset_scales_["BBB"][0] == pytest.approx(fitted.pooled_scales_[0])
    # The well-covered y feature still gets BBB's own robust statistics.
    assert fitted.asset_centers_["BBB"][1] == pytest.approx(35.0)
    assert fitted.asset_scales_["BBB"][1] == pytest.approx(25.0)
    assert any(
        "BBB" in note and "'x'" in note and "only 1 finite training" in note
        for note in fitted.notes
    )

    transformed = fitted.transform(frame)
    bbb_x = transformed.loc[transformed["asset"] == "BBB", "x"].to_numpy()
    # The five warmup NaNs stay NaN; the single finite observation is scaled
    # with the pooled pair because BBB's own x entry fell back.
    assert np.isnan(bbb_x[:-1]).all()
    expected = (10.0 - fitted.pooled_centers_[0]) / fitted.pooled_scales_[0]
    assert bbb_x[-1] == pytest.approx(expected)

    strict = fit_asset_normalizer(
        frame,
        ["x", "y"],
        min_asset_rows=4,
        clip_quantiles=None,
        unseen_fallback="nan",
    )
    strict_out = strict.transform(frame)
    strict_x = strict_out.loc[strict_out["asset"] == "BBB", "x"]
    assert strict_x.isna().all()


# ---------------------------------------------------------------------------
# 5. Unseen assets (COIN / leave-one-asset-out)
# ---------------------------------------------------------------------------


def test_unseen_asset_uses_frozen_pooled_statistics_or_nan() -> None:
    """A ticker absent from training is normalized with frozen pooled stats."""
    train = pd.DataFrame(
        {
            "asset": ["AAA"] * 4 + ["BBB"] * 4,
            "x": [0.0, 1.0, 2.0, 3.0, 100.0, 200.0, 300.0, 400.0],
        }
    )
    pooled = fit_asset_normalizer(train, ["x"], min_asset_rows=4, clip_quantiles=None)
    pooled_center = pooled.pooled_centers_[0]
    pooled_scale = pooled.pooled_scales_[0]

    probe = pd.DataFrame(
        {"asset": ["COIN", "COIN"], "x": [50.0, -50.0], "keep": [1, 2]},
        index=[10, 11],
    )
    transformed = pooled.transform(probe)

    expected = (np.array([50.0, -50.0]) - pooled_center) / pooled_scale
    np.testing.assert_allclose(transformed["x"].to_numpy(), expected, rtol=1e-14)
    assert transformed["keep"].tolist() == [1, 2]
    assert transformed.index.equals(probe.index)
    assert "COIN" not in pooled.assets_

    strict = fit_asset_normalizer(
        train,
        ["x"],
        min_asset_rows=4,
        clip_quantiles=None,
        unseen_fallback="nan",
    )
    assert strict.transform(probe)["x"].isna().all()


# ---------------------------------------------------------------------------
# 6. Train-fitted quantile clipping
# ---------------------------------------------------------------------------


def test_clipping_bounds_are_fitted_on_train_and_applied_to_validation() -> None:
    """Bounds come from train-normalized values and clip val/test outliers."""
    rng = np.random.default_rng(3)
    train = pd.DataFrame(
        {
            "asset": ["AAA"] * 100 + ["BBB"] * 100,
            "x": np.concatenate(
                [rng.normal(0.0, 1.0, 100), rng.normal(100.0, 10.0, 100)]
            ),
        }
    )
    unclipped_fit = fit_asset_normalizer(
        train, ["x"], min_asset_rows=100, clip_quantiles=None
    )
    assert unclipped_fit.clip_quantiles is None
    assert np.isnan(unclipped_fit.clip_low_).all()
    assert np.isnan(unclipped_fit.clip_high_).all()

    unclipped_train = unclipped_fit.transform(train)["x"].to_numpy()
    expected_low, expected_high = np.nanquantile(unclipped_train, (0.05, 0.95))

    fitted = fit_asset_normalizer(
        train, ["x"], min_asset_rows=100, clip_quantiles=(0.05, 0.95)
    )
    assert fitted.clip_quantiles == (0.05, 0.95)
    assert fitted.clip_low_[0] == pytest.approx(expected_low)
    assert fitted.clip_high_[0] == pytest.approx(expected_high)

    validation = pd.DataFrame(
        {
            "asset": ["AAA", "BBB", "AAA", "BBB"],
            "x": [1e9, -1e9, 0.0, 100.0],
        }
    )
    transformed = fitted.transform(validation)["x"].to_numpy()
    assert transformed[0] == pytest.approx(expected_high)
    assert transformed[1] == pytest.approx(expected_low)
    # Ordinary validation rows are clipped with the same frozen bounds, not
    # re-fitted on the validation block.
    raw_aaa = (0.0 - fitted.asset_centers_["AAA"][0]) / fitted.asset_scales_["AAA"][0]
    raw_bbb = (100.0 - fitted.asset_centers_["BBB"][0]) / fitted.asset_scales_["BBB"][0]
    assert transformed[2] == pytest.approx(
        np.clip(raw_aaa, expected_low, expected_high)
    )
    assert transformed[3] == pytest.approx(
        np.clip(raw_bbb, expected_low, expected_high)
    )

    # A fit that also saw the validation outliers would move the bounds up:
    # exactly the leak the train-only fit prevents.
    leaky = fit_asset_normalizer(
        pd.concat([train, validation], ignore_index=True),
        ["x"],
        min_asset_rows=100,
        clip_quantiles=(0.05, 0.95),
    )
    assert leaky.clip_high_[0] > fitted.clip_high_[0]


def test_clipping_can_be_disabled_and_is_shared_across_assets() -> None:
    """``clip_quantiles=None`` leaves extremes untouched; bounds are pooled."""
    frame = pd.DataFrame(
        {
            "asset": ["AAA"] * 4 + ["BBB"] * 4,
            "x": [0.0, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0],
        }
    )
    disabled = fit_asset_normalizer(frame, ["x"], min_asset_rows=4, clip_quantiles=None)
    extreme = pd.DataFrame({"asset": ["AAA", "BBB"], "x": [1e9, -1e9]})
    out = disabled.transform(extreme)["x"].to_numpy()
    expected_aaa = (1e9 - disabled.asset_centers_["AAA"][0]) / disabled.asset_scales_[
        "AAA"
    ][0]
    expected_bbb = (-1e9 - disabled.asset_centers_["BBB"][0]) / disabled.asset_scales_[
        "BBB"
    ][0]
    assert out[0] == pytest.approx(expected_aaa)
    assert out[1] == pytest.approx(expected_bbb)
    assert np.isnan(disabled.clip_low_).all()
    assert np.isnan(disabled.clip_high_).all()

    clipped = fit_asset_normalizer(
        frame, ["x"], min_asset_rows=4, clip_quantiles=(0.0, 1.0)
    )
    clipped_out = clipped.transform(extreme)["x"].to_numpy()
    # The same two frozen per-feature bounds apply to both assets.
    assert clipped_out[0] == pytest.approx(clipped.clip_high_[0])
    assert clipped_out[1] == pytest.approx(clipped.clip_low_[0])


def test_constant_columns_get_no_clipping_bounds() -> None:
    """A column constant after normalization has NaN clip bounds, not a point."""
    frame = pd.DataFrame(
        {
            "asset": ["AAA"] * 4 + ["BBB"] * 4,
            # Constant within each asset but different between them: every
            # normalized value is exactly 0.0.
            "c": [5.0] * 4 + [10.0] * 4,
            "v": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        }
    )
    fitted = fit_asset_normalizer(
        frame, ["c", "v"], min_asset_rows=4, clip_quantiles=(0.1, 0.9)
    )

    assert np.isnan(fitted.clip_low_[0])
    assert np.isnan(fitted.clip_high_[0])
    assert np.isfinite(fitted.clip_low_[1])
    assert np.isfinite(fitted.clip_high_[1])
    assert any(
        "'c'" in note and "constant after normalization" in note
        for note in fitted.notes
    )


# ---------------------------------------------------------------------------
# 7. Zero leakage from validation/test rows
# ---------------------------------------------------------------------------


def test_validation_rows_never_change_fitted_state_or_training_outputs() -> None:
    """Fitted state and train outputs are invariant to later frames."""
    rng = np.random.default_rng(17)
    assets = ["AAA", "BBB", "CCC"]
    train = pd.DataFrame(
        {
            "asset": np.repeat(assets, 50),
            "x": rng.normal(size=150),
            "y": rng.normal(loc=10.0, size=150),
        }
    )
    validation = pd.DataFrame(
        {
            "asset": np.repeat(assets, 10),
            "x": rng.normal(size=30),
            "y": rng.normal(loc=10.0, size=30),
        }
    )
    fitted = fit_asset_normalizer(train, ["x", "y"], min_asset_rows=50)

    array_names = (
        "pooled_centers_",
        "pooled_scales_",
        "clip_low_",
        "clip_high_",
    )
    snapshot = {name: getattr(fitted, name).tobytes() for name in array_names}
    asset_snapshot = {
        asset: (
            fitted.asset_centers_[asset].tobytes(),
            fitted.asset_scales_[asset].tobytes(),
        )
        for asset in fitted.fitted_assets_
    }

    train_before = fitted.transform(train)
    fitted.transform(validation)

    # Mutating the validation rows and transforming them again changes only
    # that call's output: the fitted state and the training output are frozen.
    poisoned = validation.copy()
    poisoned["x"] = 1e12
    poisoned["y"] = -1e12
    fitted.transform(poisoned)
    train_after = fitted.transform(train)

    for name in array_names:
        assert getattr(fitted, name).tobytes() == snapshot[name]
    for asset, (centers, scales) in asset_snapshot.items():
        assert fitted.asset_centers_[asset].tobytes() == centers
        assert fitted.asset_scales_[asset].tobytes() == scales
    _assert_bitwise_equal(
        train_before[["x", "y"]].to_numpy(),
        train_after[["x", "y"]].to_numpy(),
    )

    # Fitting on the combined panel would move the statistics: the frozen fit
    # is genuinely train-only.
    full = fit_asset_normalizer(
        pd.concat([train, validation], ignore_index=True),
        ["x", "y"],
        min_asset_rows=50,
    )
    assert not np.allclose(fitted.pooled_centers_, full.pooled_centers_)
    assert not np.allclose(fitted.clip_high_, full.clip_high_)


# ---------------------------------------------------------------------------
# 8. Strict row independence
# ---------------------------------------------------------------------------


def test_transform_is_strictly_row_independent() -> None:
    """One-row, batch, and shuffled transforms agree bit for bit."""
    rng = np.random.default_rng(23)
    assets = ["AAA", "BBB", "CCC"]
    train = pd.DataFrame(
        {
            "asset": np.repeat(assets, 40),
            "x": rng.normal(size=120),
            "y": rng.normal(loc=5.0, scale=2.0, size=120),
        }
    )
    train.loc[0:5, "x"] = np.nan
    fitted = fit_asset_normalizer(
        train,
        ["x", "y"],
        min_asset_rows=40,
        suffix="_anorm",
    )
    output_cols = list(fitted.output_cols)

    probe = pd.DataFrame(
        {
            "asset": ["AAA", "BBB", "COIN", "CCC", "AAA", "COIN"],
            "x": [0.0, np.nan, 1e6, -3.0, 2.0, -1e6],
            "y": [5.0, 6.0, 7.0, np.nan, 8.0, 9.0],
        }
    )
    batch = fitted.transform(probe)[output_cols].to_numpy()
    order = rng.permutation(len(probe))
    shuffled = fitted.transform(probe.iloc[order])[output_cols].to_numpy()

    for new_position, original_position in enumerate(order):
        _assert_bitwise_equal(shuffled[new_position], batch[original_position])
    for row_index in range(len(probe)):
        single = fitted.transform(probe.iloc[[row_index]])[output_cols].to_numpy()
        _assert_bitwise_equal(single[0], batch[row_index])


# ---------------------------------------------------------------------------
# 9. Suffix behavior and input immutability
# ---------------------------------------------------------------------------


def test_suffix_appends_columns_and_preserves_originals() -> None:
    """``suffix="_anorm"`` appends float64 columns without touching inputs."""
    frame = _two_asset_frame()
    original = frame.copy(deep=True)
    fitted = fit_asset_normalizer(
        frame, ["f_fast", "f_slow"], min_asset_rows=4, suffix="_anorm"
    )
    transformed = fitted.transform(frame)

    assert list(transformed.columns) == [
        "asset",
        "f_fast",
        "f_slow",
        "f_fast_anorm",
        "f_slow_anorm",
    ]
    assert (
        transformed["f_fast"].to_numpy().tobytes()
        == frame["f_fast"].to_numpy().tobytes()
    )
    assert (
        transformed["f_slow"].to_numpy().tobytes()
        == frame["f_slow"].to_numpy().tobytes()
    )
    assert transformed["f_fast_anorm"].dtype == np.float64
    assert transformed["f_slow_anorm"].dtype == np.float64
    pd.testing.assert_frame_equal(frame, original)

    # suffix=None replaces the feature columns in the returned copy only.
    plain = fit_asset_normalizer(
        frame, ["f_fast", "f_slow"], min_asset_rows=4, clip_quantiles=None
    )
    replaced = plain.transform(frame)
    assert list(replaced.columns) == ["asset", "f_fast", "f_slow"]
    assert replaced["f_fast"].dtype == np.float64
    assert not np.array_equal(replaced["f_fast"].to_numpy(), frame["f_fast"].to_numpy())
    pd.testing.assert_frame_equal(frame, original)


def test_suffix_output_name_collisions_are_rejected() -> None:
    """Appending must not silently overwrite an existing unrelated column."""
    frame = _two_asset_frame()
    with pytest.raises(ValueError):
        fit_asset_normalizer(
            frame.assign(f_fast_anorm=0.0),
            ["f_fast", "f_slow"],
            min_asset_rows=4,
            suffix="_anorm",
        )
    # A feature that already carries the suffix collides too.
    with pytest.raises(ValueError):
        fit_asset_normalizer(
            frame.assign(f_fast_anorm=0.0),
            ["f_fast", "f_fast_anorm"],
            min_asset_rows=4,
            suffix="_anorm",
        )


# ---------------------------------------------------------------------------
# 10. Frozen state
# ---------------------------------------------------------------------------


def test_fitted_state_is_frozen_and_read_only() -> None:
    """Attributes, arrays, and mappings cannot be mutated after fitting."""
    frame = _two_asset_frame()
    fitted = fit_asset_normalizer(frame, ["f_fast", "f_slow"], min_asset_rows=4)

    with pytest.raises(dataclasses.FrozenInstanceError):
        fitted.method = "standard"
    with pytest.raises(dataclasses.FrozenInstanceError):
        fitted.notes = ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        fitted.asset_col_ = "ticker"

    arrays = [
        fitted.pooled_centers_,
        fitted.pooled_scales_,
        fitted.clip_low_,
        fitted.clip_high_,
        fitted.asset_centers_["AAA"],
        fitted.asset_scales_["AAA"],
    ]
    for array in arrays:
        assert array.dtype == np.float64
        assert array.flags.writeable is False
        with pytest.raises(ValueError):
            array[0] = 0.0

    assert isinstance(fitted.asset_centers_, MappingProxyType)
    assert isinstance(fitted.asset_scales_, MappingProxyType)
    assert isinstance(fitted.asset_row_counts_, MappingProxyType)
    with pytest.raises(TypeError):
        fitted.asset_centers_["ZZZ"] = np.zeros(2)
    with pytest.raises(TypeError):
        fitted.asset_scales_["ZZZ"] = np.ones(2)
    with pytest.raises(TypeError):
        fitted.asset_row_counts_["AAA"] = 0


# ---------------------------------------------------------------------------
# 11. Input validation and empty frames
# ---------------------------------------------------------------------------


def _validation_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "asset": ["AAA", "AAA", "BBB", "BBB"],
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [1.0, 2.0, 3.0, 4.0],
            "label": ["a", "b", "c", "d"],
        }
    )


def test_fit_input_validation() -> None:
    """Bad fit arguments raise early with the documented exception types."""
    frame = _validation_frame()

    with pytest.raises(TypeError):
        fit_asset_normalizer([1.0, 2.0], ["x"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame.iloc[0:0], ["x"])
    with pytest.raises(TypeError):
        fit_asset_normalizer(frame, "x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, [])
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x", "x"])
    with pytest.raises(KeyError):
        fit_asset_normalizer(frame, ["missing"])
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["asset"])
    with pytest.raises(TypeError):
        fit_asset_normalizer(frame, ["label"])
    with pytest.raises(TypeError):
        fit_asset_normalizer(frame, ["x"], asset_col=3)  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        fit_asset_normalizer(frame, ["x"], asset_col="missing")
    missing_asset = frame.copy()
    missing_asset.loc[0, "asset"] = np.nan
    with pytest.raises(ValueError):
        fit_asset_normalizer(missing_asset, ["x"])

    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], method="minmax")
    with pytest.raises(TypeError):
        fit_asset_normalizer(frame, ["x"], method=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], unseen_fallback="drop")
    with pytest.raises(TypeError):
        fit_asset_normalizer(frame, ["x"], unseen_fallback=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], min_asset_rows=0)
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], min_asset_rows=-4)
    with pytest.raises(TypeError):
        fit_asset_normalizer(frame, ["x"], min_asset_rows=2.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fit_asset_normalizer(frame, ["x"], min_asset_rows=True)
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], clip_quantiles=(0.9, 0.1))
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], clip_quantiles=(0.1,))
    with pytest.raises(TypeError):
        fit_asset_normalizer(  # type: ignore[arg-type]
            frame, ["x"], clip_quantiles="ab"
        )
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], clip_quantiles=(-0.1, 0.5))
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], clip_quantiles=(0.1, 1.1))
    with pytest.raises(ValueError):
        fit_asset_normalizer(frame, ["x"], suffix="")
    with pytest.raises(TypeError):
        fit_asset_normalizer(frame, ["x"], suffix=3)  # type: ignore[arg-type]

    # A nullable integer feature and a bool flag are numeric and accepted.
    nullable = pd.DataFrame(
        {
            "asset": ["AAA", "AAA", "BBB", "BBB"],
            "x": pd.array([1, pd.NA, 3, 4], dtype="Int64"),
            "flag": [True, False, True, False],
        }
    )
    fitted = fit_asset_normalizer(nullable, ["x", "flag"], min_asset_rows=2)
    nullable_out = fitted.transform(nullable)[["x", "flag"]].to_numpy()
    assert not np.isinf(nullable_out).any()
    assert np.isnan(nullable_out[1, 0])  # the missing input stays missing
    assert np.isfinite(nullable_out[[0, 2, 3], 0]).all()
    assert np.isfinite(nullable_out[:, 1]).all()


def test_transform_input_validation_and_empty_frames() -> None:
    """Transform validates its frame and handles zero-row inputs cleanly."""
    frame = _validation_frame()
    fitted = fit_asset_normalizer(frame, ["x", "y"], min_asset_rows=2, suffix="_anorm")

    with pytest.raises(TypeError):
        fitted.transform([1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fitted.transform(frame, asset_col=3)  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        fitted.transform(frame.drop(columns=["asset"]))
    with pytest.raises(KeyError):
        fitted.transform(frame.drop(columns=["x"]))
    missing_asset = frame.copy()
    missing_asset.loc[0, "asset"] = np.nan
    with pytest.raises(ValueError):
        fitted.transform(missing_asset)

    empty = frame.iloc[0:0]
    transformed = fitted.transform(empty)
    assert len(transformed) == 0
    assert list(transformed.columns) == [
        "asset",
        "x",
        "y",
        "label",
        "x_anorm",
        "y_anorm",
    ]
    assert transformed["x_anorm"].dtype == np.float64
    assert transformed["y_anorm"].dtype == np.float64

    plain = fit_asset_normalizer(frame, ["x", "y"], min_asset_rows=2)
    empty_plain = plain.transform(empty)
    assert len(empty_plain) == 0
    assert empty_plain["x"].dtype == np.float64
    assert empty_plain["y"].dtype == np.float64


def test_asset_column_can_be_renamed_at_transform_time() -> None:
    """The fitted asset column name is a default, not a hard requirement."""
    frame = _validation_frame()
    fitted = fit_asset_normalizer(
        frame, ["x", "y"], min_asset_rows=2, clip_quantiles=None
    )
    renamed = frame.rename(columns={"asset": "ticker"})
    renamed_out = fitted.transform(renamed, asset_col="ticker")
    direct_out = fitted.transform(frame)
    _assert_bitwise_equal(
        renamed_out[["x", "y"]].to_numpy(),
        direct_out[["x", "y"]].to_numpy(),
    )


# ---------------------------------------------------------------------------
# Extra: non-finite training values are ignored by the statistics
# ---------------------------------------------------------------------------


def test_non_finite_training_values_are_ignored_by_statistics() -> None:
    """Inf observations do not enter the medians, means, or spreads."""
    frame = pd.DataFrame({"asset": ["AAA"] * 5, "x": [1.0, 2.0, 3.0, 4.0, np.inf]})
    fitted = fit_asset_normalizer(
        frame, ["x"], min_asset_rows=4, clip_quantiles=(0.05, 0.95)
    )

    assert fitted.asset_centers_["AAA"][0] == pytest.approx(2.5)
    assert fitted.asset_scales_["AAA"][0] == pytest.approx(1.5)
    assert fitted.pooled_centers_[0] == pytest.approx(2.5)
    assert fitted.pooled_scales_[0] == pytest.approx(1.5)

    transformed = fitted.transform(frame)
    # Non-finite input maps to NaN (never inf, and never silently clipped into
    # an artificial extreme observation), even when clipping is disabled.
    assert np.isfinite(transformed["x"].iloc[:4].to_numpy()).all()
    assert np.isnan(transformed["x"].iloc[4])

    unclipped = fit_asset_normalizer(
        frame, ["x"], min_asset_rows=4, clip_quantiles=None
    )
    unclipped_out = unclipped.transform(frame)["x"].to_numpy()
    assert not np.isinf(unclipped_out).any()
    assert np.isnan(unclipped_out[4])


@pytest.mark.parametrize("method", ["robust", "standard"])
def test_constant_per_asset_column_respects_unseen_fallback_nan(method: str) -> None:
    """With unseen_fallback='nan', a constant per-asset column stays NaN."""
    frame = pd.DataFrame(
        {
            "asset": ["AAA"] * 4 + ["BBB"] * 4,
            "x": [5.0] * 4 + [1.0, 2.0, 3.0, 4.0],
        }
    )
    fitted = fit_asset_normalizer(
        frame,
        ["x"],
        method=method,
        min_asset_rows=4,
        clip_quantiles=None,
        unseen_fallback="nan",
    )
    assert np.isnan(fitted.asset_scales_["AAA"][0])
    out = fitted.transform(frame)
    assert out.loc[out["asset"] == "AAA", "x"].isna().all()
    assert out.loc[out["asset"] == "BBB", "x"].notna().all()


def test_duplicate_column_labels_raise_value_error() -> None:
    """Duplicate column names in fit or transform raise a clear ValueError."""
    dup = pd.DataFrame(
        [["AAA", 1.0, 2.0], ["AAA", 3.0, 4.0]],
        columns=["asset", "x", "x"],
    )
    with pytest.raises(ValueError, match="duplicate column labels"):
        fit_asset_normalizer(dup, ["x"], min_asset_rows=2)


# ---------------------------------------------------------------------------
# Docstring example
# ---------------------------------------------------------------------------


def test_module_docstring_example_executes_verbatim() -> None:
    """The ``The usual call is::`` block runs exactly as written in the doc."""
    doc = normalization_module.__doc__
    assert doc is not None
    block = doc.split("The usual call is::", 1)[1]

    lines = block.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    code_lines: list[str] = []
    for line in lines[start:]:
        if line.strip() and not line.startswith("    "):
            break
        code_lines.append(line)
    source = textwrap.dedent("\n".join(code_lines)).strip()

    assert "fit_asset_normalizer" in source
    assert "normalizer.transform" in source

    namespace: dict[str, object] = {}
    # Executing the docstring block verbatim is the point of this test.
    exec(  # noqa: S102
        compile(source, "<normalization docstring example>", "exec"),
        namespace,
    )

    normalized = namespace["normalized"]
    assert isinstance(normalized, pd.DataFrame)
    assert list(normalized.columns) == ["asset", "ret_1m"]
    assert normalized["ret_1m"].dtype == np.float64
    assert np.isfinite(normalized["ret_1m"].to_numpy()).all()
