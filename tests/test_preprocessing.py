"""Synthetic-data tests for the fold-safe preprocessing layer."""

from __future__ import annotations

import dataclasses
import textwrap

import numpy as np
import pandas as pd
import pytest

import intraday_vol.modeling.preprocessing as preprocessing_module
from intraday_vol.modeling.preprocessing import Preprocessor, fit_preprocessor
from intraday_vol.modeling.support import build_design_matrix


def _assert_bitwise_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert identical dtype, shape, and bit patterns (NaN-safe)."""
    actual = np.ascontiguousarray(actual)
    expected = np.ascontiguousarray(expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


# ---------------------------------------------------------------------------
# Leakage: fit on training rows only, transform with frozen train statistics
# ---------------------------------------------------------------------------


def test_fit_is_train_only_and_validation_uses_train_statistics() -> None:
    """Validation rows are scaled with hand-computed train statistics.

    The fixture gives the training rows mean 2.5/std 1 and mean 20.5/std 10,
    while the validation rows sit two orders of magnitude away. If the fit had
    seen the validation rows the frozen statistics would move, so the
    hand-computed transformed values below are the proof that it did not.
    Clipping is disabled here so the test isolates standardization.
    """
    train = np.array(
        [[1.5, 10.5], [3.5, 10.5], [1.5, 30.5], [3.5, 30.5]], dtype=np.float32
    )
    validation = np.array([[101.5, 1000.5], [103.5, 2000.5]], dtype=np.float32)
    feature_names = ["a", "b"]

    fitted = fit_preprocessor(
        train,
        feature_names,
        scaler="standard",
        clip_quantiles=None,
    )

    # Statistics are exactly the training-row values, hand-computed.
    assert fitted.means_[0] == 2.5
    assert fitted.stds_[0] == 1.0
    assert fitted.means_[1] == 20.5
    assert fitted.stds_[1] == 10.0
    _assert_bitwise_equal(fitted.centers_, fitted.means_)
    _assert_bitwise_equal(fitted.scales_, fitted.stds_)

    # Fitting again from an independently built train-only array reproduces the
    # state bit for bit: nothing about the fit depends on rows never passed in.
    train_only_copy = np.array(train, copy=True)
    refitted = fit_preprocessor(
        train_only_copy,
        feature_names,
        scaler="standard",
        clip_quantiles=None,
    )
    _assert_bitwise_equal(fitted.means_, refitted.means_)
    _assert_bitwise_equal(fitted.stds_, refitted.stds_)
    _assert_bitwise_equal(fitted.medians_, refitted.medians_)
    _assert_bitwise_equal(fitted.scale_mask_, refitted.scale_mask_)

    # The validation rows sit in memory but are never passed: fitting on the
    # prefix of the combined fixture gives the same state bit for bit.
    full_sample = np.vstack([train, validation])
    prefix_fit = fit_preprocessor(
        full_sample[: train.shape[0]],
        feature_names,
        scaler="standard",
        clip_quantiles=None,
    )
    _assert_bitwise_equal(fitted.means_, prefix_fit.means_)
    _assert_bitwise_equal(fitted.stds_, prefix_fit.stds_)

    # The validation rows themselves are scaled with the train statistics:
    # (101.5 - 2.5) / 1 = 99, (1000.5 - 20.5) / 10 = 98, ...
    expected = np.array([[99.0, 98.0], [101.0, 198.0]], dtype=np.float32)
    np.testing.assert_array_equal(fitted.transform(validation), expected)

    # A fit that saw the full sample would move the statistics and the
    # transformed values: that is the leak this layer exists to prevent.
    leaky = fit_preprocessor(
        full_sample,
        feature_names,
        scaler="standard",
        clip_quantiles=None,
    )
    assert not np.allclose(fitted.means_, leaky.means_)
    assert not np.allclose(fitted.transform(validation), leaky.transform(validation))


def test_transform_is_row_independent_and_ignores_other_rows() -> None:
    """Row j's output is identical alone, in a batch, and with poisoned rows.

    The fixture exercises continuous columns, two features with an identical
    NaN pattern (deduplicated indicator), and a low-cardinality integer column
    (one-hot), so every transform branch is covered by the comparison.
    """
    rng = np.random.default_rng(11)
    train = rng.normal(size=(60, 5)).astype(np.float32)
    train[:4, 1] = np.nan
    train[:4, 2] = np.nan  # identical missingness pattern to column 1
    train[:, 4] = rng.integers(1, 4, size=60).astype(np.float32)
    validation = rng.normal(size=(5, 5)).astype(np.float32)
    validation[2, 0] = np.nan
    validation[1, 1] = np.nan
    validation[1, 2] = np.nan
    validation[3, 4] = np.nan  # missing category
    fitted = fit_preprocessor(
        train, ["a", "b", "c", "d", "day_of_week"]
    )

    batch = fitted.transform(validation)
    for row_index in range(validation.shape[0]):
        single = fitted.transform(validation[row_index : row_index + 1])
        _assert_bitwise_equal(single[0], batch[row_index])

    poisoned = fitted.transform(
        np.vstack(
            [
                validation,
                np.array(
                    [[1e9, -1e9, 1e9, -1e9, 3.0]], dtype=np.float32
                ),
            ]
        )
    )
    _assert_bitwise_equal(poisoned[: validation.shape[0]], batch)


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------


def test_imputation_uses_train_medians_and_records_all_nan_columns() -> None:
    """Missing entries get the train median; an all-NaN column gets 0.0."""
    X = np.array(
        [
            [1.0, np.nan, np.nan],
            [3.0, np.nan, 2.0],
            [np.nan, np.nan, 4.0],
            [5.0, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    feature_names = ["x", "all_nan", "z"]
    fitted = fit_preprocessor(
        X,
        feature_names,
        scale=False,
        impute=True,
        nan_indicator_threshold=1.0,
    )

    np.testing.assert_array_equal(fitted.medians_, np.array([3.0, 0.0, 3.0]))
    assert fitted.all_nan_columns_ == ("all_nan",)
    assert fitted.dropped == ("all_nan",)
    assert "all_nan" in fitted.zero_variance_columns_
    assert any("all_nan" in note for note in fitted.notes)
    assert fitted.output_names == feature_names

    expected = np.array(
        [
            [1.0, 0.0, 3.0],
            [3.0, 0.0, 2.0],
            [3.0, 0.0, 4.0],
            [5.0, 0.0, 3.0],
        ],
        dtype=np.float32,
    )
    transformed = fitted.transform(X)
    np.testing.assert_array_equal(transformed, expected)
    assert transformed.dtype == np.float32


def test_imputation_median_of_even_count_averages_middle_values() -> None:
    """The median follows NumPy's even-count convention, frozen at fit."""
    X = np.array([[1.0], [2.0], [3.0], [4.0], [np.nan]], dtype=np.float32)
    fitted = fit_preprocessor(X, ["x"], scale=False, impute=True)

    assert fitted.medians_[0] == 2.5
    row = fitted.transform(np.array([[np.nan]], dtype=np.float32))
    assert row[0, 0] == 2.5


def test_impute_false_passes_nans_through_untouched() -> None:
    """Disabling imputation keeps the raw missing values for tree models."""
    X = np.array([[1.0, np.nan], [np.nan, 4.0]], dtype=np.float32)
    fitted = fit_preprocessor(
        X, ["a", "b"], scale=False, impute=False, nan_indicator_threshold=1.0
    )

    transformed = fitted.transform(X)
    assert np.isnan(transformed[0, 1])
    assert np.isnan(transformed[1, 0])
    assert transformed[0, 0] == 1.0
    assert transformed[1, 1] == 4.0


# ---------------------------------------------------------------------------
# Binary passthrough, zero spread, and independent switches
# ---------------------------------------------------------------------------


def test_binary_columns_pass_through_bitwise_unscaled() -> None:
    """A {0, 1} column is untouched while a continuous column is scaled.

    The names are deliberately misleading -- the binary flag is called
    ``spread`` and the continuous column carries a staleness-indicator name --
    because binary detection must come from the data, not from the labels.
    """
    flag = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    continuous = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    misnamed_continuous = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    X = np.column_stack([flag, continuous, misnamed_continuous])
    feature_names = ["spread", "continuous", "Trade_Stale_Indicator"]

    fitted = fit_preprocessor(
        X, feature_names, scaler="standard", clip_quantiles=None
    )

    assert fitted.binary_columns_ == ("spread",)
    assert fitted.one_hot_columns_ == ()
    assert fitted.scale_mask_.tolist() == [False, True, True]
    transformed = fitted.transform(X)

    assert transformed[:, 0].tobytes() == flag.tobytes()
    hand_computed = np.array(
        [-1.3416408, -0.4472136, 0.4472136, 1.3416408], dtype=np.float32
    )
    np.testing.assert_allclose(transformed[:, 1], hand_computed, atol=1e-6)
    np.testing.assert_allclose(transformed[:, 2], hand_computed, atol=1e-6)


def test_constant_columns_are_dropped_when_scaling_and_recorded() -> None:
    """A constant cannot be scaled and would be collinear with an intercept."""
    constant = np.full(4, 5.0, dtype=np.float32)
    flag = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    varying = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
    X = np.column_stack([constant, flag, varying])

    fitted = fit_preprocessor(X, ["constant", "flag", "varying"])

    assert fitted.constant_columns_ == ("constant",)
    assert fitted.zero_variance_columns_ == ("constant",)  # alias
    assert fitted.binary_columns_ == ("flag",)
    assert fitted.one_hot_columns_ == ()
    assert fitted.keep_mask_.tolist() == [False, True, True]
    assert fitted.scale_mask_.tolist() == [False, False, True]
    assert fitted.output_names == ["flag", "varying"]
    assert any(
        "constant" in note and "dropped" in note for note in fitted.notes
    )

    transformed = fitted.transform(X)
    assert transformed.shape == (4, 2)
    assert transformed[:, 0].tobytes() == flag.tobytes()

    # scale=False is the raw-code/tree mode: the constant column is kept.
    raw = fit_preprocessor(X, ["constant", "flag", "varying"], scale=False)
    assert raw.output_names == ["constant", "flag", "varying"]
    np.testing.assert_array_equal(raw.transform(X)[:, 0], constant)


def test_scale_and_impute_switches_are_independent() -> None:
    """Each step can be disabled on its own."""
    X = np.array([[1.5, np.nan], [3.5, 2.5], [5.5, 3.5]], dtype=np.float32)
    feature_names = ["a", "b"]

    raw = fit_preprocessor(
        X,
        feature_names,
        scale=False,
        impute=False,
        nan_indicator_threshold=1.0,
    )
    raw_output = raw.transform(X)
    assert raw_output.dtype == np.float32
    _assert_bitwise_equal(raw_output, X)

    imputed_only = fit_preprocessor(
        X,
        feature_names,
        scale=False,
        impute=True,
        nan_indicator_threshold=1.0,
    )
    np.testing.assert_array_equal(
        imputed_only.transform(X),
        np.array([[1.5, 3.0], [3.5, 2.5], [5.5, 3.5]], dtype=np.float32),
    )

    scaled_only = fit_preprocessor(
        X,
        feature_names,
        scale=True,
        impute=False,
        scaler="standard",
        clip_quantiles=None,
        nan_indicator_threshold=1.0,
    )
    scaled_output = scaled_only.transform(X)
    expected_a = (
        X[:, 0].astype(np.float64) - scaled_only.means_[0]
    ) / scaled_only.stds_[0]
    np.testing.assert_allclose(scaled_output[:, 0], expected_a, rtol=1e-6)
    expected_b = (2.5 - scaled_only.means_[1]) / scaled_only.stds_[1]
    assert scaled_output[1, 1] == pytest.approx(expected_b, rel=1e-6)
    assert np.isnan(scaled_output[0, 1])  # imputation disabled


# ---------------------------------------------------------------------------
# Missing-value indicators and deduplication
# ---------------------------------------------------------------------------


def _indicator_fixture() -> tuple[np.ndarray, list[str]]:
    """100 rows: ``boundary`` is 1% NaN, ``above`` is 2% NaN, ``clean`` none."""
    base = np.arange(100, dtype=np.float32) + 0.5
    boundary = base.copy()
    boundary[0] = np.nan
    above = base.copy()
    above[:2] = np.nan
    clean = base.copy()
    return np.column_stack([boundary, above, clean]), ["boundary", "above", "clean"]


def test_nan_indicator_threshold_is_strictly_greater_than() -> None:
    """A NaN rate equal to the threshold does not add an indicator."""
    X, feature_names = _indicator_fixture()

    at_boundary = fit_preprocessor(X, feature_names)
    assert at_boundary.indicator_mask_.tolist() == [False, True, False]
    assert at_boundary.output_names == [
        "boundary",
        "above",
        "clean",
        "above_wasnan",
    ]

    at_two_percent = fit_preprocessor(
        X, feature_names, nan_indicator_threshold=0.02
    )
    assert at_two_percent.indicator_mask_.tolist() == [False, False, False]

    below_one_percent = fit_preprocessor(
        X, feature_names, nan_indicator_threshold=0.009
    )
    assert below_one_percent.indicator_mask_.tolist() == [True, True, False]

    zero_threshold = fit_preprocessor(
        X, feature_names, nan_indicator_threshold=0.0
    )
    assert zero_threshold.indicator_mask_.tolist() == [True, True, False]

    one_threshold = fit_preprocessor(
        X, feature_names, nan_indicator_threshold=1.0
    )
    assert one_threshold.indicator_mask_.tolist() == [False, False, False]


def test_nan_indicators_are_computed_per_row_from_the_input() -> None:
    """Indicator columns reflect each transformed row, not batch statistics."""
    X, feature_names = _indicator_fixture()
    fitted = fit_preprocessor(X, feature_names)

    rows = np.array(
        [
            [np.nan, 7.5, 8.5],  # boundary missing, above observed
            [1.5, np.nan, 8.5],  # above missing
            [1.5, 7.5, 8.5],  # nothing missing
        ],
        dtype=np.float32,
    )
    transformed = fitted.transform(rows)

    np.testing.assert_array_equal(
        transformed[:, 3], np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    for row_index in range(rows.shape[0]):
        single = fitted.transform(rows[row_index : row_index + 1])
        _assert_bitwise_equal(single[0], transformed[row_index])


def test_duplicate_missingness_patterns_share_one_indicator() -> None:
    """Features NaN on identical rows get one indicator, named after the first."""
    base = np.arange(100, dtype=np.float32) + 0.5
    a = base.copy()
    b = base.copy()
    c = base.copy()
    d = base.copy()
    a[:10] = np.nan
    b[:10] = np.nan  # identical pattern to a
    c[:5] = np.nan  # different pattern

    X = np.column_stack([a, b, c, d])
    fitted = fit_preprocessor(X, ["a", "b", "c", "d"])

    assert fitted.indicator_mask_.tolist() == [True, True, True, False]
    assert fitted.output_names == ["a", "b", "c", "d", "a_wasnan", "c_wasnan"]
    assert fitted.indicator_patterns_ == {
        "a_wasnan": ("a", "b"),
        "c_wasnan": ("c",),
    }
    assert any(
        "a" in note and "b" in note and "a_wasnan" in note
        for note in fitted.notes
    )

    rows = np.array(
        [
            [np.nan, np.nan, 1.5, 1.5],  # a and b missing
            [np.nan, np.nan, np.nan, 1.5],  # a, b, and c missing
            [1.5, 1.5, 1.5, 1.5],  # nothing missing
            [np.nan, 1.5, 1.5, 1.5],  # only a missing (group still fires)
        ],
        dtype=np.float32,
    )
    indicators = fitted.transform(rows)[:, 4:]
    np.testing.assert_array_equal(
        indicators,
        np.array(
            [
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )


def test_dependent_missingness_indicators_are_rank_pruned() -> None:
    """Distinct 0/1 patterns that are exact combinations are dropped."""
    base = np.arange(100, dtype=np.float32) + 0.5
    first = base.copy()
    first[:5] = np.nan
    full = base.copy()
    full[:10] = np.nan
    middle = base.copy()
    middle[5:10] = np.nan
    # full = first + middle: the vectors are disjoint, so the middle indicator
    # adds no rank to the intercept plus first/full.
    X = np.column_stack([first, full, middle])

    fitted = fit_preprocessor(X, ["first", "full", "middle"])

    assert fitted.indicator_patterns_ == {
        "first_wasnan": ("first",),
        "full_wasnan": ("full",),
    }
    assert fitted.dropped_indicator_patterns_ == {
        "middle_wasnan": ("middle",)
    }
    assert fitted.dropped_indicator_columns_ == ("middle_wasnan",)
    assert fitted.output_names == [
        "first",
        "full",
        "middle",
        "first_wasnan",
        "full_wasnan",
    ]
    assert any(
        "middle_wasnan" in note and "exact linear combination" in note
        for note in fitted.notes
    )
    design = np.column_stack(
        [np.ones(len(X)), fitted.transform(X).astype(np.float64)]
    )
    assert np.linalg.matrix_rank(design) == design.shape[1]


def test_all_nan_column_is_dropped_and_indicator_absorbed_by_intercept() -> None:
    """An all-NaN column is constant; its all-ones indicator is redundant."""
    base = np.arange(100, dtype=np.float32) + 0.5
    dead = np.full(100, np.nan, dtype=np.float32)
    X = np.column_stack([dead, base])

    fitted = fit_preprocessor(
        X, ["dead", "live"], nan_indicator_threshold=0.0
    )

    assert fitted.all_nan_columns_ == ("dead",)
    assert fitted.constant_columns_ == ("dead",)
    assert fitted.output_names == ["live"]
    assert fitted.dropped_indicator_patterns_ == {"dead_wasnan": ("dead",)}
    assert fitted.dropped_indicator_columns_ == ("dead_wasnan",)
    assert any(
        "dead" in note and "entirely NaN" in note and "dropped" in note
        for note in fitted.notes
    )


def test_scaled_design_plus_intercept_is_full_rank() -> None:
    """drop_first dummies and rank-pruned indicators leave no collinearity."""
    rng = np.random.default_rng(13)
    n_rows = 300
    first = rng.normal(size=n_rows).astype(np.float32)
    second = rng.normal(size=n_rows).astype(np.float32)
    third = rng.normal(size=n_rows).astype(np.float32)
    first[:15] = np.nan
    second[:30] = np.nan
    third[15:30] = np.nan  # second = first + third on the missingness vectors
    day_of_week = rng.integers(1, 6, size=n_rows).astype(np.float32)
    X = np.column_stack([first, second, third, day_of_week])

    fitted = fit_preprocessor(
        X, ["first", "second", "third", "day_of_week"]
    )

    assert len(fitted.one_hot_levels_["day_of_week"]) == 5
    assert len(fitted.indicator_patterns_) == 2
    design = np.column_stack(
        [np.ones(n_rows), fitted.transform(X).astype(np.float64)]
    )
    assert np.linalg.matrix_rank(design) == design.shape[1]


def test_indicator_name_collision_is_rejected() -> None:
    """A feature already named ``<name>_wasnan`` cannot collide silently."""
    X = np.array([[np.nan, 1.0], [2.0, 2.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["x", "x_wasnan"], nan_indicator_threshold=0.0)


# ---------------------------------------------------------------------------
# Robust scaling (the default) and the standard option
# ---------------------------------------------------------------------------


def test_robust_is_default_and_uses_training_median_and_iqr() -> None:
    """The default fit centers on the median and scales by the IQR."""
    x = np.arange(1000, dtype=np.float32).reshape(-1, 1)
    fitted = fit_preprocessor(x, ["x"], clip_quantiles=None)

    assert fitted.scaler == "robust"
    assert fitted.centers_[0] == 499.5
    assert fitted.scales_[0] == 499.5
    assert fitted.medians_[0] == 499.5
    # means_/stds_ stay available for introspection but are not applied.
    assert fitted.means_[0] == 499.5
    assert fitted.stds_[0] == pytest.approx(np.std(np.arange(1000.0)))

    transformed = fitted.transform(
        np.array([[0.0], [499.5], [999.0]], dtype=np.float32)
    )
    np.testing.assert_allclose(
        transformed.ravel(), np.array([-1.0, 0.0, 1.0]), atol=1e-6
    )


def test_robust_stats_are_essentially_unaffected_by_a_mean_moving_outlier() -> None:
    """One outlier moves mean/std materially but barely moves median/IQR.

    The clean sample is 0..999; the contaminated one appends 1e9. That single
    row multiplies the mean by ~2000 and the standard deviation by ~1e5, while
    the median and IQR move by one order statistic (~0.1%). Robust scaling is
    therefore stable for every ordinary minute; mean/std scaling is not.
    """
    base = np.arange(1000, dtype=np.float64)
    contaminated = np.concatenate([base, [1e9]])
    clean = fit_preprocessor(
        base.reshape(-1, 1), ["x"], scaler="robust", clip_quantiles=None
    )
    dirty = fit_preprocessor(
        contaminated.reshape(-1, 1), ["x"], scaler="robust", clip_quantiles=None
    )

    assert dirty.means_[0] / clean.means_[0] > 1000.0
    assert dirty.stds_[0] / clean.stds_[0] > 1e4

    assert abs(dirty.centers_[0] - clean.centers_[0]) / clean.centers_[0] < 0.01
    assert abs(dirty.scales_[0] - clean.scales_[0]) / clean.scales_[0] < 0.01

    probe = np.array(
        [[0.0], [250.0], [500.0], [750.0], [999.0]], dtype=np.float32
    )
    np.testing.assert_allclose(
        dirty.transform(probe), clean.transform(probe), rtol=0.01, atol=0.01
    )

    # The same contamination wrecks a mean/std scaler: every ordinary row moves.
    clean_standard = fit_preprocessor(
        base.reshape(-1, 1), ["x"], scaler="standard", clip_quantiles=None
    )
    dirty_standard = fit_preprocessor(
        contaminated.reshape(-1, 1), ["x"], scaler="standard", clip_quantiles=None
    )
    assert (
        abs(dirty_standard.centers_[0] - clean_standard.centers_[0])
        / clean_standard.centers_[0]
        > 1000.0
    )
    assert not np.allclose(
        dirty_standard.transform(probe),
        clean_standard.transform(probe),
        rtol=0.01,
        atol=0.01,
    )


def test_standard_scaler_is_optional_and_uses_mean_and_std() -> None:
    """``scaler="standard"`` keeps the original mean/std behaviour."""
    x = np.array([[1.5], [2.5], [4.5], [7.5]], dtype=np.float32)
    fitted = fit_preprocessor(
        x, ["x"], scaler="standard", clip_quantiles=None
    )

    assert fitted.scaler == "standard"
    assert fitted.centers_[0] == pytest.approx(fitted.means_[0])
    assert fitted.scales_[0] == pytest.approx(fitted.stds_[0])
    np.testing.assert_allclose(
        fitted.transform(x).ravel(),
        (x.ravel() - fitted.means_[0]) / fitted.stds_[0],
        rtol=1e-6,
    )


def test_robust_zero_iqr_sparse_column_scales_with_mean_std_fallback() -> None:
    """A sparse but continuous column must not pass through unscaled."""
    x = np.array([[1.0], [1.0], [1.0], [1.0], [5.0]], dtype=np.float32)
    fitted = fit_preprocessor(x, ["x"], clip_quantiles=None)

    # IQR is zero but the column is not binary: fall back to mean/std.
    assert fitted.scales_[0] == pytest.approx(fitted.stds_[0])
    assert fitted.centers_[0] == pytest.approx(fitted.means_[0])
    assert fitted.scales_[0] > 0.0
    assert fitted.scale_mask_.tolist() == [True]
    assert fitted.clip_mask_.tolist() == [False]
    assert fitted.one_hot_columns_ == ()
    assert fitted.constant_columns_ == ()
    assert any("zero training IQR" in note for note in fitted.notes)
    expected = (5.0 - fitted.means_[0]) / fitted.stds_[0]
    assert fitted.transform(
        np.array([[5.0]], dtype=np.float32)
    )[0, 0] == pytest.approx(expected, rel=1e-6)


def test_sparse_zero_inflated_column_is_scaled_and_true_binary_is_not() -> None:
    """Zero-inflated continuous columns scale; only exact {0, 1} passes through."""
    rng = np.random.default_rng(11)
    n_rows = 500
    sparse = np.where(
        rng.random(n_rows) < 0.92,
        0.0,
        rng.lognormal(mean=0.0, sigma=1.0, size=n_rows),
    ).astype(np.float32)
    flag = rng.integers(0, 2, size=n_rows).astype(np.float32)
    X = np.column_stack([sparse, flag])

    fitted = fit_preprocessor(X, ["abs_gap", "flag"])

    assert fitted.binary_columns_ == ("flag",)
    assert "abs_gap" not in fitted.binary_columns_
    assert fitted.constant_columns_ == ()
    assert fitted.scale_mask_.tolist() == [True, False]
    assert fitted.scales_[0] > 0.0
    assert any("zero training IQR" in note for note in fitted.notes)

    out = fitted.transform(X)
    assert np.isfinite(out).all()
    # The flag is untouched bitwise; the sparse column is centered/scaled.
    assert out[:, 1].tobytes() == flag.tobytes()
    assert not np.array_equal(out[:, 0], sparse)
    assert out[:, 0].std() > 0.5


# ---------------------------------------------------------------------------
# Train-fitted quantile clipping
# ---------------------------------------------------------------------------


def test_clipping_uses_train_quantiles_frozen_at_fit() -> None:
    """Scaled columns clip to the 0.1%/99.9% training bounds, mapped by scaler."""
    x = np.arange(100, dtype=np.float32).reshape(-1, 1)
    fitted = fit_preprocessor(x, ["x"])

    assert fitted.clip_quantiles == (0.001, 0.999)
    raw_low, raw_high = np.nanquantile(
        x.astype(np.float64), (0.001, 0.999), axis=0
    )
    expected_low = (raw_low[0] - fitted.centers_[0]) / fitted.scales_[0]
    expected_high = (raw_high[0] - fitted.centers_[0]) / fitted.scales_[0]
    assert fitted.clip_low_[0] == pytest.approx(expected_low)
    assert fitted.clip_high_[0] == pytest.approx(expected_high)

    transformed = fitted.transform(
        np.array([[1e6], [-1e6]], dtype=np.float32)
    )
    assert transformed[0, 0] == pytest.approx(fitted.clip_high_[0])
    assert transformed[1, 0] == pytest.approx(fitted.clip_low_[0])

    # The bounds are frozen: a fit that also saw the validation rows would move
    # them, which is exactly the leak this test guards against.
    leaky = fit_preprocessor(
        np.vstack([x, np.array([[1e6], [-1e6]], dtype=np.float32)]), ["x"]
    )
    assert leaky.clip_high_[0] > fitted.clip_high_[0]


def test_clip_quantiles_are_configurable_and_can_be_disabled() -> None:
    """The clipping pair is a fit argument; None disables clipping entirely."""
    x = np.arange(100, dtype=np.float32).reshape(-1, 1)

    narrow = fit_preprocessor(x, ["x"], clip_quantiles=(0.05, 0.95))
    assert narrow.clip_low_[0] == pytest.approx(-0.9)
    assert narrow.clip_high_[0] == pytest.approx(0.9)
    assert narrow.transform(
        np.array([[1e6]], dtype=np.float32)
    )[0, 0] == pytest.approx(narrow.clip_high_[0])

    disabled = fit_preprocessor(x, ["x"], clip_quantiles=None)
    assert disabled.clip_quantiles is None
    assert disabled.clip_mask_.tolist() == [False]
    raw = disabled.transform(np.array([[1e6]], dtype=np.float32))[0, 0]
    assert raw == pytest.approx(
        (1e6 - disabled.centers_[0]) / disabled.scales_[0], rel=1e-6
    )
    assert raw > narrow.clip_high_[0]


def test_clipping_never_applies_to_binary_one_hot_or_passthrough() -> None:
    """Only scaled columns carry clip bounds; flags and dummies pass through."""
    flag = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    day_of_week = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    constant = np.full(4, 7.0, dtype=np.float32)
    continuous = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    X = np.column_stack([flag, day_of_week, constant, continuous])

    fitted = fit_preprocessor(
        X, ["flag", "day_of_week", "constant", "continuous"]
    )

    assert fitted.binary_columns_ == ("flag",)
    assert fitted.one_hot_columns_ == ("day_of_week",)
    assert fitted.constant_columns_ == ("constant",)
    assert fitted.clip_mask_.tolist() == [False, False, False, True]
    assert fitted.output_names == [
        "flag",
        "day_of_week_2",
        "day_of_week_3",
        "day_of_week_4",
        "continuous",
    ]

    out = fitted.transform(
        np.array([[2.0, 9.0, 1e6, 1e6]], dtype=np.float32)
    )
    assert out[0, 0] == 2.0  # binary passthrough: no clip, even out of range
    np.testing.assert_array_equal(
        out[0, 1:4], np.zeros(3, dtype=np.float32)
    )  # unseen level 9 -> all-zero dummies
    assert out[0, 4] == pytest.approx(
        fitted.clip_high_[3]
    )  # scaled column is clipped


# ---------------------------------------------------------------------------
# Low-cardinality integer one-hot encoding
# ---------------------------------------------------------------------------


def test_declared_categorical_is_one_hot_encoded_with_drop_first() -> None:
    """A weekday code becomes k-1 dummies instead of a trend."""
    rng = np.random.default_rng(7)
    n_rows = 100
    day_of_week = rng.integers(1, 6, size=n_rows).astype(np.float32)
    continuous = rng.normal(size=n_rows).astype(np.float32)
    X = np.column_stack([continuous, day_of_week])

    fitted = fit_preprocessor(X, ["ret_1m", "day_of_week"])

    assert fitted.one_hot_levels_ == {
        "day_of_week": (1.0, 2.0, 3.0, 4.0, 5.0)
    }
    assert fitted.one_hot_reference_levels_ == {"day_of_week": 1.0}
    assert fitted.one_hot_columns_ == ("day_of_week",)
    assert fitted.scale_mask_.tolist() == [True, False]
    assert fitted.clip_mask_.tolist() == [True, False]
    assert fitted.output_names == [
        "ret_1m",
        "day_of_week_2",
        "day_of_week_3",
        "day_of_week_4",
        "day_of_week_5",
    ]
    assert any(
        "day_of_week" in note and "reference level" in note
        for note in fitted.notes
    )

    rows = np.array(
        [[0.0, 3.0], [0.0, 6.0], [np.nan, np.nan]], dtype=np.float32
    )
    out = fitted.transform(rows)
    np.testing.assert_array_equal(
        out[:, 1:],
        np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],  # unseen level: no dummy fires
                [0.0, 0.0, 0.0, 0.0],  # missing: no level is invented
            ],
            dtype=np.float32,
        ),
    )

    # The reference level is represented by the intercept, so the dummies plus
    # an intercept are full rank (the dummy trap is gone).
    design = np.column_stack(
        [np.ones(n_rows), fitted.transform(X).astype(np.float64)]
    )
    assert np.linalg.matrix_rank(design) == design.shape[1]


def test_drop_first_is_configurable() -> None:
    """``drop_first=False`` keeps all k dummies for models without intercept."""
    day_of_week = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    X = np.column_stack([np.arange(4.0, dtype=np.float32), day_of_week])

    kept = fit_preprocessor(
        X, ["x", "day_of_week"], drop_first=False
    )
    assert kept.output_names == [
        "x",
        "day_of_week_1",
        "day_of_week_2",
        "day_of_week_3",
        "day_of_week_4",
    ]
    assert kept.one_hot_reference_levels_ == {}
    assert kept.one_hot_levels_ == {"day_of_week": (1.0, 2.0, 3.0, 4.0)}


def test_categorical_parameter_controls_encoding_and_is_not_auto_detected() -> None:
    """Only declared names are encoded; integer codes are scaled by default."""
    rng = np.random.default_rng(8)
    codes = rng.integers(0, 8, size=200).astype(np.float32)
    X = np.column_stack([np.linspace(0.0, 1.0, 200), codes])
    feature_names = ["x", "code"]

    # Low cardinality alone is NOT enough: without a declaration the code is a
    # numeric feature, so unseen values in later folds cannot silently vanish.
    default = fit_preprocessor(X, feature_names)
    assert default.one_hot_levels_ == {}
    assert default.scale_mask_.tolist() == [True, True]
    assert default.output_names == feature_names

    encoded = fit_preprocessor(X, feature_names, categorical=["code"])
    assert encoded.one_hot_levels_["code"] == (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
    assert encoded.one_hot_columns_ == ("code",)
    assert encoded.scale_mask_.tolist() == [True, False]
    assert encoded.output_names == ["x"] + [
        f"code_{level}" for level in range(1, 8)
    ]

    none = fit_preprocessor(X, feature_names, categorical=[])
    assert none.one_hot_levels_ == {}

    raw = fit_preprocessor(
        X, feature_names, categorical=["code"], scale=False
    )
    assert raw.one_hot_levels_ == {}
    assert raw.output_names == feature_names

    with pytest.raises(ValueError):
        fit_preprocessor(X, feature_names, categorical=["missing"])


def test_binary_passthrough_is_unchanged_by_categorical_encoding() -> None:
    """A true {0, 1} flag stays a single passthrough column."""
    flag = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    two_level_code = np.array([2.0, 3.0, 2.0, 3.0], dtype=np.float32)
    X = np.column_stack([flag, two_level_code])

    fitted = fit_preprocessor(X, ["flag", "code"], clip_quantiles=None)

    assert fitted.binary_columns_ == ("flag",)
    assert fitted.one_hot_levels_ == {}
    assert fitted.output_names == ["flag", "code"]
    assert fitted.scale_mask_.tolist() == [False, True]

    out = fitted.transform(X)
    assert out[:, 0].tobytes() == flag.tobytes()  # bitwise passthrough
    expected = (
        two_level_code.astype(np.float64) - fitted.centers_[1]
    ) / fitted.scales_[1]
    np.testing.assert_allclose(out[:, 1], expected, rtol=1e-6)


def test_one_hot_output_name_collision_is_rejected() -> None:
    """An encoded ``<name>_<level>`` may not collide with another feature."""
    X = np.column_stack(
        [
            np.array([1.0, 2.0, 1.0, 2.0], dtype=np.float32),
            np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32),
        ]
    )
    with pytest.raises(ValueError):
        fit_preprocessor(
            X, ["code", "code_2"], categorical=["code"], drop_first=False
        )
    # With the default reference drop, code_1 is not emitted, so it is safe.
    fitted = fit_preprocessor(X, ["code", "code_1"], categorical=["code"])
    assert fitted.output_names == ["code_2", "code_1"]


# ---------------------------------------------------------------------------
# Docstring example
# ---------------------------------------------------------------------------


def test_module_docstring_example_executes_verbatim() -> None:
    """The ``The usual call is::`` block runs exactly as written in the doc."""
    doc = preprocessing_module.__doc__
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

    assert "monthly_walk_forward_splits" in source
    assert "pd.DatetimeIndex(meta[\"timestamp\"])" in source

    namespace: dict[str, object] = {}
    # Executing the docstring block verbatim is the point of this test.
    exec(  # noqa: S102
        compile(source, "<preprocessing docstring example>", "exec"),
        namespace,
    )

    X_train = namespace["X_train"]
    X_val = namespace["X_val"]
    pre = namespace["pre"]
    assert X_train.shape == (60, 1)
    assert X_val.shape == (60, 1)
    assert X_train.dtype == np.float32
    assert X_val.dtype == np.float32
    assert pre.n_features == 1
    assert np.isfinite(X_train).all()
    assert np.isfinite(X_val).all()


# ---------------------------------------------------------------------------
# Integration with build_design_matrix
# ---------------------------------------------------------------------------


def test_integration_build_design_matrix_split_fit_transform() -> None:
    """A synthetic panel flows from build_design_matrix through a time split."""
    rng = np.random.default_rng(2024)
    index = pd.date_range(
        "2024-01-08 09:30", periods=60, freq="min", tz="America/New_York"
    )
    frame = pd.DataFrame(
        {
            "asset": "AAA",
            "f_cont": rng.normal(size=60).astype(np.float32),
            "f_binary": rng.integers(0, 2, size=60).astype(np.float32),
            "f_warmup": np.concatenate(
                [np.full(5, np.nan), rng.normal(size=55)]
            ).astype(np.float32),
            "target_h5": rng.normal(size=60).astype(np.float32),
            "target_valid_h5": np.ones(60, dtype=bool),
        },
        index=index,
    )
    feature_cols = ["f_cont", "f_binary", "f_warmup"]
    X, y, meta = build_design_matrix(frame, feature_cols, 5)
    assert X.shape == (60, 3)
    assert X.dtype == np.float32
    assert y.shape == (60,)
    assert len(meta) == 60

    train_rows = (meta["timestamp"] < index[40]).to_numpy()
    val_rows = ~train_rows
    assert train_rows.sum() == 40
    assert val_rows.sum() == 20

    fitted = fit_preprocessor(X[train_rows], feature_cols)
    assert fitted.output_names == [
        "f_cont",
        "f_binary",
        "f_warmup",
        "f_warmup_wasnan",
    ]
    X_train = fitted.transform(X[train_rows])
    X_val = fitted.transform(X[val_rows])

    assert X_train.shape == (40, 4)
    assert X_val.shape == (20, 4)
    assert X_train.dtype == np.float32
    assert X_val.dtype == np.float32
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_val).any()
    # No warmup NaNs in the validation block, so its indicator is all zero.
    np.testing.assert_array_equal(X_val[:, 3], np.zeros(20, dtype=np.float32))
    # The binary column survives bitwise.
    assert X_train[:, 1].tobytes() == X[train_rows][:, 1].tobytes()
    # The frozen mean is the training-row mean, not the full-sample mean.
    assert fitted.means_[0] == pytest.approx(np.nanmean(X[train_rows, 0]))
    full_fit = fit_preprocessor(X, feature_cols)
    assert not np.isclose(fitted.means_[0], full_fit.means_[0], rtol=1e-12)


# ---------------------------------------------------------------------------
# Validation and immutability
# ---------------------------------------------------------------------------


def test_input_validation_and_frozen_state() -> None:
    """Bad inputs raise early and fitted state cannot be mutated."""
    X = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)

    with pytest.raises(ValueError):
        fit_preprocessor(np.empty((0, 2), dtype=np.float32), ["a", "b"])
    with pytest.raises(ValueError):
        fit_preprocessor(np.array([1.0, 2.0], dtype=np.float32), ["a"])
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a"])
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a", "a"])
    with pytest.raises(TypeError):
        fit_preprocessor(X, "ab")
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a", "b"], nan_indicator_threshold=1.5)
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a", "b"], nan_indicator_threshold=-0.1)
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a", "b"], scaler="minmax")
    with pytest.raises(TypeError):
        fit_preprocessor(X, ["a", "b"], scaler=3)
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a", "b"], clip_quantiles=(0.9, 0.1))
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a", "b"], clip_quantiles=(0.1,))
    with pytest.raises(TypeError):
        fit_preprocessor(X, ["a", "b"], clip_quantiles="ab")
    with pytest.raises(TypeError):
        fit_preprocessor(X, ["a", "b"], categorical="a")
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a", "b"], categorical=["a", "a"])
    with pytest.raises(ValueError):
        fit_preprocessor(X, ["a", "b"], categorical=["missing"])
    with pytest.raises(TypeError):
        fit_preprocessor(X, ["a", "b"], categorical=[1])
    with pytest.raises(TypeError):
        fit_preprocessor(X, ["a", "b"], drop_first=1)

    fitted = fit_preprocessor(X, ["a", "b"])
    with pytest.raises(ValueError):
        fitted.transform(np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError):
        fitted.transform(np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(TypeError):
        fitted.transform(
            np.array([[1.0 + 0.0j, 2.0 + 0.0j]], dtype=np.complex128)
        )
    with pytest.raises(dataclasses.FrozenInstanceError):
        fitted.scale = False
    with pytest.raises(ValueError):
        fitted.means_[0] = 0.0


def test_transform_does_not_mutate_its_input() -> None:
    """The input matrix is left exactly as it was passed."""
    X = np.array([[1.0, np.nan], [3.0, 2.0]], dtype=np.float32)
    original = X.copy()
    fitted = fit_preprocessor(X, ["a", "b"])

    fitted.transform(X)

    np.testing.assert_array_equal(X, original)


def test_output_is_float32_for_float64_input() -> None:
    """Everything float32 in, float32 out."""
    X = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float64)
    fitted = fit_preprocessor(X, ["a", "b"])

    assert fitted.means_.dtype == np.float64
    assert fitted.transform(X).dtype == np.float32


def test_preprocessor_attributes_describe_the_state() -> None:
    """The public state is self-describing for downstream model code."""
    X = np.array([[0.0, np.nan], [1.0, 2.0]], dtype=np.float32)
    fitted = fit_preprocessor(X, ["flag", "x"], nan_indicator_threshold=0.6)

    assert isinstance(fitted, Preprocessor)
    assert fitted.n_features == 2
    # x is constant (2.0) in training, so it is dropped rather than scaled.
    assert fitted.n_outputs == 1
    assert fitted.scale is True
    assert fitted.impute is True
    assert fitted.nan_indicator_threshold == 0.6
    assert fitted.binary_columns_ == ("flag",)
    assert fitted.constant_columns_ == ("x",)
    assert fitted.keep_mask_.tolist() == [True, False]
    assert fitted.output_names == ["flag"]
    assert fitted.categorical_columns_ == ()
    assert fitted.drop_first is True
