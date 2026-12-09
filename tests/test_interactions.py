"""Tests for the canonical interaction layer and its design-matrix hook."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday_vol.modeling.interactions import (
    DEFAULT_INTERACTION_SPEC,
    Indicator,
    Interaction,
    InteractionState,
    Term,
    add_interactions,
    fit_interactions,
)
from intraday_vol.modeling.support import build_design_matrix


def _fixture() -> pd.DataFrame:
    """Five rows whose interaction values can be checked by hand."""
    index = pd.date_range(
        "2024-01-08 09:30", periods=5, freq="min", tz="America/New_York"
    )
    return pd.DataFrame(
        {
            "asset": ["A"] * 5,
            "rv_15m": [1.0, 2.0, 3.0, 4.0, 5.0],
            "minutes_since_open": pd.array([0, 15, 30, 60, 120], dtype="Int64"),
            "overnight_gap_ret": [0.01, -0.02, -0.03, 0.04, -0.05],
            "xasset_logrv_mean": [-4.0, -3.0, -2.0, -1.0, 0.0],
            "volume_tod_ratio": [0.5, 1.0, 1.5, 2.0, 2.5],
            "spread_zscore_15m": [0.0, 1.0, -1.0, 2.0, -2.0],
        },
        index=index,
    )


def _model_frame() -> pd.DataFrame:
    """The fixture plus a target and a validity flag for design-matrix tests."""
    frame = _fixture()
    frame["target_h5"] = [0.1, 0.2, 0.3, 0.4, 0.5]
    frame["target_valid_h5"] = [True, True, False, True, True]
    return frame


def _centered_spec() -> tuple[Interaction, ...]:
    """A minimal centered spec used by the train-only fitting tests."""
    return (
        Interaction(
            name="rv15m_x_xasset_logrv",
            operation="product",
            terms=(Term("rv_15m"), Term("xasset_logrv_mean")),
            centered=True,
        ),
    )


def test_default_spec_is_exactly_the_four_canonical_terms() -> None:
    """The shipped layer is the curated four, in the documented order."""
    assert [item.name for item in DEFAULT_INTERACTION_SPEC] == [
        "rv15m_x_sessionprog",
        "abs_overnight_gap_x_first30",
        "rv15m_x_xasset_logrv",
        "volume_tod_ratio_x_spread_z",
    ]
    assert [item.operation for item in DEFAULT_INTERACTION_SPEC] == [
        "product",
        "product_indicator",
        "product",
        "product",
    ]
    assert [item.centered for item in DEFAULT_INTERACTION_SPEC] == [
        False,
        False,
        True,
        False,
    ]
    # The overnight term uses the magnitude of the gap, not its sign.
    assert DEFAULT_INTERACTION_SPEC[1].terms[0].absolute is True


def test_add_interactions_hand_computed_values_and_copy_semantics() -> None:
    """Every default term matches a hand-computed value on the fixture."""
    frame = _fixture()
    original = frame.copy(deep=True)
    state = fit_interactions(frame)
    augmented, names = add_interactions(frame, state=state)

    assert state.train_rows == len(frame)
    assert dict(state.centers) == {"rv_15m": 3.0, "xasset_logrv_mean": -2.0}
    assert names == [item.name for item in DEFAULT_INTERACTION_SPEC]
    assert list(augmented.columns) == list(frame.columns) + names
    assert augmented.index.equals(frame.index)
    # The input is untouched, and the original columns survive verbatim.
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(augmented[frame.columns], frame)

    # rv_15m * minutes_since_open / 390.
    np.testing.assert_allclose(
        augmented["rv15m_x_sessionprog"],
        [0.0, 30.0 / 390.0, 90.0 / 390.0, 240.0 / 390.0, 600.0 / 390.0],
    )
    # |overnight gap| only inside the strict first-30-minute window.
    np.testing.assert_allclose(
        augmented["abs_overnight_gap_x_first30"], [0.01, 0.02, 0.0, 0.0, 0.0]
    )
    # (rv_15m - 3) * (xasset_logrv_mean - (-2)) with training means 3 and -2.
    np.testing.assert_allclose(
        augmented["rv15m_x_xasset_logrv"], [4.0, 1.0, 0.0, 1.0, 4.0]
    )
    # volume_tod_ratio * spread_zscore_15m.
    np.testing.assert_allclose(
        augmented["volume_tod_ratio_x_spread_z"], [0.0, 1.0, -1.5, 4.0, -5.0]
    )
    for name in names:
        assert augmented[name].dtype == np.float64


def test_centered_term_requires_fitted_state() -> None:
    """Stateless use refuses the centered entry instead of leaking."""
    with pytest.raises(ValueError, match="fit_interactions") as excinfo:
        add_interactions(_fixture())

    message = str(excinfo.value)
    assert "rv15m_x_xasset_logrv" in message
    assert "train" in message


def test_fit_interactions_centers_only_on_train_rows() -> None:
    """Centers come from the training frame, not from the transformed frame."""
    train = pd.DataFrame(
        {"rv_15m": [1.0, 2.0, 3.0], "xasset_logrv_mean": [-4.0, -3.0, -2.0]}
    )
    state = fit_interactions(train, spec=_centered_spec())

    assert state.train_rows == 3
    assert dict(state.centers) == {"rv_15m": 2.0, "xasset_logrv_mean": -3.0}

    validation = pd.DataFrame(
        {"rv_15m": [100.0, 200.0], "xasset_logrv_mean": [10.0, 20.0]}
    )
    augmented, _ = add_interactions(validation, spec=_centered_spec(), state=state)
    np.testing.assert_allclose(
        augmented["rv15m_x_xasset_logrv"],
        [(100.0 - 2.0) * (10.0 + 3.0), (200.0 - 2.0) * (20.0 + 3.0)],
    )

    # Fitting on the validation frame would give different centers; the state
    # above must keep the training values.
    refit = fit_interactions(validation, spec=_centered_spec())
    assert dict(refit.centers) == {"rv_15m": 150.0, "xasset_logrv_mean": 15.0}


def test_fit_interactions_ignores_missing_rows_when_centering() -> None:
    """Each center is the mean over that column's non-missing training rows."""
    train = pd.DataFrame(
        {
            "rv_15m": [1.0, np.nan, 3.0],
            "xasset_logrv_mean": [-4.0, np.nan, -2.0],
        }
    )
    state = fit_interactions(train, spec=_centered_spec())

    assert dict(state.centers) == {"rv_15m": 2.0, "xasset_logrv_mean": -3.0}


def test_fit_interactions_all_missing_center_raises() -> None:
    """A centered column with no training values cannot be fitted."""
    train = pd.DataFrame({"rv_15m": [np.nan, np.nan], "xasset_logrv_mean": [1.0, 2.0]})
    with pytest.raises(ValueError, match="rv_15m"):
        fit_interactions(train, spec=_centered_spec())


def test_state_missing_center_raises() -> None:
    """A state fitted for another spec is rejected, not silently reused."""
    state = InteractionState(centers={"rv_15m": 3.0})
    with pytest.raises(ValueError, match="xasset_logrv_mean"):
        add_interactions(_fixture(), state=state)


def test_state_is_read_only() -> None:
    """The frozen state cannot be edited in place."""
    state = fit_interactions(_fixture())
    with pytest.raises(TypeError):
        state.centers["rv_15m"] = 0.0  # type: ignore[index]


def test_state_rejects_non_finite_centers() -> None:
    """Centers must be finite and the training row count non-negative."""
    with pytest.raises(ValueError):
        InteractionState(centers={"rv_15m": np.nan})
    with pytest.raises(ValueError):
        InteractionState(centers={}, train_rows=-1)


def test_nan_propagation_for_plain_products() -> None:
    """A missing input makes every product that reads it NaN."""
    frame = _fixture()
    state = fit_interactions(frame)
    frame.loc[frame.index[0], "rv_15m"] = np.nan
    frame.loc[frame.index[1], "xasset_logrv_mean"] = np.nan
    frame.loc[frame.index[2], "volume_tod_ratio"] = np.nan
    frame.loc[frame.index[3], "spread_zscore_15m"] = np.nan
    augmented, _ = add_interactions(frame, state=state)

    assert np.isnan(augmented.loc[frame.index[0], "rv15m_x_sessionprog"])
    assert np.isnan(augmented.loc[frame.index[0], "rv15m_x_xasset_logrv"])
    assert np.isnan(augmented.loc[frame.index[1], "rv15m_x_xasset_logrv"])
    assert np.isnan(augmented.loc[frame.index[2], "volume_tod_ratio_x_spread_z"])
    assert np.isnan(augmented.loc[frame.index[3], "volume_tod_ratio_x_spread_z"])
    # Rows that do not read the missing cell keep their exact values.
    assert augmented.loc[frame.index[4], "rv15m_x_xasset_logrv"] == 4.0
    assert augmented.loc[frame.index[4], "volume_tod_ratio_x_spread_z"] == -5.0


def test_abs_gap_and_indicator_nan_semantics() -> None:
    """Gated terms: |gap|, NaN x 1 = NaN, NaN x 0 = 0, unknown window = NaN."""
    frame = _fixture()
    state = fit_interactions(frame)
    frame.loc[frame.index[0], "overnight_gap_ret"] = np.nan  # active window
    frame.loc[frame.index[3], "overnight_gap_ret"] = np.nan  # inactive window
    frame.loc[frame.index[1], "minutes_since_open"] = pd.NA  # window unknown
    augmented, _ = add_interactions(frame, state=state)

    values = augmented["abs_overnight_gap_x_first30"]
    assert np.isnan(values.loc[frame.index[0]])
    assert values.loc[frame.index[3]] == 0.0
    assert np.isnan(values.loc[frame.index[1]])
    # minutes_since_open == 30 is outside the strict first-30 window.
    assert values.loc[frame.index[2]] == 0.0
    # A missing clock also poisons the session-progress product.
    assert np.isnan(augmented.loc[frame.index[1], "rv15m_x_sessionprog"])


def test_centered_transform_is_row_independent() -> None:
    """Changing later rows cannot change an earlier row's centered term."""
    frame = _fixture()
    state = fit_interactions(frame)
    augmented, _ = add_interactions(frame, state=state)

    changed = frame.copy()
    last = changed.index[-1]
    changed.loc[last, "rv_15m"] = 999.0
    changed.loc[last, "minutes_since_open"] = 390
    changed.loc[last, "overnight_gap_ret"] = 9.0
    changed.loc[last, "xasset_logrv_mean"] = 9.0
    changed.loc[last, "volume_tod_ratio"] = 9.0
    changed.loc[last, "spread_zscore_15m"] = 9.0
    rechanged, _ = add_interactions(changed, state=state)

    pd.testing.assert_frame_equal(augmented.iloc[:-1], rechanged.iloc[:-1])


def test_custom_spec_extends_the_layer_in_order() -> None:
    """A teammate can append a term without editing the default tuple."""
    spec = (
        *DEFAULT_INTERACTION_SPEC,
        Interaction(
            name="rv15m_squared",
            operation="product",
            terms=(Term("rv_15m"), Term("rv_15m")),
        ),
    )
    state = fit_interactions(_fixture(), spec=spec)
    augmented, names = add_interactions(_fixture(), spec=spec, state=state)

    assert names == [item.name for item in spec]
    assert list(augmented.columns)[-5:] == names
    np.testing.assert_allclose(augmented["rv15m_squared"], [1.0, 4.0, 9.0, 16.0, 25.0])


def test_missing_inputs_name_every_disabled_interaction() -> None:
    """The error says which columns are missing and what that turns off."""
    frame = _fixture().drop(columns=["minutes_since_open", "xasset_logrv_mean"])
    with pytest.raises(KeyError) as excinfo:
        add_interactions(frame)

    message = str(excinfo.value)
    assert "minutes_since_open" in message
    assert "xasset_logrv_mean" in message
    assert "rv15m_x_sessionprog" in message
    assert "abs_overnight_gap_x_first30" in message
    assert "rv15m_x_xasset_logrv" in message
    assert "volume_tod_ratio_x_spread_z" not in message
    assert "raw panels" in message
    assert "feature dataset" in message


def test_missing_input_lists_only_the_affected_interactions() -> None:
    """A missing column does not implicate interactions that never read it."""
    frame = _fixture().drop(columns=["xasset_logrv_mean"])
    with pytest.raises(KeyError) as excinfo:
        add_interactions(frame)

    message = str(excinfo.value)
    assert "xasset_logrv_mean" in message
    assert "rv15m_x_xasset_logrv" in message
    assert "rv15m_x_sessionprog" not in message
    assert "abs_overnight_gap_x_first30" not in message
    assert "volume_tod_ratio_x_spread_z" not in message


def test_fit_interactions_missing_inputs_name_disabled_interactions() -> None:
    """Fitting reports the same disabled-interaction detail as transforming."""
    with pytest.raises(KeyError, match="rv15m_x_xasset_logrv"):
        fit_interactions(_fixture().drop(columns=["xasset_logrv_mean"]))


def test_custom_spec_missing_column_names_the_custom_interaction() -> None:
    """Error quality holds for user-extended specs, not just the default."""
    spec = (
        Interaction(
            name="my_interaction",
            operation="product",
            terms=(Term("left_col"), Term("right_col")),
        ),
    )
    with pytest.raises(KeyError) as excinfo:
        add_interactions(pd.DataFrame({"left_col": [1.0]}), spec=spec)

    message = str(excinfo.value)
    assert "right_col" in message
    assert "my_interaction" in message


def test_invalid_spec_entries_raise_immediately() -> None:
    """Malformed declarations fail at construction or first use."""
    with pytest.raises(ValueError):
        Interaction(name="x", operation="product", terms=(Term("a"),))
    with pytest.raises(ValueError):
        Interaction(name="x", operation="sum", terms=(Term("a"), Term("b")))
    with pytest.raises(ValueError):
        Interaction(
            name="x",
            operation="product",
            terms=(Term("a"), Term("b")),
            indicator=Indicator("c", 1.0),
        )
    with pytest.raises(ValueError):
        Interaction(name="x", operation="product_indicator", terms=(Term("a"),))
    with pytest.raises(TypeError):
        Interaction(
            name="x",
            operation="product",
            terms=(Term("a"), Term("b")),
            centered="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        Term("a", absolute="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        add_interactions(_fixture(), spec=[("not", "an", "interaction")])
    with pytest.raises(TypeError):
        add_interactions(_fixture(), spec=DEFAULT_INTERACTION_SPEC[0])
    with pytest.raises(TypeError):
        add_interactions("not a frame")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fit_interactions("not a frame")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        add_interactions(_fixture(), state={})  # type: ignore[arg-type]


def test_duplicate_output_names_are_rejected() -> None:
    """Two spec entries may not write the same output column."""
    spec = (DEFAULT_INTERACTION_SPEC[0], DEFAULT_INTERACTION_SPEC[0])
    with pytest.raises(ValueError, match="duplicate"):
        add_interactions(_fixture(), spec=spec)


def test_centered_spec_cannot_mix_signed_and_absolute_terms_on_one_column() -> None:
    """Centers are keyed by column, so the two means cannot coexist."""
    spec = (
        Interaction(
            name="signed",
            operation="product",
            terms=(Term("rv_15m"), Term("xasset_logrv_mean")),
            centered=True,
        ),
        Interaction(
            name="absolute",
            operation="product",
            terms=(Term("rv_15m", absolute=True), Term("xasset_logrv_mean")),
            centered=True,
        ),
    )
    with pytest.raises(ValueError, match="rv_15m"):
        fit_interactions(_fixture(), spec=spec)


def test_non_numeric_input_column_raises() -> None:
    """A text column is reported by name instead of failing deep in pandas."""
    state = fit_interactions(_fixture())
    frame = _fixture()
    frame["rv_15m"] = "not a number"
    with pytest.raises(TypeError, match="rv_15m"):
        add_interactions(frame, state=state)


def test_empty_frame_still_gets_the_interaction_columns() -> None:
    """Zero-row frames (e.g. an empty fold) keep the schema stable."""
    state = fit_interactions(_fixture())
    frame = _fixture().iloc[:0]
    augmented, names = add_interactions(frame, state=state)

    assert len(augmented) == 0
    assert list(augmented.columns) == list(frame.columns) + names


def test_build_design_matrix_interactions_off_by_default() -> None:
    """The new keyword is backward compatible."""
    frame = _model_frame()
    X, y, meta = build_design_matrix(frame, ["rv_15m"], 5)

    assert X.shape == (4, 1)
    assert y.shape == (4,)
    assert len(meta) == 4


def test_build_design_matrix_ignores_state_when_interactions_off() -> None:
    """An unused state does not change the non-interaction path."""
    frame = _model_frame()
    state = fit_interactions(frame)
    X, _, _ = build_design_matrix(frame, ["rv_15m"], 5, interaction_state=state)

    assert X.shape == (4, 1)


def test_build_design_matrix_interactions_require_state() -> None:
    """The design-matrix switch refuses centered terms without train centers."""
    with pytest.raises(ValueError, match="fit_interactions"):
        build_design_matrix(_model_frame(), ["rv_15m"], 5, interactions=True)


def test_build_design_matrix_interactions_column_order_and_meta_alignment() -> None:
    """interactions=True appends in spec order and keeps rows aligned."""
    frame = _model_frame()
    keep = frame["target_valid_h5"]
    state = fit_interactions(frame.loc[keep])
    X, y, meta = build_design_matrix(
        frame,
        ["rv_15m", "minutes_since_open"],
        5,
        interactions=True,
        interaction_state=state,
    )
    augmented, interaction_names = add_interactions(frame, state=state)
    expected_columns = ["rv_15m", "minutes_since_open", *interaction_names]

    assert state.train_rows == int(keep.sum())
    assert X.shape == (4, len(expected_columns))
    np.testing.assert_allclose(
        X,
        augmented.loc[keep, expected_columns].to_numpy(dtype=np.float32),
    )
    np.testing.assert_allclose(
        y, frame.loc[keep, "target_h5"].to_numpy(dtype=np.float32)
    )
    assert meta["timestamp"].tolist() == frame.index[keep].tolist()
    assert meta["asset"].tolist() == ["A"] * 4
    # The caller's frame is not mutated by the interaction switch.
    assert "rv15m_x_sessionprog" not in frame.columns


def test_build_design_matrix_does_not_duplicate_manual_interaction_columns() -> None:
    """A manually listed interaction stays put; the rest are appended."""
    frame = _model_frame()
    state = fit_interactions(frame)
    manual = ["rv_15m", "rv15m_x_sessionprog"]
    X, _, _ = build_design_matrix(
        frame,
        manual,
        5,
        interactions=True,
        interaction_state=state,
    )
    expected_columns = [
        "rv_15m",
        "rv15m_x_sessionprog",
        "abs_overnight_gap_x_first30",
        "rv15m_x_xasset_logrv",
        "volume_tod_ratio_x_spread_z",
    ]
    augmented, _ = add_interactions(frame, state=state)
    keep = frame["target_valid_h5"]

    assert X.shape == (4, len(expected_columns))
    np.testing.assert_allclose(
        X,
        augmented.loc[keep, expected_columns].to_numpy(dtype=np.float32),
    )


def test_build_design_matrix_interactions_missing_inputs_raise_helpfully() -> None:
    """The design-matrix hook forwards the descriptive missing-column error."""
    frame = _model_frame().drop(columns=["spread_zscore_15m"])
    with pytest.raises(KeyError) as excinfo:
        build_design_matrix(frame, ["rv_15m"], 5, interactions=True)

    message = str(excinfo.value)
    assert "spread_zscore_15m" in message
    assert "volume_tod_ratio_x_spread_z" in message
