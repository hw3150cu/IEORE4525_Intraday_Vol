"""Tests for walk-forward validation splits."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from intraday_vol.validation.walk_forward import (
    check_split_integrity,
    leave_one_asset_out,
    loao_time_split_masks,
    monthly_walk_forward_splits,
)


def _monthly_index(
    start: str = "2021-02-01",
    end: str = "2021-08-15 23:00",
    freq: str = "1h",
) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq=freq, tz="UTC")


def _months(index: pd.DatetimeIndex, mask: np.ndarray) -> list[str]:
    times = index[mask]
    if times.tz is not None:
        times = times.tz_localize(None)
    return sorted({str(period) for period in times.to_period("M")})


def test_fold_structure_expands_monthly() -> None:
    index = _monthly_index()
    folds = monthly_walk_forward_splits(index, min_train_months=2)

    assert len(folds) == 5
    assert [fold.fold for fold in folds] == [1, 2, 3, 4, 5]
    assert _months(index, folds[0].train_mask) == ["2021-02", "2021-03"]
    assert _months(index, folds[0].val_mask) == ["2021-04"]
    assert _months(index, folds[-1].val_mask) == ["2021-08"]

    for previous, current in pairwise(folds):
        previous_train = _months(index, previous.train_mask)
        current_train = _months(index, current.train_mask)
        current_val = _months(index, current.val_mask)
        assert len(current_train) == len(previous_train) + 1
        assert current_train[: len(previous_train)] == previous_train
        assert current_train[-1] == _months(index, previous.val_mask)[0]
        assert pd.Period(current_train[-1], "M") + 1 == pd.Period(current_val[0], "M")

    assert check_split_integrity(folds, index) is True


def test_no_overlap_and_forward_order() -> None:
    index = _monthly_index()
    folds = monthly_walk_forward_splits(index, min_train_months=2)

    for fold in folds:
        train_times = index[fold.train_mask]
        val_times = index[fold.val_mask]
        assert len(train_times) > 0
        assert len(val_times) > 0
        assert not np.any(fold.train_mask & fold.val_mask)
        assert not set(train_times).intersection(val_times)
        assert val_times.min() > train_times.max()
        assert fold.train_start == train_times.min()
        assert fold.train_end == train_times.max()
        assert fold.val_start == val_times.min()
        assert fold.val_end == val_times.max()

    assert check_split_integrity(folds, index) is True


def test_embargo_binds_at_month_boundary() -> None:
    early = pd.date_range(
        "2021-02-01", "2021-03-31 21:30", freq="30min", tz="UTC"
    )
    boundary = pd.date_range(
        "2021-03-31 22:00", "2021-04-01 01:00", freq="min", tz="UTC"
    )
    index = early.union(boundary)
    folds = monthly_walk_forward_splits(
        index, min_train_months=2, embargo_minutes=30
    )

    assert len(folds) == 1
    fold = folds[0]
    val_start = index[fold.val_mask].min()
    assert val_start == pd.Timestamp("2021-04-01 00:00", tz="UTC")

    cutoff = val_start - pd.Timedelta(30, unit="m")
    embargo_zone = (index >= cutoff) & (index < val_start)
    assert embargo_zone.sum() == 30
    assert not np.any(fold.train_mask & embargo_zone)
    assert fold.train_end == pd.Timestamp("2021-03-31 23:29", tz="UTC")

    kept = pd.Timestamp("2021-03-31 23:29", tz="UTC")
    assert fold.train_mask[index.get_loc(kept)]
    assert fold.train_mask[index.get_loc(pd.Timestamp("2021-02-01", tz="UTC"))]
    assert check_split_integrity(folds, index) is True


def test_shuffled_index_selects_same_timestamps() -> None:
    index = _monthly_index()
    expected = monthly_walk_forward_splits(index, min_train_months=2)

    permutation = np.random.default_rng(7).permutation(len(index))
    shuffled = index[permutation]
    actual = monthly_walk_forward_splits(shuffled, min_train_months=2)

    assert len(actual) == len(expected)
    for expected_fold, actual_fold in zip(expected, actual):
        assert expected_fold.fold == actual_fold.fold
        assert set(index[expected_fold.train_mask]) == set(
            shuffled[actual_fold.train_mask]
        )
        assert set(index[expected_fold.val_mask]) == set(
            shuffled[actual_fold.val_mask]
        )
        assert expected_fold.val_start == actual_fold.val_start
        assert expected_fold.val_end == actual_fold.val_end

    assert check_split_integrity(actual, shuffled) is True


def test_masks_are_boolean_and_aligned_to_input_order() -> None:
    index = _monthly_index(freq="2h")
    permutation = np.random.default_rng(11).permutation(len(index))
    shuffled = index[permutation]
    folds = monthly_walk_forward_splits(shuffled, min_train_months=2)

    assert len(folds) == 5
    for fold in folds:
        for mask in (fold.train_mask, fold.val_mask):
            assert isinstance(mask, np.ndarray)
            assert mask.dtype == np.bool_
            assert mask.shape == (len(shuffled),)

        train_months = shuffled[fold.train_mask].tz_localize(None).to_period("M")
        val_months = shuffled[fold.val_mask].tz_localize(None).to_period("M")
        assert val_months.nunique() == 1
        assert train_months.nunique() == fold.fold + 1
        assert train_months.max() < val_months.min()
        assert train_months.max() == pd.Period("2021-03", "M") + (fold.fold - 1)


def test_leave_one_asset_out() -> None:
    assets = ["TSLA", "AAPL", "NVDA", "MSFT"]
    splits = leave_one_asset_out(assets)

    assert len(splits) == 4
    test_assets = [test_asset for _, test_asset in splits]
    assert sorted(test_assets) == sorted(assets)
    assert len(set(test_assets)) == 4

    for train_assets, test_asset in splits:
        assert test_asset in assets
        assert test_asset not in train_assets
        assert train_assets == sorted(set(assets) - {test_asset})


def test_check_split_integrity_accepts_valid_and_rejects_broken() -> None:
    index = _monthly_index(freq="2h")
    folds = monthly_walk_forward_splits(index, min_train_months=2)
    assert check_split_integrity(folds, index) is True

    first = folds[0]

    overlap_mask = first.val_mask.copy()
    overlap_mask[np.flatnonzero(first.train_mask)[0]] = True
    with pytest.raises(AssertionError, match="overlap"):
        check_split_integrity([replace(first, val_mask=overlap_mask)], index)

    with pytest.raises(AssertionError, match="empty"):
        check_split_integrity(
            [replace(first, val_mask=np.zeros(len(index), dtype=bool))], index
        )

    with pytest.raises(AssertionError, match="strictly after"):
        check_split_integrity(
            [replace(first, train_mask=first.val_mask, val_mask=first.train_mask)],
            index,
        )

    with pytest.raises(AssertionError, match="length"):
        check_split_integrity(
            [replace(first, train_mask=first.train_mask[:-1])], index
        )


def _pooled_panel() -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Three assets interleaved over seven months of hourly rows."""
    index = pd.date_range("2021-02-01", "2021-08-31 23:00", freq="h", tz="UTC")
    tickers = np.array(["AAA", "BBB", "CCC"])
    return tickers[np.arange(len(index)) % len(tickers)], index


def test_explicit_calendar_validates_requested_months_only() -> None:
    early = pd.date_range("2021-01-04", "2021-07-13 23:00", freq="h", tz="UTC")
    late = pd.date_range("2021-02-01", "2021-08-13 23:00", freq="h", tz="UTC")
    val_months = ["2021-03", "2021-04", "2021-05", "2021-06"]

    for index, first_train, last_train in (
        (
            early,
            ["2021-01", "2021-02"],
            ["2021-01", "2021-02", "2021-03", "2021-04", "2021-05"],
        ),
        (
            late,
            ["2021-02"],
            ["2021-02", "2021-03", "2021-04", "2021-05"],
        ),
    ):
        folds = monthly_walk_forward_splits(index, val_months=val_months)

        assert [fold.fold for fold in folds] == [1, 2, 3, 4]
        assert [_months(index, fold.val_mask) for fold in folds] == [
            [month] for month in val_months
        ]
        assert _months(index, folds[0].train_mask) == first_train
        assert _months(index, folds[-1].train_mask) == last_train
        assert check_split_integrity(folds, index) is True

    # The derived calendar, by contrast, validates on whatever month is last.
    pooled = pd.date_range("2021-01-04", "2021-08-13 23:00", freq="h", tz="UTC")
    derived = monthly_walk_forward_splits(pooled, min_train_months=2)
    assert _months(pooled, derived[-1].val_mask) == ["2021-08"]


def test_explicit_test_month_rows_never_used() -> None:
    index = pd.date_range("2021-02-01", "2021-08-31 23:00", freq="h", tz="UTC")
    folds = monthly_walk_forward_splits(
        index, val_months=["2021-05", "2021-06"], test_month="2021-07"
    )

    assert [_months(index, fold.val_mask) for fold in folds] == [
        ["2021-05"],
        ["2021-06"],
    ]
    test_start = pd.Timestamp("2021-07-01", tz="UTC")
    for fold in folds:
        for mask in (fold.train_mask, fold.val_mask):
            assert not np.any(index[mask] >= test_start)
    assert folds[-1].train_end < test_start
    assert check_split_integrity(folds, index) is True


def test_derived_mode_test_month_truncates_calendar() -> None:
    index = _monthly_index()
    folds = monthly_walk_forward_splits(
        index, min_train_months=2, test_month="2021-07"
    )

    assert [_months(index, fold.val_mask) for fold in folds] == [
        ["2021-04"],
        ["2021-05"],
        ["2021-06"],
    ]
    for fold in folds:
        for mask in (fold.train_mask, fold.val_mask):
            assert _months(index, mask) and max(_months(index, mask)) < "2021-07"
    assert check_split_integrity(folds, index) is True


def test_explicit_calendar_handles_unsorted_index() -> None:
    index = pd.date_range("2021-02-01", "2021-06-30 23:00", freq="h", tz="UTC")
    permutation = np.random.default_rng(3).permutation(len(index))
    shuffled = index[permutation]

    folds = monthly_walk_forward_splits(shuffled, val_months=["2021-04", "2021-05"])

    assert [_months(shuffled, fold.val_mask) for fold in folds] == [
        ["2021-04"],
        ["2021-05"],
    ]
    assert check_split_integrity(folds, shuffled) is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"val_months": []},
        {"val_months": ["2021-3"]},
        {"val_months": ["2021-03", "2021-03"]},
        {"val_months": ["2021-04", "2021-03"]},
        {"val_months": ["2021-03"], "test_month": "2021-03"},
        {"val_months": ["2021-03"], "test_month": "2021-02"},
        {"val_months": ["2021-03"], "test_month": "March-2021"},
        {"test_month": "2021-13"},
    ],
)
def test_explicit_calendar_rejects_invalid_input(kwargs: dict) -> None:
    index = _monthly_index()
    with pytest.raises(ValueError):
        monthly_walk_forward_splits(index, **kwargs)


def test_explicit_calendar_omits_uncovered_months_without_shifting() -> None:
    index = pd.date_range("2021-02-01", "2021-03-31 23:00", freq="h", tz="UTC")
    folds = monthly_walk_forward_splits(
        index, val_months=["2021-01", "2021-03", "2021-04", "2021-05"]
    )

    # January has no rows and April/May have no training rows before them, so
    # they are omitted; March keeps fold number 2, its position in val_months.
    assert [(fold.fold, _months(index, fold.val_mask)) for fold in folds] == [
        (2, ["2021-03"])
    ]
    assert _months(index, folds[0].train_mask) == ["2021-02"]


def test_explicit_calendar_keeps_fold_numbers_for_staggered_assets() -> None:
    early = pd.date_range("2021-01-04", "2021-07-13 23:00", freq="h", tz="UTC")
    late = pd.date_range("2021-02-01", "2021-08-13 23:00", freq="h", tz="UTC")
    coin = pd.date_range("2021-04-14", "2021-08-13 23:00", freq="h", tz="UTC")
    val_months = ["2021-03", "2021-04", "2021-05", "2021-06"]

    for index, expected in (
        (
            early,
            [(1, "2021-03"), (2, "2021-04"), (3, "2021-05"), (4, "2021-06")],
        ),
        (
            late,
            [(1, "2021-03"), (2, "2021-04"), (3, "2021-05"), (4, "2021-06")],
        ),
        (coin, [(3, "2021-05"), (4, "2021-06")]),
    ):
        folds = monthly_walk_forward_splits(index, val_months=val_months)
        assert [
            (fold.fold, _months(index, fold.val_mask)[0]) for fold in folds
        ] == expected
        assert check_split_integrity(folds, index) is True

    # COIN's first estimable fold is still May (fold 3), trained on April.
    coin_folds = monthly_walk_forward_splits(coin, val_months=val_months)
    assert _months(coin, coin_folds[0].train_mask) == ["2021-04"]


def test_explicit_calendar_boundaries_do_not_shift_with_gaps() -> None:
    index = pd.date_range("2021-02-01", "2021-06-30 23:00", freq="h", tz="UTC")
    month = index.tz_localize(None).to_period("M")
    no_april = index[month != pd.Period("2021-04", "M")]

    folds = monthly_walk_forward_splits(no_april, val_months=["2021-03", "2021-05"])

    assert [_months(no_april, fold.val_mask) for fold in folds] == [
        ["2021-03"],
        ["2021-05"],
    ]
    assert _months(no_april, folds[1].train_mask) == ["2021-02", "2021-03"]


def test_loao_time_split_masks_cross_time_and_asset() -> None:
    assets, index = _pooled_panel()
    splits = loao_time_split_masks(
        assets,
        index,
        ["2021-02", "2021-03", "2021-04"],
        ["2021-07", "2021-08"],
    )

    assert [split.test_asset for split in splits] == ["AAA", "BBB", "CCC"]
    for split in splits:
        train_times = index[split.train_mask]
        test_times = index[split.test_mask]

        assert isinstance(split.train_mask, np.ndarray)
        assert split.train_mask.dtype == np.bool_
        assert split.test_mask.dtype == np.bool_
        assert split.train_mask.shape == (len(index),)
        assert split.test_mask.shape == (len(index),)
        assert set(assets[split.train_mask]) == {"AAA", "BBB", "CCC"} - {
            split.test_asset
        }
        assert set(assets[split.test_mask]) == {split.test_asset}
        assert _months(index, split.train_mask) == ["2021-02", "2021-03", "2021-04"]
        assert _months(index, split.test_mask) == ["2021-07", "2021-08"]
        assert not np.intersect1d(train_times.asi8, test_times.asi8).size
        assert train_times.max() < test_times.min()
        assert not np.any(split.train_mask & split.test_mask)


@pytest.mark.parametrize(
    "train_months, test_months",
    [
        (["2021-05"], ["2021-05"]),
        (["2021-04", "2021-05"], ["2021-05", "2021-06"]),
        (["2021-06"], ["2021-05"]),
    ],
)
def test_loao_time_split_rejects_overlapping_periods(
    train_months: list[str], test_months: list[str]
) -> None:
    assets, index = _pooled_panel()
    with pytest.raises(ValueError, match="overlap|strictly after"):
        loao_time_split_masks(assets, index, train_months, test_months)


def test_loao_time_split_validates_alignment() -> None:
    assets, index = _pooled_panel()
    with pytest.raises(ValueError, match="length"):
        loao_time_split_masks(assets[:-1], index, ["2021-02"], ["2021-07"])
