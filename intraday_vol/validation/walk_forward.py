"""Walk-forward validation splits for intraday volatility forecasting.

Random row splitting leaks future information into training because adjacent
minutes are strongly correlated and each target looks H minutes ahead. This
module builds expanding-window calendar-month splits with an embargo gap,
leave-one-asset-out splits crossed with the time split for the pooled
cross-asset experiment, and a consistency check for split objects.

Fold boundaries are best passed explicitly with ``val_months`` and
``test_month``. Deriving them from the rows present in ``index`` is only a
convenience fallback: the assets in the cleaned panel start and end on
different dates, so the derived calendar is not comparable across assets or
between per-asset and pooled runs.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

_MONTH_PATTERN = re.compile(r"\A\d{4}-(?:0[1-9]|1[0-2])\Z")


@dataclass(frozen=True)
class Fold:
    """One expanding-window train/validation split.

    ``train_mask`` and ``val_mask`` are boolean arrays aligned to the order of
    the index passed to :func:`monthly_walk_forward_splits`, not to
    chronological order. ``train_start``/``train_end`` and
    ``val_start``/``val_end`` are the first and last timestamps selected by the
    corresponding mask.
    """

    train_mask: np.ndarray
    val_mask: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    fold: int


@dataclass(frozen=True)
class LeaveOneAssetOutSplit:
    """One leave-one-asset-out split crossed with a time split.

    ``train_mask`` and ``test_mask`` are boolean arrays aligned to the order of
    the per-row ``assets`` array passed to :func:`loao_time_split_masks`.
    Training rows are the other assets in the training months; test rows are
    ``test_asset`` in the validation/test months. The two masks never share a
    timestamp.
    """

    test_asset: str
    train_mask: np.ndarray
    test_mask: np.ndarray


def _parse_month(value: str, name: str) -> pd.Period:
    """Parse one ``YYYY-MM`` string, rejecting anything else."""
    if not isinstance(value, str) or _MONTH_PATTERN.match(value) is None:
        raise ValueError(f"{name} must be a 'YYYY-MM' string, got {value!r}")
    return pd.Period(value, freq="M")


def _parse_months(months: Sequence[str], name: str) -> list[pd.Period]:
    """Parse and validate a non-empty, strictly increasing month list."""
    if isinstance(months, str) or not isinstance(months, (Sequence, np.ndarray)):
        raise TypeError(f"{name} must be a sequence of 'YYYY-MM' strings")
    parsed = [_parse_month(month, name) for month in months]
    if not parsed:
        raise ValueError(f"{name} must not be empty")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name} must not contain duplicate months")
    if any(later <= earlier for earlier, later in pairwise(parsed)):
        raise ValueError(f"{name} must be strictly increasing")
    return parsed


def monthly_walk_forward_splits(
    index: pd.DatetimeIndex,
    min_train_months: int = 2,
    embargo_minutes: float = 30,
    val_months: Sequence[str] | None = None,
    test_month: str | None = None,
) -> list[Fold]:
    """Build expanding-window monthly walk-forward splits with an embargo.

    There are two modes.

    **Explicit calendar (recommended).** When ``val_months`` is given, the
    fold calendar is exactly those validation months, in the given order: for
    each ``"YYYY-MM"`` in ``val_months`` the training mask is every row
    strictly before that month (expanding) and the validation mask is every
    row inside that month. Fold boundaries therefore do not depend on which
    rows a particular asset happens to have: a requested month with no rows in
    ``index``, or with no rows before it to train on, is omitted instead of
    being shifted to the next month that happens to have data, and its
    calendar position is kept in ``Fold.fold`` (fold ``k`` always means
    ``val_months[k - 1]``). That keeps fold ``k`` matched across assets with
    staggered start and end dates. ``min_train_months`` is ignored in this
    mode. When ``test_month`` is also given, no row in or after that month is
    ever placed in a training or validation mask, so the final test month
    cannot leak into tuning; ``test_month`` must be strictly after the last
    validation month.

    **Derived calendar (fallback).** When ``val_months`` is omitted, fold 1
    trains on the first ``min_train_months`` calendar months present in
    ``index`` and validates on the following month; each later fold adds one
    training month. ``test_month``, if given, only truncates the derived
    calendar and excludes its rows. This mode is kept for backward
    compatibility, but it is a trap on the real panel: assets start and end
    on different dates (2021-01-04 versus 2021-02-01, COIN from 2021-04-14,
    July versus August endings), so a pooled run validates its last fold on a
    partial month with only some assets, and per-asset calls give "fold k" a
    different meaning for every asset. Pass ``val_months``/``test_month``
    whenever folds are compared across assets or across per-asset versus
    pooled runs.

    In both modes training rows whose timestamp is within
    ``embargo_minutes`` before the first validation timestamp are dropped,
    because the target at time ``t`` uses the H minutes after ``t`` and those
    rows would leak across the boundary.

    Args:
        index: Timezone-aware ``DatetimeIndex`` of observations; it does not
            need to be sorted.
        min_train_months: Number of calendar months in the first training
            window in derived mode; ignored when ``val_months`` is given.
        embargo_minutes: Width of the gap before each validation window, in
            minutes.
        val_months: Optional explicit validation months as ``"YYYY-MM"``
            strings, strictly increasing.
        test_month: Optional final test month as ``"YYYY-MM"``. Rows in or
            after it are hard-excluded from every fold. Must be strictly
            after the last validation month in explicit mode.

    Returns:
        One :class:`Fold` per estimable validation month, in chronological
        order. In explicit mode ``Fold.fold`` is the 1-based position in
        ``val_months``, so months omitted for lack of coverage leave gaps in
        the numbering rather than shifting later folds.

    Raises:
        TypeError: If ``index`` is not a ``DatetimeIndex``, or ``val_months``
            is not a sequence of strings.
        ValueError: If ``index`` contains ``NaT``, ``min_train_months`` is
            less than 1, ``embargo_minutes`` is negative, a month is not
            ``"YYYY-MM"``, ``val_months`` is empty, duplicated or not
            strictly increasing, ``test_month`` is not after the last
            validation month, or (derived mode only) the embargo removes
            every training row.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a pandas DatetimeIndex")
    if min_train_months < 1:
        raise ValueError("min_train_months must be at least 1")
    if embargo_minutes < 0:
        raise ValueError("embargo_minutes must be non-negative")
    if index.hasnans:
        raise ValueError("index must not contain NaT")

    explicit_val = _parse_months(val_months, "val_months") if val_months is not None else None
    explicit_test = _parse_month(test_month, "test_month") if test_month is not None else None
    if (
        explicit_val is not None
        and explicit_test is not None
        and explicit_test <= explicit_val[-1]
    ):
        raise ValueError("test_month must be strictly after the last validation month")

    if len(index) == 0:
        return []

    order = np.argsort(index.asi8, kind="stable")
    sorted_index = index[order]
    naive_index = (
        sorted_index.tz_localize(None) if sorted_index.tz is not None else sorted_index
    )
    month_codes = naive_index.to_period("M").asi8
    unique_months = np.unique(month_codes)

    def build_fold(
        fold_number: int, in_train: np.ndarray, in_val: np.ndarray
    ) -> Fold | None:
        val_times = sorted_index[in_val]
        val_start = val_times[0]
        val_end = val_times[-1]

        cutoff = val_start - pd.Timedelta(embargo_minutes, unit="m")
        in_train = in_train & (sorted_index < cutoff)

        train_times = sorted_index[in_train]
        if train_times.size == 0:
            return None

        train_mask = np.zeros(len(index), dtype=bool)
        train_mask[order[in_train]] = True
        val_mask = np.zeros(len(index), dtype=bool)
        val_mask[order[in_val]] = True

        return Fold(
            train_mask=train_mask,
            val_mask=val_mask,
            train_start=train_times[0],
            train_end=train_times[-1],
            val_start=val_start,
            val_end=val_end,
            fold=fold_number,
        )

    if explicit_val is not None:
        folds: list[Fold] = []
        for fold_number, val_period in enumerate(explicit_val, start=1):
            in_val = month_codes == val_period.ordinal
            if not in_val.any():
                continue
            in_train = month_codes < val_period.ordinal
            if explicit_test is not None:
                in_train &= month_codes < explicit_test.ordinal
            fold = build_fold(fold_number, in_train, in_val)
            if fold is not None:
                folds.append(fold)
        return folds

    if explicit_test is not None:
        unique_months = unique_months[unique_months < explicit_test.ordinal]

    folds = []
    for fold_number in range(1, len(unique_months) - min_train_months + 1):
        train_codes = unique_months[: min_train_months + fold_number - 1]
        val_code = unique_months[min_train_months + fold_number - 1]

        in_train = np.isin(month_codes, train_codes)
        in_val = month_codes == val_code
        if explicit_test is not None:
            in_train &= month_codes < explicit_test.ordinal

        fold = build_fold(fold_number, in_train, in_val)
        if fold is None:
            raise ValueError(
                f"fold {fold_number}: embargo_minutes={embargo_minutes} removed "
                "every training row before the validation month"
            )
        folds.append(fold)

    return folds


def leave_one_asset_out(assets: list[str]) -> list[tuple[list[str], str]]:
    """Build leave-one-asset-out splits for the pooled cross-asset model.

    This only splits by asset; it says nothing about time. Use
    :func:`loao_time_split_masks` to cross it with the time split so training
    and test rows never share a minute, otherwise cross-asset and calendar
    features let the model identify the timestamp and leak market-wide
    volatility from the other assets.

    Args:
        assets: Asset tickers used by the pooled model.

    Returns:
        One ``(train_assets, test_asset)`` tuple per asset, in input order.
        ``train_assets`` is the sorted complement of ``test_asset``.
    """
    return [
        (sorted(asset for asset in assets if asset != test_asset), test_asset)
        for test_asset in assets
    ]


def loao_time_split_masks(
    assets: Sequence[str] | pd.Series | np.ndarray,
    index: pd.DatetimeIndex,
    train_months: Sequence[str],
    test_months: Sequence[str],
) -> list[LeaveOneAssetOutSplit]:
    """Cross leave-one-asset-out with the time split.

    Leave-one-asset-out that trains and tests on the same months is inflated
    and does not measure out-of-time generalization. With calendar features
    and cross-asset features a tree can identify the exact timestamp -- the
    held-out asset's own time-of-day features plus market-wide volatility
    learned from the other assets at that same minute -- and then recall the
    memorized market-wide volatility for that timestamp. That information
    would not be available when forecasting the held-out asset out of time.
    The honest test therefore holds out both the asset and the period: train
    on the other assets during the training months and test on the held-out
    asset during the validation/test months only. The two masks returned per
    asset never share a timestamp.

    Args:
        assets: Per-row asset ticker for every observation, aligned to
            ``index``.
        index: Timezone-aware ``DatetimeIndex`` of observations; it does not
            need to be sorted, but rows are matched positionally with
            ``assets``.
        train_months: Training months as ``"YYYY-MM"`` strings, strictly
            increasing.
        test_months: Validation/test months as ``"YYYY-MM"`` strings, strictly
            increasing and strictly after ``train_months``. They must not
            overlap the training months, otherwise the test would not be out
            of time.

    Returns:
        One :class:`LeaveOneAssetOutSplit` per held-out asset, sorted by
        ticker. Each split's ``train_mask`` selects the other assets in
        ``train_months`` and ``test_mask`` selects the held-out asset in
        ``test_months``.

    Raises:
        TypeError: If ``index`` is not a ``DatetimeIndex``, ``assets`` has the
            wrong type, or ``assets`` contains non-string tickers.
        ValueError: If ``assets`` and ``index`` differ in length, ``assets``
            contains missing tickers, a month is not ``"YYYY-MM"``, a month
            list is empty, duplicated or not strictly increasing,
            ``test_months`` is not strictly after ``train_months``, a held-out
            asset has no training or test rows, or the resulting masks would
            overlap in time.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a pandas DatetimeIndex")
    if index.hasnans:
        raise ValueError("index must not contain NaT")
    if isinstance(assets, (pd.Series, pd.Index)):
        asset_values = assets.to_numpy(dtype=object)
    elif isinstance(assets, np.ndarray):
        asset_values = assets.astype(object)
    elif isinstance(assets, Sequence) and not isinstance(assets, str):
        asset_values = np.asarray(assets, dtype=object)
    else:
        raise TypeError("assets must be a per-row sequence of tickers")
    if len(asset_values) != len(index):
        raise ValueError(
            f"assets has length {len(asset_values)} but index has length {len(index)}"
        )
    if pd.isna(asset_values).any():
        raise ValueError("assets must not contain missing tickers")
    if not all(isinstance(asset, str) for asset in asset_values):
        raise TypeError("assets must contain string tickers")

    train_periods = _parse_months(train_months, "train_months")
    test_periods = _parse_months(test_months, "test_months")
    if set(train_periods) & set(test_periods):
        raise ValueError(
            "train_months and test_months must not overlap: leave-one-asset-out "
            "must also be out of time"
        )
    if test_periods[0] <= train_periods[-1]:
        raise ValueError("test_months must be strictly after train_months")

    naive_index = index.tz_localize(None) if index.tz is not None else index
    month_codes = naive_index.to_period("M").asi8
    in_train_time = np.isin(
        month_codes, np.array([period.ordinal for period in train_periods])
    )
    in_test_time = np.isin(
        month_codes, np.array([period.ordinal for period in test_periods])
    )
    if np.any(in_train_time & in_test_time):
        raise ValueError(
            "train_months and test_months must not overlap: leave-one-asset-out "
            "must also be out of time"
        )

    splits: list[LeaveOneAssetOutSplit] = []
    for test_asset in sorted({str(asset) for asset in asset_values}):
        is_test_asset = asset_values == test_asset
        train_mask = ~is_test_asset & in_train_time
        test_mask = is_test_asset & in_test_time
        if not train_mask.any():
            raise ValueError(
                f"held-out asset {test_asset}: no training rows in train_months"
            )
        if not test_mask.any():
            raise ValueError(
                f"held-out asset {test_asset}: no test rows in test_months"
            )
        if np.any(train_mask & test_mask):
            raise ValueError(
                f"held-out asset {test_asset}: train and test masks overlap"
            )
        splits.append(
            LeaveOneAssetOutSplit(
                test_asset=test_asset,
                train_mask=train_mask,
                test_mask=test_mask,
            )
        )

    return splits


def check_split_integrity(folds: Sequence[Fold], index: pd.DatetimeIndex) -> bool:
    """Check that every fold is consistent with the input index.

    Args:
        folds: Splits returned by :func:`monthly_walk_forward_splits`, or any
            other sequence of :class:`Fold` objects.
        index: The index the masks were built against.

    Returns:
        ``True`` when every fold passes.

    Raises:
        TypeError: If ``index`` is not a ``DatetimeIndex``.
        AssertionError: If a mask is misaligned, a train or validation set is
            empty, train and validation timestamps overlap, or a validation
            timestamp is not strictly after every training timestamp.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a pandas DatetimeIndex")

    for fold in folds:
        train_mask = np.asarray(fold.train_mask, dtype=bool)
        val_mask = np.asarray(fold.val_mask, dtype=bool)
        assert train_mask.shape == (len(index),), (
            f"fold {fold.fold}: train_mask must have length {len(index)}"
        )
        assert val_mask.shape == (len(index),), (
            f"fold {fold.fold}: val_mask must have length {len(index)}"
        )
        assert train_mask.any(), f"fold {fold.fold}: empty training set"
        assert val_mask.any(), f"fold {fold.fold}: empty validation set"
        assert not np.any(train_mask & val_mask), (
            f"fold {fold.fold}: train and validation masks overlap"
        )

        train_times = index[train_mask]
        val_times = index[val_mask]
        assert not np.intersect1d(train_times.asi8, val_times.asi8).size, (
            f"fold {fold.fold}: train and validation timestamps overlap"
        )
        assert val_times.min() > train_times.max(), (
            f"fold {fold.fold}: validation timestamps must be strictly after "
            "training timestamps"
        )

    return True
