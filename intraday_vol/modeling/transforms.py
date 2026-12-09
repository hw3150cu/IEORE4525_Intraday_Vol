"""Canonical stateless log and scale-normalized features.

The ``dataset-v3`` feature frame stores realized volatility, ranges, spreads
and activity counts on their natural (positive, heavily right-skewed) scale.
A linear model -- OLS, ridge, lasso -- is additive and assumes roughly
symmetric, homoskedastic residuals, so feeding it a positive variable whose
conditional distribution is close to log-normal wastes the model's capacity on
a long right tail.  Realized volatility is the textbook example: Andersen,
Bollerslev, Diebold & Labys (2003) document that ``log(rv)`` is close to
Gaussian, and the HAR literature (Corsi, 2009) is routinely estimated on logs.
Taking a log turns the multiplicative structure of volatility -- a product of
a daily level, a diurnal factor and an innovation -- into an additive one,
which is exactly what the linear layer can represent.

This module is the single declarative place where the team defines those
transforms.  It is deliberately **stateless**: every output is a row-wise
function of columns already present in the frame.  Nothing is fitted, so there
is no training/evaluation state to thread through a walk-forward split and no
way to leak evaluation statistics into the design matrix.  Contrast
:mod:`intraday_vol.modeling.interactions`, whose centered terms need a frozen
:class:`~intraday_vol.modeling.interactions.InteractionState`; the transforms
here need no equivalent.

The seven families
------------------
``log_rv``
    ``log(rv_w + eps)`` for the 5/15/30/60-minute windows and the
    same-time-yesterday lags, plus ``log_rv_day_rate``.  The latter subtracts
    ``0.5 * log(minutes_since_open)``: under Brownian scaling the variance of a
    price path grows linearly in time, so ``log(rv_day_so_far)`` carries a
    mechanical ``0.5 * log(t)`` trend from the open.  Removing it leaves a
    time-rate-normalized volatility level instead of a clock.

``log_range``
    ``log(range_w + eps)`` and the log range-to-RV ratio.  The range is a
    high-frequency volatility proxy (Parkinson, 1980); its ratio to realized
    volatility separates range-based noise from return-based noise without
    either level dominating.

``log_diurnal_ratios``
    The existing ``rv_tod_ratio_w`` columns compare current RV with the
    expanding prior-day mean at the same minute of day (Engle & Sokalska,
    2012), so they are already periodic-normalized; logging makes the ratio
    symmetric around zero.  The ``log_vol_ratio_a_b`` terms are the log
    counterparts of the existing ``vol_ratio_a_b`` ratios and are additive
    term-structure differences (a HAR-like short-versus-long contrast).

``log_cross_asset``
    ``log(rv_15m + eps) - xasset_logrv_mean`` is the asset's log volatility
    relative to the same-timestamp cross-asset mean, i.e. a market-neutral
    idiosyncratic level.  ``xasset_logrv_mean_x_session`` lets the common
    market level interact with session progress for the linear layer.

``log_activity``
    ``log1p`` of tick, volume and dollar-value sums, of average trade size,
    and the log of ``volume_tod_ratio``.  ``log1p`` is used instead of
    ``log(x + eps)`` because counts are genuinely zero when no trade printed,
    and ``log1p(0) = 0`` keeps a quiet minute at the origin rather than at
    ``log(eps)``.

``log_liquidity``
    ``log(spread + eps)``, the log spread mean and dispersion, and a realized
    Amihud-style illiquidity.  Amihud (2002) measures illiquidity as absolute
    return per dollar volume; aggregating over a window gives approximately
    ``log(rv_w) - log(value_w)``, which is the ``log(rv_w + eps) -
    log1p(value_sum_w)`` term below.  The ``log1p`` denominator avoids a
    division by zero and a ``-inf`` output.

``leverage_magnitude``
    ``log(|ret_w| + eps)`` and ``log(|overnight_gap_ret| + eps)`` make return
    magnitude additive; ``neg_ret_w = min(ret_w, 0)`` keeps the signed
    downside separate, so a linear model can price asymmetric leverage effects
    without the log transform erasing the sign.

Offsets and non-finite semantics
--------------------------------
``EPS = 1e-5`` matches :data:`intraday_vol.targets.forward_rv.TARGET_EPS`, so
a feature ``log(rv + EPS)`` is on exactly the same scale as the
``log(rv + TARGET_EPS)`` forecast target.  A flat window (exactly zero RV)
therefore maps to about ``-11.5`` instead of ``-inf``.  ``RATIO_EPS = 1e-2``
is used for the diurnal ratios because a ratio of ``0`` is a legitimate
"no volatility relative to the usual level" reading, and ``log(0 + 1e-2)``
keeps it finite and on a sensible scale.

Every computation is float64, strictly row-wise and NaN-preserving.  Domain
violations -- a negative RV, range, ratio, activity count or spread, or a
missing clock where one is needed -- become NaN rather than raising, because
they are data-quality facts the modeling layer must survive.  No output is
ever ``+inf`` or ``-inf``: a non-finite input or an overflowed result is
coerced to NaN.  A NaN input always produces a NaN output; nothing is filled,
shifted or aggregated across rows.

Usage::

    augmented, names = add_log_normalized_features(frame)
    subset, subset_names = add_log_normalized_features(
        frame, groups=("log_rv", "leverage_magnitude")
    )
    # Full-rank basis for unpenalized OLS (omits the 10 exact log-differences):
    ols_frame, ols_names = add_log_normalized_features(
        frame, include_differences=False
    )

Exact linear combinations and unpenalized OLS
---------------------------------------------
Ten output columns -- listed in :data:`LOG_DIFFERENCE_FEATURES` -- are exact
linear combinations of other outputs (or of ``xasset_logrv_mean``) on complete
rows: ``log_vol_ratio_{5_15,5_30,15_30}``, ``log_range_to_rv_{5,15,30}m``,
``log_rv_rel_market_15m``, and ``log_realized_amihud_{5,15,30}m``. Tree models
such as XGBoost benefit from them because axis-aligned splits cannot represent
``a - b`` in one split, and penalized models (Ridge/Lasso) handle them cleanly
while letting shrinkage act directly on spreads and ratios. Plain unpenalized
OLS on the full 53-column set is singular on complete rows (and nearly singular
after per-column imputation). Pass ``include_differences=False`` (or select
:data:`LINEAR_BASIS_COLUMNS`) when fitting unpenalized OLS.

Every split of a model should request the same selection so the design-matrix
schema stays aligned.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

#: Offset for ``log(x + eps)``.  Matches
#: :data:`intraday_vol.targets.forward_rv.TARGET_EPS` so transformed features
#: and the ``log(rv + TARGET_EPS)`` target share one scale.
EPS: float = 1e-5

#: Offset for non-negative diurnal ratios such as ``rv_tod_ratio_*`` and
#: ``volume_tod_ratio``.  Larger than :data:`EPS` because a zero ratio is a
#: meaningful "unusually quiet" reading rather than a missing volatility.
RATIO_EPS: float = 1e-2

#: Trading minutes in the 09:30-16:00 regular session.
SESSION_MINUTES: float = 390.0

#: Output columns grouped by the economic family they normalize.  The mapping
#: order defines :data:`DEFAULT_TRANSFORM_COLUMNS`, and the tuple order inside
#: each group defines the column order of that family.  A group is the unit
#: users select with ``groups=``; an individual output is selected with
#: ``columns=``.
TRANSFORM_GROUPS: dict[str, tuple[str, ...]] = {
    "log_rv": (
        "log_rv_5m",
        "log_rv_15m",
        "log_rv_30m",
        "log_rv_60m",
        "log_rv5m_lag1d",
        "log_rv15m_lag1d",
        "log_rv30m_lag1d",
        "log_rv_day_rate",
    ),
    "log_range": (
        "log_range_5m",
        "log_range_15m",
        "log_range_30m",
        "log_range_to_rv_5m",
        "log_range_to_rv_15m",
        "log_range_to_rv_30m",
    ),
    "log_diurnal_ratios": (
        "log_rv_tod_ratio_5m",
        "log_rv_tod_ratio_15m",
        "log_rv_tod_ratio_30m",
        "log_vol_ratio_5_15",
        "log_vol_ratio_5_30",
        "log_vol_ratio_15_30",
    ),
    "log_cross_asset": (
        "log_rv_rel_market_15m",
        "xasset_logrv_mean_x_session",
    ),
    "log_activity": (
        "log1p_ticks_sum_5m",
        "log1p_ticks_sum_15m",
        "log1p_ticks_sum_30m",
        "log1p_volume_sum_5m",
        "log1p_volume_sum_15m",
        "log1p_volume_sum_30m",
        "log1p_value_sum_5m",
        "log1p_value_sum_15m",
        "log1p_value_sum_30m",
        "log_volume_tod_ratio",
        "log1p_avg_trade_size_mean_5m",
        "log1p_avg_trade_size_mean_15m",
        "log1p_avg_trade_size_mean_30m",
    ),
    "log_liquidity": (
        "log_spread",
        "log_spread_mean_5m",
        "log_spread_mean_15m",
        "log_spread_mean_30m",
        "log_spread_std_5m",
        "log_spread_std_15m",
        "log_spread_std_30m",
        "log_realized_amihud_5m",
        "log_realized_amihud_15m",
        "log_realized_amihud_30m",
    ),
    "leverage_magnitude": (
        "log_abs_ret_1m",
        "log_abs_ret_5m",
        "log_abs_ret_15m",
        "log_abs_ret_30m",
        "log_abs_overnight_gap",
        "neg_ret_5m",
        "neg_ret_15m",
        "neg_ret_30m",
    ),
}

#: Every canonical output column, flattened in :data:`TRANSFORM_GROUPS` order.
DEFAULT_TRANSFORM_COLUMNS: tuple[str, ...] = tuple(
    name for names in TRANSFORM_GROUPS.values() for name in names
)

#: Ten output columns that are exact linear combinations of parent log columns
#: on complete rows (e.g. ``log_range_to_rv_15m = log_range_15m - log_rv_15m``).
#: Useful for axis-aligned tree splits (XGBoost) and penalized shrinkage
#: geometry (Ridge/Lasso), but singular in unpenalized OLS on complete rows.
#: Pass ``include_differences=False`` to :func:`add_log_normalized_features` or
#: select :data:`LINEAR_BASIS_COLUMNS` for unpenalized OLS.
LOG_DIFFERENCE_FEATURES: tuple[str, ...] = (
    "log_range_to_rv_5m",
    "log_range_to_rv_15m",
    "log_range_to_rv_30m",
    "log_vol_ratio_5_15",
    "log_vol_ratio_5_30",
    "log_vol_ratio_15_30",
    "log_rv_rel_market_15m",
    "log_realized_amihud_5m",
    "log_realized_amihud_15m",
    "log_realized_amihud_30m",
)

_LOG_DIFFERENCE_SET: frozenset[str] = frozenset(LOG_DIFFERENCE_FEATURES)

#: Full-rank 43-column transform basis for unpenalized OLS:
#: :data:`DEFAULT_TRANSFORM_COLUMNS` with :data:`LOG_DIFFERENCE_FEATURES`
#: omitted.
LINEAR_BASIS_COLUMNS: tuple[str, ...] = tuple(
    name for name in DEFAULT_TRANSFORM_COLUMNS if name not in _LOG_DIFFERENCE_SET
)

#: Input columns read by each output column, in evaluation order.  This is the
#: single source of truth for ``required_input_columns`` and for the
#: missing-column error, so a selected output only demands the inputs it
#: actually reads.
_OUTPUT_INPUTS: dict[str, tuple[str, ...]] = {
    # log_rv
    "log_rv_5m": ("rv_5m",),
    "log_rv_15m": ("rv_15m",),
    "log_rv_30m": ("rv_30m",),
    "log_rv_60m": ("rv_60m",),
    "log_rv5m_lag1d": ("rv5m_lag1d",),
    "log_rv15m_lag1d": ("rv15m_lag1d",),
    "log_rv30m_lag1d": ("rv30m_lag1d",),
    "log_rv_day_rate": ("rv_day_so_far", "minutes_since_open"),
    # log_range
    "log_range_5m": ("range_5m",),
    "log_range_15m": ("range_15m",),
    "log_range_30m": ("range_30m",),
    "log_range_to_rv_5m": ("range_5m", "rv_5m"),
    "log_range_to_rv_15m": ("range_15m", "rv_15m"),
    "log_range_to_rv_30m": ("range_30m", "rv_30m"),
    # log_diurnal_ratios
    "log_rv_tod_ratio_5m": ("rv_tod_ratio_5m",),
    "log_rv_tod_ratio_15m": ("rv_tod_ratio_15m",),
    "log_rv_tod_ratio_30m": ("rv_tod_ratio_30m",),
    "log_vol_ratio_5_15": ("rv_5m", "rv_15m"),
    "log_vol_ratio_5_30": ("rv_5m", "rv_30m"),
    "log_vol_ratio_15_30": ("rv_15m", "rv_30m"),
    # log_cross_asset
    "log_rv_rel_market_15m": ("rv_15m", "xasset_logrv_mean"),
    "xasset_logrv_mean_x_session": ("xasset_logrv_mean", "minutes_since_open"),
    # log_activity
    "log1p_ticks_sum_5m": ("ticks_sum_5m",),
    "log1p_ticks_sum_15m": ("ticks_sum_15m",),
    "log1p_ticks_sum_30m": ("ticks_sum_30m",),
    "log1p_volume_sum_5m": ("volume_sum_5m",),
    "log1p_volume_sum_15m": ("volume_sum_15m",),
    "log1p_volume_sum_30m": ("volume_sum_30m",),
    "log1p_value_sum_5m": ("value_sum_5m",),
    "log1p_value_sum_15m": ("value_sum_15m",),
    "log1p_value_sum_30m": ("value_sum_30m",),
    "log_volume_tod_ratio": ("volume_tod_ratio",),
    "log1p_avg_trade_size_mean_5m": ("avg_trade_size_mean_5m",),
    "log1p_avg_trade_size_mean_15m": ("avg_trade_size_mean_15m",),
    "log1p_avg_trade_size_mean_30m": ("avg_trade_size_mean_30m",),
    # log_liquidity
    "log_spread": ("spread",),
    "log_spread_mean_5m": ("spread_mean_5m",),
    "log_spread_mean_15m": ("spread_mean_15m",),
    "log_spread_mean_30m": ("spread_mean_30m",),
    "log_spread_std_5m": ("spread_std_5m",),
    "log_spread_std_15m": ("spread_std_15m",),
    "log_spread_std_30m": ("spread_std_30m",),
    "log_realized_amihud_5m": ("rv_5m", "value_sum_5m"),
    "log_realized_amihud_15m": ("rv_15m", "value_sum_15m"),
    "log_realized_amihud_30m": ("rv_30m", "value_sum_30m"),
    # leverage_magnitude
    "log_abs_ret_1m": ("ret_1m",),
    "log_abs_ret_5m": ("ret_5m",),
    "log_abs_ret_15m": ("ret_15m",),
    "log_abs_ret_30m": ("ret_30m",),
    "log_abs_overnight_gap": ("overnight_gap_ret",),
    "neg_ret_5m": ("ret_5m",),
    "neg_ret_15m": ("ret_15m",),
    "neg_ret_30m": ("ret_30m",),
}


def required_input_columns(
    columns: Sequence[str] | None = None,
    *,
    groups: Sequence[str] | None = None,
    include_differences: bool = True,
) -> tuple[str, ...]:
    """Return the input columns needed by a transform selection.

    Only inputs that a selected output actually reads are returned, so
    selecting ``columns=("log_rv_5m",)`` demands ``rv_5m`` and nothing else.
    The order is deterministic: selected outputs are visited in selection
    order and each input is kept at its first appearance.

    Args:
        columns: Output column names to transform, or ``None`` for every
            canonical column.  Mutually exclusive with ``groups``.
        groups: Transform group names to flatten in the order given, or
            ``None``.  Mutually exclusive with ``columns``.
        include_differences: When ``False``, omit
            :data:`LOG_DIFFERENCE_FEATURES` (for unpenalized OLS).

    Returns:
        Unique input column names in first-use order.

    Raises:
        TypeError: If ``columns`` or ``groups`` is a bare string or contains a
            non-string entry, or ``include_differences`` is not a bool.
        ValueError: If both ``columns`` and ``groups`` are passed, a name is
            unknown or duplicated, or ``columns`` names a difference feature
            while ``include_differences=False``.
    """
    return _required_inputs(
        resolve_transform_columns(
            columns, groups=groups, include_differences=include_differences
        )
    )


def resolve_transform_columns(
    columns: Sequence[str] | None = None,
    *,
    groups: Sequence[str] | None = None,
    include_differences: bool = True,
) -> tuple[str, ...]:
    """Resolve a transform selection to an ordered tuple of output columns.

    Exactly one of three modes is used:

    * neither argument: every column in :data:`DEFAULT_TRANSFORM_COLUMNS` (or
      :data:`LINEAR_BASIS_COLUMNS` when ``include_differences=False``);
    * ``columns``: that sequence, validated and de-duplicated;
    * ``groups``: each group's columns flattened in the order the groups were
      given (with :data:`LOG_DIFFERENCE_FEATURES` filtered out when
      ``include_differences=False``).

    Args:
        columns: Explicit output column names, or ``None``.
        groups: Transform group names, or ``None``.
        include_differences: When ``True`` (default), keep all 53 canonical
            columns including the 10 exact log-differences in
            :data:`LOG_DIFFERENCE_FEATURES`. Set to ``False`` for unpenalized
            OLS so the returned basis has no exact linear dependencies on
            complete rows. Passing an explicit difference column in
            ``columns`` with ``include_differences=False`` raises
            ``ValueError``.

    Returns:
        The selected output columns in output order.

    Raises:
        TypeError: If ``columns`` or ``groups`` is a bare string or contains a
            non-string entry, or ``include_differences`` is not a bool.
        ValueError: If both arguments are passed, a name is unknown, a
            column/group is repeated, or ``columns`` contains a difference
            feature when ``include_differences=False``.
    """
    if not isinstance(include_differences, bool):
        raise TypeError("include_differences must be a bool")
    if columns is not None and groups is not None:
        raise ValueError(
            "pass either columns= or groups=, not both; they select the same "
            "output set in two different ways"
        )
    if groups is not None:
        selected_groups = _validate_names(groups, "group")
        known = set(TRANSFORM_GROUPS)
        unknown = [name for name in selected_groups if name not in known]
        if unknown:
            raise ValueError(
                f"unknown transform group(s) {unknown}; known groups are "
                f"{list(TRANSFORM_GROUPS)}"
            )
        duplicates = _duplicates(selected_groups)
        if duplicates:
            raise ValueError(f"groups repeat output families: {duplicates}")
        resolved = tuple(
            name for group in selected_groups for name in TRANSFORM_GROUPS[group]
        )
        if not include_differences:
            return tuple(
                name for name in resolved if name not in _LOG_DIFFERENCE_SET
            )
        return resolved

    if columns is None:
        return (
            DEFAULT_TRANSFORM_COLUMNS
            if include_differences
            else LINEAR_BASIS_COLUMNS
        )

    selected_columns = _validate_names(columns, "column")
    known = set(DEFAULT_TRANSFORM_COLUMNS)
    unknown = [name for name in selected_columns if name not in known]
    if unknown:
        raise ValueError(
            f"unknown transform column(s) {unknown}; use "
            "DEFAULT_TRANSFORM_COLUMNS or a name from TRANSFORM_GROUPS"
        )
    duplicates = _duplicates(selected_columns)
    if duplicates:
        raise ValueError(f"columns repeat transform outputs: {duplicates}")
    if not include_differences:
        offending = [
            name for name in selected_columns if name in _LOG_DIFFERENCE_SET
        ]
        if offending:
            raise ValueError(
                f"include_differences=False excludes exact log-difference "
                f"column(s) {offending} (linear combinations of parent log "
                "columns that make unpenalized OLS singular on complete rows)"
            )
    return selected_columns


def add_log_normalized_features(
    frame: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    include_differences: bool = True,
    eps: float = EPS,
    ratio_eps: float = RATIO_EPS,
) -> tuple[pd.DataFrame, list[str]]:
    """Append the selected log and scale-normalized columns to a copy.

    Every output is a row-wise function of same-row inputs, so the result
    carries no forward-looking information.  The input frame is never
    modified, and outputs are written as float64; existing columns with the
    same names are overwritten, which makes repeated calls idempotent.

    For unpenalized OLS, pass ``include_differences=False`` (43 columns in
    :data:`LINEAR_BASIS_COLUMNS`) to drop the 10 exact log-difference columns
    in :data:`LOG_DIFFERENCE_FEATURES` that are linear combinations of their
    parent log columns on complete rows.  Leave ``include_differences=True``
    for Ridge, Lasso, and tree models such as XGBoost.

    Args:
        frame: Feature frame with one row per (asset, minute).  It must
            contain the input columns read by the selected outputs; raw
            panels do not carry the assembled feature columns and are rejected
            with an error naming the disabled outputs.
        columns: Output column names to add, or ``None`` for all 53 canonical
            columns (43 when ``include_differences=False``).  Mutually
            exclusive with ``groups``.
        groups: Transform groups to add, flattened in the order given, or
            ``None``.
        include_differences: When ``True`` (default), include the 10 exact
            log-difference columns in :data:`LOG_DIFFERENCE_FEATURES`.  Pass
            ``False`` for unpenalized OLS.
        eps: Positive finite offset for ``log(x + eps)``; defaults to
            :data:`EPS`.
        ratio_eps: Positive finite offset for the diurnal ratios; defaults to
            :data:`RATIO_EPS`.

    Returns:
        ``(augmented, new_columns)`` where ``augmented`` is a copy of
        ``frame`` with the selected columns appended as float64 and
        ``new_columns`` lists their names in selection order.

    Raises:
        TypeError: If ``frame`` is not a DataFrame, a selection is a bare
            string or contains a non-string entry, ``include_differences`` is
            not a bool, an offset is not a real number, an input column is not
            numeric, or a required input has duplicate labels.
        ValueError: If both ``columns`` and ``groups`` are passed, a name is
            unknown or duplicated, ``columns`` includes a difference column
            when ``include_differences=False``, or ``eps``/``ratio_eps`` is
            not positive and finite.
        KeyError: If a required input column is missing; the message names
            every missing column and the outputs it disables.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    eps_value = _positive_finite("eps", eps)
    ratio_eps_value = _positive_finite("ratio_eps", ratio_eps)
    selected = resolve_transform_columns(
        columns, groups=groups, include_differences=include_differences
    )
    required = _required_inputs(selected)
    _check_duplicate_inputs(frame, required)
    _check_missing_inputs(frame, selected)

    sources = {
        column: _numeric_column(frame, column).to_numpy(dtype=np.float64)
        for column in required
    }
    augmented = frame.copy()
    if not selected:
        return augmented, []

    selected_set = set(selected)
    computed: dict[str, np.ndarray] = {}
    for group, group_columns in TRANSFORM_GROUPS.items():
        group_names = [name for name in group_columns if name in selected_set]
        if not group_names:
            continue
        values = _GROUP_COMPUTERS[group](
            sources, set(group_names), eps_value, ratio_eps_value
        )
        for name in group_names:
            computed[name] = _sanitize(values[name])

    overwritten = [name for name in selected if name in augmented.columns]
    new_only = [name for name in selected if name not in augmented.columns]
    for name in overwritten:
        augmented[name] = computed[name]
    if new_only:
        added = pd.DataFrame(
            {name: computed[name] for name in new_only},
            index=frame.index,
        )
        augmented = pd.concat([augmented, added], axis=1)
    return augmented, list(selected)


def _required_inputs(selected: Sequence[str]) -> tuple[str, ...]:
    """Collect each selected output's inputs once, in first-use order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for name in selected:
        for column in _OUTPUT_INPUTS[name]:
            if column not in seen:
                seen.add(column)
                ordered.append(column)
    return tuple(ordered)


def _validate_names(names: Sequence[str], kind: str) -> tuple[str, ...]:
    """Validate a sequence of output or group names and return it as a tuple."""
    if isinstance(names, (str, bytes)):
        raise TypeError(
            f"{kind} selection must be a sequence of names, not a bare string"
        )
    values = tuple(names)
    for position, name in enumerate(values):
        if not isinstance(name, str) or not name:
            raise TypeError(f"{kind} entry {position} must be a non-empty string")
    return values


def _duplicates(names: Sequence[str]) -> list[str]:
    """Return the repeated names in first-appearance order."""
    seen: set[str] = set()
    repeated: list[str] = []
    for name in names:
        if name in seen and name not in repeated:
            repeated.append(name)
        seen.add(name)
    return repeated


def _positive_finite(name: str, value: float) -> float:
    """Validate a strictly positive finite offset and return it as a float."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a positive finite real number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite real number")
    return number


def _check_duplicate_inputs(frame: pd.DataFrame, required: Sequence[str]) -> None:
    """Reject duplicate column labels for any required input.

    A duplicated label makes ``frame[column]`` a DataFrame rather than a
    Series, so it cannot be read as one numeric column.
    """
    if not required:
        return
    duplicated = set(frame.columns[frame.columns.duplicated()])
    conflicts = [column for column in required if column in duplicated]
    if conflicts:
        raise TypeError(
            "frame has duplicate column labels for required input(s) "
            f"{conflicts}; transforms read exactly one Series per input"
        )


def _check_missing_inputs(frame: pd.DataFrame, selected: Sequence[str]) -> None:
    """Raise a descriptive KeyError when a selected output's inputs are absent."""
    disabled: dict[str, list[str]] = {}
    for name in selected:
        for column in _OUTPUT_INPUTS[name]:
            disabled.setdefault(column, []).append(name)
    missing = [column for column in disabled if column not in frame.columns]
    if missing:
        details = "; ".join(
            f"{column!r} disables {', '.join(disabled[column])}" for column in missing
        )
        raise KeyError(
            "frame is missing input columns required by the transform "
            f"selection: {details}. These transforms are defined on the "
            "assembled feature dataset; raw panels do not carry the required "
            "feature columns."
        )


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return ``frame[column]`` as a float64 Series aligned to the frame."""
    values = frame[column]
    if not isinstance(values, pd.Series):
        raise TypeError(
            f"frame has duplicate column labels for required input {column!r}"
        )
    if pd.api.types.is_complex_dtype(values.dtype):
        raise TypeError(f"transform input column {column!r} must be real numeric")
    try:
        return values.astype("float64")
    except (TypeError, ValueError) as exc:
        raise TypeError(f"transform input column {column!r} must be numeric") from exc


def _sanitize(values: np.ndarray) -> np.ndarray:
    """Coerce every non-finite value to NaN so no output is ever +/-inf."""
    array = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(array), array, np.nan)


def _log_nonnegative(values: np.ndarray, offset: float) -> np.ndarray:
    """``log(x + offset)`` for finite ``x >= 0``; NaN elsewhere."""
    array = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(array) & (array >= 0.0)
    safe = np.where(valid, array, 0.0)
    return np.where(valid, np.log(safe + offset), np.nan)


def _log1p_nonnegative(values: np.ndarray) -> np.ndarray:
    """``log1p(x)`` for finite ``x >= 0``; NaN elsewhere."""
    array = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(array) & (array >= 0.0)
    safe = np.where(valid, array, 0.0)
    return np.where(valid, np.log1p(safe), np.nan)


def _log_abs(values: np.ndarray, offset: float) -> np.ndarray:
    """``log(|x| + offset)`` for finite ``x``; NaN elsewhere."""
    array = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(array)
    safe = np.where(valid, np.abs(array), 0.0)
    return np.where(valid, np.log(safe + offset), np.nan)


def _log_difference(
    numerator: np.ndarray, denominator: np.ndarray, offset: float
) -> np.ndarray:
    """``log(a + offset) - log(b + offset)`` for finite ``a, b >= 0``."""
    first = np.asarray(numerator, dtype=np.float64)
    second = np.asarray(denominator, dtype=np.float64)
    valid = np.isfinite(first) & np.isfinite(second) & (first >= 0.0) & (second >= 0.0)
    safe_first = np.where(valid, first, 0.0)
    safe_second = np.where(valid, second, 0.0)
    result = np.log(safe_first + offset) - np.log(safe_second + offset)
    return np.where(valid, result, np.nan)


def _log_minus_level(
    values: np.ndarray, level: np.ndarray, offset: float
) -> np.ndarray:
    """``log(x + offset) - level`` for finite ``x >= 0`` and finite ``level``."""
    array = np.asarray(values, dtype=np.float64)
    center = np.asarray(level, dtype=np.float64)
    valid = np.isfinite(array) & np.isfinite(center) & (array >= 0.0)
    safe = np.where(valid, array, 0.0)
    safe_center = np.where(valid, center, 0.0)
    return np.where(valid, np.log(safe + offset) - safe_center, np.nan)


def _log_minus_log1p(
    values: np.ndarray, counts: np.ndarray, offset: float
) -> np.ndarray:
    """``log(x + offset) - log1p(n)`` for finite ``x, n >= 0``."""
    array = np.asarray(values, dtype=np.float64)
    total = np.asarray(counts, dtype=np.float64)
    valid = np.isfinite(array) & np.isfinite(total) & (array >= 0.0) & (total >= 0.0)
    safe = np.where(valid, array, 0.0)
    safe_total = np.where(valid, total, 0.0)
    result = np.log(safe + offset) - np.log1p(safe_total)
    return np.where(valid, result, np.nan)


def _log_day_rate(values: np.ndarray, minutes: np.ndarray, offset: float) -> np.ndarray:
    """Brownian time-rate normalization of ``rv_day_so_far``.

    ``log(rv + offset) - 0.5 * log(minutes)`` is defined only when ``rv >= 0``
    and ``minutes >= 1``; the open itself (zero elapsed minutes) has no rate.
    """
    array = np.asarray(values, dtype=np.float64)
    clock = np.asarray(minutes, dtype=np.float64)
    valid = np.isfinite(array) & (array >= 0.0) & np.isfinite(clock) & (clock >= 1.0)
    safe = np.where(valid, array, 0.0)
    safe_clock = np.where(valid, clock, 1.0)
    result = np.log(safe + offset) - 0.5 * np.log(safe_clock)
    return np.where(valid, result, np.nan)


def _session_scaled(values: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    """``value * minutes / 390`` for finite inputs; NaN elsewhere."""
    array = np.asarray(values, dtype=np.float64)
    clock = np.asarray(minutes, dtype=np.float64)
    valid = np.isfinite(array) & np.isfinite(clock)
    safe = np.where(valid, array, 0.0)
    progress = np.where(valid, clock, 0.0) / SESSION_MINUTES
    # Scale first so a huge but finite value cannot overflow before the mask.
    with np.errstate(over="ignore"):
        result = safe * progress
    return np.where(valid, result, np.nan)


def _negative_part(values: np.ndarray) -> np.ndarray:
    """``min(x, 0)`` for finite ``x``; NaN is preserved and inf becomes NaN."""
    array = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(array)
    safe = np.where(valid, array, 0.0)
    return np.where(valid, np.minimum(safe, 0.0), np.nan)


def _compute_log_rv(
    sources: Mapping[str, np.ndarray],
    names: set[str],
    eps: float,
    ratio_eps: float,
) -> dict[str, np.ndarray]:
    """Compute the ``log_rv`` family for the requested output names."""
    values: dict[str, np.ndarray] = {}
    for window in (5, 15, 30, 60):
        name = f"log_rv_{window}m"
        if name in names:
            values[name] = _log_nonnegative(sources[f"rv_{window}m"], eps)
    for window in (5, 15, 30):
        name = f"log_rv{window}m_lag1d"
        if name in names:
            values[name] = _log_nonnegative(sources[f"rv{window}m_lag1d"], eps)
    if "log_rv_day_rate" in names:
        values["log_rv_day_rate"] = _log_day_rate(
            sources["rv_day_so_far"], sources["minutes_since_open"], eps
        )
    return values


def _compute_log_range(
    sources: Mapping[str, np.ndarray],
    names: set[str],
    eps: float,
    ratio_eps: float,
) -> dict[str, np.ndarray]:
    """Compute the ``log_range`` family for the requested output names."""
    values: dict[str, np.ndarray] = {}
    for window in (5, 15, 30):
        level = f"log_range_{window}m"
        if level in names:
            values[level] = _log_nonnegative(sources[f"range_{window}m"], eps)
        ratio = f"log_range_to_rv_{window}m"
        if ratio in names:
            values[ratio] = _log_difference(
                sources[f"range_{window}m"], sources[f"rv_{window}m"], eps
            )
    return values


def _compute_log_diurnal_ratios(
    sources: Mapping[str, np.ndarray],
    names: set[str],
    eps: float,
    ratio_eps: float,
) -> dict[str, np.ndarray]:
    """Compute the ``log_diurnal_ratios`` family for the requested names."""
    values: dict[str, np.ndarray] = {}
    for window in (5, 15, 30):
        name = f"log_rv_tod_ratio_{window}m"
        if name in names:
            values[name] = _log_nonnegative(
                sources[f"rv_tod_ratio_{window}m"], ratio_eps
            )
    for short, long in ((5, 15), (5, 30), (15, 30)):
        name = f"log_vol_ratio_{short}_{long}"
        if name in names:
            values[name] = _log_difference(
                sources[f"rv_{short}m"], sources[f"rv_{long}m"], eps
            )
    return values


def _compute_log_cross_asset(
    sources: Mapping[str, np.ndarray],
    names: set[str],
    eps: float,
    ratio_eps: float,
) -> dict[str, np.ndarray]:
    """Compute the ``log_cross_asset`` family for the requested names."""
    values: dict[str, np.ndarray] = {}
    if "log_rv_rel_market_15m" in names:
        values["log_rv_rel_market_15m"] = _log_minus_level(
            sources["rv_15m"], sources["xasset_logrv_mean"], eps
        )
    if "xasset_logrv_mean_x_session" in names:
        values["xasset_logrv_mean_x_session"] = _session_scaled(
            sources["xasset_logrv_mean"], sources["minutes_since_open"]
        )
    return values


def _compute_log_activity(
    sources: Mapping[str, np.ndarray],
    names: set[str],
    eps: float,
    ratio_eps: float,
) -> dict[str, np.ndarray]:
    """Compute the ``log_activity`` family for the requested output names."""
    values: dict[str, np.ndarray] = {}
    for family in ("ticks", "volume", "value"):
        for window in (5, 15, 30):
            name = f"log1p_{family}_sum_{window}m"
            if name in names:
                values[name] = _log1p_nonnegative(sources[f"{family}_sum_{window}m"])
    if "log_volume_tod_ratio" in names:
        values["log_volume_tod_ratio"] = _log_nonnegative(
            sources["volume_tod_ratio"], ratio_eps
        )
    for window in (5, 15, 30):
        name = f"log1p_avg_trade_size_mean_{window}m"
        if name in names:
            values[name] = _log1p_nonnegative(sources[f"avg_trade_size_mean_{window}m"])
    return values


def _compute_log_liquidity(
    sources: Mapping[str, np.ndarray],
    names: set[str],
    eps: float,
    ratio_eps: float,
) -> dict[str, np.ndarray]:
    """Compute the ``log_liquidity`` family for the requested output names."""
    values: dict[str, np.ndarray] = {}
    if "log_spread" in names:
        values["log_spread"] = _log_nonnegative(sources["spread"], eps)
    for window in (5, 15, 30):
        mean_name = f"log_spread_mean_{window}m"
        if mean_name in names:
            values[mean_name] = _log_nonnegative(sources[f"spread_mean_{window}m"], eps)
        std_name = f"log_spread_std_{window}m"
        if std_name in names:
            values[std_name] = _log_nonnegative(sources[f"spread_std_{window}m"], eps)
    for window in (5, 15, 30):
        name = f"log_realized_amihud_{window}m"
        if name in names:
            values[name] = _log_minus_log1p(
                sources[f"rv_{window}m"], sources[f"value_sum_{window}m"], eps
            )
    return values


def _compute_leverage_magnitude(
    sources: Mapping[str, np.ndarray],
    names: set[str],
    eps: float,
    ratio_eps: float,
) -> dict[str, np.ndarray]:
    """Compute the ``leverage_magnitude`` family for the requested names."""
    values: dict[str, np.ndarray] = {}
    for window in (1, 5, 15, 30):
        name = f"log_abs_ret_{window}m"
        if name in names:
            values[name] = _log_abs(sources[f"ret_{window}m"], eps)
    if "log_abs_overnight_gap" in names:
        values["log_abs_overnight_gap"] = _log_abs(sources["overnight_gap_ret"], eps)
    for window in (5, 15, 30):
        name = f"neg_ret_{window}m"
        if name in names:
            values[name] = _negative_part(sources[f"ret_{window}m"])
    return values


_GROUP_COMPUTERS = {
    "log_rv": _compute_log_rv,
    "log_range": _compute_log_range,
    "log_diurnal_ratios": _compute_log_diurnal_ratios,
    "log_cross_asset": _compute_log_cross_asset,
    "log_activity": _compute_log_activity,
    "log_liquidity": _compute_log_liquidity,
    "leverage_magnitude": _compute_leverage_magnitude,
}
