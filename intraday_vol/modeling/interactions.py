"""Canonical interaction terms for linear intraday-volatility models.

Tree models such as XGBoost discover feature interactions on their own, but
OLS, ridge and lasso are additive: a product term has to be supplied
explicitly.  Hand-rolling those products in each notebook gives subtly
different terms under the same name, which makes model comparisons
meaningless.  This module is the single declarative place where the team
defines them.  The default spec is deliberately short -- four economically
motivated terms, not every pair of columns -- and
:data:`DEFAULT_INTERACTION_SPEC` is a tuple that can be extended with another
:class:`Interaction` entry.


The four default terms
----------------------
``rv15m_x_sessionprog``
    ``rv_15m`` multiplied by normalized session progress
    ``minutes_since_open / 390`` (0 at 09:30, 1 at 16:00).  Intraday
    volatility has a U-shaped diurnal pattern, so the predictive weight of
    recent realized volatility varies across the session; the interaction lets
    a linear model learn a session-dependent slope instead of one average
    slope.  It is the single-asset companion of the existing
    ``xasset_rv_mean_x_session`` term in
    :mod:`intraday_vol.features.cross_asset`.

``abs_overnight_gap_x_first30``
    ``|overnight_gap_ret|`` multiplied by the indicator
    ``1[minutes_since_open < 30]``.  Overnight information is impounded at the
    open and decays quickly, so the indicator localizes any gap effect to the
    first half hour instead of imposing it on the whole session.  The absolute
    value matters: on the Jan-Feb sample the signed gap's per-asset IC15 is
    -0.036 (Spearman, median across assets; indistinguishable from noise)
    while ``|gap|`` reaches +0.137 -- volatility responds to the SIZE of the
    overnight move, not its direction.

``rv15m_x_xasset_logrv``
    Centered product of ``rv_15m`` and ``xasset_logrv_mean``: each factor has
    its training mean subtracted before multiplying.  Market-wide volatility
    scales the persistence of idiosyncratic volatility: in a high common-
    volatility state an asset's own recent RV says more about its next RV.
    The raw product is nearly collinear with ``rv_15m`` (corr -0.991 on the
    Jan-Feb sample, because ``xasset_logrv_mean`` varies little relative to
    ``rv_15m``), which makes the term almost a rescaled copy of ``rv_15m`` and
    defeats the purpose for a linear model.  Centering both factors first
    brings the correlation down to about +0.5 (measured +0.58 with in-sample
    centers and +0.50 with January-only centers applied to February).  The
    centers must be fitted on TRAINING rows only and frozen: see
    :func:`fit_interactions` and the centering section below.  The log mean is
    used because it is scale-stable as cross-asset coverage changes (see
    :mod:`intraday_vol.features.cross_asset`).

``volume_tod_ratio_x_spread_z``
    ``volume_tod_ratio`` multiplied by ``spread_zscore_15m``.  Abnormal volume
    coinciding with abnormally wide spreads is the informed/illiquid trading
    signature; either signal alone is weaker, and a linear model needs the
    conjunction written out.  Two caveats are documented rather than hidden:
    the term is extremely heavy-tailed (``volume_tod_ratio`` reaches |z| ~ 231
    in the Jan-Feb sample), so downstream preprocessing clipping is the
    intended mitigation; and ``spread_zscore_15m`` has negligible univariate
    IC in the feature screening (per-asset mean IC15 +0.002), so this is a
    deliberate bet on the interaction itself rather than on the spread column
    alone.  The term stays in the canonical layer -- validation decides
    whether it earns its place.


Centering and leakage
---------------------
A centered interaction needs training means.  :func:`fit_interactions` estimates
them from training rows and returns a frozen :class:`InteractionState`; pass
that state to ``add_interactions(frame, state=...)`` or to
``build_design_matrix(..., interaction_state=...)``.  Fit the state on the
training rows of a walk-forward split and reuse the same frozen object for
validation and test rows.  Refitting on evaluation rows would leak their
distribution into the design matrix, so :func:`add_interactions` raises for a
centered entry when no state is supplied -- it never silently falls back to the
uncentered (near-collinear) product or fits centers on the rows being
transformed.  Typical use::

    state = fit_interactions(train_frame)
    train_augmented, names = add_interactions(train_frame, state=state)
    validation_augmented, _ = add_interactions(validation_frame, state=state)


No lookahead
------------
Every input is a feature observed at or before row ``t``: ``rv_15m`` is a
backward rolling window, ``minutes_since_open`` is calendar information,
``overnight_gap_ret`` is known when the session opens,
``xasset_logrv_mean`` is a same-timestamp, self-excluded cross-asset mean,
``volume_tod_ratio`` compares with prior days only, and
``spread_zscore_15m`` is a backward rolling statistic.  Each output is a
row-wise product of those same-row values -- there is no shift, forward fill,
or aggregation across rows -- so an interaction at ``t`` cannot contain
information from after ``t``.  Centering subtracts a constant fitted on
training rows, so it changes the level of a term but never its row-wise
information set.  Nothing in this module is fitted to the frame being
transformed.


NaN semantics
-------------
Inputs are read as float64 and every output is a float64 column.  ``|x|`` and
centering are elementwise, so they preserve NaN.  For a plain product the
output is NaN exactly where an input is NaN, because NaN propagates through
ordinary multiplication.  For a product-with-indicator the 0/1 indicator acts
as a gate: on active rows the ordinary product is returned (so NaN x 1 = NaN),
while inactive rows are structurally zero (NaN x 0 = 0), because the term is
defined to be zero outside its window rather than missing.  A missing indicator
source, such as a missing ``minutes_since_open``, is not treated as inactive --
it yields NaN because the window cannot be determined.


Extending the spec
------------------
Extend :data:`DEFAULT_INTERACTION_SPEC` with another :class:`Interaction`, or
pass a custom sequence to :func:`add_interactions`.  Add a term only when the
conjunction has an economic rationale and its inputs already exist in the
feature dataset; this is a curated layer, not a pairwise-product generator.
Every split of a model must use the same spec so the design-matrix schema
stays aligned.  If a new entry sets ``centered=True``, fit its state with
:func:`fit_interactions` on training rows and pass that state to every
transform.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from operator import mul
from types import MappingProxyType

import numpy as np
import pandas as pd

#: Trading minutes in the 09:30-16:00 regular session.
SESSION_MINUTES = 390.0

#: Width of the opening window used by ``abs_overnight_gap_x_first30``.
OPENING_WINDOW_MINUTES = 30.0

_OPERATIONS = ("product", "product_indicator")


@dataclass(frozen=True)
class Term:
    """One multiplicative input to an interaction.

    Attributes:
        column: Name of the input column in the feature frame.
        scale: Constant applied to the term before multiplication, after any
            absolute value or centering, e.g. ``1 / 390`` to turn
            ``minutes_since_open`` into session progress.
        absolute: When True, multiply by ``|column|`` instead of the signed
            value.  Used where volatility responds to magnitude rather than
            direction, such as the overnight gap.

    Raises:
        TypeError: If ``column`` is not a non-empty string, ``scale`` is not a
            real number, or ``absolute`` is not a bool.
        ValueError: If ``scale`` is not finite.
    """

    column: str
    scale: float = 1.0
    absolute: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise TypeError("Term.column must be a non-empty string")
        if isinstance(self.scale, bool) or not isinstance(
            self.scale, (int, float, np.integer, np.floating)
        ):
            raise TypeError("Term.scale must be a real number")
        if not np.isfinite(float(self.scale)):
            raise ValueError("Term.scale must be finite")
        if not isinstance(self.absolute, bool):
            raise TypeError("Term.absolute must be a bool")


@dataclass(frozen=True)
class Indicator:
    """A strict one-sided threshold gate on one column.

    The gate is active when ``frame[column] < less_than``.  The comparison is
    strict, so the threshold minute itself is outside the window.

    Raises:
        TypeError: If ``column`` is not a non-empty string or ``less_than`` is
            not a real number.
        ValueError: If ``less_than`` is not finite.
    """

    column: str
    less_than: float

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise TypeError("Indicator.column must be a non-empty string")
        if isinstance(self.less_than, bool) or not isinstance(
            self.less_than, (int, float, np.integer, np.floating)
        ):
            raise TypeError("Indicator.less_than must be a real number")
        if not np.isfinite(float(self.less_than)):
            raise ValueError("Indicator.less_than must be finite")


@dataclass(frozen=True)
class Interaction:
    """One declarative interaction term.

    Attributes:
        name: Output column name in the augmented frame.
        operation: ``"product"`` multiplies ``terms``; ``"product_indicator"``
            multiplies ``terms`` and then applies the 0/1 ``indicator`` gate.
        terms: Numeric inputs, each a :class:`Term`.  A plain product needs at
            least two terms; a gated product needs at least one.
        indicator: Gate for ``"product_indicator"``; must be ``None`` for a
            plain product.
        centered: When True, each term has its training mean subtracted before
            multiplication.  Such an interaction requires a frozen
            :class:`InteractionState` at transform time; see
            :func:`fit_interactions`.

    Raises:
        TypeError: If ``name`` is not a non-empty string, ``terms`` does not
            contain :class:`Term` entries, or ``centered`` is not a bool.
        ValueError: If ``operation`` is unknown, the number of terms is too
            small, or ``indicator`` does not match ``operation``.
    """

    name: str
    operation: str
    terms: tuple[Term, ...]
    indicator: Indicator | None = None
    centered: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise TypeError("Interaction.name must be a non-empty string")
        if self.operation not in _OPERATIONS:
            raise ValueError(
                f"operation must be one of {_OPERATIONS}, got {self.operation!r}"
            )
        if not isinstance(self.centered, bool):
            raise TypeError("Interaction.centered must be a bool")
        terms = tuple(self.terms)
        object.__setattr__(self, "terms", terms)
        if not terms:
            raise ValueError("Interaction.terms must not be empty")
        if not all(isinstance(term, Term) for term in terms):
            raise TypeError("Interaction.terms must contain Term entries")
        if self.operation == "product":
            if len(terms) < 2:
                raise ValueError("a product interaction needs at least two terms")
            if self.indicator is not None:
                raise ValueError("a product interaction must not carry an indicator")
        else:
            if not isinstance(self.indicator, Indicator):
                raise ValueError(
                    "a product_indicator interaction requires an Indicator"
                )

    @property
    def input_columns(self) -> tuple[str, ...]:
        """Every column this interaction reads, terms first then indicator."""
        columns = [term.column for term in self.terms]
        if self.indicator is not None:
            columns.append(self.indicator.column)
        return tuple(columns)


@dataclass(frozen=True)
class InteractionState:
    """Frozen centering constants estimated from training rows only.

    Attributes:
        centers: Column name -> training mean.  A centered interaction
            subtracts these constants from its factors before multiplying.
            Centers are keyed by column, so a centered spec may not mix signed
            and absolute terms on the same column.
        train_rows: Number of rows in the frame passed to
            :func:`fit_interactions`, kept as provenance for reports.

    The mapping is made read-only on construction.  Fit one state on the
    training rows of a split and pass the same object to every later split;
    refitting on validation or test rows would leak their distribution.

    Raises:
        TypeError: If ``centers`` is not a mapping of string column names to
            real numbers, or ``train_rows`` is not a non-negative int.
        ValueError: If a center is not finite or ``train_rows`` is negative.
    """

    centers: Mapping[str, float]
    train_rows: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.centers, Mapping):
            raise TypeError("InteractionState.centers must be a mapping")
        checked: dict[str, float] = {}
        for column, center in self.centers.items():
            if not isinstance(column, str) or not column:
                raise TypeError(
                    "InteractionState.centers keys must be non-empty strings"
                )
            if isinstance(center, bool) or not isinstance(
                center, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    f"InteractionState.centers[{column!r}] must be a real number"
                )
            value = float(center)
            if not np.isfinite(value):
                raise ValueError(f"InteractionState.centers[{column!r}] must be finite")
            checked[column] = value
        object.__setattr__(self, "centers", MappingProxyType(checked))
        if isinstance(self.train_rows, bool) or not isinstance(self.train_rows, int):
            raise TypeError("InteractionState.train_rows must be an int")
        if self.train_rows < 0:
            raise ValueError("InteractionState.train_rows must not be negative")


#: The canonical interaction layer: four economically motivated terms.
#:
#: The ``rv15m_x_xasset_logrv`` entry is centered, so it needs an
#: :class:`InteractionState` fitted on training rows; the other three are
#: stateless.  Extend with ``(*DEFAULT_INTERACTION_SPEC, my_interaction)``
#: rather than editing the default in place, so notebooks can be explicit
#: about the spec they used.
DEFAULT_INTERACTION_SPEC: tuple[Interaction, ...] = (
    Interaction(
        name="rv15m_x_sessionprog",
        operation="product",
        terms=(
            Term("rv_15m"),
            Term("minutes_since_open", scale=1.0 / SESSION_MINUTES),
        ),
    ),
    Interaction(
        name="abs_overnight_gap_x_first30",
        operation="product_indicator",
        terms=(Term("overnight_gap_ret", absolute=True),),
        indicator=Indicator(
            column="minutes_since_open", less_than=OPENING_WINDOW_MINUTES
        ),
    ),
    Interaction(
        name="rv15m_x_xasset_logrv",
        operation="product",
        terms=(Term("rv_15m"), Term("xasset_logrv_mean")),
        centered=True,
    ),
    Interaction(
        name="volume_tod_ratio_x_spread_z",
        operation="product",
        terms=(Term("volume_tod_ratio"), Term("spread_zscore_15m")),
    ),
)


def fit_interactions(
    train_frame: pd.DataFrame,
    *,
    spec: Sequence[Interaction] | None = None,
) -> InteractionState:
    """Estimate and freeze centering constants from TRAINING rows.

    Only the centered entries of ``spec`` need constants; plain products are
    stateless and contribute nothing to the returned state.  Each center is
    the mean of the term's column over the non-missing rows of ``train_frame``
    (the absolute value is used for ``absolute=True`` terms).

    Fit one state on the training rows of a walk-forward split, then pass that
    same frozen object to every validation and test transform.  Refitting on
    those rows would leak their distribution into the design matrix.

    Args:
        train_frame: Training rows only.
        spec: Interaction definitions to fit.  Defaults to
            :data:`DEFAULT_INTERACTION_SPEC`.

    Returns:
        A frozen :class:`InteractionState` carrying one center per centered
        input column and the number of training rows.

    Raises:
        TypeError: If ``train_frame`` is not a DataFrame, ``spec`` is invalid,
            or an input column is not numeric.
        ValueError: If a centered column has no finite non-missing training
            value.
        KeyError: If an input column is missing.
    """
    if not isinstance(train_frame, pd.DataFrame):
        raise TypeError("train_frame must be a pandas DataFrame")
    interactions = _resolve_spec(spec)
    _check_input_columns(train_frame, interactions)

    centers: dict[str, float] = {}
    for item in interactions:
        if not item.centered:
            continue
        for term in item.terms:
            if term.column in centers:
                continue
            values = _term_values(train_frame, term)
            center = values.mean(skipna=True)
            if pd.isna(center) or not np.isfinite(float(center)):
                raise ValueError(
                    f"cannot fit center for interaction {item.name!r}: training "
                    f"column {term.column!r} has no finite non-missing values"
                )
            centers[term.column] = float(center)
    return InteractionState(centers=centers, train_rows=len(train_frame))


def add_interactions(
    frame: pd.DataFrame,
    *,
    spec: Sequence[Interaction] | None = None,
    state: InteractionState | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Append the canonical interaction columns to a copy of ``frame``.

    The input frame is never modified.  Each interaction is computed from
    same-row inputs only, so the result carries no forward-looking
    information.  Output columns are written in spec order and overwrite any
    existing column of the same name, which makes repeated calls with the same
    state idempotent.

    Centered entries need the frozen training centers in ``state``.  Without a
    state they raise rather than falling back to the uncentered product or
    fitting on the rows being transformed.

    Args:
        frame: Feature frame with one row per (asset, minute).  It must
            contain every input column named by the spec; raw panels do not
            carry the assembled feature columns and are rejected with an
            error that says which interactions the missing columns disable.
        spec: Interaction definitions to apply, in output-column order.
            Defaults to :data:`DEFAULT_INTERACTION_SPEC`.
        state: Frozen centers from :func:`fit_interactions` on training rows.
            Required when the spec contains a centered entry.

    Returns:
        ``(augmented, new_columns)`` where ``augmented`` is a copy of
        ``frame`` with the interaction columns appended as float64 and
        ``new_columns`` lists their names in spec order.

    Raises:
        TypeError: If ``frame`` is not a DataFrame, ``spec`` contains a
            non-:class:`Interaction` entry, ``state`` is not an
            :class:`InteractionState`, or an input column is not numeric.
        ValueError: If the spec defines duplicate output names, a centered
            entry has no state, or the state lacks a required center.
        KeyError: If an input column is missing; the message names every
            missing column and the interactions it disables.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    interactions = _resolve_spec(spec)
    _check_input_columns(frame, interactions)

    centered = [item for item in interactions if item.centered]
    if state is not None and not isinstance(state, InteractionState):
        raise TypeError(
            "state must be an InteractionState returned by fit_interactions"
        )
    if centered:
        if state is None:
            names = ", ".join(repr(item.name) for item in centered)
            raise ValueError(
                f"centered interaction(s) {names} need frozen training centers: "
                "call fit_interactions(train_frame) and pass state=...; fitting "
                "centers on the frame being transformed would leak evaluation "
                "statistics."
            )
        missing_centers = sorted(
            {
                term.column
                for item in centered
                for term in item.terms
                if term.column not in state.centers
            }
        )
        if missing_centers:
            raise ValueError(
                "state has no centers for interaction input column(s) "
                f"{missing_centers}; refit it with fit_interactions on training "
                "rows for this spec."
            )

    augmented = frame.copy()
    names = [item.name for item in interactions]
    for item in interactions:
        values = _interaction_values(frame, item, state)
        augmented[item.name] = values.to_numpy(dtype="float64")
    return augmented, names


def _resolve_spec(
    spec: Sequence[Interaction] | None,
) -> tuple[Interaction, ...]:
    """Validate an interaction spec and return it as a tuple."""
    if spec is None:
        return DEFAULT_INTERACTION_SPEC
    if isinstance(spec, Interaction):
        raise TypeError(
            "spec must be a sequence of Interaction entries, not a single Interaction"
        )
    interactions = tuple(spec)
    for position, item in enumerate(interactions):
        if not isinstance(item, Interaction):
            raise TypeError(f"spec entry {position} is not an Interaction: {item!r}")
    names = [item.name for item in interactions]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"spec defines duplicate interaction columns: {duplicates}")

    # Centers are stored per column, so one column cannot be centered both
    # signed and absolute: the two means differ.
    center_modes: dict[str, bool] = {}
    for item in interactions:
        if not item.centered:
            continue
        for term in item.terms:
            previous = center_modes.setdefault(term.column, term.absolute)
            if previous != term.absolute:
                raise ValueError(
                    "centered spec mixes signed and absolute terms on column "
                    f"{term.column!r}; centers are keyed by column"
                )
    return interactions


def _check_input_columns(
    frame: pd.DataFrame, interactions: Sequence[Interaction]
) -> None:
    """Raise a descriptive KeyError when spec inputs are absent."""
    disabled: dict[str, list[str]] = {}
    for item in interactions:
        for column in item.input_columns:
            disabled.setdefault(column, [])
            if item.name not in disabled[column]:
                disabled[column].append(item.name)
    missing = [column for column in disabled if column not in frame.columns]
    if missing:
        details = "; ".join(
            f"{column!r} disables {', '.join(disabled[column])}" for column in missing
        )
        raise KeyError(
            "frame is missing input columns required by the interaction "
            f"spec: {details}. These interactions are defined on the "
            "assembled feature dataset; raw panels do not carry the required "
            "feature columns."
        )


def _term_values(frame: pd.DataFrame, term: Term) -> pd.Series:
    """Return one term's column as float64, optionally taking ``|x|``."""
    values = _numeric_column(frame, term.column)
    if term.absolute:
        values = values.abs()
    return values


def _interaction_values(
    frame: pd.DataFrame,
    interaction: Interaction,
    state: InteractionState | None,
) -> pd.Series:
    """Evaluate one interaction against the original frame, row by row."""
    terms = []
    for term in interaction.terms:
        values = _term_values(frame, term)
        if interaction.centered:
            if state is None:
                raise ValueError(
                    f"centered interaction {interaction.name!r} requires a "
                    "fitted InteractionState"
                )
            values = values - state.centers[term.column]
        terms.append(values * float(term.scale))
    product = reduce(mul, terms)
    if interaction.indicator is None:
        return product

    source = _numeric_column(frame, interaction.indicator.column)
    indicator = (source < interaction.indicator.less_than).astype("float64")
    indicator = indicator.where(source.notna(), np.nan)
    gated = product * indicator
    # Structural zero outside the window: NaN x 0 = 0.  A missing indicator
    # source stays NaN above because ``indicator`` is NaN, not zero.
    return gated.mask(indicator == 0.0, 0.0)


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return ``frame[column]`` as a float64 Series aligned to the frame."""
    values = frame[column]
    if not isinstance(values, pd.Series):
        raise TypeError(f"frame has duplicate column labels for {column!r}")
    try:
        return values.astype("float64")
    except (TypeError, ValueError) as exc:
        raise TypeError(f"interaction input column {column!r} must be numeric") from exc
