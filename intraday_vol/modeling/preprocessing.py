"""Fold-safe preprocessing for intraday volatility design matrices.

:func:`intraday_vol.modeling.support.build_design_matrix` deliberately keeps
feature NaNs: XGBoost consumes them natively, but a linear model cannot, and
even tree users usually want standardized columns. Without one canonical layer
every teammate hand-rolls imputation and scaling inside the fold loop, which is
exactly where two bugs are born: a scaler fitted on the validation rows (the
classic leak) and per-model row/column misalignment.

The fitting discipline is the whole point of this module. Every number that
``transform`` applies -- the per-column median, the center and spread of the
active scaler, the clipping quantiles, the binary/categorical masks, and the
NaN rates that decide which missing-value indicators exist -- is estimated
from the rows passed to :func:`fit_preprocessor` and then frozen. Those rows
must be TRAINING rows only. A mean or standard deviation fitted on the full
panel already contains the validation month's distribution, so validation
scores look better than the model can ever be out of time; the walk-forward
folds that define the train masks live in
:mod:`intraday_vol.validation.walk_forward`. The usual call is::

    import numpy as np
    import pandas as pd
    from intraday_vol.modeling.preprocessing import fit_preprocessor
    from intraday_vol.modeling.support import build_design_matrix
    from intraday_vol.validation.walk_forward import (
        monthly_walk_forward_splits,
    )

    index = pd.DatetimeIndex(
        list(pd.date_range("2023-12-28 09:30", periods=60, freq="min"))
        + list(pd.date_range("2024-01-02 09:30", periods=60, freq="min"))
    ).tz_localize("America/New_York")
    frame = pd.DataFrame(
        {
            "asset": "AAA",
            "ret_1m": np.linspace(-0.01, 0.01, 120, dtype=np.float32),
            "target_h5": np.zeros(120, dtype=np.float32),
            "target_valid_h5": np.ones(120, dtype=bool),
        },
        index=index,
    )
    feature_cols = ["ret_1m"]
    X, y, meta = build_design_matrix(frame, feature_cols, 5)
    folds = monthly_walk_forward_splits(
        pd.DatetimeIndex(meta["timestamp"]), val_months=["2024-01"]
    )
    fold = folds[0]
    pre = fit_preprocessor(X[fold.train_mask], feature_cols)
    X_train = pre.transform(X[fold.train_mask])
    X_val = pre.transform(X[fold.val_mask])

``transform`` itself is row-independent: it only applies the frozen state and
computes the ``_wasnan`` indicators from the row in front of it, never from a
batch statistic. Transforming one row at a time therefore gives bit-for-bit
the same numbers as transforming the whole fold in one call, which is what
makes it safe to score a stream of rows or to reorder them.

Scaling is robust by default. Intraday activity features are heavy-tailed: in
one two-month sample ``volume_tod_ratio`` has a median of 0.53 and an IQR of
1.05 but a maximum of 221, so a handful of illiquid minutes sit hundreds of
IQRs from the bulk while also inflating the training standard deviation. A
mean/std scaler is therefore not a neutral choice here: it both fails to
contain the outliers and lets them define the scale for every ordinary minute.
The default ``scaler="robust"`` centers on the training median and scales by
the training interquartile range (IQR = q75 - q25), which an outlier moves only
slightly; ``scaler="standard"`` keeps the mean/std behaviour for comparison.
Robust scaling has one dangerous edge case: a sparse zero-inflated column
(say, ``abs_overnight_gap_x_first30``, zero on 92% of rows and continuous when
nonzero) has an IQR of zero even though it varies. Such a column is NOT
treated as binary or passed through; it falls back to the training mean/std so
that it is scaled on the same footing as every other column, and the fallback
is recorded in ``notes``. Only genuinely constant columns are dropped, because
a constant cannot be scaled and is collinear with an intercept. Quantile
clipping (``clip_quantiles``) is applied after either scaler as a second line
of defense.

Missing-value indicators are deduplicated, then rank-pruned. Features built
from the same rolling window go NaN on exactly the same rows, so appending one
``_wasnan`` column per feature would emit several byte-identical indicator
columns -- perfectly collinear, which makes plain OLS singular. Instead, one
indicator is kept per distinct training missingness pattern, named after the
first feature exhibiting that pattern, and the ``indicator_patterns_`` mapping
records which features share it. Distinct patterns can still be exact linear
combinations of one another (a 15-minute warmup indicator is the sum of its
first-5 and next-10-minute parts, for example), so after deduplication the
indicators are visited in feature order and greedily kept only when they add
rank to the intercept plus the indicators already kept. Dropped indicators are
recorded in ``dropped_indicator_columns_``/``dropped_indicator_patterns_`` and
in ``notes``. At transform time a kept indicator fires when any feature in its
group is missing on that row.

The state object is frozen. Only columns whose observed training values are
exactly ``{0.0, 1.0}`` pass through unscaled (the staleness flags, for
example): they are detected from the data, never from their names, and a
z-score would turn a flag into an unreadable continuous variable. Every other
varying column is scaled. A constant column (including an all-NaN column,
which is imputed with ``0.0`` first) is dropped from the output and recorded
in ``constant_columns_``/``all_nan_columns_``/``notes``: it carries no
information, cannot be divided by a zero spread, and would be exactly
collinear with a model intercept. The decision is made on the training rows
only.

Categorical columns are one-hot encoded, but only when declared by name via
``categorical`` (default ``("day_of_week",)``). A numeric weekday otherwise
enters a linear model as a Monday-Friday trend, which is not what the calendar
effect means; ``<name>_<value>`` columns let the model give every level its own
coefficient. Auto-detecting categoricals from a small number of distinct
integer values is unsafe in walk-forward use: the set of values seen in one
training window can be a strict subset of later windows (``xasset_count``
gains levels when a new asset lists), so a column that looks categorical in
the first fold would encode later values as all-zero dummies -- silent
information loss and a design matrix that changes meaning across folds. Names
are therefore explicit, and a declared categorical with ``k`` training levels
emits ``k - 1`` dummies by default (``drop_first=True``), dropping the first
level as the reference so the dummies plus an intercept are not collinear (the
dummy trap). ``drop_first=False`` keeps all ``k`` dummies for models without an
intercept. With ``scale=False`` no encoding is performed: tree users get the
raw codes.

Standardized columns are clipped to train-fitted quantile bounds (0.1% and
99.9% by default, ``clip_quantiles`` configurable, ``None`` disables). The
bounds are fitted on the training rows only, exactly like the center and
spread, and are mapped through those statistics so the clip happens after
scaling. Binary, one-hot, and passthrough columns are never clipped.

When both steps are enabled the order is imputation then scaling: a missing
entry becomes the training median and is then centered and scaled. The
statistics are deliberately estimated on the observed values only, so
switching imputation on or off does not move them. ``scale=False`` and
``impute=False`` disable their step independently: XGBoost users usually want
raw NaNs and raw magnitudes.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_MISSING_INDICATOR_SUFFIX = "_wasnan"
_DEFAULT_CLIP_QUANTILES = (0.001, 0.999)
_SCALER_MODES = ("standard", "robust")
_DEFAULT_CATEGORICAL = ("day_of_week",)


def _as_float32_matrix(values: object, *, name: str) -> np.ndarray:
    """Return ``values`` as a 2-D float32 array, rejecting anything else."""
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be a 2-D array of shape (n_rows, n_features), "
            f"got {array.ndim} dimension(s)"
        )
    if np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError(f"{name} must be a real-valued array, not complex")
    try:
        return array.astype(np.float32, copy=True)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric array") from exc


def _validate_feature_names(
    feature_names: Sequence[str], n_features: int
) -> list[str]:
    """Return feature names as a list after length and uniqueness checks."""
    if isinstance(feature_names, str):
        raise TypeError("feature_names must be a sequence of names, not a string")
    names = list(feature_names)
    if len(names) != n_features:
        raise ValueError(
            f"feature_names has {len(names)} entries but X_train has "
            f"{n_features} column(s)"
        )
    if any(not isinstance(name, str) for name in names):
        raise TypeError("feature_names must contain only strings")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must not contain duplicate names")
    return names


def _validate_nan_indicator_threshold(value: float) -> float:
    """Return the indicator threshold as a float in [0, 1]."""
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError("nan_indicator_threshold must be a real number") from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("nan_indicator_threshold must be between 0 and 1")
    return threshold


def _validate_clip_quantiles(
    value: Sequence[float] | None,
) -> tuple[float, float] | None:
    """Return validated ``(low, high)`` clipping quantiles, or None."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise TypeError("clip_quantiles must be a (low, high) pair or None")
    try:
        pair = tuple(value)
    except TypeError as exc:
        raise TypeError("clip_quantiles must be a (low, high) pair or None") from exc
    if len(pair) != 2:
        raise ValueError("clip_quantiles must contain exactly two quantiles")
    try:
        low, high = float(pair[0]), float(pair[1])
    except (TypeError, ValueError) as exc:
        raise TypeError("clip_quantiles must contain real numbers") from exc
    if not (0.0 <= low <= 1.0 and 0.0 <= high <= 1.0):
        raise ValueError("clip_quantiles must lie between 0 and 1")
    if low > high:
        raise ValueError("clip_quantiles lower bound must not exceed the upper")
    return (low, high)


def _validate_categorical(
    value: Sequence[str] | None, names: Sequence[str]
) -> tuple[str, ...]:
    """Return the declared categorical columns, defaulting to day_of_week.

    ``None`` selects the module default filtered to the columns actually
    present, so fitting on a feature subset does not fail. An explicit list is
    validated strictly: an unknown name is almost always a typo and would
    silently disable the encoding.
    """
    if value is None:
        return tuple(name for name in _DEFAULT_CATEGORICAL if name in names)
    if isinstance(value, (str, bytes)):
        raise TypeError("categorical must be a sequence of column names")
    try:
        declared = tuple(value)
    except TypeError as exc:
        raise TypeError(
            "categorical must be a sequence of column names"
        ) from exc
    for name in declared:
        if not isinstance(name, str):
            raise TypeError("categorical must contain only column names")
    if len(set(declared)) != len(declared):
        raise ValueError("categorical must not contain duplicates")
    missing = [name for name in declared if name not in names]
    if missing:
        raise ValueError(
            f"categorical columns are not in feature_names: {missing}"
        )
    return declared


def _validate_drop_first(value: bool) -> bool:
    """Return ``drop_first`` after requiring a real bool."""
    if not isinstance(value, bool):
        raise TypeError("drop_first must be a bool")
    return value


def _format_level(level: float) -> str:
    """Format a numeric category level for an output column name."""
    numeric = float(level)
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:g}"


def _prune_dependent_indicators(
    patterns: dict[str, tuple[str, ...]],
    nan_mask: np.ndarray,
    names: Sequence[str],
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Greedily drop indicators that add no rank to intercept + kept ones.

    Indicators are visited in feature order (the insertion order of
    ``patterns``), so the result is deterministic. A modified Gram-Schmidt
    basis starts with the intercept: a constant indicator, or one that is an
    exact linear combination of the intercept and earlier indicators, is
    dropped. Distinct 0/1 patterns can be dependent (a 15-minute warmup
    indicator equals the sum of its 5- and 10-minute parts), and such a column
    makes an OLS design matrix singular exactly like a duplicate would.
    """
    feature_index = {name: index for index, name in enumerate(names)}
    n_rows = nan_mask.shape[0]
    kept: dict[str, tuple[str, ...]] = {}
    dropped: dict[str, tuple[str, ...]] = {}
    basis: list[np.ndarray] = [np.full(n_rows, 1.0 / np.sqrt(n_rows))]
    for indicator_name, group in patterns.items():
        missing = np.zeros(n_rows, dtype=bool)
        for name in group:
            missing |= nan_mask[:, feature_index[name]]
        column = missing.astype(np.float64)
        residual = column.copy()
        # Two Gram-Schmidt passes keep the basis orthonormal enough to make
        # the exact-dependency test reliable on long columns.
        for _ in range(2):
            for vector in basis:
                residual -= vector * float(vector @ residual)
        norm = float(np.sqrt(residual @ residual))
        reference = float(np.sqrt(column @ column))
        if norm > 1e-8 * max(1.0, reference):
            basis.append(residual / norm)
            kept[indicator_name] = group
        else:
            dropped[indicator_name] = group
    return kept, dropped


def _validate_scaler(value: str) -> str:
    """Return the scaler mode after validation."""
    if not isinstance(value, str):
        raise TypeError("scaler must be 'standard' or 'robust'")
    if value not in _SCALER_MODES:
        raise ValueError(
            f"scaler must be one of {_SCALER_MODES}, got {value!r}"
        )
    return value


@dataclass(frozen=True, eq=False)
class Preprocessor:
    """Frozen imputation/scaling state fitted on training rows only.

    Instances are created by :func:`fit_preprocessor`; constructing one by hand
    bypasses the validation and is not supported. The dataclass is frozen, so
    the fitted statistics cannot be replaced accidentally inside a fold loop.
    Equality is identity (``eq=False``) because the state holds NumPy arrays.

    Attributes:
        feature_names_: Input feature names, in the order of ``transform``'s
            input columns.
        output_names: Output column names. The feature block comes first: a
            plain feature contributes one column, a declared categorical
            contributes one ``<name>_<value>`` dummy per non-reference training
            level, and a dropped constant column contributes none. One
            rank-pruned ``<name>_wasnan`` column per independent training
            missingness pattern follows the feature block.
        means_: Per-feature mean of the observed training values. NaN for an
            all-NaN column. Kept for introspection and used by
            ``scaler="standard"`` and by the zero-IQR fallback;
            ``centers_`` is what ``transform`` applies.
        stds_: Per-feature population standard deviation (``ddof=0``) of the
            observed training values. NaN for an all-NaN column.
        centers_: Per-feature center actually applied by ``transform``: the
            mean under ``scaler="standard"``, the median under
            ``scaler="robust"`` (except a zero-IQR fallback column, which uses
            the mean).
        scales_: Per-feature scale actually applied by ``transform``: the
            standard deviation under ``scaler="standard"``, the interquartile
            range (q75 - q25) under ``scaler="robust"``. A non-binary column
            whose training IQR is zero falls back to its standard deviation so
            a sparse zero-inflated column is still scaled.
        medians_: Per-feature training medians. Used for imputation, for robust
            centering, and for the all-NaN fallback of ``0.0``.
        scale_mask_: Boolean mask over ``feature_names_``; True where the
            column is scaled by ``transform``.
        keep_mask_: Boolean mask over ``feature_names_``; True where the
            column appears in the output feature block. Constant columns are
            dropped when ``scale=True`` (they cannot be scaled and are
            collinear with an intercept); with ``scale=False`` every column is
            kept.
        clip_mask_: Boolean mask over ``feature_names_``; True where the
            scaled column is clipped to its frozen bounds.
        clip_low_: Per-feature lower clipping bound in scaled space; NaN where
            the column is not clipped.
        clip_high_: Per-feature upper clipping bound in scaled space; NaN where
            the column is not clipped.
        indicator_mask_: Boolean mask over ``feature_names_``; True where the
            feature's training NaN rate exceeded ``nan_indicator_threshold``.
            Indicators in ``output_names`` are deduplicated by pattern and
            rank-pruned, so this mask can be True for features that share an
            emitted indicator or whose indicator was dropped as redundant.
        indicator_patterns_: Mapping from each emitted ``_wasnan`` column name
            to the feature names whose training missingness pattern it
            represents, after deduplication and rank pruning. The first feature
            of each group supplies the name.
        dropped_indicator_patterns_: Mapping for indicators dropped by the
            rank-pruning step: each was an exact linear combination of the
            intercept and the indicators kept before it.
        dropped_indicator_columns_: Names of the rank-pruned indicators, in the
            order they were dropped.
        one_hot_levels_: Mapping from each declared categorical feature to its
            sorted training levels; the feature is absent when it was not
            encoded (for example ``scale=False``).
        one_hot_reference_levels_: Mapping from each declared categorical
            feature to the first training level, which ``drop_first`` omits
            from the output.
        binary_columns_: Feature names detected as binary in training (their
            observed values are exactly ``{0.0, 1.0}``); passed through
            unscaled.
        constant_columns_: Feature names whose observed training values are
            constant (including all-NaN columns); dropped from the output when
            ``scale=True``.
        all_nan_columns_: Feature names with no observed training value.
        one_hot_columns_: Feature names that were one-hot encoded.
        notes: Human-readable record of every column handled by a fallback
            rule, plus any disabled step.
        scale: Whether scaling was requested at fit time.
        impute: Whether imputation was requested at fit time.
        scaler: ``"standard"`` (mean/std) or ``"robust"`` (median/IQR).
        nan_indicator_threshold: Fraction above which a ``_wasnan`` column is
            considered.
        clip_quantiles: ``(low, high)`` training quantiles used for clipping,
            or None when clipping is disabled.
        categorical_columns_: Categorical column names declared at fit time
            (after applying the default), whether or not they were encoded.
        drop_first: Whether the first training level of each categorical was
            dropped as the reference.
    """

    feature_names_: tuple[str, ...]
    output_names: list[str]
    means_: np.ndarray
    stds_: np.ndarray
    centers_: np.ndarray
    scales_: np.ndarray
    medians_: np.ndarray
    scale_mask_: np.ndarray
    keep_mask_: np.ndarray
    clip_mask_: np.ndarray
    clip_low_: np.ndarray
    clip_high_: np.ndarray
    indicator_mask_: np.ndarray
    indicator_patterns_: dict[str, tuple[str, ...]]
    dropped_indicator_patterns_: dict[str, tuple[str, ...]]
    dropped_indicator_columns_: tuple[str, ...]
    one_hot_levels_: dict[str, tuple[float, ...]]
    one_hot_reference_levels_: dict[str, float]
    binary_columns_: tuple[str, ...]
    constant_columns_: tuple[str, ...]
    all_nan_columns_: tuple[str, ...]
    one_hot_columns_: tuple[str, ...]
    notes: tuple[str, ...]
    scale: bool
    impute: bool
    scaler: str
    nan_indicator_threshold: float
    clip_quantiles: tuple[float, float] | None
    categorical_columns_: tuple[str, ...]
    drop_first: bool

    def __post_init__(self) -> None:
        """Make the fitted arrays read-only so a fold loop cannot mutate them."""
        for name in (
            "means_",
            "stds_",
            "centers_",
            "scales_",
            "medians_",
            "scale_mask_",
            "keep_mask_",
            "clip_mask_",
            "clip_low_",
            "clip_high_",
            "indicator_mask_",
        ):
            getattr(self, name).setflags(write=False)

    @property
    def dropped(self) -> tuple[str, ...]:
        """Alias for ``all_nan_columns_``: entirely-NaN training columns."""
        return self.all_nan_columns_

    @property
    def zero_variance_columns_(self) -> tuple[str, ...]:
        """Alias for ``constant_columns_``: zero training variance."""
        return self.constant_columns_

    @property
    def n_features(self) -> int:
        """Number of input feature columns."""
        return len(self.feature_names_)

    @property
    def n_outputs(self) -> int:
        """Number of columns returned by :meth:`transform`."""
        return len(self.output_names)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the frozen state to rows, returning a float32 matrix.

        The computation is row-independent: every output element depends only
        on the corresponding input row and the frozen fit-time statistics, so
        transforming rows one at a time gives the same result as transforming
        them in one batch, in any order.

        Missing inputs of scaled and passthrough columns are replaced by the
        frozen per-column median when imputation was enabled; otherwise they
        stay NaN. Scaled columns are centered and divided by the frozen center
        and spread (median/IQR for ``scaler="robust"``, mean/std for
        ``scaler="standard"``, and mean/std for a zero-IQR fallback column) and
        then clipped to the frozen quantile bounds. Binary columns pass through
        unscaled; constant columns are not part of the output when
        ``scale=True``. One-hot columns encode the observed value, so a missing
        value -- and the dropped reference level when ``drop_first`` is True --
        produces all-zero dummies; imputing a category with a median would
        invent a level. The rank-pruned ``_wasnan`` indicator columns follow the
        feature block and are computed from this row's NaNs (any missing member
        of an indicator group fires it), never from batch statistics.

        Args:
            X: Rows to transform, shape ``(n_rows, len(feature_names_))``.

        Returns:
            A float32 array of shape ``(n_rows, len(output_names))``.

        Raises:
            ValueError: If ``X`` is not 2-D or has the wrong number of columns.
            TypeError: If ``X`` is not a real-valued numeric array.
        """
        values = np.asarray(X)
        if values.ndim != 2:
            raise ValueError(
                "X must be a 2-D array of shape (n_rows, n_features), "
                f"got {values.ndim} dimension(s)"
            )
        if values.shape[1] != self.n_features:
            raise ValueError(
                f"X has {values.shape[1]} column(s) but the preprocessor was "
                f"fitted on {self.n_features}"
            )
        if np.issubdtype(values.dtype, np.complexfloating):
            raise TypeError("X must be a real-valued array, not complex")
        try:
            values = values.astype(np.float32, copy=False)
        except (TypeError, ValueError) as exc:
            raise TypeError("X must be a numeric array") from exc

        n_rows = values.shape[0]
        output = np.empty((n_rows, self.n_outputs), dtype=np.float32)
        nan_mask = np.isnan(values)

        next_column = 0
        for column_index in range(self.n_features):
            if not self.keep_mask_[column_index]:
                continue
            name = self.feature_names_[column_index]
            column = values[:, column_index]
            levels = self.one_hot_levels_.get(name)
            if levels is not None:
                # Categorical: encode the observed value; NaN matches no level.
                encoded_levels = levels[1:] if self.drop_first else levels
                for level in encoded_levels:
                    output[:, next_column] = column == level
                    next_column += 1
                continue

            if self.impute:
                filled = np.where(
                    nan_mask[:, column_index],
                    self.medians_[column_index],
                    column,
                ).astype(np.float64)
            else:
                filled = column.astype(np.float64)
            if self.scale_mask_[column_index]:
                scaled = (
                    filled - self.centers_[column_index]
                ) / self.scales_[column_index]
                if self.clip_mask_[column_index]:
                    scaled = np.clip(
                        scaled,
                        self.clip_low_[column_index],
                        self.clip_high_[column_index],
                    )
                output[:, next_column] = scaled
            else:
                output[:, next_column] = filled
            next_column += 1

        feature_index = {
            name: index for index, name in enumerate(self.feature_names_)
        }
        for group in self.indicator_patterns_.values():
            missing = np.zeros(n_rows, dtype=bool)
            for name in group:
                missing |= nan_mask[:, feature_index[name]]
            output[:, next_column] = missing
            next_column += 1
        return output


def fit_preprocessor(
    X_train: np.ndarray,
    feature_names: Sequence[str],
    *,
    scale: bool = True,
    impute: bool = True,
    nan_indicator_threshold: float = 0.01,
    clip_quantiles: Sequence[float] | None = _DEFAULT_CLIP_QUANTILES,
    scaler: str = "robust",
    categorical: Sequence[str] | None = None,
    drop_first: bool = True,
) -> Preprocessor:
    """Fit a frozen imputation/scaling state on TRAINING rows only.

    This is the canonical preprocessing layer for the intraday design matrix.
    Pass the training rows of one walk-forward fold -- never the validation
    rows and never the full panel. A median, center, spread, clipping bound, or
    one-hot level set that saw the validation month leaks its distribution into
    the model and inflates out-of-sample scores; the fold masks that select the
    training rows are built by
    :mod:`intraday_vol.validation.walk_forward`.

    The fitted state is returned frozen. Fitting twice on the same training
    rows gives bitwise-identical statistics, and ``transform`` never consults
    the rows it is given for anything but the per-row ``_wasnan`` indicators.

    Args:
        X_train: Training rows only, shape ``(n_rows, n_features)``, typically
            ``build_design_matrix(...)[0][train_mask]``. NaNs are expected.
        feature_names: Column names aligned to ``X_train``'s columns.
        scale: When True (default), scale every varying non-binary column,
            one-hot encode the declared categorical columns, and drop constant
            columns (they cannot be scaled and are collinear with an
            intercept). When False, magnitudes and raw category codes pass
            through untouched, which is what tree models want.
        impute: When True (default), replace missing values with the training
            column median for scaled and passthrough columns. When False, NaNs
            pass through, which is what tree models that handle missing values
            natively want. One-hot columns always encode the observed value and
            leave a missing value as all-zero dummies.
        nan_indicator_threshold: Consider a ``<name>_wasnan`` column for every
            feature whose training NaN rate is STRICTLY greater than this
            fraction (default 0.01, i.e. one percent). At exactly the threshold
            no indicator is considered. Features with identical training
            missingness patterns share a single emitted indicator, and
            indicators that add no rank to the intercept plus the ones already
            kept are dropped.
        clip_quantiles: ``(low, high)`` training quantiles used to clip scaled
            columns, default ``(0.001, 0.999)``. Pass ``None`` to disable
            clipping. Binary, one-hot, and passthrough columns are never
            clipped.
        scaler: ``"robust"`` (default) centers on the training median and
            scales by the training interquartile range; ``"standard"`` uses the
            mean and population standard deviation. Robust is the default
            because intraday activity features are heavy-tailed and a few
            illiquid minutes would otherwise define the scale for every
            ordinary minute. A non-binary column whose IQR is zero (a sparse
            zero-inflated feature, for example) falls back to its training
            mean/std rather than passing through unscaled.
        categorical: Column names to one-hot encode, default ``None``, which
            means ``("day_of_week",)`` filtered to the columns present. An
            explicit sequence is validated strictly: every name must be a
            feature. Categoricals are declared by name on purpose. Detecting
            them from a small number of distinct integer values is unsafe in
            walk-forward use because the value set drifts across time:
            ``xasset_count`` gains levels when an asset lists, so a column that
            looks categorical in an early fold would encode later values as
            all-zero dummies -- silent information loss and a design matrix
            that changes meaning across folds. Every column not declared here,
            including low-cardinality integer codes, is scaled numerically.
        drop_first: When True (default), drop the first training level of each
            categorical and emit ``k - 1`` dummies, so the dummies plus an
            intercept are not collinear (the dummy trap). Set False to keep all
            ``k`` dummies for models fitted without an intercept.

    Returns:
        A frozen :class:`Preprocessor`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If ``X_train`` is empty or not 2-D, if ``feature_names``
            does not match its column count or contains duplicates, if a
            threshold, quantile, scaler mode, categorical name, or drop-first
            flag is invalid, or if generated output column names collide.
    """
    values = _as_float32_matrix(X_train, name="X_train")
    if values.shape[0] == 0:
        raise ValueError("X_train must contain at least one training row")
    names = _validate_feature_names(feature_names, values.shape[1])
    threshold = _validate_nan_indicator_threshold(nan_indicator_threshold)
    clip = _validate_clip_quantiles(clip_quantiles)
    scaler_mode = _validate_scaler(scaler)
    categorical_names = _validate_categorical(categorical, names)
    drop_reference = _validate_drop_first(drop_first)

    values64 = values.astype(np.float64)
    nan_mask = np.isnan(values64)
    nan_counts = nan_mask.sum(axis=0)
    nan_rates = nan_counts / values64.shape[0]

    with warnings.catch_warnings():
        # All-NaN columns are handled explicitly below; nan-aware reductions
        # would warn about them.
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(values64, axis=0)
        means = np.nanmean(values64, axis=0)
        stds = np.nanstd(values64, axis=0, ddof=0)
        quartiles = np.nanquantile(values64, (0.25, 0.75), axis=0)
    medians = medians.copy()
    all_nan = nan_counts == values64.shape[0]
    medians[all_nan] = 0.0
    iqrs = np.asarray(quartiles[1] - quartiles[0], dtype=np.float64)

    # Binary detection is data-driven and exact: observed (non-NaN) values are
    # {0.0, 1.0} and nothing else. A sparse continuous column that happens to
    # be mostly zero is NOT binary.
    binary = np.zeros(len(names), dtype=bool)
    for column_index in range(len(names)):
        observed = values64[~nan_mask[:, column_index], column_index]
        if observed.size and np.array_equal(
            np.unique(observed), np.array([0.0, 1.0])
        ):
            binary[column_index] = True

    # A constant column cannot be scaled: dividing by a zero spread emits
    # inf/NaN, and centering it carries no information. It is collinear with an
    # intercept, so it is dropped from the scaled output (and recorded). With
    # scale=False the raw column is kept for trees.
    constant = np.isnan(stds) | (stds == 0.0)

    # One-hot encoding is applied only to declared categorical columns, and
    # only in scaled mode: scale=False is the raw-code mode for trees.
    one_hot_levels: dict[str, tuple[float, ...]] = {}
    if scale:
        categorical_set = set(categorical_names)
        for column_index, name in enumerate(names):
            if name not in categorical_set or constant[column_index]:
                continue
            observed = values64[~nan_mask[:, column_index], column_index]
            one_hot_levels[name] = tuple(
                float(level) for level in np.unique(observed)
            )
    one_hot = np.array([name in one_hot_levels for name in names], dtype=bool)

    # The center and spread that transform will actually apply. Both are fitted
    # on observed training values only, so enabling imputation never moves them.
    fallback = np.zeros(len(names), dtype=bool)
    if scaler_mode == "standard":
        centers = means.copy()
        scales = stds.copy()
    else:
        centers = medians.copy()
        scales = iqrs.copy()
        # Robust zero-IQR fallback. A sparse zero-inflated column has IQR 0 but
        # is continuous when nonzero; passing it through unscaled would leave it
        # on a different penalty scale from every other feature. Only constants
        # (std 0) may not be scaled, and they are dropped above.
        zero_iqr = np.isnan(scales) | (scales == 0.0)
        fallback = zero_iqr & ~constant & ~binary & ~one_hot
        centers[fallback] = means[fallback]
        scales[fallback] = stds[fallback]

    keep_mask = ~constant if scale else np.ones(len(names), dtype=bool)
    scale_mask = (
        keep_mask & ~binary & ~one_hot
        if scale
        else np.zeros(len(names), dtype=bool)
    )

    clip_mask = np.zeros(len(names), dtype=bool)
    clip_low = np.full(len(names), np.nan, dtype=np.float64)
    clip_high = np.full(len(names), np.nan, dtype=np.float64)
    if clip is not None and scale:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bounds = np.nanquantile(values64, clip, axis=0)
        raw_low = np.asarray(bounds[0], dtype=np.float64)
        raw_high = np.asarray(bounds[1], dtype=np.float64)
        clip_mask = scale_mask.copy()
        clip_low[clip_mask] = (
            raw_low[clip_mask] - centers[clip_mask]
        ) / scales[clip_mask]
        clip_high[clip_mask] = (
            raw_high[clip_mask] - centers[clip_mask]
        ) / scales[clip_mask]

    # Deduplicate indicators by training missingness pattern: features sharing
    # a rolling window are NaN on identical rows, and byte-identical indicator
    # columns would be perfectly collinear in plain OLS.
    indicator_mask = nan_rates > threshold
    indicator_patterns: dict[str, tuple[str, ...]] = {}
    pattern_to_name: dict[bytes, str] = {}
    for column_index in range(len(names)):
        if not indicator_mask[column_index]:
            continue
        pattern_key = nan_mask[:, column_index].tobytes()
        existing = pattern_to_name.get(pattern_key)
        if existing is None:
            indicator_name = (
                f"{names[column_index]}{_MISSING_INDICATOR_SUFFIX}"
            )
            pattern_to_name[pattern_key] = indicator_name
            indicator_patterns[indicator_name] = (names[column_index],)
        else:
            indicator_patterns[existing] = (
                indicator_patterns[existing] + (names[column_index],)
            )

    # Distinct patterns can still be exact linear combinations of one another
    # (a 15-minute warmup is the sum of its 5- and 10-minute parts), which is
    # just as singular for OLS as a duplicate. Keep a deterministic maximal
    # independent subset, seeded with the intercept.
    indicator_patterns, dropped_indicator_patterns = (
        _prune_dependent_indicators(indicator_patterns, nan_mask, names)
    )

    feature_block_names: list[str] = []
    for column_index, name in enumerate(names):
        if not keep_mask[column_index]:
            continue
        levels = one_hot_levels.get(name)
        if levels is None:
            feature_block_names.append(name)
        else:
            encoded_levels = levels[1:] if drop_reference else levels
            feature_block_names.extend(
                f"{name}_{_format_level(level)}" for level in encoded_levels
            )

    output_names = feature_block_names + list(indicator_patterns)
    indicator_collisions = sorted(set(indicator_patterns) & set(names))
    if indicator_collisions:
        raise ValueError(
            "generated missing-value indicator names collide with feature "
            f"names: {indicator_collisions}"
        )
    seen: set[str] = set()
    duplicate_outputs: set[str] = set()
    for output_name in output_names:
        if output_name in seen:
            duplicate_outputs.add(output_name)
        seen.add(output_name)
    if duplicate_outputs:
        raise ValueError(
            "generated output column names collide: "
            f"{sorted(duplicate_outputs)}"
        )

    notes: list[str] = []
    for column_index in range(len(names)):
        if all_nan[column_index]:
            if scale:
                notes.append(
                    f"column {names[column_index]!r} is entirely NaN in the "
                    "training rows; dropped (constant, collinear with an "
                    "intercept)"
                )
            else:
                notes.append(
                    f"column {names[column_index]!r} is entirely NaN in the "
                    "training rows; imputed with 0.0"
                )
    for column_index in range(len(names)):
        if constant[column_index] and not all_nan[column_index]:
            if scale:
                notes.append(
                    f"column {names[column_index]!r} is constant in the "
                    "training rows; dropped (cannot be scaled and is collinear "
                    "with an intercept)"
                )
            else:
                notes.append(
                    f"column {names[column_index]!r} is constant in the "
                    "training rows; passed through (scale=False)"
                )
    for column_index in range(len(names)):
        if fallback[column_index]:
            notes.append(
                f"column {names[column_index]!r} has zero training IQR but "
                "varies and is not binary; scaled with the training mean/std "
                "instead"
            )
    for name, levels in one_hot_levels.items():
        if drop_reference and len(levels) > 1:
            notes.append(
                f"declared categorical {name!r} encoded into "
                f"{len(levels) - 1} dummy column(s); reference level "
                f"{_format_level(levels[0])!r} dropped"
            )
        elif drop_reference:
            notes.append(
                f"declared categorical {name!r} has a single training level "
                f"{_format_level(levels[0])!r}; encoded as the reference with "
                "no dummy columns"
            )
        else:
            notes.append(
                f"declared categorical {name!r} encoded into {len(levels)} "
                "dummy column(s); drop_first=False keeps every level"
            )
    for indicator_name, group in indicator_patterns.items():
        if len(group) > 1:
            notes.append(
                f"features {list(group)!r} share an identical training NaN "
                f"pattern; one {indicator_name!r} indicator is kept"
            )
    for indicator_name, group in dropped_indicator_patterns.items():
        notes.append(
            f"missing-value indicator {indicator_name!r} (features "
            f"{list(group)!r}) is an exact linear combination of the intercept "
            "and kept indicators; dropped"
        )
    if not scale:
        notes.append("scaling disabled (scale=False)")
    else:
        notes.append(f"scaler={scaler_mode!r}")
    if not impute:
        notes.append(
            "imputation disabled (impute=False); missing values pass through"
        )
    if clip is not None and scale:
        notes.append(
            f"scaled columns clipped to training {clip[0]:g}/{clip[1]:g} "
            "quantiles"
        )

    return Preprocessor(
        feature_names_=names,
        output_names=output_names,
        means_=means,
        stds_=stds,
        centers_=centers,
        scales_=scales,
        medians_=medians,
        scale_mask_=scale_mask,
        keep_mask_=keep_mask,
        clip_mask_=clip_mask,
        clip_low_=clip_low,
        clip_high_=clip_high,
        indicator_mask_=indicator_mask,
        indicator_patterns_=indicator_patterns,
        dropped_indicator_patterns_=dropped_indicator_patterns,
        dropped_indicator_columns_=tuple(dropped_indicator_patterns),
        one_hot_levels_=one_hot_levels,
        one_hot_reference_levels_={
            name: levels[0]
            for name, levels in one_hot_levels.items()
            if drop_reference and len(levels) > 1
        },
        binary_columns_=tuple(
            names[column_index]
            for column_index in range(len(names))
            if binary[column_index]
        ),
        constant_columns_=tuple(
            names[column_index]
            for column_index in range(len(names))
            if constant[column_index]
        ),
        all_nan_columns_=tuple(
            names[column_index]
            for column_index in range(len(names))
            if all_nan[column_index]
        ),
        one_hot_columns_=tuple(one_hot_levels),
        notes=tuple(notes),
        scale=bool(scale),
        impute=bool(impute),
        scaler=scaler_mode,
        nan_indicator_threshold=threshold,
        clip_quantiles=clip,
        categorical_columns_=categorical_names,
        drop_first=drop_reference,
    )
