"""Fold-safe per-asset normalization for pooled multi-asset volatility models.

Pipeline 3 pools every asset into one model and keeps the asset identifier as a
feature, so a row from a calm mega-cap and a row from a volatile small-cap share
the same coefficients. That only works when the numeric features are comparable
across assets. They usually are not: the same ``volume_tod_ratio`` of 1.0 is an
ordinary minute for one ticker and a violent one for another, and realized
volatility levels differ by orders of magnitude. A single pooled scaler leaves
those asset-level shifts in the design matrix, and the model spends capacity
re-learning which ticker a row belongs to instead of which minutes are unusual
for that ticker.

:func:`fit_asset_normalizer` fits one center and one spread per asset and
feature, so a row is expressed relative to its own asset's recent behaviour.
The asset identifier is still passed to the model separately; normalization
removes the scale nuisance, not the identity. The state is returned frozen and
``transform`` is strictly row-independent: every output element depends only on
that row's values and asset and on the frozen training statistics, never on the
other rows in the batch. Transforming one row at a time therefore gives
bit-for-bit the same numbers as transforming a whole fold, in any order, which
is what makes it safe to score a stream of rows or to shuffle them.

The fitting discipline is the whole point of this module, exactly as in
:mod:`intraday_vol.modeling.preprocessing`. Every number that ``transform``
applies -- the per-asset centers and spreads, the pooled fallback statistics,
and the clipping bounds -- is estimated from the rows passed to
:func:`fit_asset_normalizer` and then frozen. Those rows must be TRAINING rows
only. A per-asset median fitted on the full panel already contains the
validation month's distribution, so validation scores look better than the
model can ever be out of time. The usual call is::

    import pandas as pd
    from intraday_vol.modeling.normalization import fit_asset_normalizer

    frame = pd.DataFrame(
        {
            "asset": ["AAA"] * 4 + ["BBB"] * 4,
            "ret_1m": [0.001, 0.002, 0.003, 0.004,
                       0.010, 0.020, 0.030, 0.040],
        }
    )
    train = frame.iloc[:4]  # AAA only; BBB lists later
    normalizer = fit_asset_normalizer(
        train, ["ret_1m"], min_asset_rows=4, clip_quantiles=None
    )
    normalized = normalizer.transform(frame, asset_col="asset")

Two levels of fallback make the layer usable for staggered listings such as
COIN and for leave-one-asset-out (LOAO) experiments. First, an asset with fewer
than ``min_asset_rows`` training rows is not fitted at all: it is listed in
``fallback_assets_`` and every row of that asset is normalized with the pooled
training statistics (``unseen_fallback="pooled"``) or left as NaN
(``unseen_fallback="nan"``). Second, inside an otherwise well-covered asset, a
single feature can still have too few finite observations -- a newly listed
asset is NaN for every rolling feature during its warmup. Such a ``(asset,
feature)`` entry falls back the same way and is recorded in ``notes``. The
default is ``"pooled"`` because a held-out asset still needs a usable row, and
pooled training statistics are legitimate past information; ``"nan"`` is the
strict option when a fallback row should be excluded rather than approximated.
An asset that never appeared in training is handled by the same rule at
transform time, so a COIN validation month can be scored by a model fitted
before COIN existed.

Scaling is robust by default, for the same reason as in the preprocessing
layer: intraday activity features are heavy-tailed, so a handful of illiquid
minutes can inflate a standard deviation and drag a mean. The default
``method="robust"`` centers on the per-asset median and scales by the per-asset
interquartile range (IQR = q75 - q25). A sparse zero-inflated feature has an IQR
of zero even though it varies; it falls back to the per-asset mean and
population standard deviation rather than passing through unscaled, and the
fallback is recorded in ``notes``. ``method="standard"`` keeps the mean/std
behaviour, and ``method="demean"`` only subtracts the per-asset mean (scale
1.0), which is useful for models that want to own the scaling themselves.

Degenerate columns never produce ``inf``. When a column is constant (or
entirely missing) in training its spread is zero or NaN, so the frozen scale is
NaN and the normalized value is NaN -- not a division by zero. A constant
per-asset column whose pooled spread is still finite falls back to that pooled
spread instead. When ``unseen_fallback="nan"`` every fallback entry is NaN by
construction.

Clipping is a second line of defense against extreme minutes. With
``clip_quantiles`` set (``(0.001, 0.999)`` by default), the training rows are
normalized internally with the fitted state and the quantiles of those
normalized values are frozen as ``clip_low_``/``clip_high_`` per feature. The
bounds are fitted on training rows only and are shared across assets, exactly
like the pooled statistics; validation and test rows are clipped with the same
frozen bounds. Pass ``clip_quantiles=None`` to disable clipping.

The state object is frozen. The internal NumPy arrays are read-only and the
mappings are :class:`types.MappingProxyType` views, so a fold loop cannot
accidentally mutate fitted state between folds.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType

import numpy as np
import pandas as pd

_METHODS = ("robust", "standard", "demean")
_UNSEEN_FALLBACKS = ("pooled", "nan")
_DEFAULT_CLIP_QUANTILES = (0.001, 0.999)


def _validate_feature_cols(
    frame: pd.DataFrame, feature_cols: Sequence[str], asset_col: str
) -> tuple[str, ...]:
    """Return validated feature names, rejecting bad names and dtypes."""
    if isinstance(feature_cols, (str, bytes)):
        raise TypeError("feature_cols must be a sequence of column names, not a string")
    try:
        names = tuple(feature_cols)
    except TypeError as exc:
        raise TypeError("feature_cols must be a sequence of column names") from exc
    if not names:
        raise ValueError("feature_cols must contain at least one column name")
    if any(not isinstance(name, str) for name in names):
        raise TypeError("feature_cols must contain only strings")
    if len(set(names)) != len(names):
        raise ValueError("feature_cols must not contain duplicate names")
    for name in names:
        if name == asset_col:
            raise ValueError(f"feature_cols must not contain asset_col {asset_col!r}")
        if name not in frame.columns:
            raise KeyError(f"feature column {name!r} is not a column of frame")
    for name in names:
        if not isinstance(frame[name], pd.Series):
            raise ValueError(f"frame has duplicate column labels for {name!r}")
        dtype = frame[name].dtype
        is_numeric = pd.api.types.is_numeric_dtype(dtype)
        is_complex = pd.api.types.is_complex_dtype(dtype)
        if not is_numeric or is_complex:
            raise TypeError(
                f"feature column {name!r} must be numeric, got dtype {dtype!r}"
            )
    return names


def _validate_asset_col(frame: pd.DataFrame, asset_col: object) -> str:
    """Return ``asset_col`` after checking its presence and missingness."""
    if not isinstance(asset_col, str):
        raise TypeError("asset_col must be a string column name")
    if asset_col not in frame.columns:
        raise KeyError(f"asset_col {asset_col!r} is not a column of frame")
    if not isinstance(frame[asset_col], pd.Series):
        raise ValueError(f"frame has duplicate column labels for {asset_col!r}")
    if frame[asset_col].isna().any():
        raise ValueError("asset_col must not contain missing values")
    return asset_col


def _validate_method(value: object) -> str:
    """Return the scaling method after validation."""
    if not isinstance(value, str):
        raise TypeError(f"method must be one of {_METHODS}")
    if value not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {value!r}")
    return value


def _validate_unseen_fallback(value: object) -> str:
    """Return the unseen-asset fallback mode after validation."""
    if not isinstance(value, str):
        raise TypeError(f"unseen_fallback must be one of {_UNSEEN_FALLBACKS}")
    if value not in _UNSEEN_FALLBACKS:
        raise ValueError(
            f"unseen_fallback must be one of {_UNSEEN_FALLBACKS}, got {value!r}"
        )
    return value


def _validate_min_asset_rows(value: object) -> int:
    """Return ``min_asset_rows`` after requiring a positive integer."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("min_asset_rows must be an integer")
    rows = int(value)
    if rows < 1:
        raise ValueError("min_asset_rows must be at least 1")
    return rows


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


def _validate_suffix(
    suffix: object, names: Sequence[str], frame: pd.DataFrame
) -> str | None:
    """Return ``suffix`` after checking it cannot overwrite existing columns."""
    if suffix is None:
        return None
    if not isinstance(suffix, str):
        raise TypeError("suffix must be a string or None")
    if not suffix:
        raise ValueError("suffix must be a non-empty string")
    outputs = [f"{name}{suffix}" for name in names]
    if len(set(outputs)) != len(outputs):
        raise ValueError("generated output column names collide with each other")
    collisions = sorted(set(outputs) & set(frame.columns))
    if collisions:
        raise ValueError(
            f"suffixed output column names collide with existing columns: {collisions}"
        )
    return suffix


def _float64_matrix(frame: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    """Return the named columns as a 2-D float64 matrix, NaN for missing."""
    columns: list[np.ndarray] = []
    for name in names:
        try:
            values = frame[name].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"feature column {name!r} must be numeric") from exc
        columns.append(values)
    if not columns:
        return np.empty((len(frame), 0), dtype=np.float64)
    return np.column_stack(columns)


def _asset_codes(frame: pd.DataFrame, asset_col: str) -> pd.Series:
    """Return the asset identifiers as strings, preserving the row index."""
    return frame[asset_col].astype(str)


def _pooled_statistics(
    values: np.ndarray,
    method: str,
    names: Sequence[str],
    notes: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return pooled centers/scales computed from finite training values."""
    with warnings.catch_warnings():
        # All-NaN columns are handled explicitly below; nan-aware reductions
        # would warn about them.
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.nanmean(values, axis=0)
        stds = np.nanstd(values, axis=0, ddof=0)
        medians = np.nanmedian(values, axis=0)
        quartiles = np.nanquantile(values, (0.25, 0.75), axis=0)
    iqrs = np.asarray(quartiles[1] - quartiles[0], dtype=np.float64)

    all_missing = ~np.isfinite(means)
    constant = np.isfinite(stds) & (stds == 0.0)

    if method == "demean":
        centers = np.asarray(means, dtype=np.float64).copy()
        scales = np.ones(values.shape[1], dtype=np.float64)
        for column_index, name in enumerate(names):
            if all_missing[column_index]:
                notes.append(
                    f"pooled feature {name!r} has no finite training values; "
                    "its pooled center is NaN and every normalized value will "
                    "be NaN"
                )
            elif constant[column_index]:
                notes.append(
                    f"pooled feature {name!r} is constant in the training "
                    "rows; demean centering maps every value to 0.0"
                )
        return centers, scales

    if method == "standard":
        centers = np.asarray(means, dtype=np.float64).copy()
        scales = np.asarray(stds, dtype=np.float64).copy()
        degenerate = ~np.isfinite(scales) | (scales == 0.0)
        scales[degenerate] = np.nan
        for column_index, name in enumerate(names):
            if all_missing[column_index]:
                notes.append(
                    f"pooled feature {name!r} has no finite training values; "
                    "its pooled scale is NaN so every normalized value will be "
                    "NaN"
                )
            elif constant[column_index]:
                notes.append(
                    f"pooled feature {name!r} is constant in the training "
                    "rows; its pooled scale is NaN so every normalized value "
                    "will be NaN"
                )
        return centers, scales

    # Robust: median/IQR, with the mean/std fallback for zero-IQR columns.
    centers = np.asarray(medians, dtype=np.float64).copy()
    scales = np.asarray(iqrs, dtype=np.float64).copy()
    zero_iqr = ~np.isfinite(scales) | (scales == 0.0)
    fallback = zero_iqr & np.isfinite(stds) & (stds > 0.0)
    centers[fallback] = means[fallback]
    scales[fallback] = stds[fallback]
    degenerate = zero_iqr & ~fallback
    scales[degenerate] = np.nan
    for column_index, name in enumerate(names):
        if all_missing[column_index]:
            notes.append(
                f"pooled feature {name!r} has no finite training values; "
                "its pooled scale is NaN so every normalized value will be NaN"
            )
        elif fallback[column_index]:
            notes.append(
                f"pooled feature {name!r} has zero training IQR but varies; "
                "scaled with the pooled mean/std instead"
            )
        elif constant[column_index]:
            notes.append(
                f"pooled feature {name!r} is constant in the training rows; "
                "its pooled scale is NaN so every normalized value will be NaN"
            )
    return centers, scales


def _row_statistics(
    codes: np.ndarray,
    asset_centers: Mapping[str, np.ndarray],
    asset_scales: Mapping[str, np.ndarray],
    pooled_centers: np.ndarray,
    pooled_scales: np.ndarray,
    unseen_fallback: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand frozen statistics to one center/scale row per input row.

    The lookup is deliberately per row: a row's statistics depend only on its
    own asset identifier, never on which other assets appear in the batch.
    """
    n_rows = codes.shape[0]
    n_features = pooled_centers.shape[0]
    centers = np.empty((n_rows, n_features), dtype=np.float64)
    scales = np.empty((n_rows, n_features), dtype=np.float64)
    if unseen_fallback == "pooled":
        centers[:] = pooled_centers
        scales[:] = pooled_scales
    else:
        centers.fill(np.nan)
        scales.fill(np.nan)
    for asset in np.unique(codes):
        if asset not in asset_centers:
            continue
        mask = codes == asset
        centers[mask] = asset_centers[asset]
        scales[mask] = asset_scales[asset]
    return centers, scales


def _normalize_matrix(
    values: np.ndarray,
    centers: np.ndarray,
    scales: np.ndarray,
    clip_low: np.ndarray,
    clip_high: np.ndarray,
) -> np.ndarray:
    """Apply frozen centers/scales and clip finite bounds, never emitting inf."""
    usable = (
        np.isfinite(values)
        & np.isfinite(centers)
        & np.isfinite(scales)
        & (scales != 0.0)
    )
    output = np.full(values.shape, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        np.divide(values - centers, scales, out=output, where=usable)
    output = np.where(np.isfinite(output), output, np.nan)
    for column_index in range(values.shape[1]):
        low = clip_low[column_index]
        high = clip_high[column_index]
        if np.isfinite(low) and np.isfinite(high):
            output[:, column_index] = np.clip(output[:, column_index], low, high)
    return output


@dataclass(frozen=True, eq=False)
class PerAssetNormalizer:
    """Frozen per-asset normalization state fitted on training rows only.

    Instances are created by :func:`fit_asset_normalizer`; constructing one by
    hand bypasses the validation and is not supported. The dataclass is frozen
    and :meth:`__post_init__` makes the fitted arrays read-only and the mappings
    immutable, so a fold loop cannot replace or mutate fitted state between
    folds. Equality is identity (``eq=False``) because the state holds NumPy
    arrays.

    Attributes:
        feature_cols_: Input feature names, in the order ``transform`` reads
            them and ``output_cols`` emits them.
        asset_col_: Name of the asset column used at fit time. ``transform``
            defaults to it but may be given a differently named column.
        method: ``"robust"`` (median/IQR), ``"standard"`` (mean/std), or
            ``"demean"`` (mean only, scale 1.0).
        min_asset_rows: Minimum number of training rows an asset needs before
            its own statistics are fitted, and minimum number of finite
            observations a feature needs inside an asset.
        clip_quantiles: ``(low, high)`` training quantiles used to clip the
            normalized columns, or None when clipping is disabled.
        unseen_fallback: ``"pooled"`` to normalize unseen assets and sparse
            ``(asset, feature)`` entries with the frozen pooled training
            statistics, or ``"nan"`` to leave them NaN.
        suffix: Optional suffix appended to every output column name.
        assets_: Sorted tuple of every asset seen in the training rows,
            including the sparse ones that were not fitted. This is the full
            training asset universe, not the set of fitted assets.
        fitted_assets_: Sorted tuple of training assets with at least
            ``min_asset_rows`` rows, in the same order as ``assets_``. Only
            these assets have entries in ``asset_centers_``/``asset_scales_``.
        fallback_assets_: Sorted tuple of training assets with fewer than
            ``min_asset_rows`` rows. Their rows are routed to the
            ``unseen_fallback`` statistics at transform time, exactly like a
            genuinely unseen asset.
        asset_row_counts_: Read-only mapping from every training asset to its
            total number of training rows (rows, not finite feature values).
        asset_centers_: Read-only mapping from each fitted asset to its
            read-only float64 center vector of length ``len(feature_cols_)``.
            Sparse assets are absent by design.
        asset_scales_: Read-only mapping from each fitted asset to its
            read-only float64 scale vector. Every scale is 1.0 when
            ``method == "demean"``.
        pooled_centers_: Read-only float64 pooled center vector fitted on every
            training row (NaN for an entirely missing column).
        pooled_scales_: Read-only float64 pooled scale vector fitted on every
            training row (all 1.0 for ``method == "demean"``; NaN for a
            constant or entirely missing column under the other methods).
        clip_low_: Read-only float64 lower clipping bound per feature in
            normalized space; NaN when clipping is disabled or the normalized
            training column is constant.
        clip_high_: Read-only float64 upper clipping bound per feature; NaN
            under the same conditions as ``clip_low_``.
        notes: Human-readable record of every fallback asset, sparse
            ``(asset, feature)`` fallback, zero-IQR fallback, constant or
            all-missing column, and disabled/enabled option.
    """

    feature_cols_: tuple[str, ...]
    asset_col_: str
    method: str
    min_asset_rows: int
    clip_quantiles: tuple[float, float] | None
    unseen_fallback: str
    suffix: str | None
    assets_: tuple[str, ...]
    fitted_assets_: tuple[str, ...]
    fallback_assets_: tuple[str, ...]
    asset_row_counts_: Mapping[str, int]
    asset_centers_: Mapping[str, np.ndarray]
    asset_scales_: Mapping[str, np.ndarray]
    pooled_centers_: np.ndarray
    pooled_scales_: np.ndarray
    clip_low_: np.ndarray
    clip_high_: np.ndarray
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        """Freeze every fitted array and wrap the mappings read-only."""
        for name in (
            "pooled_centers_",
            "pooled_scales_",
            "clip_low_",
            "clip_high_",
        ):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        for name in ("asset_centers_", "asset_scales_"):
            frozen: dict[str, np.ndarray] = {}
            for asset, values in dict(getattr(self, name)).items():
                array = np.array(values, dtype=np.float64, copy=True)
                array.setflags(write=False)
                frozen[str(asset)] = array
            object.__setattr__(self, name, MappingProxyType(frozen))
        object.__setattr__(
            self,
            "asset_row_counts_",
            MappingProxyType(
                {
                    str(asset): int(count)
                    for asset, count in dict(self.asset_row_counts_).items()
                }
            ),
        )

    @property
    def output_cols(self) -> tuple[str, ...]:
        """Names of the columns ``transform`` writes, with ``suffix`` applied."""
        if self.suffix:
            return tuple(f"{name}{self.suffix}" for name in self.feature_cols_)
        return self.feature_cols_

    def transform(
        self,
        frame: pd.DataFrame,
        *,
        asset_col: str | None = None,
    ) -> pd.DataFrame:
        """Apply the frozen per-asset statistics to a copy of ``frame``.

        Each row is normalized with the center and scale of the asset named in
        that row. Rows of an asset that was not fitted -- a genuinely unseen
        ticker such as COIN in a pre-IPO training window, or a training asset
        below ``min_asset_rows`` -- use the frozen pooled training statistics
        when ``unseen_fallback == "pooled"`` and NaN otherwise. A fitted asset
        whose feature had too few finite training observations likewise uses
        its frozen per-feature fallback entry. The lookup never consults batch
        statistics, so transforming one row at a time is bit-for-bit identical
        to transforming the whole frame in any order.

        The input is never mutated. With ``suffix=None`` the feature columns of
        the returned copy are replaced by their normalized float64 values; with
        a suffix the originals are preserved and one new ``<name><suffix>``
        column per feature is appended. Columns outside ``feature_cols_`` are
        copied unchanged. A zero or NaN scale yields NaN, never ``inf``, and
        finite clip bounds are applied after normalization.

        Args:
            frame: Rows to normalize. Must contain the asset column and every
                fitted feature column.
            asset_col: Asset column to use, defaulting to the column fitted at
                fit time. A different name is allowed so a caller can normalize
                a frame whose identifier column is named differently.

        Returns:
            A new DataFrame with the same index and non-feature columns as
            ``frame`` and the normalized output columns as float64. An empty
            ``frame`` yields an empty result with the output columns present.

        Raises:
            TypeError: If ``frame`` is not a DataFrame, if ``asset_col`` is not
                a string, or if a feature column cannot be cast to float64.
            KeyError: If the asset column or a fitted feature column is
                missing from ``frame``.
            ValueError: If the asset column contains missing values.
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        column = self.asset_col_ if asset_col is None else asset_col
        if not isinstance(column, str):
            raise TypeError("asset_col must be a string column name")
        if column not in frame.columns:
            raise KeyError(f"asset_col {column!r} is not a column of frame")
        if not isinstance(frame[column], pd.Series):
            raise ValueError(f"frame has duplicate column labels for {column!r}")
        if frame[column].isna().any():
            raise ValueError("asset_col must not contain missing values")
        missing = [name for name in self.feature_cols_ if name not in frame.columns]
        if missing:
            raise KeyError(f"frame is missing fitted feature columns: {missing}")
        for name in self.feature_cols_:
            if not isinstance(frame[name], pd.Series):
                raise ValueError(f"frame has duplicate column labels for {name!r}")

        result = frame.copy()
        codes = _asset_codes(frame, column).to_numpy()
        values = _float64_matrix(frame, self.feature_cols_)
        centers, scales = _row_statistics(
            codes,
            self.asset_centers_,
            self.asset_scales_,
            self.pooled_centers_,
            self.pooled_scales_,
            self.unseen_fallback,
        )
        normalized = _normalize_matrix(
            values, centers, scales, self.clip_low_, self.clip_high_
        )
        for column_index, output_name in enumerate(self.output_cols):
            result[output_name] = normalized[:, column_index]
        return result


def fit_asset_normalizer(
    train_frame: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    asset_col: str = "asset",
    method: str = "robust",
    min_asset_rows: int = 200,
    clip_quantiles: Sequence[float] | None = _DEFAULT_CLIP_QUANTILES,
    unseen_fallback: str = "pooled",
    suffix: str | None = None,
) -> PerAssetNormalizer:
    """Fit a frozen per-asset normalizer on TRAINING rows only.

    This is the canonical per-asset feature layer for Pipeline 3 (pooled model
    with asset identifiers) and for leave-one-asset-out experiments. Pass the
    training rows of one walk-forward fold -- never the validation rows and
    never the full panel. A per-asset median, spread, pooled fallback, or
    clipping bound that saw the validation month leaks its distribution into
    the model and inflates out-of-sample scores; the fold masks that select the
    training rows are built by
    :mod:`intraday_vol.validation.walk_forward`.

    Every training asset is recorded in ``assets_`` and ``asset_row_counts_``.
    An asset with at least ``min_asset_rows`` rows gets its own center/scale
    vectors and appears in ``fitted_assets_``; a sparser asset appears in
    ``fallback_assets_`` instead and is routed to the pooled statistics at
    transform time. Within a fitted asset, a feature with fewer than
    ``min_asset_rows`` finite observations (heavy warmup NaNs for a newly
    listed ticker) falls back per entry, so one short feature does not discard
    the asset's otherwise usable statistics.

    Pooled statistics are always computed from every training row. Under
    ``method="robust"`` a pooled or per-asset column whose IQR is zero falls
    back to mean/std when the standard deviation is positive; a constant
    column keeps a NaN scale and therefore normalizes to NaN rather than
    ``inf``. Clipping bounds, when enabled, are fitted by normalizing the
    training rows internally and taking the requested quantiles of the finite
    normalized values per feature.

    Args:
        train_frame: Training rows only, containing ``asset_col`` and every
            feature column. Feature NaNs are expected and ignored by the
            statistics.
        feature_cols: Numeric feature columns to normalize, in the order
            ``transform`` should read them. Must be unique, non-empty, and
            must not include ``asset_col``.
        asset_col: Column holding the asset ticker; defaults to ``"asset"``.
        method: ``"robust"`` (default) centers on the per-asset median and
            scales by the per-asset IQR; ``"standard"`` uses the per-asset mean
            and population standard deviation; ``"demean"`` subtracts the
            per-asset mean and leaves the scale at 1.0.
        min_asset_rows: Minimum total training rows for an asset to be fitted,
            and minimum finite observations for a feature inside an asset.
            Must be an integer of at least 1.
        clip_quantiles: ``(low, high)`` training quantiles used to clip the
            normalized columns, default ``(0.001, 0.999)``. Pass ``None`` to
            disable clipping.
        unseen_fallback: ``"pooled"`` (default) normalizes unseen assets and
            sparse ``(asset, feature)`` entries with the frozen pooled
            statistics; ``"nan"`` leaves them NaN.
        suffix: Optional non-empty string appended to every output column name,
            for example ``"_anorm"`` to append columns next to the originals.
            Output names must not collide with existing columns. ``None``
            (default) replaces the feature columns in the returned copy.

    Returns:
        A frozen :class:`PerAssetNormalizer`.

    Raises:
        TypeError: If an argument has the wrong type, or if a feature column is
            not numeric.
        ValueError: If ``train_frame`` is empty, a feature name is empty,
            duplicated, or equal to ``asset_col``, if ``asset_col`` contains
            missing values, if ``method``, ``unseen_fallback``,
            ``min_asset_rows``, ``clip_quantiles``, or ``suffix`` is invalid,
            or if suffixed output names collide with existing columns.
        KeyError: If ``asset_col`` or a feature column is missing.
    """
    if not isinstance(train_frame, pd.DataFrame):
        raise TypeError("train_frame must be a pandas DataFrame")
    if train_frame.shape[0] == 0:
        raise ValueError("train_frame must contain at least one training row")
    asset = _validate_asset_col(train_frame, asset_col)
    names = _validate_feature_cols(train_frame, feature_cols, asset)
    scaling_method = _validate_method(method)
    fallback_mode = _validate_unseen_fallback(unseen_fallback)
    min_rows = _validate_min_asset_rows(min_asset_rows)
    clip = _validate_clip_quantiles(clip_quantiles)
    output_suffix = _validate_suffix(suffix, names, train_frame)

    values = _float64_matrix(train_frame, names)
    # Statistics ignore both NaN and non-finite inputs; a transform keeps the
    # input values as given and only protects against a degenerate scale.
    stats_values = np.where(np.isfinite(values), values, np.nan)

    notes: list[str] = []
    pooled_centers, pooled_scales = _pooled_statistics(
        stats_values, scaling_method, names, notes
    )
    pooled_scale_usable = np.isfinite(pooled_scales) & (pooled_scales > 0.0)

    codes = _asset_codes(train_frame, asset)
    code_values = codes.to_numpy()
    assets = tuple(sorted(codes.unique()))
    count_series = codes.value_counts()
    asset_row_counts = {
        asset_name: int(count_series[asset_name]) for asset_name in assets
    }

    asset_centers: dict[str, np.ndarray] = {}
    asset_scales: dict[str, np.ndarray] = {}
    fitted_assets: list[str] = []
    fallback_assets: list[str] = []
    for asset_name in assets:
        row_count = asset_row_counts[asset_name]
        if row_count < min_rows:
            fallback_assets.append(asset_name)
            if fallback_mode == "pooled":
                notes.append(
                    f"asset {asset_name!r} has {row_count} training rows "
                    f"(< min_asset_rows={min_rows}); routed to the pooled "
                    "training statistics"
                )
            else:
                notes.append(
                    f"asset {asset_name!r} has {row_count} training rows "
                    f"(< min_asset_rows={min_rows}); normalized values will be "
                    "NaN (unseen_fallback='nan')"
                )
            continue

        fitted_assets.append(asset_name)
        subset = stats_values[code_values == asset_name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            asset_means = np.nanmean(subset, axis=0)
            asset_stds = np.nanstd(subset, axis=0, ddof=0)
            asset_medians = np.nanmedian(subset, axis=0)
            asset_quartiles = np.nanquantile(subset, (0.25, 0.75), axis=0)
        asset_iqrs = np.asarray(
            asset_quartiles[1] - asset_quartiles[0], dtype=np.float64
        )
        observed = np.isfinite(subset).sum(axis=0)
        enough = observed >= min_rows

        centers = np.full(len(names), np.nan, dtype=np.float64)
        scales = np.full(len(names), np.nan, dtype=np.float64)

        for column_index in np.flatnonzero(~enough):
            name = names[column_index]
            if fallback_mode == "pooled":
                centers[column_index] = pooled_centers[column_index]
                scales[column_index] = pooled_scales[column_index]
                if pooled_scale_usable[column_index]:
                    notes.append(
                        f"asset {asset_name!r}: feature {name!r} has only "
                        f"{int(observed[column_index])} finite training "
                        f"rows (< min_asset_rows={min_rows}); using the "
                        "pooled training statistics"
                    )
                else:
                    notes.append(
                        f"asset {asset_name!r}: feature {name!r} has only "
                        f"{int(observed[column_index])} finite training "
                        f"rows (< min_asset_rows={min_rows}) and the pooled "
                        "scale is unavailable; normalized values will be NaN"
                    )
            else:
                notes.append(
                    f"asset {asset_name!r}: feature {name!r} has only "
                    f"{int(observed[column_index])} finite training rows "
                    f"(< min_asset_rows={min_rows}); normalized values will "
                    "be NaN (unseen_fallback='nan')"
                )

        if scaling_method == "demean":
            centers[enough] = asset_means[enough]
            scales[enough] = 1.0
        elif scaling_method == "standard":
            centers[enough] = asset_means[enough]
            scales[enough] = asset_stds[enough]
            degenerate = enough & (~np.isfinite(asset_stds) | (asset_stds == 0.0))
            if fallback_mode == "pooled":
                scales[degenerate] = np.where(
                    pooled_scale_usable[degenerate],
                    pooled_scales[degenerate],
                    np.nan,
                )
            else:
                scales[degenerate] = np.nan
            for column_index in np.flatnonzero(degenerate):
                name = names[column_index]
                if fallback_mode == "pooled" and pooled_scale_usable[column_index]:
                    notes.append(
                        f"asset {asset_name!r}: feature {name!r} is constant "
                        "in its training rows; scaled with the pooled training "
                        "scale instead"
                    )
                else:
                    notes.append(
                        f"asset {asset_name!r}: feature {name!r} is constant "
                        "in its training rows and no fallback scale is "
                        "used; normalized values will be NaN"
                    )
        else:  # robust
            centers[enough] = asset_medians[enough]
            scales[enough] = asset_iqrs[enough]
            zero_iqr = enough & (~np.isfinite(asset_iqrs) | (asset_iqrs == 0.0))
            vary = zero_iqr & np.isfinite(asset_stds) & (asset_stds > 0.0)
            centers[vary] = asset_means[vary]
            scales[vary] = asset_stds[vary]
            for column_index in np.flatnonzero(vary):
                notes.append(
                    f"asset {asset_name!r}: feature {names[column_index]!r} "
                    "has zero training IQR but varies; scaled with the "
                    "per-asset mean/std instead"
                )
            degenerate = zero_iqr & ~vary
            if fallback_mode == "pooled":
                scales[degenerate] = np.where(
                    pooled_scale_usable[degenerate],
                    pooled_scales[degenerate],
                    np.nan,
                )
            else:
                scales[degenerate] = np.nan
            for column_index in np.flatnonzero(degenerate):
                name = names[column_index]
                if fallback_mode == "pooled" and pooled_scale_usable[column_index]:
                    notes.append(
                        f"asset {asset_name!r}: feature {name!r} is constant "
                        "in its training rows; scaled with the pooled training "
                        "scale instead"
                    )
                else:
                    notes.append(
                        f"asset {asset_name!r}: feature {name!r} is constant "
                        "in its training rows and no fallback scale is "
                        "used; normalized values will be NaN"
                    )

        asset_centers[asset_name] = centers
        asset_scales[asset_name] = scales

    clip_low = np.full(len(names), np.nan, dtype=np.float64)
    clip_high = np.full(len(names), np.nan, dtype=np.float64)
    if clip is not None:
        row_centers, row_scales = _row_statistics(
            code_values,
            asset_centers,
            asset_scales,
            pooled_centers,
            pooled_scales,
            fallback_mode,
        )
        unclipped = _normalize_matrix(
            stats_values,
            row_centers,
            row_scales,
            clip_low,
            clip_high,
        )
        for column_index, name in enumerate(names):
            column = unclipped[:, column_index]
            finite = column[np.isfinite(column)]
            if finite.size == 0:
                notes.append(
                    f"feature {name!r} has no finite normalized training "
                    "values; its clipping bounds stay NaN"
                )
                continue
            if float(np.ptp(finite)) == 0.0:
                notes.append(
                    f"feature {name!r} is constant after normalization; its "
                    "clipping bounds stay NaN"
                )
                continue
            low, high = np.nanquantile(finite, clip)
            clip_low[column_index] = float(low)
            clip_high[column_index] = float(high)
        notes.append(
            f"normalized columns clipped to training {clip[0]:g}/{clip[1]:g} quantiles"
        )

    notes.append(f"method={scaling_method!r}")
    notes.append(f"unseen_fallback={fallback_mode!r}")

    return PerAssetNormalizer(
        feature_cols_=names,
        asset_col_=asset,
        method=scaling_method,
        min_asset_rows=min_rows,
        clip_quantiles=clip,
        unseen_fallback=fallback_mode,
        suffix=output_suffix,
        assets_=assets,
        fitted_assets_=tuple(fitted_assets),
        fallback_assets_=tuple(fallback_assets),
        asset_row_counts_=asset_row_counts,
        asset_centers_=asset_centers,
        asset_scales_=asset_scales,
        pooled_centers_=pooled_centers,
        pooled_scales_=pooled_scales,
        clip_low_=clip_low,
        clip_high_=clip_high,
        notes=tuple(notes),
    )
