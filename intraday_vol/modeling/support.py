"""Modeling support helpers for intraday volatility forecasting.

The utilities here cover the secondary high-volatility classification task,
the pooled pipeline with asset identifiers and asset-specific normalization,
and the time-of-day and volatility-regime groupings used in reporting.

Two labelling strategies exist and they answer different questions:

* :func:`decile_threshold` and :func:`high_vol_labels` pool every asset into
  one threshold. Use them only when the model has no asset identity and the
  question is "is this row in the top decile of the whole panel?".
* :func:`fit_decile_thresholds` and :func:`high_vol_labels_per_asset` estimate
  one threshold per asset. Use them for the assignment's definition of a
  high-volatility interval: RV in the top decile of *that asset's own* historical
  distribution. A pooled threshold is not a substitute, because assets with
  different volatility levels get very different positive rates, so a pooled
  classifier mostly learns to recognize the ticker.

Every helper that estimates a statistic from data must be fitted on training
rows only and then applied frozen to validation and test rows. Estimating a
threshold or a per-asset standard deviation on the full sample would leak the
validation distribution into the model.


Leave-one-asset-out note
------------------------
Per-asset decile thresholds must be fitted on rows that precede the evaluation
month, but they may be fitted on the *held-out asset's own* pre-test rows even
in a leave-one-asset-out experiment: those rows are past information that
would legitimately be available at prediction time, so this is not leakage.
Fitting thresholds only on the training assets leaves the held-out asset with
no valid labels at all.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from intraday_vol.modeling.interactions import InteractionState, add_interactions
from intraday_vol.modeling.normalization import (
    PerAssetNormalizer,
    fit_asset_normalizer,
)


def decile_threshold(
    rv: pd.Series | Sequence[float] | np.ndarray, quantile: float = 0.9
) -> float:
    """Estimate one POOLED realized-volatility quantile for all assets.

    .. warning::
        This pools every asset into a single threshold. For the assignment's
        per-asset high-volatility definition use
        :func:`fit_decile_thresholds` instead: with very different asset
        volatility levels, a pooled 0.9 quantile gives positive rates that
        range from tens of percent for the most volatile ticker down to zero
        for the calmest, so the classifier mostly learns which ticker it is
        looking at. Only use this function for a genuinely pooled task whose
        question is "top decile of the whole panel".

    This is the threshold-estimation step for the pooled labels. It must only
    be called on TRAINING rows; pass the frozen threshold to
    :func:`high_vol_labels` for validation and test rows. Estimating the
    quantile on the full sample would leak the label distribution across
    folds.

    Args:
        rv: Realized-volatility observations, such as ``rv_h5``.
        quantile: Quantile to estimate in [0, 1]; 0.9 selects the top decile.

    Returns:
        The quantile as a float, or NaN when every observation is missing.

    Raises:
        ValueError: If ``quantile`` is outside [0, 1].
    """
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    values = pd.Series(rv, dtype=float)
    return float(values.quantile(quantile))


def high_vol_labels(
    rv: pd.Series | Sequence[float] | np.ndarray, threshold: float
) -> pd.Series:
    """Label observations at or above one POOLED volatility threshold.

    .. warning::
        This applies a single threshold to every asset, so it is only correct
        for a pooled task. For the per-asset high-volatility definition use
        :func:`high_vol_labels_per_asset` with thresholds fitted by
        :func:`fit_decile_thresholds`; otherwise the label mostly encodes the
        asset's volatility level rather than a top-decile event.

    Args:
        rv: Realized-volatility observations to label.
        threshold: Quantile returned by :func:`decile_threshold` on training
            data; the same value must be used for every later split.

    Returns:
        A float Series aligned to ``rv`` with 1.0 where ``rv >= threshold``,
        0.0 below the threshold, and NaN where ``rv`` is missing. The dtype is
        float because a NumPy integer column cannot hold NaN.

    Raises:
        ValueError: If ``threshold`` is NaN.
    """
    if pd.isna(threshold):
        raise ValueError("threshold must not be NaN")
    values = pd.Series(rv, dtype=float)
    labels = (values >= threshold).astype(float).where(values.notna())
    labels.name = "high_vol"
    return labels


def fit_decile_thresholds(
    frame: pd.DataFrame,
    asset_col: str,
    rv_col: str,
    quantile: float = 0.9,
) -> pd.Series:
    """Estimate one realized-volatility quantile per asset.

    This is the per-asset threshold-estimation step for the assignment's
    high-volatility labels: a row is high-volatility when its RV is in the top
    decile of ITS OWN asset's distribution. One threshold per asset keeps the
    positive rate comparable across tickers, whereas a pooled threshold makes
    calm assets almost always negative and volatile assets much more often
    positive.

    The thresholds are estimated from the rows passed, so call this on
    TRAINING rows only. Freeze the returned Series and pass it to
    :func:`high_vol_labels_per_asset` for validation and test rows; refitting
    on those rows would leak their distribution into the labels.

    Args:
        frame: Training rows containing ``asset_col`` and ``rv_col``.
        asset_col: Column holding the asset ticker.
        rv_col: Column holding realized volatility, such as ``rv_h5``.
        quantile: Quantile to estimate in [0, 1]; 0.9 selects the top decile.

    Returns:
        A float Series indexed by asset (sorted) with one threshold per asset.
        An asset whose training observations are all missing gets a NaN
        threshold; :func:`high_vol_labels_per_asset` then leaves its rows
        unlabelled.

    Raises:
        TypeError: If ``frame`` is not a DataFrame.
        KeyError: If ``asset_col`` or ``rv_col`` is not a column of ``frame``.
        ValueError: If ``asset_col`` contains missing values or if
            ``quantile`` is outside [0, 1].
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    for column in (asset_col, rv_col):
        if column not in frame.columns:
            raise KeyError(f"{column!r} is not a column of frame")
    if frame[asset_col].isna().any():
        raise ValueError("asset_col must not contain missing values")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")

    values = frame[rv_col].astype(float)
    thresholds = values.groupby(
        frame[asset_col].to_numpy(), sort=True
    ).quantile(quantile)
    thresholds = thresholds.astype(float)
    thresholds.name = "threshold"
    thresholds.index.name = asset_col
    return thresholds


def high_vol_labels_per_asset(
    frame: pd.DataFrame,
    asset_col: str,
    rv_col: str,
    thresholds: Mapping[str, float] | pd.Series,
) -> pd.Series:
    """Label each row against its own asset's frozen volatility threshold.

    Each row is compared with the threshold for the asset named in that row,
    as fitted by :func:`fit_decile_thresholds` on training data. Rows whose
    asset was not present when the thresholds were fitted (for example a
    held-out asset or a newly listed ticker) cannot be labelled and receive
    NaN, as do rows whose own threshold is NaN and rows with missing RV.

    Args:
        frame: Rows to label, containing ``asset_col`` and ``rv_col``.
        asset_col: Column holding the asset ticker.
        rv_col: Column holding realized volatility, such as ``rv_h5``.
        thresholds: Per-asset thresholds from :func:`fit_decile_thresholds`,
            either the returned Series or an equivalent mapping. They must
            have been fitted on training rows only.

    Returns:
        A float Series aligned to ``frame`` with 1.0 where
        ``rv >= threshold_of_asset``, 0.0 below it, and NaN where the row
        cannot be labelled (unseen asset, missing threshold, or missing RV).

    Raises:
        TypeError: If ``frame`` is not a DataFrame, or ``thresholds`` is
            neither a pandas Series nor a mapping.
        KeyError: If ``asset_col`` or ``rv_col`` is not a column of ``frame``.
        ValueError: If ``asset_col`` contains missing values, or if
            ``thresholds`` has duplicate asset entries.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    for column in (asset_col, rv_col):
        if column not in frame.columns:
            raise KeyError(f"{column!r} is not a column of frame")
    if frame[asset_col].isna().any():
        raise ValueError("asset_col must not contain missing values")

    if isinstance(thresholds, pd.Series):
        lookup = thresholds.astype(float)
    elif isinstance(thresholds, Mapping):
        lookup = pd.Series(dict(thresholds), dtype=float)
    else:
        raise TypeError("thresholds must be a pandas Series or a mapping")
    if lookup.index.has_duplicates:
        raise ValueError("thresholds must have one entry per asset")

    per_row_threshold = frame[asset_col].map(lookup).astype(float)
    values = frame[rv_col].astype(float)
    usable = per_row_threshold.notna() & values.notna()
    labels = pd.Series(np.nan, index=frame.index, dtype=float)
    labels[usable] = (
        values[usable] >= per_row_threshold[usable]
    ).astype(float)
    labels.name = "high_vol"
    return labels


def encode_asset_ids(
    assets: pd.Series,
    drop_first: bool = True,
    categories: Sequence[str] | None = None,
) -> pd.DataFrame:
    """One-hot encode asset tickers as ``asset_{TICKER}`` columns.

    Columns are ordered alphabetically by ticker so the design matrix is
    deterministic. With ``drop_first=True`` the alphabetically first asset's
    column is omitted as the reference level for linear models; rows of that
    asset are then all zeros.

    .. warning::
        When ``categories`` is omitted, the columns are derived from the
        tickers that happen to appear in ``assets``. Train and validation
        design matrices then diverge whenever their asset coverage differs
        (staggered start dates, mid-sample IPOs), and a model fitted on one
        schema cannot be applied to the other. Fit ``categories`` once on the
        TRAINING asset universe, for example
        ``categories = sorted(train[asset_col].unique())``, and pass the same
        sequence to every split.

    Args:
        assets: Asset ticker per row, aligned to the model frame.
        drop_first: Drop the first asset column when True.
        categories: Optional fixed asset universe. When given, the output
            columns are exactly ``asset_{c}`` for the sorted ``categories``
            (minus the first when ``drop_first`` is True), whatever tickers
            appear in ``assets``. Tickers outside ``categories`` encode as all
            zeros, which is the correct leave-one-asset-out behaviour for a
            held-out asset.

    Returns:
        An integer 0/1 DataFrame with the same index as ``assets``.

    Raises:
        ValueError: If ``assets`` contains a missing ticker, or if
            ``categories`` contains missing or duplicate tickers.
        TypeError: If ``categories`` is a bare string rather than a sequence
            of tickers.
    """
    tickers = pd.Series(assets)
    if tickers.isna().any():
        raise ValueError("assets must not contain missing tickers")
    codes = tickers.astype(str)
    if categories is None:
        unique = sorted(codes.unique())
    else:
        if isinstance(categories, str):
            raise TypeError("categories must be a sequence of tickers")
        fixed = pd.Series(categories)
        if fixed.isna().any():
            raise ValueError("categories must not contain missing tickers")
        fixed_codes = fixed.astype(str)
        unique = sorted(fixed_codes.unique())
        if len(unique) != len(fixed_codes):
            raise ValueError("categories must not contain duplicate tickers")
    kept = unique[1:] if drop_first else unique
    encoded = pd.DataFrame(
        0, index=tickers.index, columns=[f"asset_{ticker}" for ticker in kept]
    )
    for ticker in kept:
        encoded[f"asset_{ticker}"] = (codes == ticker).astype(int)
    return encoded


class AssetNormalizer:
    """Legacy per-asset z-score wrapper delegating to :class:`PerAssetNormalizer`.

    .. note::
        For new Pipeline 3 and leave-one-asset-out (LOAO) code, prefer the
        canonical :func:`intraday_vol.modeling.normalization.fit_asset_normalizer`
        (:class:`~intraday_vol.modeling.normalization.PerAssetNormalizer`),
        which supports ``method="robust"|"standard"|"demean"``, explicit
        ``feature_cols``, ``min_asset_rows``, train-only quantile clipping, and
        ``unseen_fallback="pooled"`` for staggered listings such as COIN.
        ``AssetNormalizer`` is retained for backwards compatibility and
        delegates internally to ``fit_asset_normalizer(..., method="standard",
        min_asset_rows=1, clip_quantiles=None, unseen_fallback="nan")``.

    ``fit`` estimates a mean and a population standard deviation (``ddof=0``)
    for every floating-point feature column within each asset. ``transform``
    then applies those frozen statistics using each row's asset identifier, so
    a row is never normalized with statistics that include itself.

    The asset column itself, boolean flags, and integer-valued count or helper
    columns are left untouched. That includes columns such as tick counts,
    volume, ``target_valid_h5``, and ``minutes_since_open``; cast a count column
    to float before ``fit`` if it should be normalized. Callers should select
    the feature columns they want normalized before calling, and must pass
    training rows to ``fit``.

    Attributes:
        asset_col_: Name of the asset column supplied to ``fit``.
        feature_columns_: Floating-point columns normalized by this instance.
        means_: Per-asset means indexed by asset, one column per feature.
        stds_: Per-asset standard deviations, same layout as ``means_``.
    """

    def __init__(self) -> None:
        """Initialize an unfitted normalizer."""
        self.asset_col_: str | None = None
        self.feature_columns_: list[str] | None = None
        self.means_: pd.DataFrame | None = None
        self.stds_: pd.DataFrame | None = None
        self._normalizer_: PerAssetNormalizer | None = None

    @staticmethod
    def _feature_columns(frame: pd.DataFrame, asset_col: str) -> list[str]:
        """Return the floating-point feature columns to normalize."""
        return [
            column
            for column in frame.columns
            if column != asset_col
            and pd.api.types.is_float_dtype(frame[column])
        ]

    def fit(self, frame: pd.DataFrame, asset_col: str) -> AssetNormalizer:
        """Estimate per-asset means and standard deviations from ``frame``.

        Only the rows in ``frame`` are used. Downstream code must pass training
        rows so validation and test statistics never enter the fit.

        Args:
            frame: Training rows containing ``asset_col`` and feature columns.
            asset_col: Column holding the asset ticker.

        Returns:
            ``self``, fitted.

        Raises:
            TypeError: If ``frame`` is not a DataFrame.
            KeyError: If ``asset_col`` is not a column of ``frame``.
            ValueError: If ``asset_col`` contains missing values or ``frame``
                has no floating-point feature columns.
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        if asset_col not in frame.columns:
            raise KeyError(f"asset_col {asset_col!r} is not a column of frame")
        if frame[asset_col].isna().any():
            raise ValueError("asset_col must not contain missing values")
        features = self._feature_columns(frame, asset_col)
        if not features:
            raise ValueError(
                "frame has no floating-point feature columns to normalize"
            )
        normalizer = fit_asset_normalizer(
            frame,
            features,
            asset_col=asset_col,
            method="standard",
            min_asset_rows=1,
            clip_quantiles=None,
            unseen_fallback="nan",
        )
        grouped = frame.groupby(asset_col, sort=True, observed=True)[features]
        self._normalizer_ = normalizer
        self.asset_col_ = asset_col
        self.feature_columns_ = features
        self.means_ = grouped.mean()
        self.stds_ = grouped.std(ddof=0)
        return self

    def transform(self, frame: pd.DataFrame, asset_col: str) -> pd.DataFrame:
        """Z-score each row with its asset's fit-time mean and standard deviation.

        Delegates to the fitted :class:`PerAssetNormalizer`. Rows whose asset
        was unseen at fit time, and rows in columns whose per-asset standard
        deviation is zero or missing, receive NaN rather than infinity. Columns
        outside ``feature_columns_`` are copied unchanged.

        Args:
            frame: Rows to transform, including ``asset_col``.
            asset_col: Asset column; must match the name used in ``fit``.

        Returns:
            A copy of ``frame`` with the fitted feature columns normalized.

        Raises:
            RuntimeError: If called before ``fit``.
            TypeError: If ``frame`` is not a DataFrame.
            KeyError: If ``asset_col`` or a fitted feature column is missing.
            ValueError: If ``asset_col`` differs from the fitted column.
        """
        if (
            self._normalizer_ is None
            or self.feature_columns_ is None
            or self.means_ is None
            or self.stds_ is None
            or self.asset_col_ is None
        ):
            raise RuntimeError("AssetNormalizer must be fitted before transform")
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        if asset_col != self.asset_col_:
            raise ValueError(
                f"asset_col {asset_col!r} does not match fitted "
                f"{self.asset_col_!r}"
            )
        return self._normalizer_.transform(frame, asset_col=asset_col)

    def fit_transform(self, frame: pd.DataFrame, asset_col: str) -> pd.DataFrame:
        """Fit on ``frame`` and return its normalized copy."""
        return self.fit(frame, asset_col).transform(frame, asset_col)


def time_of_day_bucket(
    minutes_since_open: pd.Series | Sequence[float] | np.ndarray,
    bucket_minutes: int = 30,
) -> pd.Series:
    """Map minutes since the 09:30 open to fixed-width time-of-day buckets.

    Bucket ``k`` covers ``[09:30 + k * bucket_minutes,
    09:30 + (k + 1) * bucket_minutes)``. With the default width, bucket 0 is
    09:30-09:59, bucket 1 is 10:00-10:29, and bucket 13 is 16:00-16:29, so
    16:00 maps to the last bucket. Minutes before the open get negative
    buckets.

    Args:
        minutes_since_open: Minutes elapsed since 09:30; 0 at 09:30.
        bucket_minutes: Bucket width in minutes; must be positive.

    Returns:
        A float Series aligned to the input whose non-missing values are
        integer bucket indices, with NaN where the input is missing.

    Raises:
        ValueError: If ``bucket_minutes`` is not positive.
    """
    if bucket_minutes <= 0:
        raise ValueError("bucket_minutes must be positive")
    values = pd.Series(minutes_since_open, dtype=float)
    buckets = np.floor(values / float(bucket_minutes))
    buckets.name = "time_of_day_bucket"
    return buckets


def vol_regime_labels(
    market_rv: pd.Series | Sequence[float] | np.ndarray, n_regimes: int = 3
) -> pd.Series:
    """Assign reporting-only volatility regimes by quantile binning.

    The supplied market realized-volatility series is split into ``n_regimes``
    quantile bins with :func:`pandas.qcut`, so labels run from 0 (lowest market
    volatility) to ``n_regimes - 1``. Equal quantile edges are dropped, so a
    series with few distinct values can yield fewer populated labels, and a
    constant series yields all NaN. Missing inputs stay missing.

    This helper is for stratification of final-report results, not a predictor.
    If regimes are used inside validation, recompute the bin edges on each
    training fold and apply them to validation rows; fitting the bins on the
    full sample would leak the validation distribution.

    Args:
        market_rv: Market-wide realized-volatility series, one value per row
            to stratify.
        n_regimes: Number of quantile regimes; must be at least 2.

    Returns:
        A float Series aligned to ``market_rv`` with labels 0..n_regimes-1 and
        NaN where the input is missing.

    Raises:
        ValueError: If ``n_regimes`` is less than 2.
    """
    if n_regimes < 2:
        raise ValueError("n_regimes must be at least 2")
    values = pd.Series(market_rv, dtype=float)
    labels = pd.qcut(
        values, q=n_regimes, labels=False, duplicates="drop"
    ).astype(float)
    labels.name = "vol_regime"
    return labels


def build_design_matrix(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    *,
    target_col: str | None = None,
    valid_only: bool = True,
    interactions: bool = False,
    dtype: np.dtype = np.float32,
    interaction_state: InteractionState | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Assemble numpy design matrices from a feature panel for modeling.

    This is the canonical artifact-to-model bridge: one tested conversion so
    that fold masks, validity flags, and column selection cannot drift apart
    across teammates' notebooks.

    Args:
        frame: Feature dataset indexed by tz-aware timestamp with an ``asset``
            column (the ``dataset-v1`` release layout).
        feature_cols: Feature columns, in the exact order the model should see
            them. Missing columns raise immediately — a silent mismatch here
            is how alignment bugs start.
        horizon: Forward horizon in minutes (5, 15, or 30); the target column
            is ``target_h{horizon}`` unless ``target_col`` overrides it.
        target_col: Optional explicit target column name.
        valid_only: When True (default), rows whose ``target_valid_h{horizon}``
            flag is false or missing are dropped, as are rows with a missing
            target. Feature NaNs (warmup) are KEPT — XGBoost handles them
            natively; filter them yourself only for models that cannot.
        interactions: When True, add the canonical interaction terms from
            :mod:`intraday_vol.modeling.interactions` to a copy of ``frame``
            and append their names to ``feature_cols`` in spec order. Terms
            the caller already listed are not duplicated. This is the
            recommended switch for linear models, which cannot discover
            interactions themselves; tree models can leave it off.
        dtype: Floating dtype for X and y, float32 by default to match the
            artifact and halve modeling memory.
        interaction_state: Frozen centers from
            :func:`intraday_vol.modeling.interactions.fit_interactions`, fitted
            on TRAINING rows only. Required when ``interactions`` is True
            because the default spec contains a centered term; never fit it on
            the validation or test rows being transformed.

    Returns:
        ``(X, y, meta)`` where X is ``(n, len(feature_cols))`` in the given
        column order, y is ``(n,)``, and meta is a DataFrame with the aligned
        ``timestamp`` and ``asset`` per row — required for walk-forward fold
        masks and grouped evaluation. Row order is preserved from ``frame``.
    """
    feature_cols = list(feature_cols)
    if interactions:
        frame, interaction_cols = add_interactions(frame, state=interaction_state)
        feature_cols.extend(
            column for column in interaction_cols if column not in feature_cols
        )

    missing = [c for c in feature_cols if c not in frame.columns]
    if missing:
        raise KeyError(f"frame is missing feature columns: {missing}")
    target = target_col or f"target_h{horizon}"
    if target not in frame.columns:
        raise KeyError(f"frame is missing target column {target!r}")
    if "asset" not in frame.columns:
        raise KeyError("frame is missing the 'asset' column")

    mask = np.ones(len(frame), dtype=bool)
    if valid_only:
        flag = f"target_valid_h{horizon}"
        if flag in frame.columns:
            mask &= frame[flag].fillna(False).to_numpy(dtype=bool)
        mask &= frame[target].notna().to_numpy()

    sub = frame.loc[mask]
    x = sub[feature_cols].to_numpy(dtype=dtype, copy=True)
    y = sub[target].to_numpy(dtype=dtype, copy=True)
    meta = pd.DataFrame({"timestamp": sub.index, "asset": sub["asset"].to_numpy()})
    return x, y, meta
