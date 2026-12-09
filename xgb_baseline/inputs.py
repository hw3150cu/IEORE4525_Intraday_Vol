from pathlib import Path

import pandas as pd

from intraday_vol import api
from intraday_vol.features.volatility_decomp import DECOMP_GROUPS

RELEASES = (api.FEATURE_RELEASE, api.LEGACY_FEATURE_RELEASE)

# Preserve the raw predictors and their training order for the published v3 baseline.
V3_SHARED_FEATURES = (
    # Calendar and time of day
    "minutes_since_open", "day_of_week", "tod_sin", "tod_cos",
    "tod_sin2", "tod_cos2", "tod_sin3", "tod_cos3",
    # Trade prices, ranges, and returns
    "ret_1m", "ret_5m", "ret_15m", "ret_30m", "overnight_gap_ret",
    "range_5m", "range_15m", "range_30m",
    "dist_from_high_5m", "dist_from_low_5m", "dist_from_high_15m", "dist_from_low_15m",
    "dist_from_high_30m", "dist_from_low_30m",
    # Historical volatility and return statistics
    "rv_5m", "rv_15m", "rv_30m", "rv_60m", "rv_day_so_far",
    "rv_tod_ratio_5m", "rv_tod_ratio_15m", "rv_tod_ratio_30m",
    "rv5m_lag1d", "rv15m_lag1d", "rv30m_lag1d",
    "vol_ratio_5_15", "vol_ratio_5_30", "vol_ratio_15_30",
    "ret1m_autocorr_15m", "ret1m_autocorr_30m",
    "rskew_15m", "rkurt_15m", "rskew_30m", "rkurt_30m",
    # Trade activity
    "volume_sum_5m", "volume_mean_5m", "volume_sum_15m", "volume_mean_15m",
    "volume_sum_30m", "volume_mean_30m",
    "value_sum_5m", "value_mean_5m", "value_sum_15m", "value_mean_15m",
    "value_sum_30m", "value_mean_30m",
    "ticks_sum_5m", "ticks_mean_5m", "ticks_sum_15m", "ticks_mean_15m",
    "ticks_sum_30m", "ticks_mean_30m",
    "volume_accel_5m", "volume_accel_15m", "volume_accel_30m", "volume_tod_ratio",
    "avg_trade_size_mean_5m", "avg_trade_size_mean_15m", "avg_trade_size_mean_30m",
    "Trade Stale Indicator",
    # Other tickers' trade returns and trailing volatility
    "xasset_ret_mean", "xasset_rv_mean", "xasset_logrv_mean", "xasset_ret_dispersion",
    "xasset_logrv_dispersion", "xasset_rv_mean_x_session", "xasset_count",
)

V3_QUOTE_FEATURES = (
    "spread", "spread_chg_1m", "spread_chg_5m",
    "spread_mean_5m", "spread_std_5m", "spread_mean_15m", "spread_std_15m",
    "spread_mean_30m", "spread_std_30m", "spread_zscore_15m", "spread_zscore_30m",
    "mid_ret_1m", "mid_ret_5m", "mid_ret_15m",
    "qa_volume_imbalance", "qa_ticks_imbalance",
    "qa_volume_imbalance_mean_5m", "qa_volume_imbalance_mean_15m", "qa_volume_imbalance_mean_30m",
    "qa_ticks_imbalance_mean_5m", "qa_ticks_imbalance_mean_15m", "qa_ticks_imbalance_mean_30m",
    "Bid-Ask Stale Indicator",
)


def feature_columns(*, release: str = api.FEATURE_RELEASE, include_quotes: bool = False) -> tuple[str, ...]:
    """Return ordered model predictors for a frozen release and quote setting."""
    if release == api.LEGACY_FEATURE_RELEASE:
        return V3_SHARED_FEATURES + V3_QUOTE_FEATURES if include_quotes else V3_SHARED_FEATURES
    if release != api.FEATURE_RELEASE:
        raise ValueError(f"Unsupported feature release {release!r}. Choose from {RELEASES}.")
    if include_quotes:
        return api.CANDIDATE_FEATURE_COLUMNS
    quote_columns = set(V3_QUOTE_FEATURES) | set(DECOMP_GROUPS["quote_volatility"])
    return tuple(
        name for name in api.CANDIDATE_FEATURE_COLUMNS
        if name not in quote_columns and not name.startswith("log_spread")
    )


def load_panel(path: str | Path | None = None, *, release: str = api.FEATURE_RELEASE) -> pd.DataFrame:
    """Load a cached release, or a local combined Parquet of the same schema."""
    predictors = feature_columns(release=release, include_quotes=True)
    trailing_rv = ("rv_5m", "rv_15m", "rv_30m")
    columns = list(dict.fromkeys((*predictors, *trailing_rv, *api.TARGET_COLUMNS)))
    if path is not None:
        return api.read_parquet_robust(path, columns=["timestamp", "asset", *columns])
    return api.load_dataset(release=release, columns=columns).reset_index()


def prepare_inputs(
    panel: pd.DataFrame, *, horizon: int = 15, include_quotes: bool = False,
    release: str = api.FEATURE_RELEASE,
) -> pd.DataFrame:
    """Return model inputs, historical RV and one target, indexed by (timestamp, asset).

    Keep rows with a valid, observed target at the requested horizon. Missing
    predictor values stay in the frame for XGBoost. The target is the last column.
    """
    if horizon not in (5, 15, 30):
        raise ValueError("horizon must be 5, 15, or 30 minutes")

    target = f"target_h{horizon}"
    valid = panel[f"target_valid_h{horizon}"].eq(True).fillna(False) & panel[target].notna()
    features = feature_columns(release=release, include_quotes=include_quotes)
    # Raw trailing RV is a v3 predictor and a scoring input for both releases.
    columns = list(dict.fromkeys(("timestamp", "asset", *features, f"rv_{horizon}m", target)))
    prepared = panel.loc[valid, columns].set_index(["timestamp", "asset"])
    if not prepared.index.is_unique:
        raise ValueError("Eligible input rows must have unique (timestamp, asset) keys.")
    return prepared.sort_index()
