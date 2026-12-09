import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

# Support importing this module directly from the baseline directory.
repo_root = str(Path(__file__).resolve().parents[1])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from intraday_vol.evaluation.metrics import regression_metrics
from intraday_vol.targets.forward_rv import TARGET_EPS


def matched_forecasts(
    actual: pd.Series, predicted: Mapping[str, pd.Series], trailing_rv: pd.Series
) -> pd.DataFrame:
    """Align the target and all forecasts on their common finite ticker-minutes.

    actual and predicted are in log-volatility units. trailing_rv is the
    same-horizon historical volatility from the Parquet, in its original units.
    """
    baseline = np.log(trailing_rv.astype(float) + TARGET_EPS)
    series = [actual, baseline, *predicted.values()]
    if any(not values.index.is_unique for values in series):
        raise ValueError("Each series must have one observation per (timestamp, asset).")

    aligned = pd.concat(series, axis=1, join="inner", keys=["actual", "Historical baseline", *predicted])
    matched = aligned.loc[np.isfinite(aligned).fillna(False).all(axis=1)]
    if matched.empty:
        raise ValueError("No ticker-minutes have a finite target, baseline, and prediction from every model.")
    return matched


def score_matched_forecasts(matched: pd.DataFrame) -> pd.DataFrame:
    """Score the baseline and each model on the rows returned by matched_forecasts."""
    rows = []
    for name in matched.columns[1:]:
        metrics = regression_metrics(matched["actual"], matched[name], matched["Historical baseline"])
        rows.append({
            "forecast": name,
            "rows": metrics["n"],
            "MAE": metrics["mae"],
            "RMSE": metrics["rmse"],
            "OOS R2": metrics["oos_r2"],
            "QLIKE": metrics["qlike"],
            "Spearman": metrics["rank_corr"],
        })
    return pd.DataFrame(rows)


def evaluate_predictions(
    actual: pd.Series, predicted: Mapping[str, pd.Series], trailing_rv: pd.Series
) -> pd.DataFrame:
    """Score the historical baseline and models on ticker-minutes shared by every forecast."""
    return score_matched_forecasts(matched_forecasts(actual, predicted, trailing_rv))


def _strategy_rmses(scores: pd.DataFrame, strategies: list[str]) -> pd.DataFrame:
    """Arrange the matched scores by period, feature configuration and model strategy."""
    models = scores.loc[scores["forecast"].ne("Historical baseline")].copy()
    models[["features", "strategy"]] = models["forecast"].str.rsplit(" / ", n=1, expand=True)
    periods = list(models["period"].unique())
    if "All months" in periods:
        periods.remove("All months")
        periods.append("All months")
    index = pd.MultiIndex.from_product([periods, models["features"].unique()], names=["period", "features"])
    table = models.pivot(index=["period", "features"], columns="strategy", values="RMSE")
    table = table.reindex(index=index, columns=strategies)
    if table.isna().any().any():
        raise ValueError("Each period and feature configuration needs RMSE for every compared strategy.")
    return table


def ticker_rmse_deltas(scores: pd.DataFrame) -> pd.DataFrame:
    """Return matched pooled RMSE with ticker ID minus RMSE without it for each period."""
    table = _strategy_rmses(scores, ["ID off", "ID on"])
    deltas = (table["ID on"] - table["ID off"]).unstack("period")
    return deltas.reindex(index=table.index.unique("features"), columns=table.index.unique("period"))


def strategy_rmse_comparison(scores: pd.DataFrame) -> pd.DataFrame:
    """Compare per-ticker and pooled RMSE for each period and feature configuration."""
    table = _strategy_rmses(scores, ["ID off", "ID on", "per ticker"]).rename(
        columns={"ID off": "pooled ID off", "ID on": "pooled ID on"}
    )
    table["per ticker - pooled ID on"] = table["per ticker"] - table["pooled ID on"]
    table["per ticker - pooled ID off"] = table["per ticker"] - table["pooled ID off"]
    return table.rename_axis(columns=None).reset_index()
