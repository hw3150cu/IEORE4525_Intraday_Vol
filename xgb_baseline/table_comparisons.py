"""Controlled comparisons of the saved pooled and per-ticker validation scores."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd


REPRESENTATIONS = {
    "raw": "Raw",
    "normalized": "Normalized",
    "raw_plus_normalized": "Raw + normalized",
}
QUOTES = {"no quotes": "Without quotes", "with quotes": "With quotes"}
STRATEGIES = {
    "ID off": "Pooled, ID off",
    "ID on": "Pooled, ID on",
    "per ticker": "Per ticker",
}
POOLED = ("ID off", "ID on")
COMBINED = "All months"


@dataclass(frozen=True)
class ComparisonRow:
    controls: tuple[str, ...]
    configs: tuple[str, ...]
    rmses: tuple[float, ...]
    month_wins: tuple[int, ...]
    preferred: tuple[bool, ...]


@dataclass(frozen=True)
class ComparisonTable:
    key: str
    title: str
    controls: tuple[str, ...]
    settings: tuple[str, ...]
    rows: list[ComparisonRow]


def _rmse_matrix(scores: pd.DataFrame) -> pd.DataFrame:
    """Validate that each period scores the full set of models on equally many rows."""
    required = {"period", "forecast", "rows", "RMSE"}
    if not required.issubset(scores.columns):
        raise ValueError(f"Missing comparison columns: {sorted(required.difference(scores.columns))}")
    if scores[["period", "forecast"]].isna().any().any() or scores.duplicated(["period", "forecast"]).any():
        raise ValueError("Each forecast needs one named record per period.")
    periods = scores["period"].drop_duplicates()
    months = periods.loc[periods.ne(COMBINED)]
    if COMBINED not in periods.values or months.empty or not months.astype(str).str.fullmatch(
        r"[0-9]{4}-(?:0[1-9]|1[0-2])"
    ).all():
        raise ValueError("The results need monthly periods in YYYY-MM format and an All months period.")

    row_counts = pd.to_numeric(scores["rows"], errors="raise")
    counts_array = row_counts.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(counts_array).all() or not (row_counts.gt(0) & row_counts.mod(1).eq(0)).all():
        raise ValueError("Scored row counts must be positive integers.")
    counts = row_counts.groupby(scores["period"])
    if counts.nunique().ne(1).any():
        raise ValueError("All forecasts in a period must have the same scored row count.")
    per_period = counts.first()
    if per_period.loc[months].sum() != per_period.loc[COMBINED]:
        raise ValueError("The combined row count must equal the sum of the monthly row counts.")

    models = scores.loc[scores["forecast"].ne("Historical baseline"), ["period", "forecast", "RMSE"]].copy()
    models["RMSE"] = pd.to_numeric(models["RMSE"], errors="raise")
    expected = [" / ".join(c) for c in product(REPRESENTATIONS, QUOTES, STRATEGIES)]
    if set(models["forecast"]) != set(expected):
        raise ValueError("Expected all 18 representation, quote, and training strategy configurations.")
    matrix = models.pivot(index="period", columns="forecast", values="RMSE").reindex(
        index=[*sorted(months), COMBINED], columns=expected
    )
    values = matrix.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Every period must have a finite, nonnegative RMSE for every configuration.")
    return matrix


def build_comparisons(scores: pd.DataFrame) -> list[ComparisonTable]:
    """Build matched comparisons using saved combined RMSE and exact monthly minima."""
    matrix = _rmse_matrix(scores)
    monthly = matrix.drop(index=COMBINED)

    def compare(controls: tuple[str, ...], settings: list[tuple[str, str, str]]) -> ComparisonRow:
        configs = tuple(" / ".join(setting) for setting in settings)
        overall = matrix.loc[COMBINED, list(configs)]
        by_month = monthly.loc[:, list(configs)]
        wins = by_month.eq(by_month.min(axis=1), axis=0).sum(axis=0)
        return ComparisonRow(
            controls, configs, tuple(overall), tuple(wins), tuple(overall.eq(overall.min()))
        )

    quote_rows = [
        compare((REPRESENTATIONS[rep], STRATEGIES[strategy]), [(rep, quote, strategy) for quote in QUOTES])
        for rep, strategy in product(REPRESENTATIONS, STRATEGIES)
    ]
    id_rows = [
        compare((REPRESENTATIONS[rep], QUOTES[quote]), [(rep, quote, strategy) for strategy in POOLED])
        for rep, quote in product(REPRESENTATIONS, QUOTES)
    ]
    representation_rows = [
        compare((QUOTES[quote], STRATEGIES[strategy]), [(rep, quote, strategy) for rep in REPRESENTATIONS])
        for quote, strategy in product(QUOTES, STRATEGIES)
    ]
    strategy_rows = [
        compare((REPRESENTATIONS[rep], QUOTES[quote], pooled), [(rep, quote, pooled), (rep, quote, "per ticker")])
        for rep, quote, pooled in product(REPRESENTATIONS, QUOTES, POOLED)
    ]
    return [
        ComparisonTable("quotes", "Quote features", ("Representation", "Training strategy"),
                        tuple(QUOTES.values()), quote_rows),
        ComparisonTable("ticker_ids", "Ticker IDs in pooled models", ("Representation", "Quote features"),
                        ("ID off", "ID on"), id_rows),
        ComparisonTable("representation", "Feature representation", ("Quote features", "Training strategy"),
                        tuple(REPRESENTATIONS.values()), representation_rows),
        ComparisonTable("strategy", "Training strategy", ("Representation", "Quote features", "Pooled ticker ID"),
                        ("Pooled", "Per ticker"), strategy_rows),
    ]
