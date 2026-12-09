"""Script version of the Phase 1 data-cleaning notebook.

Original author: Matthew (branch `Data-Cleaning-(Matthew)`; notebooks in
`notebooks/`). Synced here to V4 semantics and maintained as the packaged
pipeline module.

The cleaning semantics intentionally match the current V4 notebook: each trading
date is reindexed onto the explicit 09:30-16:00 session grid, prices are forward
filled (with a backward fill only for leading gaps), activity fields are zero
filled, and no rows are dropped after reindexing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK_COLUMNS = [
    "Open",
    "Close",
    "High",
    "Low",
    "Value",
    "Volume",
    "Number Ticks",
]

TRADE_PRICE_COLUMNS = ["Trade Open", "Trade Close", "Trade High", "Trade Low"]
TRADE_ACTIVITY_COLUMNS = ["Trade Value", "Trade Volume", "Trade Number Ticks"]
QUOTE_PRICE_COLUMNS = [
    "Bid Open",
    "Bid Close",
    "Bid High",
    "Bid Low",
    "Ask Open",
    "Ask Close",
    "Ask High",
    "Ask Low",
]
QUOTE_ACTIVITY_COLUMNS = [
    "Bid Value",
    "Bid Volume",
    "Bid Number Ticks",
    "Ask Value",
    "Ask Volume",
    "Ask Number Ticks",
]
RETURN_HORIZONS = [1, 5, 15, 30]


def reindex_to_session_grid(trade_dataset: pd.DataFrame) -> pd.DataFrame:
    """Reindex each trading date onto the explicit 09:30-16:00 minute grid.

    Missing minutes are inserted as NaN rows; raw rows outside the session are
    dropped. Mirrors the V3 notebook exactly.
    """
    sessions = []
    for _, session in trade_dataset.groupby(trade_dataset.index.date, sort=True):
        first = session.index[0]
        grid = pd.date_range(
            start=first.replace(hour=9, minute=30),
            end=first.replace(hour=16, minute=0),
            freq="min",
        )
        sessions.append(session.reindex(grid))
    return pd.concat(sessions)


def discover_stocks(data_dir: str | Path) -> list[str]:
    files = os.listdir(data_dir)
    return sorted(x.split(".")[0] for x in files if "csv" in x)


def read_block(data_path: str | Path, usecols: list[int], prefix: str) -> pd.DataFrame:
    names = ["Datetime"] + [f"{prefix} {column}" for column in BLOCK_COLUMNS]
    dataset = pd.read_csv(
        data_path,
        skiprows=4,
        usecols=usecols,
        low_memory=False,
        index_col=0,
        names=names,
    )
    dataset.index = (
        pd.to_datetime(dataset.index, format="mixed", errors="coerce")
        .tz_localize("America/New_York")
        .floor("min")
    )
    return dataset


def add_trade_returns(trade_dataset: pd.DataFrame) -> pd.DataFrame:
    data_dates = trade_dataset.index.date
    for horizon in RETURN_HORIZONS:
        trade_dataset[f"Log {horizon}-Minute Return"] = trade_dataset[
            "Trade Close"
        ].groupby(data_dates, group_keys=False).transform(
            lambda x, horizon=horizon: np.log(x.pct_change(periods=horizon) + 1)
        )
    return trade_dataset


def clean_stock(stock: str, data_dir: str | Path = "raw_data") -> pd.DataFrame:
    data_path = os.path.join(data_dir, str(stock) + ".csv")

    trade_dataset = read_block(data_path, list(range(0, 8)), "Trade")
    trade_dataset = reindex_to_session_grid(trade_dataset)
    # V4: staleness is marked BEFORE filling so downstream can tell carried
    # prices from observed ones; prices are forward-filled only — the V3
    # backward-fill copied future same-day prices into opening minutes, which
    # is lookahead. Leading minutes with no prior price stay NaN.
    trade_dataset["Trade Stale Indicator"] = trade_dataset[
        TRADE_PRICE_COLUMNS + TRADE_ACTIVITY_COLUMNS
    ].isna().any(axis=1)
    trade_dataset[TRADE_PRICE_COLUMNS] = trade_dataset[TRADE_PRICE_COLUMNS].ffill()
    trade_dataset[TRADE_ACTIVITY_COLUMNS] = trade_dataset[
        TRADE_ACTIVITY_COLUMNS
    ].fillna(0)
    trade_dataset = add_trade_returns(trade_dataset)

    bid_dataset = read_block(data_path, list(range(9, 17)), "Bid")
    ask_dataset = read_block(data_path, list(range(18, 26)), "Ask")

    combined_bid_ask_dataset = pd.merge(
        left=bid_dataset,
        right=ask_dataset,
        how="outer",
        left_index=True,
        right_index=True,
    )
    complete_dataset = pd.merge(
        left=trade_dataset,
        right=combined_bid_ask_dataset,
        how="left",
        left_index=True,
        right_index=True,
    )

    complete_dataset = complete_dataset.loc[
        (complete_dataset.index.time >= pd.to_datetime("9:30").time())
        & (complete_dataset.index.time <= pd.to_datetime("16:00").time())
    ]

    # V3 fills quote prices and activity AFTER the merge, so no trade row is
    # dropped for lacking an exactly aligned quote observation. The same
    # backward-fill caveat applies to leading quote gaps.
    complete_dataset["Bid-Ask Stale Indicator"] = complete_dataset[
        QUOTE_PRICE_COLUMNS + QUOTE_ACTIVITY_COLUMNS
    ].isna().any(axis=1)
    complete_dataset[QUOTE_PRICE_COLUMNS] = complete_dataset[QUOTE_PRICE_COLUMNS].ffill()
    complete_dataset[QUOTE_ACTIVITY_COLUMNS] = complete_dataset[
        QUOTE_ACTIVITY_COLUMNS
    ].fillna(0)

    complete_dataset["Bid-Ask Verification"] = (
        complete_dataset["Bid Close"] <= complete_dataset["Ask Close"]
    )

    return complete_dataset


def clean_all_stocks(
    data_dir: str | Path = "raw_data", stocks: list[str] | None = None
) -> dict[str, pd.DataFrame]:
    stock_list = stocks if stocks is not None else discover_stocks(data_dir)
    return {stock: clean_stock(stock, data_dir) for stock in stock_list}


def write_cleaned_data(
    cleaned_stock_data: dict[str, pd.DataFrame], output_dir: str | Path
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for stock, dataset in cleaned_stock_data.items():
        output_path = os.path.join(output_dir, stock + ".csv")
        dataset.to_csv(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Phase 1 intraday data-cleaning pipeline."
    )
    parser.add_argument(
        "--data-dir",
        default="raw_data",
        help="Directory containing the raw CSV files (default: raw_data).",
    )
    parser.add_argument(
        "--stocks",
        nargs="*",
        default=None,
        help="Optional subset of stock tickers to clean (default: all CSVs).",
    )
    parser.add_argument(
        "--output-dir",
        default="cleaned_data",
        help="Directory for cleaned CSV output (default: cleaned_data).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run the cleaning pipeline without writing cleaned CSV files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stocks = args.stocks if args.stocks else discover_stocks(args.data_dir)
    print("Stocks To Evaluate:")
    print(stocks)

    cleaned_stock_data = {}
    bid_ask_verifications = 0
    bid_ask_violations = 0
    for stock in stocks:
        print("-" * 80)
        print(f"Evaluating Stock: {stock}")
        complete_dataset = clean_stock(stock, args.data_dir)
        cleaned_stock_data[stock] = complete_dataset
        verification = complete_dataset["Bid-Ask Verification"]
        stock_verifications = int(verification.sum())
        stock_violations = int((~verification).sum())
        bid_ask_verifications += stock_verifications
        bid_ask_violations += stock_violations
        print(f"Bid-Ask Verifications: {stock_verifications}")
        print(f"Bid-Ask Violations: {stock_violations}")
        print(
            f"Completed {stock}: {len(complete_dataset):,} rows, "
            f"{len(complete_dataset.columns)} columns"
        )

    if not args.no_write:
        write_cleaned_data(cleaned_stock_data, args.output_dir)
        print(f"Cleaned CSV files written to: {args.output_dir}")

    print("Results On Bid-Ask Verification:")
    print(
        "Total Bid-Ask Violations (Closing Minute Bid > Closing Minute Ask): "
        f"{bid_ask_violations}"
    )
    print(
        "Total Bid-Ask Verifications (Closing Minute Bid <= Closing Minute Ask): "
        f"{bid_ask_verifications}"
    )
    total_checks = bid_ask_verifications + bid_ask_violations
    if total_checks:
        print(f"Total Bid-Ask Violation %: {bid_ask_violations / total_checks:.4%}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
