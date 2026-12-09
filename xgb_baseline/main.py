import argparse
import logging
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

# Support running this file directly from an IDE or the command line.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xgb_baseline.evaluation import evaluate_predictions, strategy_rmse_comparison, ticker_rmse_deltas
from intraday_vol import api
from xgb_baseline.graphic_tables import generate_graphic_tables, results_directory
from xgb_baseline.inputs import RELEASES, feature_columns, load_panel, prepare_inputs
from xgb_baseline.representations import iter_feature_representations, ticker_indicators
from xgb_baseline.validation import make_folds
from xgb_baseline.model_cache import load_or_train_model
from xgb_baseline.per_ticker import predict_per_ticker
from xgb_baseline.training import predict
from intraday_vol.evaluation.metrics import rmse


logger = logging.getLogger(__name__)


def main(horizon: int = 15, *, release: str = api.FEATURE_RELEASE) -> None:
    """Compare pooled and separate ticker models on validation rows with ticker history."""
    target = f"target_h{horizon}"
    trailing_rv = f"rv_{horizon}m"
    logger.info("Loading %s inputs for the %d-minute model...", release, horizon)
    panel = prepare_inputs(load_panel(release=release), horizon=horizon, include_quotes=True, release=release)
    logger.info("Building walk-forward folds for %s eligible rows...", f"{len(panel):,}")
    folds = make_folds(panel.index, horizon=horizon)
    predictions_by_month = {}
    for fold in folds:
        month = fold.val_start.strftime("%Y-%m")
        forecasts = {}
        train_y = panel.loc[fold.train_mask, target]
        fold_val_y = panel.loc[fold.val_mask, target]
        train_assets = train_y.index.get_level_values("asset").unique()
        val_assets = fold_val_y.index.get_level_values("asset")
        known = val_assets.isin(train_assets)
        all_known = known.all()
        val_y = fold_val_y.loc[known]
        if not all_known:
            logger.info("%s | Excluding %s eligible rows without ticker training history (%s)",
                        month, f"{(~known).sum():,}", ", ".join(val_assets[~known].unique()))
        train_ids, val_ids = ticker_indicators(train_y.index, val_y.index)
        for include_quotes in (False, True):
            quote_label = "with quotes" if include_quotes else "no quotes"
            columns = list(feature_columns(release=release, include_quotes=include_quotes))
            variants = iter_feature_representations(
                panel.loc[fold.train_mask, columns], panel.loc[fold.val_mask, columns]
            )
            for representation, train_x, val_x in variants:
                if not all_known:
                    val_x = val_x.loc[known]
                for include_ticker_ids in (False, True):
                    ticker_label = "ID on" if include_ticker_ids else "ID off"
                    label = f"{representation} / {quote_label} / {ticker_label}"
                    run_label = f"Fold {fold.fold}/{len(folds)} ({month}, {label})"
                    start = perf_counter()
                    fit_x, predict_x = train_x, val_x
                    if include_ticker_ids:
                        fit_x = pd.concat([train_x, train_ids], axis=1)
                        predict_x = pd.concat([val_x, val_ids], axis=1)
                    logger.info("%s | Checking the model cache...", run_label)
                    model, _, cache_hit = load_or_train_model(
                        fit_x, train_y, horizon=horizon, fold_number=fold.fold,
                        include_quotes=include_quotes, representation=representation,
                        include_ticker_ids=include_ticker_ids,
                    )
                    logger.info("%s | Predicting %s rows...", run_label, f"{len(val_y):,}")
                    forecasts[label] = predict(model, predict_x)
                    logger.info("%s | %s | RMSE before baseline matching %.6f in %.1fs",
                                run_label, "loaded" if cache_hit else "trained",
                                rmse(val_y, forecasts[label]), perf_counter() - start)
                    del fit_x, predict_x, model
                label = f"{representation} / {quote_label} / per ticker"
                logger.info("Fold %d/%d (%s, %s) | Fitting or loading separate models...",
                            fold.fold, len(folds), month, label)
                forecasts[label] = predict_per_ticker(
                    train_x, train_y, val_x, horizon=horizon, fold_number=fold.fold,
                    include_quotes=include_quotes, representation=representation,
                )
                del train_x, val_x
        predictions_by_month[month] = pd.DataFrame(forecasts)

    predictions_by_month["All months"] = pd.concat(list(predictions_by_month.values()))
    tables = []
    for period, predictions in predictions_by_month.items():
        observed = panel.loc[predictions.index, [target, trailing_rv]]
        scores = evaluate_predictions(observed[target], dict(predictions.items()), observed[trailing_rv])
        scores.insert(0, "period", period)
        tables.append(scores)
    scores = pd.concat(tables, ignore_index=True)
    results_path = results_directory(release) / f"per_ticker_comparison_h{horizon}.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(results_path, index=False)
    print(f"\n{horizon}-minute validation metrics on matched ticker-minutes")
    print(scores.to_string(index=False, float_format="{:.6f}".format))
    print("\nRMSE change from adding ticker IDs (ID on minus ID off)")
    print(ticker_rmse_deltas(scores).to_string(float_format="{:+.6f}".format))
    print("\nRMSE on matched rows by training strategy (negative differences favor per-ticker training)")
    print(strategy_rmse_comparison(scores).to_string(index=False, float_format="{:.6f}".format))
    print(f"\nFull validation metrics saved to {results_path}")
    generate_graphic_tables(scores, results_path.parent, horizon=horizon)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run monthly XGBoost validation on a frozen dataset.")
    parser.add_argument("--horizon", type=int, choices=(5, 15, 30), default=15)
    parser.add_argument("--release", choices=RELEASES, default=api.FEATURE_RELEASE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    main(args.horizon, release=args.release)
