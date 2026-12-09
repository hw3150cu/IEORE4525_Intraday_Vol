import unittest
from unittest.mock import patch

import pandas as pd

from xgb_baseline.per_ticker import predict_per_ticker


class TestPerTickerForecast(unittest.TestCase):
    def setUp(self):
        names = ["timestamp", "asset"]
        train_index = pd.MultiIndex.from_tuples([(1, "A"), (1, "B"), (2, "A")], names=names)
        val_index = pd.MultiIndex.from_tuples([(3, "B"), (3, "A"), (4, "B")], names=names)
        self.train_x = pd.DataFrame({"feature": [4, 5, 6]}, index=train_index)
        self.train_y = pd.Series([1.0, 10.0, 3.0], index=train_index)
        self.val_x = pd.DataFrame({"feature": [7, 8, 9]}, index=val_index)
        self.settings = dict(horizon=15, fold_number=2, include_quotes=True, representation="normalized")

    def test_interleaved_validation_rows_use_only_their_tickers_training_rows(self):
        def fit(features, targets, *, ticker, **settings):
            self.assertEqual(settings, self.settings)
            expected = self.train_x.index.get_level_values("asset") == ticker
            pd.testing.assert_frame_equal(features, self.train_x.loc[expected])
            pd.testing.assert_series_equal(targets, self.train_y.loc[expected])
            return (ticker, targets.mean()), None, False

        def forecast(model, features):
            ticker, offset = model
            self.assertTrue((features.index.get_level_values("asset") == ticker).all())
            return (features["feature"] + offset).rename("predicted_log_rv")

        with patch("xgb_baseline.per_ticker.load_or_train_model", side_effect=fit) as fitter, \
                patch("xgb_baseline.per_ticker.predict", side_effect=forecast):
            result = predict_per_ticker(self.train_x, self.train_y, self.val_x, **self.settings)
        self.assertEqual(fitter.call_count, 2)
        expected = pd.Series([17.0, 10.0, 19.0], index=self.val_x.index, name="predicted_log_rv")
        pd.testing.assert_series_equal(result, expected)

    def test_unseen_validation_ticker_is_rejected_before_fitting(self):
        val_x = self.val_x.rename(index={"A": "COIN"}, level="asset")
        with patch("xgb_baseline.per_ticker.load_or_train_model") as fitter:
            with self.assertRaisesRegex(ValueError, "without training rows.*COIN"):
                predict_per_ticker(self.train_x, self.train_y, val_x, **self.settings)
        fitter.assert_not_called()
