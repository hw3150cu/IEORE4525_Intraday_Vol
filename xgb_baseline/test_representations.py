import unittest

import numpy as np
import pandas as pd

from xgb_baseline.representations import iter_feature_representations, ticker_indicators


class TestFeatureRepresentations(unittest.TestCase):
    def test_ticker_indicators_use_only_tickers_observed_in_training(self):
        # The two slices retain the full panel's categorical vocabulary.
        assets = pd.Categorical(["B", "A", "B", "NEW", "B"], categories=["NEW", "B", "A"])
        index = pd.MultiIndex.from_arrays([[1, 1, 2, 3, 3], assets], names=["timestamp", "asset"])
        train_index, val_index = index[:3], index[3:]
        train, val = ticker_indicators(train_index, val_index)
        columns = ["ticker_A", "ticker_B"]
        pd.testing.assert_frame_equal(
            train, pd.DataFrame([[0, 1], [1, 0], [0, 1]], index=train_index, columns=columns, dtype="uint8")
        )
        pd.testing.assert_frame_equal(
            val, pd.DataFrame([[0, 0], [0, 1]], index=val_index, columns=columns, dtype="uint8")
        )

    def test_coin_gets_an_indicator_only_after_appearing_in_training(self):
        names = ["timestamp", "asset"]
        march = pd.MultiIndex.from_tuples([(1, "ABR"), (1, "ZNGA")], names=names)
        april = pd.MultiIndex.from_tuples([(2, "COIN"), (2, "ABR")], names=names)
        may = pd.MultiIndex.from_tuples([(3, "COIN")], names=names)

        _, april_ids = ticker_indicators(march, april)
        pd.testing.assert_frame_equal(
            april_ids, pd.DataFrame([[0, 0], [1, 0]], index=april,
                                    columns=["ticker_ABR", "ticker_ZNGA"], dtype="uint8")
        )
        _, may_ids = ticker_indicators(march.append(april), may)
        pd.testing.assert_frame_equal(
            may_ids, pd.DataFrame([[0, 1, 0]], index=may,
                                  columns=["ticker_ABR", "ticker_COIN", "ticker_ZNGA"], dtype="uint8")
        )

    def test_held_out_values_use_frozen_training_statistics(self):
        train_index = pd.MultiIndex.from_tuples(
            [(1, "A"), (1, "B"), (2, "A"), (2, "B")], names=["timestamp", "asset"]
        )
        val_index = pd.MultiIndex.from_tuples(
            [(3, "NEW"), (3, "A"), (3, "B"), (4, "A")], names=train_index.names
        )
        train = pd.DataFrame(
            {"rv_15m": [1.0, 10.0, 3.0, 10.0], "tod_sin": [0.0, 0.0, 0.5, 0.5]}, index=train_index
        )
        val = pd.DataFrame(
            {"rv_15m": [12.0, 5.0, 10.0, np.nan], "tod_sin": [0.5, 0.5, 0.5, 0.7]}, index=val_index
        )
        variants = {name: (x, v) for name, x, v in iter_feature_representations(train, val)}
        _, normalized = variants["normalized"]
        _, combined = variants["raw_plus_normalized"]

        # NEW uses pooled training statistics; A uses (mean=2, std=1); B is constant.
        pooled_score = (12.0 - train.rv_15m.mean()) / train.rv_15m.std(ddof=0)
        np.testing.assert_allclose(normalized["rv_15m_z_by_ticker"], [pooled_score, 3.0, np.nan, np.nan])
        pd.testing.assert_series_equal(normalized["tod_sin"], val["tod_sin"])
        pd.testing.assert_frame_equal(combined[val.columns], val)
        self.assertEqual(list(combined.columns), ["rv_15m", "tod_sin", "rv_15m_z_by_ticker"])
        pd.testing.assert_series_equal(combined["rv_15m_z_by_ticker"], normalized["rv_15m_z_by_ticker"])
