import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from intraday_vol import api
from xgb_baseline.inputs import feature_columns, load_panel, prepare_inputs


class TestReleaseInputs(unittest.TestCase):
    def test_release_predictors_and_quote_controls(self):
        v4 = feature_columns(include_quotes=True)
        v4_shared = set(feature_columns(include_quotes=False))
        self.assertEqual(v4, api.CANDIDATE_FEATURE_COLUMNS)
        self.assertEqual((len(v4_shared), len(v4)), (94, 123))
        self.assertTrue(v4_shared < set(v4))
        self.assertEqual(feature_columns(include_quotes=False), tuple(col for col in v4 if col in v4_shared))
        self.assertTrue({"log_realized_amihud_15m", "log_rv_rel_market_15m", "log_rv_5d_mean"} <= v4_shared)
        for quote in ("Bid-Ask Stale Indicator", "mid_ret_1m", "qa_volume_imbalance",
                      "log_spread", "log_mid_rv_15m", "log_noise_ratio_30m"):
            self.assertIn(quote, v4)
            self.assertNotIn(quote, v4_shared)
        self.assertTrue(set(v4).isdisjoint((*api.TARGET_COLUMNS, "rv_5m", "rv_15m", "rv_30m")))

        v3 = feature_columns(release="dataset-v3", include_quotes=True)
        v3_shared = feature_columns(release="dataset-v3", include_quotes=False)
        self.assertEqual((len(v3_shared), len(v3)), (75, 98))
        self.assertIn("rv_15m", v3_shared)
        self.assertIn("spread", v3)
        self.assertNotIn("spread", v3_shared)
        self.assertNotIn("log_spread", v3)

    def test_preparation_keeps_the_baseline_and_filters_each_horizons_target(self):
        timestamps = pd.date_range("2021-03-02 10:00", periods=4, freq="min", tz="America/New_York")
        panel = pd.DataFrame(1.0, index=range(4), columns=api.CANDIDATE_FEATURE_COLUMNS)
        panel["asset"] = "ABR"
        panel["timestamp"] = timestamps[::-1]
        panel["unapproved_predictor"] = 999
        for offset, horizon in enumerate((5, 15, 30)):
            panel[f"rv_{horizon}m"] = np.arange(4) + 0.1 * horizon
            panel[f"rv_h{horizon}"] = 999
            panel[f"target_h{horizon}"] = [float(horizon), 1.0, 2.0, np.nan]
            panel[f"target_valid_h{horizon}"] = np.arange(4) != offset
        panel["log_rv_5d_mean"] = np.nan

        for offset, horizon in enumerate((5, 15, 30)):
            target, baseline = f"target_h{horizon}", f"rv_{horizon}m"
            expected = panel.drop(index=[offset, 3]).set_index(["timestamp", "asset"]).sort_index()
            for quotes in (False, True):
                with self.subTest(horizon=horizon, quotes=quotes):
                    features = list(feature_columns(include_quotes=quotes))
                    result = prepare_inputs(panel, horizon=horizon, include_quotes=quotes)
                    pd.testing.assert_frame_equal(result, expected[features + [baseline, target]])

    def test_cached_releases_and_explicit_parquet_use_the_robust_reader(self):
        times = pd.date_range("2021-05-03 10:00", periods=2, freq="min", tz="America/New_York")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"INTRADAY_VOL_DATA": directory}),
            patch.object(api, "ASSETS", ("ABR",)),
            patch.object(api, "fetch_file", side_effect=AssertionError("The fixture must stay offline")),
            patch.object(pd, "read_parquet", side_effect=AssertionError("Use the team's robust reader")),
        ):
            for release, level in (("dataset-v3", 3.0), ("dataset-v4", 4.0)):
                features = list(feature_columns(release=release, include_quotes=True))
                columns = list(dict.fromkeys([*features, *api.TARGET_COLUMNS, "rv_5m", "rv_15m", "rv_30m"]))
                panel = pd.DataFrame(level, index=range(len(times)), columns=columns)
                for h in (5, 15, 30):
                    panel[f"target_valid_h{h}"] = True
                panel["asset"], panel["timestamp"] = "ABR", times
                path = Path(directory) / release / "ABR.parquet"
                path.parent.mkdir()
                panel.to_parquet(path, index=False)
                kwargs = {"release": release} if release == "dataset-v3" else {}
                from_cache = prepare_inputs(load_panel(**kwargs), include_quotes=True, **kwargs)
                from_path = prepare_inputs(load_panel(path, **kwargs), include_quotes=True, **kwargs)
                pd.testing.assert_frame_equal(from_cache, from_path)
                self.assertEqual(str(from_cache.index.get_level_values("timestamp").tz), "America/New_York")
                self.assertEqual(from_cache["target_h15"].tolist(), [level, level])
                self.assertEqual(list(from_cache.columns).count("rv_15m"), 1)
                self.assertEqual(list(from_cache.columns[:len(features)]), features)
