import math
import unittest
from itertools import product

import pandas as pd

from xgb_baseline.graphic_tables import common_preferred
from xgb_baseline.table_comparisons import build_comparisons


REPRESENTATIONS = ("raw", "normalized", "raw_plus_normalized")
QUOTES = ("no quotes", "with quotes")
STRATEGIES = ("ID off", "ID on", "per ticker")


def synthetic_scores(monthly_overrides=None):
    months = ("2021-03", "2021-04", "2021-05", "2021-06")
    counts = (10, 10, 10, 100)
    overrides = monthly_overrides or {}
    records = []
    for i, setting in enumerate(product(REPRESENTATIONS, QUOTES, STRATEGIES)):
        forecast = " / ".join(setting)
        values = overrides.get(setting, [2 + i / 10] * len(months))
        for period, count, value in zip(months, counts, values):
            records.append((period, forecast, count, value))
        combined = math.sqrt(sum(n * v**2 for n, v in zip(counts, values)) / sum(counts))
        records.append(("All months", forecast, sum(counts), combined))
    return pd.DataFrame(records, columns=["period", "forecast", "rows", "RMSE"])


class TestGraphicTables(unittest.TestCase):
    def test_each_row_varies_only_its_setting_and_covers_every_control(self):
        expected = {
            "quotes": [[(r, q, s) for q in QUOTES] for r, s in product(REPRESENTATIONS, STRATEGIES)],
            "ticker_ids": [[(r, q, s) for s in STRATEGIES[:2]] for r, q in product(REPRESENTATIONS, QUOTES)],
            "representation": [[(r, q, s) for r in REPRESENTATIONS] for q, s in product(QUOTES, STRATEGIES)],
            "strategy": [[(r, q, s), (r, q, "per ticker")] for r, q, s in product(REPRESENTATIONS, QUOTES, STRATEGIES[:2])],
        }
        tables = build_comparisons(synthetic_scores())
        self.assertCountEqual([table.key for table in tables], expected)
        for table in tables:
            with self.subTest(table=table.key):
                actual = [frozenset(row.configs) for row in table.rows]
                wanted = [frozenset(" / ".join(setting) for setting in row) for row in expected[table.key]]
                self.assertCountEqual(actual, wanted)

    def test_combined_winner_can_have_fewer_monthly_wins_and_ties_credit_both(self):
        left = ("raw", "no quotes", "per ticker")
        right = ("raw", "with quotes", "per ticker")
        tied_left = ("normalized", "no quotes", "ID on")
        tied_right = ("normalized", "with quotes", "ID on")
        scores = synthetic_scores({
            left: [1, 1, 1, 3], right: [1, 2, 2, 1],
            tied_left: [1, 2, 3, 4], tied_right: [1, 2, 3, 4],
        })
        quotes = next(t for t in build_comparisons(scores) if t.key == "quotes")
        row = next(r for r in quotes.rows if " / ".join(left) in r.configs)
        self.assertEqual(row.month_wins, (3, 2))
        self.assertEqual(row.preferred, (False, True))
        tied = next(r for r in quotes.rows if " / ".join(tied_left) in r.configs)
        self.assertEqual(tied.month_wins, (4, 4))
        self.assertEqual(tied.preferred, (True, True))

    def test_intersection_includes_per_ticker_when_it_beats_both_pooled_models(self):
        separate = ("raw", "no quotes", "per ticker")
        pooled = ("normalized", "with quotes", "ID on")
        scores = synthetic_scores({separate: [0.25] * 4, pooled: [0.5] * 4})
        candidates = common_preferred(build_comparisons(scores))
        self.assertEqual(candidates, {" / ".join(separate), " / ".join(pooled)})

        # Beating one pooled comparator is insufficient to retain the separate model.
        rival = ("raw", "no quotes", "ID on")
        scores = synthetic_scores({separate: [0.25] * 4, pooled: [0.5] * 4, rival: [0.125] * 4})
        self.assertEqual(common_preferred(build_comparisons(scores)), {" / ".join(rival), " / ".join(pooled)})
