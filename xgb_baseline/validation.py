import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

# Support importing this module directly from the baseline directory.
repo_root = str(Path(__file__).resolve().parents[1])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from intraday_vol.validation.walk_forward import Fold, monthly_walk_forward_splits


def make_folds(
    timestamps: pd.DatetimeIndex | pd.MultiIndex,
    *,
    horizon: int = 15,
    validation_months: Sequence[str] = ("2021-03", "2021-04", "2021-05", "2021-06"),
    test_month: str = "2021-07",
) -> list[Fold]:
    """Build expanding monthly folds with a gap equal to the forecast horizon in minutes.

    Pass the index from prepare_inputs() or its timestamp level. Each fold's
    train_mask and val_mask select row positions and can be reused for feature
    sets with identical indices. The test month and later rows are excluded.
    """
    if horizon not in (5, 15, 30):
        raise ValueError("horizon must be 5, 15, or 30 minutes")
    if isinstance(timestamps, pd.MultiIndex):
        timestamps = timestamps.get_level_values("timestamp")

    return monthly_walk_forward_splits(
        timestamps,
        val_months=validation_months,
        test_month=test_month,
        embargo_minutes=horizon,
    )
