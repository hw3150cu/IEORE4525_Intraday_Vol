from __future__ import annotations

import hashlib
import inspect
import json
import logging
import pickle
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import numpy as np
import pandas as pd
import sklearn

try:
    import xgboost
    from xgboost import XGBRegressor
    from xgboost.core import XGBoostError
except ModuleNotFoundError:
    xgboost = None  # type: ignore[assignment]
    XGBRegressor = None  # type: ignore[assignment]
    XGBoostError = Exception  # type: ignore[assignment]

from xgb_baseline.training import MODEL_PARAMS, train_model


logger = logging.getLogger(__name__)
MODELS_DIR = Path(__file__).resolve().parent / "models"
# The progress wrapper observes model.fit. Keep its original spelling in the
# fingerprint so enabling the display also reuses previously trained models.
_TRAINING_SOURCE = inspect.getsource(train_model).replace(
    "_fit_with_progress(model, train_features, train_targets)",
    "model.fit(train_features, train_targets)",
)


def _fingerprint(
    features, targets, horizon, fold_number, include_quotes, *,
    representation="raw", include_ticker_ids=False, ticker=None, final_test_month=None,
):
    """Identify the fit by its settings, software, schema, and ordered training data."""
    signature = {
        "parameters": MODEL_PARAMS,
        "training_source": _TRAINING_SOURCE,
        "versions": [sys.version_info[:3], xgboost.__version__, sklearn.__version__,
                     np.__version__, pd.__version__],
        "horizon": horizon,
        "fold": fold_number,
        "include_quotes": include_quotes,
        "features": list(zip(features.columns, features.dtypes.astype(str))),
        "target": [targets.name, str(targets.dtype)],
        "index": [(name, str(features.index.get_level_values(i).dtype))
                  for i, name in enumerate(features.index.names)],
        "rows": len(features),
    }
    # Existing raw-model pickles were written before representation was a setting.
    if representation != "raw":
        if representation not in ("normalized", "raw_plus_normalized"):
            raise ValueError(f"Unknown feature representation: {representation!r}")
        signature["representation"] = representation
    # Older cache keys already describe the predictors used when ticker IDs are off.
    if include_ticker_ids:
        signature["include_ticker_ids"] = True
    if ticker is not None:
        signature["ticker"] = ticker
    if final_test_month is not None:
        signature["final_test_month"] = final_test_month
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8"))
    for data in (features, targets):
        row_hashes = pd.util.hash_pandas_object(data, index=True)
        digest.update(row_hashes.to_numpy(dtype="<u8").tobytes())
    return digest.hexdigest()


def load_or_train_model(
    train_features: pd.DataFrame,
    train_targets: pd.Series,
    *,
    horizon: int,
    fold_number: int | None = None,
    final_test_month: str | None = None,
    include_quotes: bool,
    representation: str = "raw",
    include_ticker_ids: bool = False,
    ticker: str | None = None,
    models_dir: Path = MODELS_DIR,
) -> tuple[XGBRegressor, Path, bool]:
    """Load or fit a model for one validation fold or a final calendar-month holdout."""
    if (fold_number is None) == (final_test_month is None):
        raise ValueError("Specify exactly one of fold_number and final_test_month.")
    cache_dir = Path(models_dir)
    if final_test_month is None:
        split = f"fold{fold_number}"
    else:
        if not re.fullmatch(r"[0-9]{4}-(?:0[1-9]|1[0-2])", final_test_month):
            raise ValueError("final_test_month must be a YYYY-MM calendar month.")
        cache_dir /= "final"
        split = f"final_{final_test_month}"
    key = _fingerprint(
        train_features, train_targets, horizon, fold_number, include_quotes,
        representation=representation, include_ticker_ids=include_ticker_ids, ticker=ticker,
        final_test_month=final_test_month,
    )
    quote_flag = "with_quotes" if include_quotes else "no_quotes"
    variant = "" if representation == "raw" else f"_{representation}"
    ticker_flag = "_ticker_ids" if include_ticker_ids else ""
    if ticker is not None:
        cache_dir /= "per_ticker"
        ticker_flag += f"_asset_{quote(ticker, safe='')}"
    path = cache_dir / f"xgb_h{horizon}_{split}_{quote_flag}{variant}{ticker_flag}_{key}.pkl"

    if path.is_file():
        try:
            logger.info("Loading the saved model...")
            with path.open("rb") as file:
                model = pickle.load(file)
            if isinstance(model, XGBRegressor) and getattr(model, "_training_cache_key", None) == key:
                return model, path, True
            logger.warning("Cache key mismatch in %s. Refitting.", path.name)
        except (pickle.UnpicklingError, EOFError, ValueError, TypeError, AttributeError,
                ImportError, IndexError, XGBoostError) as error:
            logger.warning("Could not load %s (%s). Refitting.", path.name, error)

    logger.info("Training %d trees on %s rows...", MODEL_PARAMS["n_estimators"], f"{len(train_features):,}")
    model = train_model(train_features, train_targets)
    model._training_cache_key = key
    logger.info("Saving the trained model...")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete pickle, including when two runs train the same fold.
    file = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return model, path, False
