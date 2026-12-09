"""Canonical dataset loading API for the intraday-volatility project.

One tested download/cache/read path so that every notebook and script sees
exactly the same panel. Teammates should not hand-roll their own release
download or ``pd.read_parquet`` glue: five slightly different versions of that
glue is how alignment bugs start. This module mirrors the philosophy of
:mod:`intraday_vol.modeling.support` — a single canonical bridge with the
invariants written down.

Data availability
-----------------
The data files below are derived row-by-row from the licensed course CSVs, so
they are **not distributed** with this repository or its releases. Build them
locally with ``python scripts/rebuild_data.py`` (raw CSVs in ``raw_data/``),
which writes exactly the cache layout described below, and check them with
``python scripts/verify_data.py``. Once the files are in the cache, nothing is
ever downloaded. The download chain further down is kept only for
environments that still host the files as release assets.

Two artifacts are read from that cache (historically GitHub release files):

* ``processed=True`` (the default) reads the engineered feature dataset from
  release :data:`FEATURE_RELEASE` (``dataset-v4``) — keys, calendar, 81 raw
  intraday features, 7 cross-asset features, 2 staleness flags, 53 canonical
  log/scale transforms, 22 volatility-decomposition/quote-RV/multi-day HAR
  features, and 9 targets/validity flags (**184 columns** total). Pass
  ``release="dataset-v3"`` (:data:`LEGACY_FEATURE_RELEASE`) to load the earlier
  109-column release for legacy baseline reproduction.
* ``processed=False`` reads the raw cleaned minute-bar panels from release
  :data:`PANELS_RELEASE` — the per-asset timeseries straight out of the
  cleaning module, with no derived features and no targets.

Both releases are per-asset, but their release assets use different names::

    <data_dir>/dataset-v4/<ASSET>.parquet
    <data_dir>/panels-v1/panel_<ASSET>.parquet

The combined ``feature_dataset_all.parquet`` file is deliberately never
downloaded: even an all-assets request concatenates the per-asset files, so
there is exactly one code path and no 100+ MB redundant cache entry.

Cache location
--------------
``data_dir`` defaults to ``~/.cache/intraday_vol/`` and can be overridden with
the ``INTRADAY_VOL_DATA`` environment variable (or the ``data_dir`` argument).
Files already present in the cache are used as-is and never re-downloaded.
Missing files are fetched through a three-step chain, because this is a
private repository:

1. ``gh release download`` when the authenticated GitHub CLI is on ``PATH``
   (teammates already use it for this repo);
2. the GitHub REST API with ``GITHUB_TOKEN`` (release-tag lookup, then the
   asset endpoint);
3. the plain public release URL, which works once the repository is public.

The public ``releases/download/...`` URL returns 404 for a private repo even
with a token, so it is deliberately the last fallback.

Timestamp normalisation
-----------------------
The artifacts store ``timestamp`` as a tz-aware ``America/New_York`` parquet
column. On pandas 3.x + recent pyarrow, ``pd.read_parquet`` can fail on that
column inside pandas' timezone standardisation. Every read here goes through
:func:`read_parquet_robust`, which reads the arrow table directly, drops the
pandas schema metadata, converts the timestamp column to a naive UTC arrow
column before it ever reaches pandas, and then re-localises it to
``America/New_York``. That keeps one small documented workaround instead of a
pandas-version check in every caller.

Returned frame
--------------
:func:`load_dataset` returns one DataFrame indexed by the tz-aware
``timestamp`` with the ``asset`` column present. Rows are concatenated asset by
asset in the requested order and each asset keeps the row order of its parquet
file. The frame is **not** re-sorted by ``(asset, timestamp)``: the artifact is
already written in time order per asset, and silently re-sorting would hide a
corrupt file rather than surface it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from intraday_vol.features.volatility_decomp import (
    DECOMP_LINEAR_BASIS_COLUMNS,
    DEFAULT_DECOMP_COLUMNS,
)
from intraday_vol.modeling.transforms import (
    DEFAULT_TRANSFORM_COLUMNS,
    LINEAR_BASIS_COLUMNS,
)

__all__ = [
    "ASSETS",
    "FEATURE_RELEASE",
    "LEGACY_FEATURE_RELEASE",
    "PANELS_RELEASE",
    "RETAINED_RAW_COLUMNS",
    "CANDIDATE_FEATURE_COLUMNS",
    "LINEAR_BASIS_FEATURE_COLUMNS",
    "TARGET_COLUMNS",
    "GITHUB_RELEASE_BASE",
    "GITHUB_API_BASE",
    "REPO_SLUG",
    "DEFAULT_DATA_DIR",
    "ENV_DATA_DIR",
    "FEATURE_FILENAME_TEMPLATE",
    "PANELS_FILENAME_TEMPLATE",
    "DatasetError",
    "FetchError",
    "resolve_data_dir",
    "dataset_filename",
    "read_parquet_robust",
    "validate_parquet",
    "fetch_file",
    "fetch_with_gh",
    "fetch_with_api",
    "fetch_from_url",
    "download_dataset",
    "load_dataset",
]

#: The 17 tickers in the released artifacts. Release files are per-asset.
ASSETS: tuple[str, ...] = (
    "ABR",
    "AMZN",
    "ASML",
    "BA",
    "COIN",
    "GS",
    "NET",
    "NFLX",
    "NIO",
    "NKE",
    "NVDA",
    "TGP",
    "TSLA",
    "UAL",
    "UBS",
    "USX",
    "ZNGA",
)

#: GitHub release holding the frozen final engineered feature dataset (184 columns:
#: all 109 dataset-v3 columns + 53 canonical transforms + 22 volatility decomposition).
FEATURE_RELEASE = "dataset-v4"

#: Prior 109-column raw-feature release kept frozen for historical baseline/PR #23 reproducibility.
LEGACY_FEATURE_RELEASE = "dataset-v3"

#: GitHub release holding the raw cleaned minute-bar panels (no features).
PANELS_RELEASE = "panels-v1"

#: Target and validity columns present in every feature release.
TARGET_COLUMNS: tuple[str, ...] = (
    "rv_h5",
    "target_h5",
    "target_valid_h5",
    "rv_h15",
    "target_h15",
    "target_valid_h15",
    "rv_h30",
    "target_h30",
    "target_valid_h30",
)

#: The 48 clean/bounded raw features retained from dataset-v3 alongside the
#: log/normalized and volatility-decomposition layers (calendar, staleness,
#: signed returns, high/low distances, volume accel, quote imbalances, higher
#: moments, and scale-free cross-asset terms).
RETAINED_RAW_COLUMNS: tuple[str, ...] = (
    "minutes_since_open",
    "day_of_week",
    "tod_sin",
    "tod_cos",
    "tod_sin2",
    "tod_cos2",
    "tod_sin3",
    "tod_cos3",
    "Trade Stale Indicator",
    "Bid-Ask Stale Indicator",
    "ret_1m",
    "ret_5m",
    "ret_15m",
    "ret_30m",
    "mid_ret_1m",
    "mid_ret_5m",
    "mid_ret_15m",
    "dist_from_high_5m",
    "dist_from_low_5m",
    "dist_from_high_15m",
    "dist_from_low_15m",
    "dist_from_high_30m",
    "dist_from_low_30m",
    "volume_accel_5m",
    "volume_accel_15m",
    "volume_accel_30m",
    "spread_chg_1m",
    "spread_chg_5m",
    "qa_volume_imbalance",
    "qa_ticks_imbalance",
    "qa_volume_imbalance_mean_5m",
    "qa_volume_imbalance_mean_15m",
    "qa_volume_imbalance_mean_30m",
    "qa_ticks_imbalance_mean_5m",
    "qa_ticks_imbalance_mean_15m",
    "qa_ticks_imbalance_mean_30m",
    "ret1m_autocorr_15m",
    "ret1m_autocorr_30m",
    "rskew_15m",
    "rkurt_15m",
    "rskew_30m",
    "rkurt_30m",
    "spread_zscore_15m",
    "spread_zscore_30m",
    "xasset_ret_mean",
    "xasset_logrv_mean",
    "xasset_ret_dispersion",
    "xasset_logrv_dispersion",
)

#: Full 123-column engineered candidate feature pool in ``dataset-v4``:
#: 48 retained raw + 53 canonical transforms + 22 volatility decomposition.
#: Includes the 14 explicit ``(a - b)`` log-difference contrasts (directly
#: penalizable pre-built spreads/ratios for Ridge/Lasso, and axis-aligned split
#: shortcuts for trees); actual feature selection happens in validation.
CANDIDATE_FEATURE_COLUMNS: tuple[str, ...] = (
    RETAINED_RAW_COLUMNS + DEFAULT_TRANSFORM_COLUMNS + DEFAULT_DECOMP_COLUMNS
)

#: 109-column exact full-rank algebraic basis of :data:`CANDIDATE_FEATURE_COLUMNS`:
#: omits the 14 exact ``(a - b)`` linear-span differences (10 in
#: ``LOG_DIFFERENCE_FEATURES`` + 4 in ``DECOMP_DIFFERENCE_FEATURES``) so
#: unpenalized OLS has no exact linear dependencies on complete rows.
#: Near-collinearity across window/activity families (e.g. within-asset value vs
#: volume ``rho ~ 0.998``; ~31 effective spectral dimensions) still remains, so
#: further pruning or regularization is decided via walk-forward validation.
LINEAR_BASIS_FEATURE_COLUMNS: tuple[str, ...] = (
    RETAINED_RAW_COLUMNS + LINEAR_BASIS_COLUMNS + DECOMP_LINEAR_BASIS_COLUMNS
)

#: Base URL for GitHub release assets; a v4 release only changes the constants.
GITHUB_RELEASE_BASE = (
    "https://github.com/hw3150cu/IEORE4525_Intraday_Vol/releases/download"
)

#: Repository slug used by the ``gh`` CLI and REST API fallbacks.
REPO_SLUG = "hw3150cu/IEORE4525_Intraday_Vol"

#: GitHub REST API base URL for the token fallback.
GITHUB_API_BASE = "https://api.github.com"

_REPO_API = f"{GITHUB_API_BASE}/repos/{REPO_SLUG}"


class _AuthStrippingRedirectHandler(HTTPRedirectHandler):
    """Drop ``Authorization`` when GitHub redirects to signed storage.

    The release-asset endpoint answers with a 302 to
    ``objects.githubusercontent.com``. That signed URL must not also receive
    the API token, because S3 rejects requests that carry two auth mechanisms.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            if urlparse(req.full_url).netloc != urlparse(newurl).netloc:
                redirected.remove_header("Authorization")
        return redirected


_API_OPENER = build_opener(_AuthStrippingRedirectHandler)


def _open_api_asset(request: Request, timeout: int = 120):
    """Open an API asset request with the auth-stripping redirect handler."""
    return _API_OPENER.open(request, timeout=timeout)


#: Default cache root; override with ``INTRADAY_VOL_DATA`` or ``data_dir``.
DEFAULT_DATA_DIR = Path.home() / ".cache" / "intraday_vol"

#: Environment variable that overrides the default cache root.
ENV_DATA_DIR = "INTRADAY_VOL_DATA"

#: Release-asset filename templates. The live releases are not named the same
#: way: dataset-v3 ships ``<ASSET>.parquet`` while panels-v1 ships
#: ``panel_<ASSET>.parquet``.
FEATURE_FILENAME_TEMPLATE = "{asset}.parquet"
PANELS_FILENAME_TEMPLATE = "panel_{asset}.parquet"

#: All artifact timestamps are US equity regular-session time.
_TIMEZONE = "America/New_York"

_TIMESTAMP = "timestamp"
_ASSET = "asset"


class DatasetError(RuntimeError):
    """Raised when a dataset file cannot be downloaded, validated, or read.

    ``ValueError`` is used instead for caller mistakes such as an unknown
    ticker, so a broad ``except DatasetError`` never hides a typo.
    """


class FetchError(RuntimeError):
    """Raised when one download strategy fails; the next one is tried."""


def resolve_data_dir(data_dir: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the cache root, expanding ``~`` and honouring the environment.

    Args:
        data_dir: Explicit cache root. When given it wins over the environment
            variable and the default.

    Returns:
        The cache root as an absolute-ish :class:`~pathlib.Path` (``~`` is
        expanded; the path is not required to exist yet).
    """
    if data_dir is not None:
        return Path(data_dir).expanduser()
    from_env = os.environ.get(ENV_DATA_DIR)
    if from_env:
        return Path(from_env).expanduser()
    return DEFAULT_DATA_DIR.expanduser()


def _release_for(processed: bool) -> str:
    return FEATURE_RELEASE if processed else PANELS_RELEASE


def dataset_filename(asset: str, processed: bool = True) -> str:
    """Return the release-asset filename for one ticker.

    The two releases name their per-asset files differently: ``dataset-v3``
    uses ``<ASSET>.parquet`` and ``panels-v1`` uses ``panel_<ASSET>.parquet``.
    Keeping the mapping here means a future release rename is a one-line
    change in the constants above.

    Args:
        asset: Ticker such as ``"ABR"``; normally one of :data:`ASSETS`.
        processed: ``True`` for the feature release, ``False`` for panels.

    Returns:
        The bare filename inside the release, without the cache directory.
    """
    template = FEATURE_FILENAME_TEMPLATE if processed else PANELS_FILENAME_TEMPLATE
    return template.format(asset=asset)


def _release_url(release: str, filename: str) -> str:
    return f"{GITHUB_RELEASE_BASE}/{release}/{filename}"


def _resolve_assets(assets: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Validate and normalise the ``assets`` argument, preserving order."""
    if assets is None:
        return list(ASSETS)
    if isinstance(assets, str):
        requested = [assets]
    else:
        requested = list(assets)
    if not requested:
        raise ValueError("assets must contain at least one ticker")
    # Drop duplicates while keeping the caller's order: a repeated ticker would
    # silently duplicate every row of that asset in the concatenated panel.
    requested = list(dict.fromkeys(requested))
    valid = set(ASSETS)
    unknown = [asset for asset in requested if asset not in valid]
    if unknown:
        raise ValueError(
            f"Unknown asset(s): {', '.join(unknown)}. "
            f"Valid assets ({len(ASSETS)}): {', '.join(ASSETS)}"
        )
    return requested


def _resolve_columns(
    columns: str | list[str] | tuple[str, ...] | None,
) -> list[str] | None:
    """Normalise ``columns`` and always keep the two key columns.

    The parquet reader needs ``timestamp`` and ``asset`` even when the caller
    only asked for feature columns, because the result is indexed by timestamp
    and carries the asset identity. They are appended rather than prepended so
    the caller's requested order is preserved for the data columns.
    """
    if columns is None:
        return None
    if isinstance(columns, str):
        requested = [columns]
    else:
        requested = list(columns)
    requested = list(dict.fromkeys(requested))
    for key in (_TIMESTAMP, _ASSET):
        if key not in requested:
            requested.append(key)
    return requested


def read_parquet_robust(
    path: str | os.PathLike[str],
    columns: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Read an artifact parquet file with a pandas-version-proof timestamp.

    This is the single documented workaround for the pandas 3.x + pyarrow
    ``'NoneType' object has no attribute timezone`` failure inside pandas'
    ``tz_standardize``: the arrow table is read directly, its pandas schema
    metadata is stripped, a tz-aware timestamp column is cast to naive UTC
    arrow *before* ``to_pandas``, and the resulting pandas column is converted
    back to tz-aware ``America/New_York``. A tz-naive timestamp is treated as
    New York wall-clock time (the artifacts are regular-session minutes).

    Args:
        path: Parquet file to read.
        columns: Optional column subset, passed straight to the arrow reader
            for column pruning. Unlike :func:`load_dataset`, this helper does
            not add key columns for you; callers that need them should include
            them.

    Returns:
        A DataFrame with a tz-aware ``timestamp`` column when the file has
        one. The timestamp is a column, not the index; :func:`load_dataset`
        sets the index.

    Raises:
        DatasetError: If the file is not readable as parquet or the requested
            columns are missing.
    """
    try:
        table = pq.read_table(
            path, columns=list(columns) if columns is not None else None
        )
    except Exception as exc:  # pyarrow raises several unrelated types
        raise DatasetError(f"Could not read parquet file {path}: {exc}") from exc

    # Drop the embedded pandas metadata: that metadata is what routes a
    # tz-aware timestamp back through pandas' fragile tz_standardize path.
    table = table.replace_schema_metadata(None)

    if _TIMESTAMP in table.column_names:
        field = table.schema.field(_TIMESTAMP)
        if pa.types.is_timestamp(field.type):
            if field.type.tz is not None:
                # Casting a tz-aware arrow timestamp to a tz-naive one keeps
                # the UTC instant. to_pandas then sees plain naive datetimes.
                utc_naive = pc.cast(table[_TIMESTAMP], pa.timestamp("ns"))
                table = table.set_column(
                    table.schema.get_field_index(_TIMESTAMP), _TIMESTAMP, utc_naive
                )
                frame = table.to_pandas()
                frame[_TIMESTAMP] = (
                    pd.to_datetime(frame[_TIMESTAMP], utc=True)
                    .dt.tz_convert(_TIMEZONE)
                )
            else:
                frame = table.to_pandas()
                frame[_TIMESTAMP] = pd.to_datetime(frame[_TIMESTAMP]).dt.tz_localize(
                    _TIMEZONE
                )
        else:
            frame = table.to_pandas()
            frame[_TIMESTAMP] = _as_new_york(frame[_TIMESTAMP])
    else:
        frame = table.to_pandas()
    return frame


def _as_new_york(values: pd.Series) -> pd.Series:
    """Convert a timestamp-like column to tz-aware ``America/New_York``."""
    parsed = pd.to_datetime(values)
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(_TIMEZONE)
    return parsed.dt.tz_convert(_TIMEZONE)


def validate_parquet(path: str | os.PathLike[str]) -> int:
    """Check that a file opens as parquet and has at least one row.

    This is the lightweight post-download integrity check: it reads only the
    parquet footer, not the data.

    Args:
        path: File to validate.

    Returns:
        The number of rows in the file.

    Raises:
        DatasetError: If the file cannot be opened as parquet or is empty.
    """
    try:
        metadata = pq.ParquetFile(path).metadata
    except Exception as exc:
        raise DatasetError(f"{path} is not a readable parquet file: {exc}") from exc
    if metadata is None or metadata.num_rows <= 0:
        raise DatasetError(f"{path} contains no rows")
    return int(metadata.num_rows)


def _release_and_filename(url: str) -> tuple[str, str]:
    """Split ``.../releases/download/<tag>/<filename>`` into its last two parts."""
    parts = url.rstrip("/").split("/")
    if len(parts) < 2:
        raise ValueError(f"cannot parse release tag and filename from {url!r}")
    return parts[-2], parts[-1]


def fetch_with_gh(
    release: str, filename: str, destination: str | os.PathLike[str]
) -> None:
    """Download one release asset with the authenticated ``gh`` CLI.

    This is the first fallback because teammates already authenticate ``gh``
    for this private repository. Authentication is checked implicitly by the
    command: if the CLI is not logged in, it exits non-zero and
    :func:`fetch_file` moves on to the next strategy.

    Args:
        release: Release tag, such as ``dataset-v3``.
        filename: Asset filename inside that release.
        destination: Final cache path.

    Raises:
        FetchError: If ``gh`` is absent, the command fails, or it produces no
            file.
    """
    if shutil.which("gh") is None:
        raise FetchError("gh CLI not found on PATH")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="intraday_vol_gh_") as tmpdir:
        command = [
            "gh",
            "release",
            "download",
            release,
            "--repo",
            REPO_SLUG,
            "--pattern",
            filename,
            "--dir",
            tmpdir,
            "--clobber",
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
        except Exception as exc:
            raise FetchError(f"gh release download could not run: {exc}") from exc
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise FetchError(
                f"gh release download exited {result.returncode}: "
                f"{detail or 'no output'}"
            )
        downloaded = Path(tmpdir) / filename
        if not downloaded.is_file():
            raise FetchError(
                f"gh reported success but {filename!r} is missing from {tmpdir}"
            )
        shutil.move(str(downloaded), destination)


def fetch_with_api(
    release: str, filename: str, destination: str | os.PathLike[str]
) -> None:
    """Download one release asset through the GitHub REST API.

    This is the second fallback and requires ``GITHUB_TOKEN``. It looks up the
    release by tag, finds the asset by name, then downloads the asset endpoint
    with ``Accept: application/octet-stream``.

    Args:
        release: Release tag, such as ``dataset-v3``.
        filename: Asset filename inside that release.
        destination: Final cache path.

    Raises:
        FetchError: If the token is missing, the release/asset lookup fails,
            or the download fails.
    """
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise FetchError("GITHUB_TOKEN is not set")
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "intraday-vol-loader",
    }
    try:
        with urlopen(
            Request(f"{_REPO_API}/releases/tags/{release}", headers=headers),
            timeout=60,
        ) as response:
            payload = json.load(response)
    except Exception as exc:
        raise FetchError(f"release lookup failed: {exc}") from exc

    assets = payload.get("assets", []) if isinstance(payload, dict) else []
    asset = next(
        (item for item in assets if item.get("name") == filename),
        None,
    )
    if asset is None:
        names = ", ".join(str(item.get("name")) for item in assets) or "none"
        raise FetchError(
            f"release {release!r} has no asset {filename!r} (assets: {names})"
        )
    asset_id = asset.get("id")
    if asset_id is None:
        raise FetchError(f"release {release!r} asset {filename!r} has no id")

    download_headers = dict(headers)
    download_headers["Accept"] = "application/octet-stream"
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        with _open_api_asset(
            Request(
                f"{_REPO_API}/releases/assets/{asset_id}",
                headers=download_headers,
            ),
            timeout=120,
        ) as response, open(partial, "wb") as handle:
            shutil.copyfileobj(response, handle)
        partial.replace(destination)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise FetchError(f"asset download failed: {exc}") from exc
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def fetch_from_url(url: str, destination: str | os.PathLike[str]) -> None:
    """Download a plain public release URL with urllib (last fallback).

    The ``releases/download/...`` URL returns 404 for a private repository even
    with a token, so this strategy only succeeds once the repository is public.

    Args:
        url: Public release asset URL.
        destination: Final cache path.

    Raises:
        FetchError: If the request fails.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        with urlopen(url, timeout=120) as response, open(partial, "wb") as handle:
            shutil.copyfileobj(response, handle)
        partial.replace(destination)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise FetchError(f"GET {url} failed: {exc}") from exc
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def fetch_file(
    url: str,
    destination: str | os.PathLike[str],
    *,
    release: str | None = None,
    filename: str | None = None,
) -> str:
    """Download one release asset using the first strategy that works.

    The chain is ``gh release download`` (authenticated CLI), then the GitHub
    REST API (``GITHUB_TOKEN``), then the plain public release URL. The first
    two are needed because the repository is private.

    Args:
        url: Public release asset URL, used by the last fallback and to infer
            ``release``/``filename`` when they are omitted.
        destination: Final cache path.
        release: Release tag; inferred from ``url`` when omitted.
        filename: Asset filename; inferred from ``url`` when omitted.

    Returns:
        The label of the strategy that succeeded, for logging and tests.

    Raises:
        DatasetError: If all three strategies fail; the message names every
            strategy and its error.
    """
    destination = Path(destination)
    if release is None or filename is None:
        release, filename = _release_and_filename(url)
    strategies = [
        (
            "gh release download (gh CLI)",
            lambda: fetch_with_gh(release, filename, destination),
        ),
        (
            "GitHub REST API (GITHUB_TOKEN)",
            lambda: fetch_with_api(release, filename, destination),
        ),
        (
            "public release URL (urllib)",
            lambda: fetch_from_url(url, destination),
        ),
    ]
    failures: list[str] = []
    for label, strategy in strategies:
        try:
            strategy()
        except Exception as exc:
            failures.append(f"{label}: {exc}")
            continue
        return label
    raise DatasetError(
        f"all fetch strategies failed for {filename!r} from release {release!r}: "
        + " | ".join(failures)
        + ". This repository is private, so the public release URL only works "
        "for browser sessions; authenticate the gh CLI or set GITHUB_TOKEN."
    )


def _ensure_cached(path: Path, release: str, filename: str) -> Path:
    """Return ``path``, downloading and validating it first when missing."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = _release_url(release, filename)
    try:
        # Keep the two-argument call shape: tests and offline workflows can
        # still replace fetch_file with a simple (url, destination) function.
        fetch_file(url, path)
    except Exception as exc:
        # A custom fetch could have created the destination before failing;
        # never leave a partial file that a later cache hit would trust.
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".part").unlink(missing_ok=True)
        raise DatasetError(
            f"{path} is not in the local cache. The data files are derived from "
            f"the licensed course CSVs and are not distributed: copy the 17 CSVs "
            f"into raw_data/ and run `python scripts/rebuild_data.py` (see "
            f"docs/REPRODUCING.md), which writes exactly this cache layout. "
            f"(A download of {filename!r} from release {release!r} was also tried "
            f"and failed: {exc}. This machine may be offline, and this private "
            f"repository needs an authenticated `gh` or GITHUB_TOKEN for any "
            f"release download.)"
        ) from exc
    try:
        validate_parquet(path)
    except DatasetError as exc:
        path.unlink(missing_ok=True)
        raise DatasetError(
            f"Downloaded file {path} failed its integrity check and was deleted: "
            f"{exc}. The download may have been truncated; retry, or place a "
            f"valid copy at {path} manually."
        ) from exc
    return path


def download_dataset(
    processed: bool = True,
    *,
    assets: str | list[str] | tuple[str, ...] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    release: str | None = None,
) -> dict[str, Path]:
    """Pre-populate the cache without loading the panels.

    Args:
        processed: ``True`` downloads :data:`FEATURE_RELEASE`; ``False``
            downloads the raw panels from :data:`PANELS_RELEASE`.
        assets: ``None`` for all 17 tickers, a ticker string, or a list.
        data_dir: Cache root; defaults to ``INTRADAY_VOL_DATA`` or
            ``~/.cache/intraday_vol/``.
        release: Optional explicit release tag override (e.g.
            ``"dataset-v3"`` for legacy baseline reproduction).

    Returns:
        Mapping ``asset -> cached parquet path`` in the requested order.
    """
    tag = release if release is not None else _release_for(processed)
    root = resolve_data_dir(data_dir)
    downloaded: dict[str, Path] = {}
    for asset in _resolve_assets(assets):
        filename = dataset_filename(asset, processed)
        path = root / tag / filename
        downloaded[asset] = _ensure_cached(path, tag, filename)
    return downloaded


def load_dataset(
    processed: bool = True,
    *,
    assets: str | list[str] | tuple[str, ...] | None = None,
    columns: str | list[str] | tuple[str, ...] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    release: str | None = None,
) -> pd.DataFrame:
    """Load the canonical intraday-volatility panel.

    Args:
        processed: ``True`` (default) loads the engineered feature dataset
            from :data:`FEATURE_RELEASE` (``dataset-v4``, 184 columns).
            ``False`` loads the raw cleaned minute-bar panels from
            :data:`PANELS_RELEASE` — no derived features, no targets.
        assets: ``None`` (default) for all 17 tickers, one ticker string, or a
            list of tickers. Unknown names raise immediately with the valid
            list; duplicates are ignored. The requested order is preserved.
        columns: Optional column subset passed to each per-file parquet read
            for pruning (e.g. ``list(LINEAR_BASIS_FEATURE_COLUMNS) + list(TARGET_COLUMNS)``).
            The key columns ``timestamp`` and ``asset`` are always kept.
        data_dir: Cache root. Defaults to ``INTRADAY_VOL_DATA`` if set, else
            ``~/.cache/intraday_vol/``. Files live under
            ``<data_dir>/<release_tag>/<filename>``, where the filename is
            ``<ASSET>.parquet`` for features and ``panel_<ASSET>.parquet``
            for raw panels.
        release: Optional explicit release tag override (e.g.
            ``release="dataset-v3"`` to load the legacy 109-column artifact).

    Returns:
        One DataFrame indexed by the tz-aware ``America/New_York`` timestamp,
        with the ``asset`` column present. Assets are concatenated in the
        requested order (or :data:`ASSETS` order) and each asset keeps its
        parquet file's row order; the frame is not re-sorted globally.

    Raises:
        ValueError: If an asset name is unknown or ``assets`` is empty.
        DatasetError: If a file cannot be downloaded, fails the post-download
            integrity check, or cannot be read from the cache.
    """
    tag = release if release is not None else _release_for(processed)
    root = resolve_data_dir(data_dir)
    requested_assets = _resolve_assets(assets)
    read_columns = _resolve_columns(columns)

    frames: list[pd.DataFrame] = []
    for asset in requested_assets:
        filename = dataset_filename(asset, processed)
        path = _ensure_cached(root / tag / filename, tag, filename)
        try:
            frame = read_parquet_robust(path, columns=read_columns)
        except DatasetError as exc:
            raise DatasetError(
                f"{exc}. If this cached file is corrupt, run "
                f"`python -m intraday_vol doctor --fix` and retry."
            ) from exc
        if _TIMESTAMP not in frame.columns:
            raise DatasetError(f"{path} has no {_TIMESTAMP!r} column")
        if _ASSET not in frame.columns:
            raise DatasetError(f"{path} has no {_ASSET!r} column")
        frame = frame.set_index(_TIMESTAMP)
        frame.index.name = _TIMESTAMP
        frames.append(frame)

    return pd.concat(frames, axis=0) if len(frames) > 1 else frames[0]
