"""Offline tests for the canonical dataset loader and its CLI.

Every test builds tiny parquet fixtures in ``tmp_path``; no test touches the
network. Loader tests monkeypatch :func:`intraday_vol.api.fetch_file` with a
local copy, while fallback-chain tests monkeypatch the three strategy
functions (``gh``, REST API, public URL) individually.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from intraday_vol import api
from intraday_vol.__main__ import main

TZ = "America/New_York"
START = "2021-02-01 09:30"

FEATURE_COLUMNS = {"ret_1m": 1.0, "target_h5": 0.0, "target_valid_h5": 1.0}
PANEL_COLUMNS = {"close": 100.0, "volume": 10.0}


def _panel(asset: str, columns: dict[str, float], n: int = 4) -> pd.DataFrame:
    """Build a tiny per-asset frame with a tz-aware timestamp column."""
    stamps = pd.date_range(START, periods=n, freq="min", tz=TZ)
    data: dict[str, object] = {"timestamp": stamps, "asset": [asset] * n}
    for offset, (name, base) in enumerate(columns.items()):
        data[name] = np.arange(n, dtype="float32") + base + offset
    return pd.DataFrame(data)


def _write(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def _release_filename(release: str, asset: str) -> str:
    """The live release-asset names, hard-coded so a template drift fails."""
    if release in (api.FEATURE_RELEASE, api.LEGACY_FEATURE_RELEASE):
        return f"{asset}.parquet"
    if release == api.PANELS_RELEASE:
        return f"panel_{asset}.parquet"
    raise AssertionError(f"unexpected release {release!r}")


def _assert_new_york(stamps) -> None:
    """Assert New York wall clock and instants, not a tz-object repr.

    ``str(tz)`` differs across pandas' pytz/zoneinfo backends, so this checks
    the behaviour instead: the 09:30 fixture is 14:30 UTC in February, and
    converting back gives 09:30 EST.
    """
    index = pd.DatetimeIndex(stamps)
    assert index.tz is not None
    utc = index.tz_convert("UTC")
    assert (utc[0].hour, utc[0].minute) == (14, 30)
    ny = utc.tz_convert("America/New_York")
    assert (ny[0].hour, ny[0].minute) == (9, 30)
    assert ny[0].tzname() == "EST"


def _populate_source(
    source: Path,
    release: str,
    assets: list[str] | tuple[str, ...],
    columns: dict[str, float],
) -> Path:
    """Write a fake release tree that the injected fetch copies from."""
    for asset in assets:
        _write(
            source / release / _release_filename(release, asset),
            _panel(asset, columns),
        )
    return source


def _install_fetch(monkeypatch: pytest.MonkeyPatch, source: Path) -> list[str]:
    """Point ``api.fetch_file`` at a local release tree; record URLs."""
    calls: list[str] = []

    def fake_fetch(url: str, destination: str | Path) -> None:
        calls.append(url)
        relative = url.split("/releases/download/", 1)[1]
        shutil.copyfile(source / relative, destination)

    monkeypatch.setattr(api, "fetch_file", fake_fetch)
    return calls


def _cache_path(cache: Path, release: str, asset: str) -> Path:
    return cache / release / _release_filename(release, asset)


# ---------------------------------------------------------------------------
# Release selection and frame shape
# ---------------------------------------------------------------------------


def test_release_filename_templates_match_live_assets() -> None:
    """The two live releases use different per-asset filenames."""
    assert api.dataset_filename("ABR", processed=True) == "ABR.parquet"
    assert api.dataset_filename("ABR", processed=False) == "panel_ABR.parquet"
    assert api.FEATURE_FILENAME_TEMPLATE == "{asset}.parquet"
    assert api.PANELS_FILENAME_TEMPLATE == "panel_{asset}.parquet"


def test_default_processed_uses_feature_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default reads dataset-v3 and returns the engineered layout."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _populate_source(source, api.PANELS_RELEASE, ["ABR"], PANEL_COLUMNS)
    calls = _install_fetch(monkeypatch, source)
    cache = tmp_path / "cache"

    frame = api.load_dataset(assets=["ABR"], data_dir=cache)

    assert calls == [
        f"{api.GITHUB_RELEASE_BASE}/{api.FEATURE_RELEASE}/ABR.parquet"
    ]
    assert "ret_1m" in frame.columns
    assert "close" not in frame.columns
    assert _cache_path(cache, api.FEATURE_RELEASE, "ABR").is_file()
    assert frame.index.name == "timestamp"
    _assert_new_york(frame.index)
    assert frame["asset"].tolist() == ["ABR"] * 4


def test_processed_false_uses_panels_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``processed=False`` reads the raw cleaned panels from panels-v1."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _populate_source(source, api.PANELS_RELEASE, ["ABR"], PANEL_COLUMNS)
    calls = _install_fetch(monkeypatch, source)

    frame = api.load_dataset(
        processed=False, assets=["ABR"], data_dir=tmp_path / "cache"
    )

    assert calls == [
        f"{api.GITHUB_RELEASE_BASE}/{api.PANELS_RELEASE}/panel_ABR.parquet"
    ]
    assert "close" in frame.columns
    assert "ret_1m" not in frame.columns
    assert frame.index.name == "timestamp"
    _assert_new_york(frame.index)


def test_asset_filter_preserves_requested_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requested asset order is preserved; each file keeps its row order."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR", "TSLA"], FEATURE_COLUMNS)
    calls = _install_fetch(monkeypatch, source)

    frame = api.load_dataset(assets=["TSLA", "ABR"], data_dir=tmp_path / "cache")

    assert frame["asset"].tolist() == ["TSLA"] * 4 + ["ABR"] * 4
    # Not globally re-sorted: each asset keeps its own file's time order.
    stamps = pd.date_range(START, periods=4, freq="min", tz=TZ)
    assert frame.index.tolist() == list(stamps) + list(stamps)
    assert [url.rsplit("/", 1)[1] for url in calls] == [
        "TSLA.parquet",
        "ABR.parquet",
    ]


def test_assets_accepts_a_single_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare ticker string behaves like a one-element list."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)

    frame = api.load_dataset(assets="ABR", data_dir=tmp_path / "cache")

    assert set(frame["asset"]) == {"ABR"}


def test_unknown_asset_raises_with_valid_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A typo fails immediately, names the typo, and lists every valid ticker."""
    monkeypatch.setattr(
        api, "fetch_file", lambda *a, **k: pytest.fail("fetch must not be called")
    )

    with pytest.raises(ValueError) as excinfo:
        api.load_dataset(assets=["ABR", "NOPE"], data_dir=tmp_path / "cache")

    message = str(excinfo.value)
    assert "NOPE" in message
    for asset in api.ASSETS:
        assert asset in message


def test_all_assets_request_never_downloads_combined_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An all-assets request still concatenates the 17 per-asset files."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, api.ASSETS, FEATURE_COLUMNS)
    calls = _install_fetch(monkeypatch, source)

    frame = api.load_dataset(data_dir=tmp_path / "cache")

    expected = {
        f"{api.GITHUB_RELEASE_BASE}/{api.FEATURE_RELEASE}/{asset}.parquet"
        for asset in api.ASSETS
    }
    assert len(calls) == len(api.ASSETS) == 17
    assert set(calls) == expected
    assert frame["asset"].drop_duplicates().tolist() == list(api.ASSETS)
    assert len(frame) == 17 * 4


def test_env_var_sets_default_cache_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``INTRADAY_VOL_DATA`` overrides the default cache root."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)
    cache = tmp_path / "env-cache"
    monkeypatch.setenv(api.ENV_DATA_DIR, str(cache))

    api.load_dataset(assets=["ABR"])

    assert _cache_path(cache, api.FEATURE_RELEASE, "ABR").is_file()


# ---------------------------------------------------------------------------
# Column pruning
# ---------------------------------------------------------------------------


def test_column_pruning_keeps_timestamp_and_asset_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only requested columns are read, but the two keys are always kept."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)
    real_read = api.read_parquet_robust
    seen: list[list[str] | None] = []

    def spy(path, columns=None):
        seen.append(list(columns) if columns is not None else None)
        return real_read(path, columns=columns)

    monkeypatch.setattr(api, "read_parquet_robust", spy)
    requested = ["ret_1m"]

    frame = api.load_dataset(
        assets=["ABR"], columns=requested, data_dir=tmp_path / "cache"
    )

    assert requested == ["ret_1m"]  # the caller's list is not mutated
    assert seen == [["ret_1m", "timestamp", "asset"]]
    assert set(frame.columns) == {"ret_1m", "asset"}
    assert frame.index.name == "timestamp"
    _assert_new_york(frame.index)


def test_column_pruning_does_not_duplicate_explicit_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keys already in ``columns`` are not appended a second time."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)
    real_read = api.read_parquet_robust
    seen: list[list[str] | None] = []

    def spy(path, columns=None):
        seen.append(list(columns) if columns is not None else None)
        return real_read(path, columns=columns)

    monkeypatch.setattr(api, "read_parquet_robust", spy)

    api.load_dataset(
        assets=["ABR"],
        columns=["asset", "ret_1m", "timestamp"],
        data_dir=tmp_path / "cache",
    )

    assert seen == [["asset", "ret_1m", "timestamp"]]


def test_missing_column_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requesting a column the artifact does not have fails clearly."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)

    with pytest.raises(api.DatasetError, match="does_not_exist"):
        api.load_dataset(
            assets=["ABR"], columns=["does_not_exist"], data_dir=tmp_path / "cache"
        )


# ---------------------------------------------------------------------------
# Timestamp workaround
# ---------------------------------------------------------------------------


def test_read_parquet_robust_returns_new_york_time_without_pandas_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The robust reader never delegates to ``pd.read_parquet``."""
    stamps = pd.date_range(START, periods=3, freq="min", tz=TZ)
    path = _write(
        tmp_path / "tz.parquet",
        pd.DataFrame(
            {"timestamp": stamps, "asset": ["ABR"] * 3, "x": [1.0, 2.0, 3.0]}
        ),
    )
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda *a, **k: pytest.fail("pandas reader must not be used"),
    )

    frame = api.read_parquet_robust(path)

    _assert_new_york(frame["timestamp"])
    # Compare instants, not tz objects or dtype reprs: pytz and zoneinfo
    # implementations of the same zone must both pass.
    assert list(frame["timestamp"]) == list(stamps)
    assert frame["x"].tolist() == [1.0, 2.0, 3.0]


def test_read_parquet_robust_localises_naive_timestamps(tmp_path: Path) -> None:
    """A tz-naive timestamp column is treated as New York wall-clock time."""
    stamps = pd.date_range(START, periods=3, freq="min")  # naive on purpose
    path = _write(
        tmp_path / "naive.parquet",
        pd.DataFrame({"timestamp": stamps, "asset": ["ABR"] * 3}),
    )

    frame = api.read_parquet_robust(path)

    _assert_new_york(frame["timestamp"])
    assert frame["timestamp"].iloc[0].hour == 9
    assert frame["timestamp"].iloc[0].minute == 30


# ---------------------------------------------------------------------------
# Download fallback chain: gh -> GitHub API -> public URL
# ---------------------------------------------------------------------------


class _FakeResponse:
    """Minimal context-managed response for monkeypatched ``urlopen``."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._position = 0

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self._data[self._position:]
            self._position = len(self._data)
            return chunk
        chunk = self._data[self._position:self._position + size]
        self._position += len(chunk)
        return chunk

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def test_fetch_prefers_gh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gh CLI is tried first and short-circuits the chain."""
    destination = tmp_path / "ABR.parquet"
    seen: list[tuple[str, str]] = []

    def fake_gh(release: str, filename: str, path: str | Path) -> None:
        seen.append((release, filename))
        Path(path).write_bytes(b"from gh")

    monkeypatch.setattr(api, "fetch_with_gh", fake_gh)
    monkeypatch.setattr(
        api, "fetch_with_api", lambda *a, **k: pytest.fail("API must not run")
    )
    monkeypatch.setattr(
        api, "fetch_from_url", lambda *a, **k: pytest.fail("URL must not run")
    )

    used = api.fetch_file(
        f"{api.GITHUB_RELEASE_BASE}/{api.FEATURE_RELEASE}/ABR.parquet",
        destination,
        release=api.FEATURE_RELEASE,
        filename="ABR.parquet",
    )

    assert used.startswith("gh release download")
    assert seen == [(api.FEATURE_RELEASE, "ABR.parquet")]
    assert destination.read_bytes() == b"from gh"


def test_load_dataset_uses_gh_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chain-backed download is validated and cached like any other file."""
    panel = _panel("ABR", FEATURE_COLUMNS)
    destination: list[Path] = []

    def fake_gh(release: str, filename: str, path: str | Path) -> None:
        assert release == api.FEATURE_RELEASE
        assert filename == "ABR.parquet"
        destination.append(Path(path))
        panel.to_parquet(path, index=False)

    monkeypatch.setattr(api, "fetch_with_gh", fake_gh)
    monkeypatch.setattr(api, "fetch_with_api", lambda *a, **k: pytest.fail("no API"))
    monkeypatch.setattr(api, "fetch_from_url", lambda *a, **k: pytest.fail("no URL"))

    frame = api.load_dataset(assets=["ABR"], data_dir=tmp_path / "cache")

    assert len(frame) == 4
    assert set(frame["asset"]) == {"ABR"}
    assert destination == [tmp_path / "cache" / api.FEATURE_RELEASE / "ABR.parquet"]
    assert destination[0].is_file()


def test_fetch_falls_back_to_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unauthenticated gh CLI falls through to the token API."""
    destination = tmp_path / "ABR.parquet"

    def fail_gh(*args: object, **kwargs: object) -> None:
        raise api.FetchError("gh not authenticated")

    def fake_api(release: str, filename: str, path: str | Path) -> None:
        Path(path).write_bytes(b"from api")

    monkeypatch.setattr(api, "fetch_with_gh", fail_gh)
    monkeypatch.setattr(api, "fetch_with_api", fake_api)
    monkeypatch.setattr(
        api, "fetch_from_url", lambda *a, **k: pytest.fail("URL must not run")
    )

    used = api.fetch_file(
        f"{api.GITHUB_RELEASE_BASE}/{api.FEATURE_RELEASE}/ABR.parquet",
        destination,
        release=api.FEATURE_RELEASE,
        filename="ABR.parquet",
    )

    assert used.startswith("GitHub REST API")
    assert destination.read_bytes() == b"from api"


def test_fetch_falls_back_to_public_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no gh and no token, the plain release URL is the last resort."""
    destination = tmp_path / "ABR.parquet"

    def fail(*args: object, **kwargs: object) -> None:
        raise api.FetchError("not available")

    def fake_url(url: str, path: str | Path) -> None:
        Path(path).write_bytes(b"from url")

    monkeypatch.setattr(api, "fetch_with_gh", fail)
    monkeypatch.setattr(api, "fetch_with_api", fail)
    monkeypatch.setattr(api, "fetch_from_url", fake_url)

    used = api.fetch_file(
        f"{api.GITHUB_RELEASE_BASE}/{api.FEATURE_RELEASE}/ABR.parquet",
        destination,
        release=api.FEATURE_RELEASE,
        filename="ABR.parquet",
    )

    assert used.startswith("public release URL")
    assert destination.read_bytes() == b"from url"


def test_fetch_infers_release_and_filename_from_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``fetch_file`` can derive the tag/filename when only the URL is given."""
    seen: list[tuple[str, str]] = []

    def fake_gh(release: str, filename: str, path: str | Path) -> None:
        seen.append((release, filename))
        Path(path).write_bytes(b"from gh")

    monkeypatch.setattr(api, "fetch_with_gh", fake_gh)
    monkeypatch.setattr(api, "fetch_with_api", lambda *a, **k: pytest.fail("no API"))
    monkeypatch.setattr(api, "fetch_from_url", lambda *a, **k: pytest.fail("no URL"))

    api.fetch_file(
        f"{api.GITHUB_RELEASE_BASE}/{api.FEATURE_RELEASE}/ABR.parquet",
        tmp_path / "ABR.parquet",
    )

    assert seen == [(api.FEATURE_RELEASE, "ABR.parquet")]


def test_fetch_error_names_all_three_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The aggregate error names gh, the token API and the public URL."""
    def fail_gh(*args: object, **kwargs: object) -> None:
        raise api.FetchError("gh not authenticated")

    def fail_api(*args: object, **kwargs: object) -> None:
        raise api.FetchError("GITHUB_TOKEN is not set")

    def fail_url(*args: object, **kwargs: object) -> None:
        raise api.FetchError("HTTP Error 404: Not Found")

    monkeypatch.setattr(api, "fetch_with_gh", fail_gh)
    monkeypatch.setattr(api, "fetch_with_api", fail_api)
    monkeypatch.setattr(api, "fetch_from_url", fail_url)

    with pytest.raises(api.DatasetError) as excinfo:
        api.fetch_file(
            f"{api.GITHUB_RELEASE_BASE}/{api.FEATURE_RELEASE}/ABR.parquet",
            tmp_path / "ABR.parquet",
            release=api.FEATURE_RELEASE,
            filename="ABR.parquet",
        )

    message = str(excinfo.value)
    assert "gh release download" in message
    assert "GitHub REST API" in message
    assert "public release URL" in message
    assert "gh not authenticated" in message
    assert "GITHUB_TOKEN is not set" in message
    assert "HTTP Error 404" in message
    assert "private" in message


def test_fetch_with_gh_runs_release_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gh strategy builds the documented command and moves the asset."""
    destination = tmp_path / "ABR.parquet"
    commands: list[list[str]] = []
    monkeypatch.setattr(api.shutil, "which", lambda name: "/usr/bin/gh")

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command)
        outdir = Path(command[command.index("--dir") + 1])
        (outdir / "ABR.parquet").write_bytes(b"gh-bytes")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(api.subprocess, "run", fake_run)

    api.fetch_with_gh(api.FEATURE_RELEASE, "ABR.parquet", destination)

    command = commands[0]
    assert command[:4] == ["gh", "release", "download", api.FEATURE_RELEASE]
    assert command[command.index("--repo") + 1] == api.REPO_SLUG
    assert command[command.index("--pattern") + 1] == "ABR.parquet"
    assert "--clobber" in command
    assert destination.read_bytes() == b"gh-bytes"


def test_fetch_with_gh_reports_command_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-zero gh exit becomes a labelled FetchError."""
    monkeypatch.setattr(api.shutil, "which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(
        api.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=1, stdout="", stderr="not logged in"
        ),
    )

    with pytest.raises(api.FetchError, match="not logged in"):
        api.fetch_with_gh(
            api.FEATURE_RELEASE, "ABR.parquet", tmp_path / "ABR.parquet"
        )


def test_fetch_with_gh_requires_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing gh binary is reported without running a subprocess."""
    monkeypatch.setattr(api.shutil, "which", lambda name: None)

    with pytest.raises(api.FetchError, match="not found on PATH"):
        api.fetch_with_gh(
            api.FEATURE_RELEASE, "ABR.parquet", "unused/ABR.parquet"
        )


def test_fetch_with_api_uses_release_and_asset_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API strategy looks up the tag then downloads the asset id."""
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    destination = tmp_path / "ABR.parquet"
    requests: list[api.Request] = []

    def fake_urlopen(request: api.Request, timeout: int | None = None) -> _FakeResponse:
        requests.append(request)
        url = request.full_url
        assert url.endswith(f"/releases/tags/{api.FEATURE_RELEASE}")
        payload = {
            "assets": [
                {"name": "ABR.parquet", "id": 42},
                {"name": "TSLA.parquet", "id": 43},
            ]
        }
        return _FakeResponse(json.dumps(payload).encode())

    def fake_open_asset(
        request: api.Request, timeout: int | None = None
    ) -> _FakeResponse:
        requests.append(request)
        url = request.full_url
        assert url.endswith("/releases/assets/42")
        return _FakeResponse(b"api-bytes")

    monkeypatch.setattr(api, "urlopen", fake_urlopen)
    monkeypatch.setattr(api, "_open_api_asset", fake_open_asset)

    api.fetch_with_api(api.FEATURE_RELEASE, "ABR.parquet", destination)

    assert destination.read_bytes() == b"api-bytes"
    assert len(requests) == 2
    first = requests[0]
    second = requests[1]
    assert first.get_header("Authorization") == "Bearer test-token"
    assert first.get_header("Accept") == "application/vnd.github+json"
    assert second.get_header("Accept") == "application/octet-stream"
    assert second.get_header("Authorization") == "Bearer test-token"


def test_api_redirect_strips_authorization_for_signed_storage() -> None:
    """The signed storage redirect must not receive the API token too."""
    handler = api._AuthStrippingRedirectHandler()
    original = api.Request(
        f"{api._REPO_API}/releases/assets/42",
        headers={"Authorization": "Bearer secret"},
    )

    redirected = handler.redirect_request(
        original,
        None,
        302,
        "Found",
        {},
        "https://objects.githubusercontent.com/github-production-asset/42",
    )

    assert redirected is not None
    assert redirected.get_header("Authorization") is None
    assert redirected.full_url.startswith("https://objects.githubusercontent.com/")

    same_host = handler.redirect_request(
        original,
        None,
        302,
        "Found",
        {},
        f"{api._REPO_API}/releases/assets/43",
    )
    assert same_host is not None
    assert same_host.get_header("Authorization") == "Bearer secret"


def test_fetch_with_api_requires_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without GITHUB_TOKEN the API strategy fails fast."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(
        api, "urlopen", lambda *a, **k: pytest.fail("must not call the API")
    )

    with pytest.raises(api.FetchError, match="GITHUB_TOKEN is not set"):
        api.fetch_with_api(
            api.FEATURE_RELEASE, "ABR.parquet", tmp_path / "ABR.parquet"
        )


def test_fetch_with_api_reports_missing_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A release without the requested asset is a labelled FetchError."""
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    def fake_urlopen(request: object, timeout: int | None = None) -> _FakeResponse:
        return _FakeResponse(
            json.dumps({"assets": [{"name": "TSLA.parquet", "id": 1}]}).encode()
        )

    monkeypatch.setattr(api, "urlopen", fake_urlopen)

    with pytest.raises(api.FetchError, match="no asset"):
        api.fetch_with_api(
            api.FEATURE_RELEASE, "ABR.parquet", tmp_path / "ABR.parquet"
        )


def test_fetch_from_url_writes_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The public-URL strategy streams the response to the cache path."""
    destination = tmp_path / "ABR.parquet"
    monkeypatch.setattr(
        api, "urlopen", lambda url, timeout=None: _FakeResponse(b"url-bytes")
    )

    api.fetch_from_url("https://example.invalid/ABR.parquet", destination)

    assert destination.read_bytes() == b"url-bytes"


def test_download_error_names_all_three_fetch_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``load_dataset`` surfaces the full chain and the offline hint."""
    def fail_gh(*args: object, **kwargs: object) -> None:
        raise api.FetchError("gh not authenticated")

    def fail_api(*args: object, **kwargs: object) -> None:
        raise api.FetchError("GITHUB_TOKEN is not set")

    def fail_url(*args: object, **kwargs: object) -> None:
        raise api.FetchError("HTTP Error 404: Not Found")

    monkeypatch.setattr(api, "fetch_with_gh", fail_gh)
    monkeypatch.setattr(api, "fetch_with_api", fail_api)
    monkeypatch.setattr(api, "fetch_from_url", fail_url)
    cache = tmp_path / "cache"

    with pytest.raises(api.DatasetError) as excinfo:
        api.load_dataset(assets=["ABR"], data_dir=cache)

    message = str(excinfo.value)
    for fragment in (
        "gh release download",
        "GitHub REST API",
        "public release URL",
        "GITHUB_TOKEN",
        "offline",
        "private",
    ):
        assert fragment in message
    assert not list(cache.rglob("*.parquet"))


# ---------------------------------------------------------------------------
# Download / cache behaviour
# ---------------------------------------------------------------------------


def test_cache_hit_does_not_refetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid cached file is used as-is and ``fetch_file`` is never called."""
    cache = tmp_path / "cache"
    _write(
        _cache_path(cache, api.FEATURE_RELEASE, "ABR"),
        _panel("ABR", FEATURE_COLUMNS),
    )
    monkeypatch.setattr(
        api, "fetch_file", lambda *a, **k: pytest.fail("cache hit must not download")
    )

    frame = api.load_dataset(assets=["ABR"], data_dir=cache)

    assert "ret_1m" in frame.columns
    assert len(frame) == 4


def test_corrupt_download_is_deleted_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A truncated download is removed before the error is raised."""
    cache = tmp_path / "cache"
    path = _cache_path(cache, api.FEATURE_RELEASE, "ABR")

    def corrupt_fetch(
        url: str,
        destination: str | Path,
        *,
        release: str | None = None,
        filename: str | None = None,
    ) -> None:
        Path(destination).write_bytes(b"not a parquet file")

    monkeypatch.setattr(api, "fetch_file", corrupt_fetch)

    with pytest.raises(api.DatasetError, match="integrity check"):
        api.load_dataset(assets=["ABR"], data_dir=cache)

    assert not path.exists()
    assert not list(cache.rglob("*.part"))


def test_empty_download_is_deleted_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero-row parquet fails the integrity check and is deleted."""
    cache = tmp_path / "cache"
    path = _cache_path(cache, api.FEATURE_RELEASE, "ABR")
    empty = _panel("ABR", FEATURE_COLUMNS, n=0)

    def empty_fetch(
        url: str,
        destination: str | Path,
        *,
        release: str | None = None,
        filename: str | None = None,
    ) -> None:
        empty.to_parquet(destination, index=False)

    monkeypatch.setattr(api, "fetch_file", empty_fetch)

    with pytest.raises(api.DatasetError, match="integrity check"):
        api.load_dataset(assets=["ABR"], data_dir=cache)

    assert not path.exists()


def test_cached_corrupt_file_points_at_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt file already in cache raises with a ``doctor --fix`` hint."""
    cache = tmp_path / "cache"
    path = _cache_path(cache, api.FEATURE_RELEASE, "ABR")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"broken")
    monkeypatch.setattr(
        api, "fetch_file", lambda *a, **k: pytest.fail("cache hit must not download")
    )

    with pytest.raises(api.DatasetError, match="doctor --fix"):
        api.load_dataset(assets=["ABR"], data_dir=cache)

    assert path.exists()  # the loader does not silently delete cache files


def test_download_failure_hints_offline_and_manual_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed fetch explains the offline case and where to drop the file."""
    cache = tmp_path / "cache"

    def failing_fetch(
        url: str,
        destination: str | Path,
        *,
        release: str | None = None,
        filename: str | None = None,
    ) -> None:
        Path(destination).write_bytes(b"partial download")
        raise OSError("network unreachable")

    monkeypatch.setattr(api, "fetch_file", failing_fetch)

    with pytest.raises(api.DatasetError) as excinfo:
        api.load_dataset(assets=["ABR"], data_dir=cache)

    message = str(excinfo.value)
    assert "offline" in message
    assert str(_cache_path(cache, api.FEATURE_RELEASE, "ABR")) in message
    assert not _cache_path(cache, api.FEATURE_RELEASE, "ABR").exists()
    assert not list(cache.rglob("*.part"))


def test_explicit_data_dir_beats_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``data_dir`` wins over ``INTRADAY_VOL_DATA``."""
    monkeypatch.setenv(api.ENV_DATA_DIR, str(tmp_path / "env-cache"))

    assert api.resolve_data_dir(tmp_path / "explicit") == tmp_path / "explicit"


def test_download_dataset_returns_paths_in_requested_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``download_dataset`` exposes the cache paths without loading panels."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR", "TSLA"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)
    cache = tmp_path / "cache"

    paths = api.download_dataset(assets=["TSLA", "ABR"], data_dir=cache)

    assert list(paths) == ["TSLA", "ABR"]
    assert all(path.is_file() for path in paths.values())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_download_prints_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``download`` populates the cache and prints per-file and total sizes."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR", "TSLA"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)
    cache = tmp_path / "cache"

    code = main(["download", "--assets", "ABR", "TSLA", "--data-dir", str(cache)])

    out = capsys.readouterr().out
    assert code == 0
    assert "MB" in out
    assert "total" in out
    assert _cache_path(cache, api.FEATURE_RELEASE, "ABR").is_file()
    assert _cache_path(cache, api.FEATURE_RELEASE, "TSLA").is_file()


def test_cli_info_reports_counts_and_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``info`` reads metadata and the timestamp column, not the features."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)
    cache = tmp_path / "cache"
    assert main(["download", "--assets", "ABR", "--data-dir", str(cache)]) == 0
    capsys.readouterr()

    code = main(["info", "--data-dir", str(cache)])

    out = capsys.readouterr().out
    assert code == 0
    assert "ABR" in out
    assert "4 rows" in out
    assert "cols" in out
    assert "2021-02-01 09:30" in out


def test_cli_info_fails_helpfully_on_empty_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``info`` points at the download command when nothing is cached."""
    code = main(["info", "--data-dir", str(tmp_path / "empty")])

    captured = capsys.readouterr()
    assert code == 1
    assert "download" in captured.err


def test_cli_raw_download_and_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--raw`` routes both commands to the panels release."""
    source = tmp_path / "source"
    _populate_source(source, api.PANELS_RELEASE, ["ABR"], PANEL_COLUMNS)
    _install_fetch(monkeypatch, source)
    cache = tmp_path / "cache"

    assert main(["download", "--raw", "--assets", "ABR", "--data-dir", str(cache)]) == 0
    assert _cache_path(cache, api.PANELS_RELEASE, "ABR").is_file()
    capsys.readouterr()

    assert main(["info", "--raw", "--data-dir", str(cache)]) == 0
    out = capsys.readouterr().out
    assert api.PANELS_RELEASE in out
    assert "ABR" in out


def test_cli_doctor_clean_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``doctor`` exits zero when every cached file is readable."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)
    cache = tmp_path / "cache"
    assert main(["download", "--assets", "ABR", "--data-dir", str(cache)]) == 0
    capsys.readouterr()

    assert main(["doctor", "--data-dir", str(cache)]) == 0
    assert "all cached files are readable" in capsys.readouterr().out


def test_cli_doctor_reports_and_fixes_corrupt_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``doctor`` reports corrupt files and only deletes them with ``--fix``."""
    source = tmp_path / "source"
    _populate_source(source, api.FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    _install_fetch(monkeypatch, source)
    cache = tmp_path / "cache"
    assert main(["download", "--assets", "ABR", "--data-dir", str(cache)]) == 0
    corrupt = _cache_path(cache, api.PANELS_RELEASE, "TSLA")
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"broken")
    capsys.readouterr()

    assert main(["doctor", "--data-dir", str(cache)]) == 1
    first = capsys.readouterr()
    assert "CORRUPT" in first.out
    assert corrupt.exists()

    assert main(["doctor", "--fix", "--data-dir", str(cache)]) == 1
    second = capsys.readouterr()
    assert "deleted" in second.out
    assert not corrupt.exists()
    assert _cache_path(cache, api.FEATURE_RELEASE, "ABR").is_file()


# ---------------------------------------------------------------------------
# dataset-v4 canonical feature sets and legacy release override
# ---------------------------------------------------------------------------


def test_canonical_v4_release_and_feature_set_constants() -> None:
    """dataset-v4 constants expose exact 123 candidate / 109 linear-basis lists."""
    from intraday_vol.features.volatility_decomp import DECOMP_DIFFERENCE_FEATURES
    from intraday_vol.modeling.transforms import LOG_DIFFERENCE_FEATURES

    assert api.FEATURE_RELEASE == "dataset-v4"
    assert api.LEGACY_FEATURE_RELEASE == "dataset-v3"
    assert len(api.RETAINED_RAW_COLUMNS) == 48
    assert len(api.CANDIDATE_FEATURE_COLUMNS) == 123
    assert len(api.LINEAR_BASIS_FEATURE_COLUMNS) == 109
    assert len(api.TARGET_COLUMNS) == 9
    assert len(set(api.CANDIDATE_FEATURE_COLUMNS)) == 123
    assert len(set(api.LINEAR_BASIS_FEATURE_COLUMNS)) == 109
    expected_diffs = set(LOG_DIFFERENCE_FEATURES) | set(DECOMP_DIFFERENCE_FEATURES)
    assert len(expected_diffs) == 14
    assert (
        set(api.CANDIDATE_FEATURE_COLUMNS) - set(api.LINEAR_BASIS_FEATURE_COLUMNS)
        == expected_diffs
    )
    assert set(api.LINEAR_BASIS_FEATURE_COLUMNS).issubset(
        set(api.CANDIDATE_FEATURE_COLUMNS)
    )


def test_load_and_download_dataset_support_explicit_release_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``release='dataset-v3'`` fetches and caches under the legacy release dir."""
    source = tmp_path / "source"
    _populate_source(source, api.LEGACY_FEATURE_RELEASE, ["ABR"], FEATURE_COLUMNS)
    calls = _install_fetch(monkeypatch, source)
    cache = tmp_path / "cache"

    paths = api.download_dataset(
        assets=["ABR"], data_dir=cache, release=api.LEGACY_FEATURE_RELEASE
    )
    assert paths["ABR"] == _cache_path(cache, api.LEGACY_FEATURE_RELEASE, "ABR")
    assert calls == [
        f"{api.GITHUB_RELEASE_BASE}/{api.LEGACY_FEATURE_RELEASE}/ABR.parquet"
    ]

    frame = api.load_dataset(
        assets=["ABR"], data_dir=cache, release=api.LEGACY_FEATURE_RELEASE
    )
    assert len(frame) == 4
    assert len(calls) == 1  # second call hits cache
