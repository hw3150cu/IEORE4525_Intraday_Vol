"""Command-line entry point: ``python -m intraday_vol <command>``.

Commands
--------
``download``
    Pre-populate the local cache (per-asset parquet files) and print the size
    of every file plus the total. ``--raw`` downloads the cleaned minute-bar
    panels instead of the engineered feature dataset.
``info``
    Report row counts, column counts and the first/last timestamp of every
    cached asset by reading parquet metadata and the timestamp column only —
    the feature columns are never loaded.
``doctor``
    Verify that every cached parquet file opens and is non-empty. Corrupt
    files are reported; they are deleted only when ``--fix`` is passed.

The cache root is ``--data-dir`` if given, else ``$INTRADAY_VOL_DATA``, else
``~/.cache/intraday_vol/``. See :mod:`intraday_vol.api` for the canonical
loader used by both the CLI and notebooks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq

from intraday_vol import api


def _cached_files(root: Path, processed: bool) -> dict[str, Path]:
    """Return cached per-asset files for a release, in ``ASSETS`` order.

    The two releases name their files differently (``<ASSET>.parquet`` versus
    ``panel_<ASSET>.parquet``), so the cache is enumerated through the same
    :func:`intraday_vol.api.dataset_filename` mapping the loader downloads
    with. That also keeps the combined file out of ``info``.
    """
    release = api.FEATURE_RELEASE if processed else api.PANELS_RELEASE
    directory = root / release
    if not directory.is_dir():
        return {}
    cached: dict[str, Path] = {}
    for asset in api.ASSETS:
        path = directory / api.dataset_filename(asset, processed)
        if path.is_file():
            cached[asset] = path
    return cached


def _cmd_download(args: argparse.Namespace) -> int:
    paths = api.download_dataset(
        processed=not args.raw, assets=args.assets, data_dir=args.data_dir
    )
    total = 0
    for asset, path in paths.items():
        size = path.stat().st_size
        total += size
        print(f"{asset:<5} {size / 1e6:9.2f} MB  {path}")
    print(f"{'total':<5} {total / 1e6:9.2f} MB  ({len(paths)} files)")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    processed = not args.raw
    release = api.FEATURE_RELEASE if processed else api.PANELS_RELEASE
    root = api.resolve_data_dir(args.data_dir)
    cached = _cached_files(root, processed)
    if not cached:
        print(
            f"No cached files for release {release!r} under {root / release}. "
            f"Run `python -m intraday_vol download"
            f"{' --raw' if args.raw else ''}` first.",
            file=sys.stderr,
        )
        return 1

    print(f"release {release}  cache {root / release}")
    failures = 0
    for asset, path in cached.items():
        try:
            metadata = pq.ParquetFile(path).metadata
            stamps = api.read_parquet_robust(path, columns=["timestamp"])["timestamp"]
            first = stamps.min()
            last = stamps.max()
        except Exception as exc:
            failures += 1
            print(f"{asset:<5} CORRUPT: {exc}", file=sys.stderr)
            continue
        print(
            f"{asset:<5} {metadata.num_rows:>9,d} rows  "
            f"{metadata.num_columns:>3d} cols  {first}  ->  {last}"
        )
    return 1 if failures else 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    root = api.resolve_data_dir(args.data_dir)
    releases = [api.FEATURE_RELEASE, api.PANELS_RELEASE]
    checked = 0
    corrupt: list[tuple[Path, str]] = []
    partials: list[Path] = []

    for release in releases:
        directory = root / release
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.parquet")):
            checked += 1
            try:
                api.validate_parquet(path)
            except api.DatasetError as exc:
                corrupt.append((path, str(exc)))
        partials.extend(sorted(directory.glob("*.part")))

    if checked == 0 and not partials:
        print(f"No cached files to check under {root}.")
        return 0

    print(f"checked {checked} cached file(s) under {root}")
    for path, reason in corrupt:
        print(f"CORRUPT {path}: {reason}")
        if args.fix:
            path.unlink(missing_ok=True)
            print(f"deleted {path}")
    for path in partials:
        print(f"PARTIAL {path}")
        if args.fix:
            path.unlink(missing_ok=True)
            print(f"deleted {path}")

    if not corrupt and not partials:
        print("all cached files are readable parquet files")
        return 0
    if args.fix:
        print(f"removed {len(corrupt) + len(partials)} bad file(s)")
    else:
        print("re-run with --fix to delete the bad files")
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for ``python -m intraday_vol``."""
    parser = argparse.ArgumentParser(
        prog="python -m intraday_vol",
        description="Download, inspect and verify the intraday-vol dataset cache.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser(
        "download", help="pre-populate the local cache and print file sizes"
    )
    download.add_argument(
        "--raw",
        action="store_true",
        help=f"download the raw cleaned panels ({api.PANELS_RELEASE}) "
        f"instead of the feature dataset ({api.FEATURE_RELEASE})",
    )
    download.add_argument(
        "--assets",
        nargs="+",
        metavar="TICKER",
        help=f"subset of the {len(api.ASSETS)} tickers (default: all)",
    )
    download.add_argument(
        "--data-dir",
        help="cache root (default: $INTRADAY_VOL_DATA or ~/.cache/intraday_vol)",
    )
    download.set_defaults(func=_cmd_download)

    info = sub.add_parser(
        "info", help="show row/column counts and timestamp range of cached files"
    )
    info.add_argument(
        "--raw",
        action="store_true",
        help=f"inspect the raw cleaned panels ({api.PANELS_RELEASE})",
    )
    info.add_argument("--data-dir", help="cache root")
    info.set_defaults(func=_cmd_info)

    doctor = sub.add_parser(
        "doctor", help="verify cached parquet files and report corrupt ones"
    )
    doctor.add_argument(
        "--fix", action="store_true", help="delete corrupt and partial files"
    )
    doctor.add_argument("--data-dir", help="cache root")
    doctor.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; returns a process exit code (0 success, 1 failure)."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (api.DatasetError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
