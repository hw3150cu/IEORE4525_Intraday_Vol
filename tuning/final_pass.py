"""Run-once guard for the single July 2021 pass of the frozen tree models.

The same guard as ``regression/v4/july_v4.py`` (PR #57), for ``tuning/july_trees.py``. Before July
is read, the pass refuses to run if

- the working tree has uncommitted changes to tracked files (the manifest names the commit that ran);
- its outputs or its marker files already exist here;
- a marker is in any commit of any branch fetched from origin;
- its GitHub release already exists, or the releases cannot be checked;
- its dataset is not the dataset-v4 release file, byte for byte (``DATASET_V4_SHA256``).

It then creates the marker with an exclusive create, so two runs in this checkout cannot both
start. The marker stays even if the pass fails part-way, and a failure is appended to it: a failed
pass is not rerun without a team decision. Every check raises explicitly, so ``python -O`` cannot
remove it.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parents[1]

# GitHub release dataset-v4, asset feature_dataset_all.parquet: the digest GitHub reports for it
# (releases API, "digest"). Every July pass must read exactly this file.
DATASET_V4_SHA256 = "6614b62020703c81fd4dfd2933a1270a12866a38405398527fa072cea9b68b0e"
DATASET_V4_BYTES = 499_689_618


class ProtocolError(RuntimeError):
    """A pre-registered check failed."""


def require(ok: bool, msg: str) -> None:
    """Enforce a protocol check. Not an assert, so python -O cannot remove it."""
    if not ok:
        raise ProtocolError(msg)


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


def source_state() -> dict:
    """The commit that runs, and any uncommitted changes to tracked files."""
    st = git("status", "--porcelain", "--untracked-files=no")
    require(st.returncode == 0, f"git status failed: {st.stderr.strip()}")
    changes = [x for x in st.stdout.splitlines() if x]
    head = git("rev-parse", "HEAD")
    require(head.returncode == 0, f"not a git checkout: {head.stderr.strip()}")
    return {"commit": head.stdout.strip(), "tracked_changes": changes, "clean": not changes}


def origin_repo() -> str:
    """owner/name of the origin remote, so the release check looks at the team's repository."""
    url = git("remote", "get-url", "origin").stdout.strip()
    name = url.split("github.com", 1)[-1].lstrip(":/").removesuffix(".git")
    require("github.com" in url and name.count("/") == 1, f"origin is not a GitHub repository: {url!r}")
    return name


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M %Z")


def claim_marker(path: Path, text: str) -> None:
    """Create the run-once marker atomically; fail if it already exists (exclusive create)."""
    try:
        with open(path, "x") as fh:
            fh.write(text)
    except FileExistsError:
        raise ProtocolError(f"July was already opened here:\n{path.read_text().strip()}") from None


def append_marker(path: Path, line: str) -> None:
    with open(path, "a") as fh:
        fh.write(line.rstrip("\n") + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def file_identity(path: Path) -> dict:
    path = Path(path)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def require_canonical_dataset(path: Path) -> dict:
    """The dataset-v4 release file, byte for byte; refuses anything else before July is read."""
    require(Path(path).exists(), f"{path} does not exist")
    ident = file_identity(path)
    require(ident["sha256"] == DATASET_V4_SHA256 and ident["bytes"] == DATASET_V4_BYTES,
            f"{path} is not the dataset-v4 release file (sha256 {ident['sha256']}, {ident['bytes']:,} bytes; "
            f"expected {DATASET_V4_SHA256}, {DATASET_V4_BYTES:,} bytes)")
    return ident


def _paths(x: Path | Iterable[Path]) -> list[Path]:
    return [Path(x)] if isinstance(x, (str, Path)) else [Path(p) for p in x]


def rel_path(p: Path) -> str:
    """``p`` relative to the repository when it is inside it, else as given."""
    try:
        return str(Path(p).relative_to(REPO))
    except ValueError:
        return str(p)


def local_checks(source: dict, markers: Path | Iterable[Path], outputs: Path | Iterable[Path]) -> None:
    """The checks that need no network: clean tree, no marker here, no output here."""
    require(source["clean"], "uncommitted changes to tracked files; commit first so the manifest names "
                             "the code that runs:\n  " + "\n  ".join(source["tracked_changes"]))
    for marker in _paths(markers):
        require(not marker.exists(), f"July was already opened here ({rel_path(marker)} exists)")
    for out in _paths(outputs):
        require(not out.exists(), f"{out} already exists")


def network_checks(markers: Path | Iterable[Path], release: str | None) -> None:
    """The checks that need GitHub: no marker on any fetched branch, no published release."""
    fetch = git("fetch", "--quiet", "origin")
    require(fetch.returncode == 0, f"git fetch origin failed, so other branches cannot be checked:\n{fetch.stderr.strip()}")
    log_proc = git("log", "--all", "--format=%h %s", "--", *[rel_path(m) for m in _paths(markers)])
    require(log_proc.returncode == 0, f"git log failed while checking branches:\n{log_proc.stderr.strip()}")
    seen = log_proc.stdout.strip()
    require(not seen, f"a July marker is already committed on a branch:\n{seen}")
    if release is None:
        return
    rel = subprocess.run(["gh", "release", "view", release, "--repo", origin_repo(), "--json", "tagName"],
                         cwd=REPO, capture_output=True, text=True)
    require(rel.returncode != 0, f"a {release} release is already published")
    require("not found" in rel.stderr.lower(),
            f"could not check the GitHub releases for {release} (is gh installed and signed in?):\n{rel.stderr.strip()}")


RECEIPT_MAX_AGE_S = 12 * 3600
RECEIPT_SKEW_S = 60


def verify_sha256sums_if_present(paths: Iterable[Path]) -> None:
    """If a file's directory contains SHA256SUMS.txt, verify the file matches its recorded digest."""
    by_dir: dict[Path, list[Path]] = {}
    for p in _paths(paths):
        by_dir.setdefault(p.parent, []).append(p)
    for folder, files in by_dir.items():
        sums_path = folder / "SHA256SUMS.txt"
        if not sums_path.exists():
            continue
        expected: dict[str, str] = {}
        for line in sums_path.read_text().splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                expected[parts[1].lstrip("*")] = parts[0].lower()
        for p in files:
            require(p.name in expected, f"{p.name} is missing from {sums_path}")
            actual = sha256_file(p)
            require(actual == expected[p.name],
                    f"{p.name} does not match {sums_path} (got {actual}, expected {expected[p.name]})")


def write_receipt(path: Path, source: dict, markers: Iterable[Path], release: str | None) -> dict:
    """Run the network checks here (a machine with GitHub access) and record that they passed, for a
    worker machine without network access to present in place of running them itself."""
    require(source["clean"], "uncommitted changes to tracked files; commit before checking")
    markers = _paths(markers)
    network_checks(markers, release)
    receipt = {"commit": source["commit"], "markers": [rel_path(m) for m in markers], "release": release,
               "checked_at": time.time(), "checked_at_text": now()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def check_receipt(path: Path, source: dict, markers: Iterable[Path], release: str | None) -> dict:
    require(Path(path).exists(), f"network-check receipt {path} does not exist")
    r = json.loads(Path(path).read_text())
    require(r.get("commit") == source["commit"], f"the receipt is for commit {r.get('commit')}, not {source['commit']}")
    require({rel_path(m) for m in _paths(markers)} <= set(r.get("markers", [])), "the receipt does not cover these markers")
    require(r.get("release") == release, f"the receipt checked release {r.get('release')!r}, not {release!r}")
    age = time.time() - float(r.get("checked_at", 0))
    require(-RECEIPT_SKEW_S <= age <= RECEIPT_MAX_AGE_S, f"the receipt is {age / 3600:.1f} h old; check again")
    return r


def preflight(source: dict, markers: Path | Iterable[Path], outputs: Path | Iterable[Path],
              release: str | None, receipt: Path | None = None) -> None:
    """Every check that can refuse a pass, run before July is read.

    ``release=None`` skips the release check. A machine without GitHub access passes ``receipt``: the
    file ``write_receipt`` wrote on a machine with access, for the same commit and markers.
    """
    local_checks(source, markers, outputs)
    if receipt is None:
        network_checks(markers, release)
    else:
        check_receipt(receipt, source, markers, release)
