"""The v4 linear model's single July 2021 pass (PROTOCOL_v4.md, addendum), plus a June dry run.

Two modes, from the repository root:

    python regression/v4/july_v4.py dryrun
        No July. Runs the July pass's loader, cut-off, split, fit and release code on June
        instead: train January-May, predict June at the nested June penalties, and check the
        forecasts reproduce the stored nested June forecasts of run_v4.py main. Only the
        arguments differ from the July pass (last month June instead of July) and the run-once
        guard is not used. Writes to build/linear-v1-dryrun/.

    python regression/v4/july_v4.py july --final-pass
        The one July pass. Run only in the team's final July pass, after the other tracks have
        frozen their models. Trains January-June at the frozen penalties, predicts July, and
        writes build/linear-v1/ (models-v0 schema, manifest, checksums) and
        results/july_v4_metrics.csv.

Run-once guard of the July pass. Before July is read, it refuses to run if
- the working tree has uncommitted changes to tracked files (the manifest names the commit that ran);
- build/linear-v1/ or results/JULY_V4_SCORED_ONCE.txt exists here;
- the marker file is in any commit of any branch fetched from origin;
- a `linear-v1` GitHub release exists, or that cannot be checked.
It then creates the marker with an exclusive create, so two runs cannot both start. The marker
stays even if the pass fails part-way, and a failed pass is not rerun without a team decision.
After the pass, the marker and results/july_v4_metrics.csv are committed and pushed at once.

Fixed in advance (PROTOCOL_v4.md, addendum): pipeline (iii) Lasso, lambda = 0.010 / 0.0022 /
0.0032 (results/nested_summary.csv, lam_star), the team's 109-column basis, preprocessing fitted
on the training months only, the 30-minute embargo, and the baseline's scored rows. Nothing here
can change the model, the penalty or the rows. Every protocol check raises explicitly, so it
also holds under python -O.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "regression/OLS"), str(REPO)]
import v4_lib as V  # noqa: E402
from intraday_vol.validation.walk_forward import monthly_walk_forward_splits  # noqa: E402
from tuning.metrics import diebold_mariano, evaluate_all_and_liquid  # noqa: E402

L, P = V.L, V.P
PIPELINE, MODEL = "within", "lasso"
HORIZONS = (5, 15, 30)
MARKER = HERE / "results/JULY_V4_SCORED_ONCE.txt"
JULY_DIR = REPO / "build/linear-v1"
DRYRUN_DIR = REPO / "build/linear-v1-dryrun"
NESTED = REPO / "build/regression_v4/nested_forecasts.parquet"
DRYRUN_TOL = 1e-6
FROZEN = {5: 1.0e-2, 15: 2.154e-3, 30: 3.162e-3}                  # PROTOCOL_v4.md, addendum


class ProtocolError(RuntimeError):
    """A pre-registered check failed."""


def require(ok: bool, msg: str) -> None:
    """Enforce a protocol check. Not an assert, so python -O cannot remove it."""
    if not ok:
        raise ProtocolError(msg)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


def origin_repo() -> str:
    """owner/name of the origin remote, so the release check looks at the team's repository."""
    url = git("remote", "get-url", "origin").stdout.strip()
    name = url.split("github.com", 1)[-1].lstrip(":/").removesuffix(".git")
    require("github.com" in url and name.count("/") == 1, f"origin is not a GitHub repository: {url!r}")
    return name


def source_state() -> dict:
    """The commit that runs, and any uncommitted changes to tracked files."""
    changes = [x for x in git("status", "--porcelain", "--untracked-files=no").stdout.splitlines() if x]
    return {"commit": git("rev-parse", "HEAD").stdout.strip(), "tracked_changes": changes, "clean": not changes}


# --------------------------------------------------------------------------
# penalties and data
# --------------------------------------------------------------------------
def on_grid(lam: float) -> float:
    """``lam`` as the exact protocol grid value it stands for; refuses anything off the grid."""
    grid = P.GRIDS[MODEL]
    k = int(np.argmin(np.abs(grid - lam)))
    require(np.isclose(grid[k], lam, rtol=1e-9, atol=0.0), f"penalty {lam} is not on the protocol grid")
    return float(grid[k])


def frozen_lambdas() -> dict[int, float]:
    """The July penalties: lam_star of the chosen model, as recorded before July was opened."""
    s = pd.read_csv(HERE / "results/nested_summary.csv")
    s = s[(s.pipeline == PIPELINE) & (s.model == MODEL)].set_index("H")
    lam = {H: on_grid(float(s.loc[H, "lam_star"])) for H in HORIZONS}
    for H in HORIZONS:
        require(np.isclose(lam[H], FROZEN[H], rtol=1e-3), f"H={H}: lam_star {lam[H]} is not the frozen {FROZEN[H]}")
    return lam


def june_lambdas() -> dict[int, float]:
    """The exact nested penalties used for June in run_v4.py main (chosen on February-May)."""
    f = pd.read_parquet(NESTED, columns=["H", "month", "pipeline", "model", "lam"])
    f = f[(f.pipeline == PIPELINE) & (f.model == MODEL) & (f.month == "2021-06")]
    out = {}
    for H in HORIZONS:
        lam = f.loc[f.H == H, "lam"].unique()
        require(len(lam) == 1, f"H={H}: June has {len(lam)} penalties in the stored run")
        out[H] = on_grid(float(lam[0]))
    return out


def load_through(last_month: str, parquet_path: str | Path | None = None) -> pd.DataFrame:
    """dataset-v4 rows from January to ``last_month``, by V.load_v4's own loader and cut-off.

    The dry run calls this with June and the July pass with July: the same code either way.
    """
    require(last_month in ("2021-06", "2021-07"),
            f"only June (dry run) or July (the single pass) may be the last month, not {last_month}")
    df = V.load_v4(parquet_path=parquet_path, last_month=last_month)
    after = (pd.Period(last_month, "M") + 1).strftime("%Y-%m")
    months = set(df["month"])
    require(df["month"].max() == last_month and after not in months, f"loaded months {sorted(months)}")
    return df


def lasso_at(d: V.Design, lam: float) -> np.ndarray:
    """Coefficients at ``lam`` by the same warm-started path run_v4.py used (grid values >= lam)."""
    grid = P.GRIDS[MODEL]
    sub = grid[grid >= lam * (1 - 1e-9)]
    require(len(sub) > 0 and np.isclose(sub.min(), lam, rtol=1e-9, atol=0.0), "penalty must lie on the protocol grid")
    B, bad = V.path(MODEL, d, sub)
    require(not any(np.isclose(lam, x) for x in bad), f"lambda {lam} did not converge")
    return B[int(np.argmin(sub))]


def score_month(df: pd.DataFrame, month: str, lambdas: dict[int, float]) -> dict[int, pd.DataFrame]:
    next_month = (pd.Period(month, "M") + 1).strftime("%Y-%m")
    fold = monthly_walk_forward_splits(pd.DatetimeIndex(df["timestamp"]), val_months=[month],
                                       test_month=next_month, embargo_minutes=30)[0]
    X = V.feature_matrix(df)
    ts = pd.DatetimeIndex(pd.to_datetime(df["timestamp"]))
    ts = ts.tz_convert("America/New_York") if ts.tz is not None else ts.tz_localize("America/New_York")
    out = {}
    for H in HORIZONS:
        t0 = time.time()
        ok = L.scored_rows(df, H)
        tr, va = fold.train_mask & ok, fold.val_mask & ok
        m = df["month"].to_numpy()
        require(m[tr].max() < month and set(m[va]) == {month}, f"H={H}: train/validation months are wrong")
        d = V.fit_design(df, X, tr, va, H, PIPELINE, month)
        pred = V.predict(d, lasso_at(d, lambdas[H]))
        r = d.rows_v
        out[H] = pd.DataFrame({
            "row": r,
            "timestamp": ts[r],
            "asset": df["asset"].to_numpy()[r].astype(str),
            "month": month,
            "date": ts[r].date,
            "y_true": d.y_v.astype(np.float32),
            "y_base": d.base_v.astype(np.float32),
            "y_pred": pred.astype(np.float32),
        }).sort_values(["timestamp", "asset"], kind="stable").reset_index(drop=True)
        log(f"H={H} {month}: trained on {d.n_train:,} rows, {len(r):,} forecasts, lambda {lambdas[H]:.6g} "
            f"({time.time() - t0:.0f}s)")
    return out


# --------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------
def write_release(preds: dict[int, pd.DataFrame], out_dir: Path, release: str, month: str,
                  lambdas: dict[int, float], status: str, source: dict, feature_check: bool | None,
                  fresh: bool) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=not fresh)
    rows, horizons = [], {}
    for H, f in preds.items():
        path = out_dir / f"lasso_v4_h{H}_{'july' if month == '2021-07' else 'dryrun_' + month.replace('-', '_')}.parquet"
        table = pa.Table.from_pandas(f.drop(columns="row"), preserve_index=False)
        table = table.cast(pa.schema([fld.with_type(pa.large_string()) if fld.name in ("asset", "month") else fld
                                      for fld in table.schema]).with_metadata(table.schema.metadata))
        pq.write_table(table, path)
        back = pd.read_parquet(path)
        y, b, p = (back[c].to_numpy(np.float64) for c in ("y_true", "y_base", "y_pred"))
        a, dates = back["asset"].to_numpy(), back["date"].to_numpy()
        metrics = evaluate_all_and_liquid(y, p, b, a)
        liq = ~np.isin(a, L.ILLIQUID)
        dm = {"liquid_15": diebold_mariano(y[liq], p[liq], b[liq], dates[liq]),
              "all_17": diebold_mariano(y, p, b, dates)}
        horizons[str(H)] = {"predictions_file": path.name, "rows": len(back), "lambda": lambdas[H],
                            "metrics": metrics, "dm_vs_baseline": dm}
        for sl, m in metrics.items():
            rows.append(dict(H=H, slice=sl, **{k: v for k, v in m.items()},
                             dm_t=dm.get(sl, {}).get("t_stat"), dm_p_t=dm.get(sl, {}).get("p_value_t")))
    manifest = {
        "release": release, "status": status, "dataset_release": "dataset-v4", "month": month,
        "lockbox_touched": month == "2021-07",
        "model": {"pipeline": "(iii) pooled with asset effects (within estimator)", "estimator": "Lasso",
                  "features": f"LINEAR_BASIS_FEATURE_COLUMNS ({len(V.LINEAR_BASIS)} columns)",
                  "feature_list_check": feature_check,
                  "training": f"all months before {month}, 30-minute embargo",
                  "protocol": "regression/v4/PROTOCOL_v4.md, addendum"},
        "schema": ["timestamp", "asset", "month", "date", "y_true", "y_base", "y_pred"],
        "source": {"script": "regression/v4/july_v4.py", **source},
        "horizons": horizons,
    }
    (out_dir / f"{release.replace('-', '_')}_manifest.json").write_text(json.dumps(manifest, indent=1))
    files = sorted(p for p in out_dir.iterdir() if p.name != "SHA256SUMS.txt")
    (out_dir / "SHA256SUMS.txt").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# run-once guard
# --------------------------------------------------------------------------
def claim_marker(path: Path, text: str) -> None:
    """Create the run-once marker atomically; fail if it already exists (exclusive create)."""
    try:
        with open(path, "x") as fh:
            fh.write(text)
    except FileExistsError:
        raise ProtocolError(f"July was already opened for the v4 model:\n{path.read_text().strip()}") from None


def preflight_july(source: dict) -> None:
    """Every check that can refuse the pass, run before July is read."""
    require(source["clean"], "uncommitted changes to tracked files; commit first so the manifest names "
                             "the code that runs:\n  " + "\n  ".join(source["tracked_changes"]))
    require(not MARKER.exists(), f"July was already opened for the v4 model ({MARKER.relative_to(REPO)} exists)")
    require(not JULY_DIR.exists(), f"{JULY_DIR.relative_to(REPO)} already exists")
    fetch = git("fetch", "--quiet", "origin")
    require(fetch.returncode == 0, f"git fetch origin failed, so other branches cannot be checked:\n{fetch.stderr.strip()}")
    seen = git("log", "--all", "--format=%h %s", "--", str(MARKER.relative_to(REPO))).stdout.strip()
    require(not seen, f"the July marker is already committed on a branch:\n{seen}")
    rel = subprocess.run(["gh", "release", "view", "linear-v1", "--repo", origin_repo(), "--json", "tagName"], cwd=REPO,
                         capture_output=True, text=True)
    require(rel.returncode != 0, "a linear-v1 release is already published")
    require("not found" in rel.stderr.lower(),
            f"could not check the GitHub releases for linear-v1 (is gh installed and signed in?):\n{rel.stderr.strip()}")


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------
def dryrun() -> None:
    feature_check = V.check_feature_list()
    frozen_lambdas()                                              # the July penalties must check out too
    lambdas = june_lambdas()
    df = load_through("2021-06")                                  # January-June: no July
    preds = score_month(df, "2021-06", lambdas)
    stored = pd.read_parquet(NESTED)
    stored = stored[(stored.pipeline == PIPELINE) & (stored.model == MODEL) & (stored.month == "2021-06")]
    for H, f in preds.items():
        s = stored[stored.H == H].set_index("row").pred
        require(set(s.index) == set(f["row"]), f"H={H}: June rows differ from the stored run")
        diff = np.abs(s.reindex(f["row"]).to_numpy() - f["y_pred"].to_numpy(np.float64))
        log(f"H={H} dry run: {len(f):,} rows match; max |forecast - stored nested forecast| = {diff.max():.2e}")
        require(diff.max() < DRYRUN_TOL, f"H={H}: dry run does not reproduce run_v4.py")
    table = write_release(preds, DRYRUN_DIR, "linear-v1-dryrun", "2021-06", lambdas, "dryrun_june",
                          source_state(), feature_check, fresh=False)
    print(table[["H", "slice", "oos_r2", "rmse", "mae", "dm_t"]].round(4).to_string(index=False))
    log(f"dry run passed (feature list check: {feature_check}): the July pass's code reproduces the stored June forecasts")


def july(final_pass: bool) -> None:
    if not final_pass:
        sys.exit("Refusing to open the July lockbox without --final-pass (PROTOCOL_v4.md, addendum).")
    feature_check = V.check_feature_list()
    require(feature_check is True, "intraday_vol.api.LINEAR_BASIS_FEATURE_COLUMNS could not be imported to check the basis")
    lambdas = frozen_lambdas()
    source = source_state()
    preflight_july(source)
    started = time.strftime("%Y-%m-%d %H:%M %Z")
    claim_marker(MARKER, f"STARTED {started}: v4 Lasso July 2021 pass, commit {source['commit']}, lambda {lambdas} "
                         "(PROTOCOL_v4.md, addendum). Without a COMPLETED line below, the pass stopped after July "
                         "may have been read: do not rerun it without a team decision.\n")
    try:
        df = load_through("2021-07")
        preds = score_month(df, "2021-07", lambdas)
        table = write_release(preds, JULY_DIR, "linear-v1", "2021-07", lambdas, "frozen_july_single_pass",
                              source, feature_check, fresh=True)
        table.to_csv(HERE / "results/july_v4_metrics.csv", index=False)
    except BaseException as exc:                                  # incl. Ctrl-C: the marker records it
        with open(MARKER, "a") as fh:
            fh.write(f"FAILED {time.strftime('%Y-%m-%d %H:%M %Z')}: {type(exc).__name__}: {exc}. "
                     "July may have been read; do not rerun without a team decision.\n")
        raise
    with open(MARKER, "a") as fh:
        fh.write(f"COMPLETED {time.strftime('%Y-%m-%d %H:%M %Z')}: build/linear-v1/ and results/july_v4_metrics.csv written.\n")
    print(table[["H", "slice", "oos_r2", "rmse", "mae", "dm_t"]].round(4).to_string(index=False))
    log("July pass done. Now commit and push results/JULY_V4_SCORED_ONCE.txt and results/july_v4_metrics.csv, "
        "and publish build/linear-v1/ as the linear-v1 release.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("dryrun", "july"))
    ap.add_argument("--final-pass", action="store_true", help="required to open the July lockbox")
    args = ap.parse_args()
    try:
        dryrun() if args.mode == "dryrun" else july(args.final_pass)
    except ProtocolError as exc:
        sys.exit(f"Stopped by a protocol check: {exc}")


if __name__ == "__main__":
    main()
