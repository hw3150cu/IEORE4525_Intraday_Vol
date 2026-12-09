#!/usr/bin/env python3
"""Train-only univariate feature screening for the dataset-v3 feature matrix.

SAMPLE DISCIPLINE (binding)
---------------------------
Only January-February 2021 rows are analysed. March-June are walk-forward
validation months and July is the untouched test month, so this script filters
the input to the Jan-Feb window *before* computing anything and refuses to run
if the sample contains rows outside it. Every number it writes is therefore a
training-sample number.

What it produces (both files are written under ``analysis/`` by default):

* ``feature_screen_ic.csv`` -- per feature: overall and worst-per-asset NaN
  rates, and the pooled univariate Spearman rank IC against
  ``target_h{5,15,30}`` on valid rows, plus the median of the per-asset H=15
  rank ICs (dispersion across assets).
* ``feature_clusters.csv`` -- greedy redundancy clustering of the feature set
  on a **per-asset** correlation matrix: Pearson correlations are computed
  within each asset, combined across assets with the median Fisher z, and
  clustered with seed order = descending |IC15| and join threshold
  |rho| >= 0.85. The CSV records the seed, size, mean within-cluster |rho|
  and each member's |rho| with its seed.

Why per-asset correlations: pooling all assets into one correlation matrix
ranks *assets* as much as it ranks feature co-movement. Volume and dollar value
are not comparable across tickers, so their pooled correlation is ~0.40 while
within any given asset it is ~0.998. The redundancy map must therefore be
built from within-asset correlations and then combined, not from the pooled
sample. The script also clusters the pooled matrix and prints how many features
change group, as a check against the earlier pooled implementation.

PORTABILITY
-----------
The parquet is read with pyarrow and the pandas schema metadata is stripped
before conversion. That avoids a tz-aware timestamp conversion defect seen with
pandas 3.0 + pyarrow 24; on that combination the failure is an ``AttributeError``
inside ``to_pandas()`` ("'NoneType' object has no attribute 'timezone'"), so the
fallback catches it along with the pandas 2 conversion errors. If stripping is
not enough, the loader casts the timestamp column to a naive nanosecond type and
re-attaches the timezone in pandas. Numbers are stable across pandas versions,
but tiny floating-point differences are possible (CSV output is reproducible to
the printed precision, not byte-identical).

Usage::

    python scripts/run_feature_screening.py path/to/feature_dataset.parquet

The feature parquet is the dataset-v3 release layout: a ``timestamp`` column
(tz-aware America/New_York) plus ``asset`` plus feature/target columns. The
repo root is inferred from this script's location; no absolute paths are used.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]

# Binding sample window: train-only. Half-open [start, end).
SAMPLE_START = pd.Timestamp("2021-01-01", tz="America/New_York")
SAMPLE_END = pd.Timestamp("2021-03-01", tz="America/New_York")

HORIZONS = (5, 15, 30)
TARGET_PREFIXES = ("rv_h", "target_h", "target_valid_h")
KEY_COLUMNS = ("timestamp", "asset")

# A per-asset IC is only reported when that asset has at least this many usable
# rows for the feature/horizon pair; otherwise the asset is treated as missing
# for the median (a rank correlation on a handful of rows is noise).
MIN_ASSET_OBS = 200
# A per-asset correlation contributes only when the pair has at least this many
# complete rows in that asset; below it the asset abstains for that pair.
MIN_PAIR_OBS = 200
# |rho| at or above which a feature joins an existing seed's cluster.
CLUSTER_RHO = 0.85
# Correlation combination across assets. The median is the default because a
# single asset with a near-perfect correlation has an arbitrarily large Fisher
# z and would dominate an unweighted mean; "fisher_z" is the documented
# alternative.
DEFAULT_COMBINE = "median"
COMBINE_METHODS = ("median", "fisher_z")


def _convert_first(table: pa.Table) -> pd.DataFrame:
    """First conversion attempt: strip pandas metadata, then convert."""
    return table.replace_schema_metadata(None).to_pandas()


def _table_to_pandas(table: pa.Table) -> pd.DataFrame:
    """Convert an Arrow table to pandas, dodging tz-conversion defects.

    pandas 3.0 + pyarrow 24 can fail on ``to_pandas()`` when the table carries
    pandas schema metadata and a tz-aware timestamp column; the observed
    failure is an ``AttributeError`` ("'NoneType' object has no attribute
    'timezone'"), not a ``TypeError``. Stripping the metadata is enough in most
    cases; if conversion still fails, cast every tz-aware timestamp to a naive
    nanosecond type and restore the timezone in pandas afterwards (the
    underlying epoch value is UTC, so no instant is lost).
    """
    try:
        return _convert_first(table)
    except (
        TypeError,
        ValueError,
        AttributeError,
        pa.ArrowInvalid,
        pa.ArrowNotImplementedError,
    ):
        pass

    columns: list[pa.ChunkedArray] = []
    timezones: dict[str, str] = {}
    for field in table.schema:
        column = table.column(field.name)
        if pa.types.is_timestamp(field.type) and field.type.tz is not None:
            timezones[field.name] = field.type.tz
            column = column.cast(pa.timestamp("ns"))
        columns.append(column)
    frame = pa.Table.from_arrays(columns, names=table.column_names).to_pandas()
    for name, tz in timezones.items():
        frame[name] = pd.to_datetime(frame[name], utc=True).dt.tz_convert(tz)
    return frame


def read_feature_frame(path: Path) -> pd.DataFrame:
    """Read the feature parquet through pyarrow with the robust conversion."""
    table = pq.read_table(path, use_pandas_metadata=False)
    return _table_to_pandas(table)


def load_train_sample(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read the feature parquet and return only the Jan-Feb 2021 rows."""
    frame = read_feature_frame(path)
    if "timestamp" in frame.columns:
        timestamps = pd.to_datetime(frame["timestamp"]).reset_index(drop=True)
    else:  # tolerate an index-backed artifact
        timestamps = pd.to_datetime(pd.Series(frame.index))
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("America/New_York")
    else:
        timestamps = timestamps.dt.tz_convert("America/New_York")

    mask = ((timestamps >= SAMPLE_START) & (timestamps < SAMPLE_END)).to_numpy()
    sample = frame.loc[mask].reset_index(drop=True)
    sample_ts = timestamps[mask].reset_index(drop=True)

    # Hard guard: nothing outside the training window may be analysed.
    if len(sample_ts) and (sample_ts.min() < SAMPLE_START or sample_ts.max() >= SAMPLE_END):
        raise SystemExit("sample discipline violated: rows outside Jan-Feb 2021")
    if sample_ts.empty:
        raise SystemExit("no rows in the Jan-Feb 2021 window")
    return sample, sample_ts


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """All v3 columns except the keys and the 9 target/validity columns."""
    return [
        column
        for column in frame.columns
        if column not in KEY_COLUMNS
        and not column.startswith(TARGET_PREFIXES)
    ]


def rank_ic(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Spearman rank correlation of two float arrays, NaN-safe.

    Implemented as Pearson correlation of average ranks so that SciPy is not a
    dependency. Returns (NaN, n) when fewer than MIN_ASSET_OBS usable rows or
    when either side is constant.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    n = int(finite.sum())
    if n < MIN_ASSET_OBS:
        return float("nan"), n
    xr = pd.Series(x[finite]).rank(method="average").to_numpy()
    yr = pd.Series(y[finite]).rank(method="average").to_numpy()
    if xr.std() == 0.0 or yr.std() == 0.0:
        return float("nan"), n
    return float(np.corrcoef(xr, yr)[0, 1]), n


def screen_ic(
    sample: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Pooled rank IC per feature/horizon plus per-asset median IC at H=15."""
    rows: list[dict] = []
    targets: dict[int, np.ndarray] = {}
    valid_arrays: dict[int, np.ndarray] = {}

    for horizon in HORIZONS:
        target = sample[f"target_h{horizon}"].astype(np.float64).to_numpy()
        valid = sample[f"target_valid_h{horizon}"].fillna(False).to_numpy(dtype=bool)
        targets[horizon] = target
        valid_arrays[horizon] = valid & np.isfinite(target)

    assets = sample["asset"].to_numpy()
    per_asset_index = {
        asset: np.flatnonzero(assets == asset) for asset in sorted(np.unique(assets))
    }
    target15 = targets[15]
    valid15 = valid_arrays[15]

    for feature in features:
        x = sample[feature].astype(np.float64).to_numpy()
        record: dict = {"feature": feature}
        for horizon in HORIZONS:
            ic, n = rank_ic(x, targets[horizon])
            record[f"ic_h{horizon}"] = ic
            record[f"n_obs_h{horizon}"] = n

        asset_ics = []
        for asset, idx in per_asset_index.items():
            sub = idx[valid15[idx]]
            ic, n = rank_ic(x[sub], target15[sub])
            if n >= MIN_ASSET_OBS and np.isfinite(ic):
                asset_ics.append(ic)
        record["ic_h15_asset_median"] = (
            float(np.median(asset_ics)) if asset_ics else float("nan")
        )
        record["n_assets_h15"] = len(asset_ics)
        rows.append(record)

    return pd.DataFrame(rows), valid_arrays


def nan_rates(sample: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Overall NaN rate and worst-per-asset NaN rate for every feature."""
    overall = sample[features].isna().mean()
    by_asset = sample.groupby("asset", sort=True)[features].apply(
        lambda group: group.isna().mean()
    )
    worst_asset = by_asset.idxmax(axis=0)
    worst_rate = by_asset.max(axis=0)
    # a feature with no NaNs has no "worst asset"; leave the label blank
    worst_asset = worst_asset.where(worst_rate > 0, other="")
    return pd.DataFrame(
        {
            "feature": features,
            "nan_rate": overall.reindex(features).to_numpy(),
            "nan_rate_worst_asset": worst_rate.reindex(features).to_numpy(),
            "worst_asset": worst_asset.reindex(features).to_numpy(),
        }
    )


def combine_correlations(
    sample: pd.DataFrame, features: list[str], method: str = DEFAULT_COMBINE
) -> tuple[pd.DataFrame, int]:
    """Combine per-asset Pearson correlations across assets.

    Each asset contributes one correlation matrix, computed on that asset's
    complete pairwise rows (pairs with fewer than MIN_PAIR_OBS rows abstain).
    Correlations are clipped away from +-1, Fisher-z transformed, and combined
    across the assets where the pair is defined: the default is the median z,
    because one asset with a near-perfect correlation has an arbitrarily large
    z and would dominate an unweighted mean. ``method="fisher_z"`` takes the
    unweighted mean z instead. Every asset is one unit of analysis, so the
    longest history cannot dominate either way.
    """
    assets = sorted(sample["asset"].unique())
    matrices = []
    for asset in assets:
        sub = sample.loc[sample["asset"] == asset, features].astype(np.float64)
        matrices.append(
            sub.corr(method="pearson", min_periods=MIN_PAIR_OBS).to_numpy()
        )
    stacked = np.arctanh(np.clip(np.stack(matrices), -1 + 1e-12, 1 - 1e-12))
    valid = np.isfinite(stacked)
    count = valid.sum(axis=0)

    if method == "fisher_z":
        z = np.divide(
            np.where(valid, stacked, 0.0).sum(axis=0),
            count,
            out=np.full(count.shape, np.nan),
            where=count > 0,
        )
    elif method == "median":
        z = np.ma.median(np.ma.masked_invalid(stacked), axis=0).filled(np.nan)
    else:
        raise ValueError(f"unknown correlation combination method: {method}")

    combined = np.tanh(z)
    np.fill_diagonal(combined, 1.0)
    return pd.DataFrame(combined, index=features, columns=features), len(assets)


def greedy_clusters(
    ic: pd.DataFrame, corr: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """Greedy seed clustering by descending |IC15| at |rho| >= CLUSTER_RHO.

    Features are visited in descending |IC15| order (ties broken by name). A
    feature joins the first already-seeded cluster whose seed correlates with
    it at |rho| >= 0.85; otherwise it becomes a new seed. This is deliberately
    seed-based (not average-linkage), so a member can correlate weakly with
    other members.
    """
    abs_ic = ic.set_index("feature")["ic_h15"].abs().fillna(0.0)
    order = sorted(features, key=lambda f: (-abs_ic.get(f, 0.0), f))

    cluster_of: dict[str, int] = {}
    seeds: list[str] = []
    for feature in order:
        for cluster_id, seed in enumerate(seeds):
            rho = corr.at[feature, seed]
            if np.isfinite(rho) and abs(rho) >= CLUSTER_RHO:
                cluster_of[feature] = cluster_id
                break
        else:
            cluster_of[feature] = len(seeds)
            seeds.append(feature)

    records = []
    for cluster_id, seed in enumerate(seeds):
        members = [f for f in order if cluster_of[f] == cluster_id]
        if len(members) > 1:
            pairs = [
                abs(corr.at[a, b])
                for i, a in enumerate(members)
                for b in members[i + 1 :]
                if np.isfinite(corr.at[a, b])
            ]
            mean_rho = float(np.mean(pairs)) if pairs else float("nan")
        else:
            mean_rho = float("nan")
        for feature in members:
            records.append(
                {
                    "feature": feature,
                    "cluster": cluster_id,
                    "seed": seed,
                    "is_seed": feature == seed,
                    "cluster_size": len(members),
                    "mean_within_abs_rho": mean_rho,
                    "abs_ic_h15": float(abs_ic.get(feature, 0.0)),
                    "rho_with_seed": float(abs(corr.at[feature, seed])),
                }
            )
    return pd.DataFrame(records)


def cluster_membership(clusters: pd.DataFrame) -> dict[str, frozenset[str]]:
    """Map each feature to the frozenset of features sharing its cluster."""
    groups = clusters.groupby("cluster")["feature"].apply(frozenset)
    return {
        row["feature"]: groups[row["cluster"]]
        for row in clusters[["feature", "cluster"]].to_dict("records")
    }


def compare_partitions(
    old: pd.DataFrame, new: pd.DataFrame, features: list[str]
) -> tuple[int, int, int]:
    """Count changed co-membership, changed seed, and changed co-cluster pairs."""
    old_members = cluster_membership(old)
    new_members = cluster_membership(new)
    changed = sum(1 for f in features if old_members[f] != new_members[f])

    old_seed = dict(zip(old["feature"], old["seed"]))
    new_seed = dict(zip(new["feature"], new["seed"]))
    seed_changed = sum(1 for f in features if old_seed[f] != new_seed[f])

    old_cluster = dict(zip(old["feature"], old["cluster"]))
    new_cluster = dict(zip(new["feature"], new["cluster"]))
    pair_changed = sum(
        1
        for i, a in enumerate(features)
        for b in features[i + 1 :]
        if (old_cluster[a] == old_cluster[b]) != (new_cluster[a] == new_cluster[b])
    )
    return changed, seed_changed, pair_changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="dataset-v3 feature parquet")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "analysis",
        help="where to write the two CSVs (default: <repo>/analysis)",
    )
    parser.add_argument(
        "--corr-combine",
        choices=COMBINE_METHODS,
        default=DEFAULT_COMBINE,
        help="how per-asset correlations are combined (default: median)",
    )
    args = parser.parse_args(argv)

    sample, sample_ts = load_train_sample(args.parquet)
    features = feature_columns(sample)
    print(
        f"train-only sample: {len(sample):,} rows x {len(features)} features, "
        f"{sample_ts.min()} -> {sample_ts.max()}, "
        f"{sample['asset'].nunique()} assets",
        flush=True,
    )

    ic, valid_arrays = screen_ic(sample, features)
    nans = nan_rates(sample, features)
    screen = nans.merge(ic, on="feature", how="left")

    # Redundancy is built from within-asset correlations, not from the pooled
    # sample: pooling mixes asset identity into the correlation.
    combined_corr, n_assets = combine_correlations(
        sample, features, method=args.corr_combine
    )
    clusters = greedy_clusters(screen, combined_corr, features)

    # The pooled matrix is recomputed only to quantify what the correction
    # changes; it is not written anywhere.
    pooled_corr = sample[features].astype(np.float32).corr(method="pearson")
    pooled_clusters = greedy_clusters(screen, pooled_corr, features)
    changed, seed_changed, pair_changed = compare_partitions(
        pooled_clusters, clusters, features
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ic_path = out_dir / "feature_screen_ic.csv"
    cluster_path = out_dir / "feature_clusters.csv"
    screen.sort_values("feature").to_csv(ic_path, index=False, float_format="%.6g")
    clusters.sort_values(
        ["cluster", "is_seed", "abs_ic_h15"], ascending=[True, False, False]
    ).to_csv(cluster_path, index=False, float_format="%.6g")

    # ---- console summary (the numbers quoted in docs/feature_appendix.md) ----
    for horizon in HORIZONS:
        n_valid = int(valid_arrays[horizon].sum())
        print(f"\nH={horizon}: valid target rows = {n_valid:,}")
        top = screen.reindex(
            screen[f"ic_h{horizon}"].abs().sort_values(ascending=False).index
        ).head(20)
        print(
            f"  top 20 by |IC|: "
            + ", ".join(
                f"{r['feature']}={r[f'ic_h{horizon}']:+.3f}"
                for r in top.to_dict("records")
            )
        )

    print(
        f"\ncorrelation combination: per-asset Pearson over {n_assets} assets, "
        f"{args.corr_combine} z, min {MIN_PAIR_OBS} complete rows/pair"
    )
    print(f"clusters (combined): {clusters['cluster'].nunique()}")
    print(f"clusters (pooled, previous method): {pooled_clusters['cluster'].nunique()}")
    print(
        f"features changing cluster co-membership (pooled -> combined): "
        f"{changed} of {len(features)}"
    )
    print(
        f"features changing seed: {seed_changed}; feature pairs changing "
        f"co-cluster status: {pair_changed} of "
        f"{len(features) * (len(features) - 1) // 2}"
    )
    for a, b in [
        ("value_sum_5m", "volume_sum_5m"),
        ("range_15m", "range_30m"),
        ("dist_from_high_15m", "dist_from_high_30m"),
    ]:
        print(
            f"  {a} vs {b}: pooled {pooled_corr.at[a, b]:+.3f}, "
            f"combined {combined_corr.at[a, b]:+.3f}"
        )
    print(
        "cluster sizes: "
        + ", ".join(
            f"{size}"
            for size in clusters.groupby("cluster").size().sort_values(ascending=False)
        )
    )
    print(f"\nwrote {ic_path}\nwrote {cluster_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
