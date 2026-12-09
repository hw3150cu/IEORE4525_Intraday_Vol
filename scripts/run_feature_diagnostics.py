"""Feature ablation + signal decay after a regression run (command line).

The logic lives in ``intraday_vol.evaluation.diagnostics``; this script builds
(or loads) the feature dataset, runs ``diagnose`` with the example ridge model
and writes the tables as CSV.

Usage (from the repo root)::

    python scripts/run_feature_diagnostics.py --horizon 15 --out diagnostics/
    # or reuse the parquet written by scripts/build_feature_dataset.py:
    python scripts/run_feature_diagnostics.py --dataset build/dataset/feature_dataset_all.parquet
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from intraday_vol.evaluation import diagnostics as D  # noqa: E402
from intraday_vol.evaluation.ablation import PRIMARY_LOSS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Feature ablation + signal decay after a regression run.")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "raw_data"))
    parser.add_argument("--dataset", help="parquet from scripts/build_feature_dataset.py (skips the build)")
    parser.add_argument("--horizon", type=int, default=15, choices=D.HORIZONS)
    parser.add_argument("--out", default="diagnostics")
    args = parser.parse_args()

    frame = D.load_feature_frame(args.dataset) if args.dataset else D.build_feature_frame(args.data_dir)
    X, targets, meta, index, baseline = D.prepare(frame, args.horizon)
    d = D.diagnose(D.ridge_fit(), X, targets[args.horizon], meta, index, baseline=baseline,
                   targets_for_map=targets)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d.ablation.to_csv(out / "ablation.csv", index=False)
    d.ablation_by_bucket.to_csv(out / "ablation_by_bucket.csv", index=False)
    d.signal_map.to_csv(out / "signal_map.csv", index=False)
    d.staleness.to_csv(out / "staleness.csv", index=False)
    for name, table in d.model_slices.items():
        table.to_csv(out / f"model_by_{name}.csv", index=False)
    print(d.ablation.query(f"loss == '{PRIMARY_LOSS}'")[
        ["group", "n_features", "delta_pct", "t_stat", "p_bh", "noise_floor_pct", "verdict"]].to_string(index=False))
    print(f"probe false-positive rate of the raw test ({PRIMARY_LOSS}): {d.probe_false_positive_rate:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
