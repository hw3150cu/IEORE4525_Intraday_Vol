"""Generate individual and combined comparison figures from saved validation scores."""

import argparse
import sys
from math import isfinite
from pathlib import Path

import pandas as pd

# Support running this file directly from an IDE or the command line.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from intraday_vol import api
from xgb_baseline.inputs import RELEASES
from xgb_baseline.table_comparisons import (
    COMBINED, QUOTES, REPRESENTATIONS, STRATEGIES, ComparisonTable, build_comparisons,
)
from xgb_baseline.table_renderer import render_combined, render_holdout, render_table


def results_directory(release: str) -> Path:
    """Keep the published v3 artifacts at their original paths."""
    root = Path(__file__).resolve().parent / "results"
    return root if release == api.LEGACY_FEATURE_RELEASE else root / release


def common_preferred(tables: list[ComparisonTable]) -> set[str]:
    """Select configurations that attain the minimum in every comparison they enter."""
    tested = set()
    defeated = set()
    for table in tables:
        for row in table.rows:
            tested.update(row.configs)
            defeated.update(name for name, won in zip(row.configs, row.preferred) if not won)
    return tested - defeated


def _label(config: str) -> str:
    rep, quotes, strategy = config.split(" / ")
    return " · ".join((REPRESENTATIONS[rep], QUOTES[quotes], STRATEGIES[strategy]))


def preference_summary(scores: pd.DataFrame, tables: list[ComparisonTable]) -> str:
    """Contrast frequent row winners and mutually compatible choices with the observed minimum."""
    overall = scores.loc[scores["period"].eq(COMBINED) & scores["forecast"].ne("Historical baseline")]
    ranked = overall.set_index("forecast")["RMSE"].astype(float).sort_values(kind="stable")
    best = set(ranked.index[ranked.eq(ranked.min())])
    compatible = common_preferred(tables)
    lines = ["Preferred settings by combined validation RMSE", "",
             "Controlled rows won by each setting (shared minima count for each setting)"]
    frequent = set(ranked.index)
    for table in tables:
        counts = [sum(row.preferred[i] for row in table.rows) for i in range(len(table.settings))]
        lines.append(f"{table.title} — " + ", ".join(
            f"{s} {n}/{len(table.rows)}" for s, n in zip(table.settings, counts)
        ))
        most_wins = max(counts)
        for row in table.rows:
            frequent.difference_update(name for name, n in zip(row.configs, counts) if n < most_wins)

    lines.extend(["", "Configurations favored by the most frequent settings on each dimension"])
    lines.extend(_label(name) for name in ranked.index if name in frequent)
    if not frequent:
        lines.append("No single configuration combines all of these settings.")
    else:
        lines.append("These configurations include an overall minimum." if best & frequent
                     else "The overall minimum is outside this group.")

    lines.extend(["", "Configurations preferred in every controlled comparison they enter"])
    for name in ranked.index:
        if name in compatible:
            rank = 1 + int(ranked.lt(ranked[name]).sum())
            lines.append(f"{_label(name)} — RMSE {ranked[name]:.9f}, overall rank {rank}/{len(ranked)}")
    if compatible:
        parts = [name.split(" / ") for name in compatible]
        dimensions = {
            "Feature representation": {REPRESENTATIONS[r] for r, _, _ in parts},
            "Quote features": {QUOTES[q] for _, q, _ in parts},
            "Training strategy": {"Per ticker" if s == "per ticker" else "Pooled" for _, _, s in parts},
        }
        if all(s != "per ticker" for _, _, s in parts):
            dimensions["Ticker IDs"] = {s for _, _, s in parts}
        shared = [f"{k} = {next(iter(v))}" for k, v in dimensions.items() if len(v) == 1]
        lines.append("The shared settings are " + ", ".join(shared) + "." if shared
                     else "These configurations have no setting in common.")
    if len(compatible) == 2:
        first, second = [name for name in ranked.index if name in compatible]
        months = scores.loc[scores["period"].ne(COMBINED) & scores["forecast"].isin(compatible)]
        paired = months.pivot(index="period", columns="forecast", values="RMSE").astype(float)
        for name, other in ((first, second), (second, first)):
            wins = int(paired[name].le(paired[other]).sum())
            lines.append(f"{_label(name)} won {wins}/{len(paired)} months head-to-head (including ties).")
        lines.append(f"The combined RMSE gap is {ranked[second] - ranked[first]:.9f}.")

    lines.extend(["", f"The lowest combined RMSE across all {len(ranked)} configurations is {ranked.min():.9f}."])
    lines.extend(_label(name) for name in ranked.index if name in best)
    if not best.issubset(compatible):
        raise ValueError("The overall RMSE minimum must win every controlled comparison it enters.")
    lines.append("The controlled comparisons agree with the overall minimum. Both checks use the same validation scores.")
    return "\n".join(lines)


def generate_graphic_tables(scores: pd.DataFrame, results_dir: Path, *, horizon: int) -> Path:
    """Save the combined figure, individual tables, and preference summary beside the CSV."""
    tables = build_comparisons(scores)
    months = sorted(scores.loc[scores["period"].ne(COMBINED), "period"].unique())
    n_rows = int(scores.loc[scores["period"].eq(COMBINED), "rows"].iloc[0])
    output = results_dir / f"graphic_tables_h{horizon}"
    output.mkdir(parents=True, exist_ok=True)
    for table in tables:
        render_table(table, output / f"{table.key}.png", horizon=horizon, months=months, n_rows=n_rows)
    combined_path = output / "all_comparisons.png"
    render_combined(tables, combined_path, horizon=horizon, months=months, n_rows=n_rows)
    summary = preference_summary(scores, tables)
    (output / "preference_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(f"\n{summary}\n\nCombined graphic saved to {combined_path}")
    return output


def generate_holdout_table(results_dir: Path, *, period: str = "2021-07") -> Path:
    """Read the three holdout score files and render their matched comparisons together."""
    pairs = {}
    metrics = ["MAE", "RMSE", "OOS R2", "QLIKE", "Spearman"]
    for horizon in (5, 15, 30):
        path = results_dir / f"holdout_{period}_h{horizon}_metrics.csv"
        scores = pd.read_csv(path, engine="pyarrow").set_index("forecast")
        baseline = "Historical baseline"
        model = scores.index[scores.index.str.startswith("Pooled XGBoost (")]
        if len(scores) != 2 or baseline not in scores.index or len(model) != 1:
            raise ValueError(f"{path.name} needs one XGBoost winner and one historical baseline.")
        if not scores["period"].eq(period).all() or scores["rows"].nunique() != 1 or not scores["rows"].gt(0).all():
            raise ValueError(f"Period or matched row counts disagree in {path.name}.")
        pair = scores.loc[[model[0], baseline], ["rows", *metrics]].copy()
        if not all(isfinite(v) for v in pair[metrics].to_numpy().flat):
            raise ValueError(f"Missing or nonfinite holdout metric in {path.name}.")
        pair.index = ["XGBoost winner", baseline]
        pairs[horizon] = pair
    output = results_dir / f"holdout_{period}_comparison.png"
    render_holdout(pairs, output, period=period)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--horizon", type=int, default=15, help="Horizon of the saved validation results in minutes")
    group.add_argument("--holdout", action="store_true", help="Compare the saved July test metrics for all horizons")
    parser.add_argument("--release", choices=RELEASES,
                        help="Default: the published v3 scores for validation, or v4 for the holdout.")
    args = parser.parse_args()
    default_release = api.FEATURE_RELEASE if args.holdout else api.LEGACY_FEATURE_RELEASE
    results_dir = results_directory(args.release or default_release)
    if args.holdout:
        print(generate_holdout_table(results_dir))
    else:
        scores = pd.read_csv(results_dir / f"per_ticker_comparison_h{args.horizon}.csv", engine="pyarrow")
        generate_graphic_tables(scores, results_dir, horizon=args.horizon)
