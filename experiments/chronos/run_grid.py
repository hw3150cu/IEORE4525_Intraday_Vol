"""Zero-shot Chronos-3 (small) on the full clock grid of March-June 2021, pooled across assets.

Exploratory only: not part of the frozen lineup. By default evaluates March–June 2021 and reads nothing
after June 2021; pass `--month 2021-07` for the post-hoc July check (after the official single pass).

Design (only the 5% blend weight was set before any Chronos result; the rest was screened on March-June):
- Clock grid: forecast times 09:30 + k*H minutes, from 09:30 + H to 16:00 - H, every asset and session.
  The target windows of one asset therefore never overlap.
- Series: each asset's log trailing RV, log(rv_{H}m + 1e-5), at every clock-grid point of the session
  INCLUDING the 16:00 close (390/H non-overlapping windows a day). The close has no valid forward target,
  so it is never a forecast time, but it must stay in the context: without it the step after the last
  forecast slot of each day would always be the next morning's open. The context of a forecast at t is
  that series up to and including t (the latest window is known at t), at most --context points
  (385 = five sessions at H = 5) and at least --min-context.
- Covariates: six dataset-v4 predictors at the same points (see SIX_COVARIATES); minutes_since_open at
  t + H is given as the known-in-advance input.
- Pooled: one call per timestamp holding every asset available at t, with cross_learning=True, so the
  series share information only with other series whose contexts end at the same minute. (Batching
  several times of one asset with cross-learning on would let earlier forecasts see later data.)
- Point forecast: the median; --mean also stores the mean of the 1%..99% quantiles.

    python experiments/chronos/run_grid.py --horizon 15 --context 385 --dataset feature_dataset_all.parquet \\
        --model /path/to/chronos-3-small:<sha256> --shard 0/3 --out build/chronos_grid
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from intraday_vol.api import read_parquet_robust  # noqa: E402

DATASET_V4_SHA256 = "6614b62020703c81fd4dfd2933a1270a12866a38405398527fa072cea9b68b0e"
EPS = 1e-5
OPEN, CLOSE = 570, 960  # 09:30 and 16:00, minutes after midnight (New York)


def six_covariates(H: int) -> list[str]:
    jump = "log_jump_ratio_30m" if H == 30 else "log_jump_ratio_15m"
    return ["minutes_since_open", "xasset_logrv_mean", f"log_rv_tod_ratio_{H}m", "log_volume_tod_ratio",
            f"log_spread_mean_{H}m", jump]


def _minute(timestamps: pd.Series) -> np.ndarray:
    ts = pd.DatetimeIndex(timestamps)
    ts = ts.tz_convert("America/New_York") if ts.tz is not None else ts
    return np.asarray(ts.hour * 60 + ts.minute)


def clock_grid_mask(timestamps: pd.Series, H: int) -> np.ndarray:
    """Forecast times: 09:30 + k*H for k >= 1, up to 16:00 - H (New York time)."""
    m = _minute(timestamps)
    return ((m - OPEN) % H == 0) & (m - OPEN >= H) & (m <= CLOSE - H)


def series_grid_mask(timestamps: pd.Series, H: int) -> np.ndarray:
    """Context-series points: 09:30 + k*H for k >= 1, up to and including the 16:00 close."""
    m = _minute(timestamps)
    return ((m - OPEN) % H == 0) & (m - OPEN >= H) & (m <= CLOSE)


def context_window(i: int, context: int, min_context: int) -> tuple[int, int] | None:
    """Rows [lo, i] of an asset's grid series: ends at the origin, at most `context` long."""
    lo = max(0, i - context + 1)
    return (lo, i + 1) if i + 1 - lo >= min_context else None


def build_series(df: pd.DataFrame, H: int, covs: list[str]) -> dict:
    out = {}
    for asset, g in df.groupby("asset", sort=True):
        g = g.reset_index(drop=True)
        out[asset] = {"ts": pd.Index(g["timestamp"]), "logrv": np.log(g[f"rv_{H}m"].to_numpy(float) + EPS),
                      "target": g[f"target_h{H}"].to_numpy(float), "cov": {c: g[c].to_numpy(float) for c in covs}}
    return out


def items_at(t, series: dict, H: int, covs: list[str], context: int, min_context: int):
    """Inputs for every asset available at timestamp t; every context ends at t."""
    items, meta = [], []
    for asset, s in series.items():
        if t not in s["ts"]:
            continue
        i = s["ts"].get_loc(t)
        w = context_window(i, context, min_context)
        if w is None or not np.isfinite(s["logrv"][w[0]:w[1]]).all() or not np.isfinite(s["target"][i]):
            continue
        lo, hi = w
        items.append({"target": s["logrv"][lo:hi].copy(),
                      "past_covariates": {c: s["cov"][c][lo:hi].copy() for c in covs},
                      "future_covariates": {"minutes_since_open": np.array([s["cov"]["minutes_since_open"][i] + H])}})
        meta.append({"asset": asset, "y_true": s["target"][i], "y_base": s["logrv"][i], "context_len": hi - lo,
                     "context_end": s["ts"][hi - 1]})
    return items, meta


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, choices=[5, 15, 30], required=True)
    ap.add_argument("--context", type=int, default=385)
    ap.add_argument("--min-context", type=int, default=32)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--model", required=True, help="dir:sha256 of the chronos-3-small weights")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th session starting at k")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--mode", choices=["pooled", "single"], default="pooled")
    ap.add_argument("--mean", action="store_true", help="also store the mean of the 1%%..99%% quantiles")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--month", default="", help="evaluate one month, e.g. 2021-07 (post-hoc July); default March-June")
    ap.add_argument("--accept-rebuilt", action="store_true",
                    help="accept a locally rebuilt dataset-v4 (scripts/rebuild_data.py) whose content matches the published fingerprints (docs/data_fingerprints.json) although its bytes differ")
    args = ap.parse_args()
    import torch  # noqa: PLC0415 - heavy imports only when running the model
    from chronos import Chronos3Pipeline  # noqa: PLC0415

    t0 = time.time()
    if sha256_file(args.dataset) != DATASET_V4_SHA256:
        if not args.accept_rebuilt:
            raise SystemExit("dataset is not the pinned dataset-v4 file (for a locally rebuilt copy, add --accept-rebuilt)")
        from intraday_vol.data.fingerprint import check_combined_dataset
        ok, msg = check_combined_dataset(args.dataset)
        if not ok:
            raise SystemExit(f"rebuilt dataset does not match the published dataset-v4: {msg}")
    H = args.horizon
    k, n = map(int, args.shard.split("/"))
    covs = six_covariates(H)
    df = read_parquet_robust(args.dataset, columns=["timestamp", "asset", f"rv_{H}m", f"target_h{H}", f"target_valid_h{H}", *covs])
    last = int(args.month[-2:]) if args.month else 6
    df = df[df["timestamp"].dt.month <= last]  # nothing after the evaluated month is read
    # context series: every non-overlapping window of the session, including the 16:00 close
    df = df[series_grid_mask(df["timestamp"], H)].dropna(subset=[f"rv_{H}m"]).sort_values(["asset", "timestamp"])
    assert df["timestamp"].max().month <= last
    series = build_series(df, H, covs)
    # forecast times: up to 16:00 - H, with a valid target
    origin = clock_grid_mask(df["timestamp"], H) & df[f"target_valid_h{H}"].to_numpy() & df[f"target_h{H}"].notna().to_numpy()
    evald = df[origin]
    evald = evald[evald["timestamp"].dt.month.between(3, 6)] if not args.month else evald[evald["timestamp"].dt.month == last]
    sessions = sorted(evald["timestamp"].dt.normalize().unique())
    mine = set(sessions[k::n])
    stamps = sorted(t for t in evald["timestamp"].unique() if pd.Timestamp(t).normalize() in mine)
    mdir, want = args.model.split(":")
    if sha256_file(Path(mdir) / "model.safetensors") != want:
        raise SystemExit("weights checksum mismatch")
    pipe = Chronos3Pipeline.from_pretrained(mdir, device_map="cuda",
                                            torch_dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32)
    levels = [round(0.01 * i, 2) for i in range(1, 100)] if args.mean else [0.5]
    rows = []
    with torch.inference_mode():
        for t in stamps:
            items, meta = items_at(t, series, H, covs, args.context, args.min_context)
            if not items:
                continue
            q, _ = pipe.predict_quantiles(items, prediction_length=1, quantile_levels=levels, batch_size=4096,
                                          cross_learning=args.mode == "pooled")
            for m, qq in zip(meta, q):
                assert m["context_end"] == t
                rows.append({"timestamp": pd.Timestamp(t), "asset": m["asset"], "H": H, "context_len": m["context_len"],
                             "chronos": round(float(qq[0, 0, levels.index(0.5)]), 5),
                             **({"chronos_mean": round(float(qq[0, 0, :].float().mean()), 5)} if args.mean else {})})
    out = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"h{H}_{args.mode}_{args.dtype}_ctx{args.context}{'_' + args.month if args.month else ''}_shard{k}of{n}"
    out.to_csv(args.out / f"grid_{tag}.csv.gz", index=False)
    (args.out / f"grid_{tag}.json").write_text(json.dumps({
        "H": H, "context": args.context, "min_context": args.min_context, "covariates": covs,
        "mode": args.mode, "dtype": args.dtype, "shard": args.shard, "month": args.month or "2021-03..2021-06", "timestamps": len(stamps),
        "forecasts": len(out), "elapsed_s": round(time.time() - t0, 1), "lockbox_touched": last >= 7}, indent=1))
    print(f"H={H} shard {args.shard}: {len(out)} forecasts, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
