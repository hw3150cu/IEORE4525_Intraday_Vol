# Zero-shot Chronos-3 small: the fourth component of our final Blend-4

Our final ensemble is **Blend-4**: Lasso, XGBoost Wave 3 and XGBoost Wave 4 at 31.67% each, plus zero-shot
`amazon/chronos-3-small` at 5% (that is, 95% Equal-Weight Blend-3 + 5% Chronos-3).
Chronos was added after the official single July pass, so Section 8's official lockbox results stay those
of the pre-registered Blend-3; the primary test of the Chronos blend is on March–June 2021, and its July
scores are post-hoc. Chronos is not trained on our data at all (zero-shot), so nothing in it was fitted to
the months it is scored on.

## Result

Rule: **95% Blend-3 (31.67% each to Lasso, Wave 3, Wave 4) + 5% Chronos**, scored with Equal-17 OOS $R^2$
against the historical-volatility baseline on exactly the rows Chronos forecast. Only the 5% weight was set before any Chronos result (in the first version of PR #96). The six features, pooled batching, the clock grid and the 385-point context were chosen while screening variants on March–June, so the March–June gains are screened in-sample rather than a clean holdout, and the July rows are post-hoc.

| H | Period | Rows | Chronos alone | Blend-3 | **Gain of the 5% blend** | 95% interval | RMSE Blend-3 → 5% blend |
|---|---|---|---|---|---|---|---|
| 5 | Mar–Jun | 109,648 | 0.428 | 0.451 | **+6.0 bps** | +4.3 to +8.1 | 0.8286 → 0.8293 |
| 15 | Mar–Jun | 35,579 | 0.399 | 0.417 | **+22.7 bps** | +18.9 to +27.3 | 0.3830 → 0.3825 |
| 30 | Mar–Jun | 17,064 | 0.450 | 0.473 | **+29.4 bps** | +23.8 to +35.8 | 0.2498 → 0.2492 |
| 5 | July (post-hoc) | 20,405 | 0.412 | 0.417 | **+21.9 bps** | +2.5 to +46.1 | 0.8325 → 0.8329 |
| 15 | July (post-hoc) | 6,625 | 0.383 | 0.419 | **+11.8 bps** | +2.7 to +23.2 | 0.4052 → 0.4050 |
| 30 | July (post-hoc) | 3,180 | 0.456 | 0.490 | **+18.6 bps** | +8.0 to +30.7 | 0.2708 → 0.2704 |

- **Small but consistent.** Every interval is above zero, and March–June is positive in every month
  (H = 5: +12.5 / +6.4 / +3.3 / +3.1; H = 15: +35.4 / +23.3 / +22.6 / +11.4; H = 30: +42.2 / +28.9 / +28.6 /
  +19.5 bps). For scale, the Wave 3 → Wave 4 tuning refinement added +20 / +40 / +4 bps.
- **Modest diversification.** Chronos alone is close to our models but not better, and its errors are highly
  correlated with Blend-3's (0.93–0.97).
- **RMSE barely moves.** Pooled RMSE changes by −0.24% / −0.13% / +0.08% at H = 30 / 15 / 5 in March–June
  and by −0.15% / −0.05% / +0.05% in July. At H = 5 Chronos improves 15 of 17 assets, but pooled RMSE is
  dominated by the two illiquid names (TGP, USX).
- **July is post-hoc:** the same rule on the frozen July forecasts (`linear-v1`, `models-final`), run after
  the official single July pass, so it does not replace the official July results.

The interval resamples whole trading days with replacement (1,000 draws) after all forecasts are made; it
changes no forecast and keeps the dependence between rows of the same day.
`report/figures/eval_chronos_blend_gain.png` shows the gains by horizon and by month.

## Design (`run_grid.py`; settings screened on March–June, see above)

- **Model:** `amazon/chronos-3-small` (156M parameters), `chronos-forecasting` 3.0.0, bfloat16 on a GB10 GPU.
  The median is the point forecast (a check before the close fix found the mean of the 1%–99% quantiles
  gave the same blend gain).
- **Full clock grid:** a forecast every H minutes from 09:30 + H to 16:00 − H, for every asset and session
  of March–June. Target windows of one asset never overlap.
- **Series and context:** each asset's log trailing RV at every clock-grid point of the session including
  the 16:00 close; the context ends at the forecast time (that window is known then) and holds up to 385
  points (five sessions at H = 5, about 15 at H = 15, about 30 at H = 30).
- **Covariates (six):** `minutes_since_open` (also given for t + H, known in advance), `xasset_logrv_mean`,
  `log_rv_tod_ratio_{H}m`, `log_volume_tod_ratio`, `log_spread_mean_{H}m`, `log_jump_ratio_{15,30}m`.
- **Pooled, no asset ID:** one call per timestamp holding all assets available then, with
  `cross_learning=True`, so series share information only with series that end at the same minute.

## What we checked along the way

- **Pretraining overlap (caveat).** Chronos-3 was released in 2026 and pretrained on large public time-series
  collections that may include 2021 market data. Zero-shot rules out training on our data, not that the model
  saw similar or even the same series from these months, which would flatter both periods.
- **Coverage.** 28–30 grid rows per horizon have no Chronos forecast (30 / 30 / 28 at H = 5 / 15 / 30): COIN on
  its first one to three sessions after the 14 April listing, before it has the 32-point minimum context. Both
  blends are scored without them; every other official grid row is covered, in both periods.

- **Two bugs in earlier versions, both fixed before the numbers above:**
  1. *Leak (first version of this PR).* Chronos-3's `predict` defaults to `cross_learning=True`, and batches
     held consecutive forecast times of the same asset, so earlier forecasts could see later data. The context
     also ended one step before the forecast time.
  2. *Missing close.* The context series was built from forecast-eligible rows only, so it lost every 16:00
     bar: the step after the last slot of each day was always the next morning's open, and Chronos
     over-forecast that slot by about 0.9 in log RV (H = 30). The close is now in the context series (it is
     never a forecast time), and a test checks it.
- **No look-ahead:** each forecast's context ends at the forecast time; a 15:30 forecast sees earlier days'
  16:00 bars but nothing after 15:30 of its own day. Chronos forecasts every official grid row except the COIN rows above, and a re-run
  on another machine reproduced the forecasts exactly.
- **Features matter, more features do not.** On a 64-per-asset-month sample, six features lifted Chronos
  from far weaker to near our models at H = 5; 17–18 features changed the 5% gain by under 1 bp.
- **Other models, tried only univariate on small samples:** Chronos-Bolt small (zero-shot, and with a head
  fine-tuned on one asset), TimesFM 2.0, and Chronos-3 large at H = 30. None showed a reliable gain, so none
  was carried forward. Chronos-3 itself cannot yet be fine-tuned.

## Reproduce

```bash
# forecasts (GPU), one horizon at a time; --shard k/n splits the sessions across machines
python experiments/chronos/run_grid.py --horizon 15 --context 385 \
    --dataset /path/to/feature_dataset_all.parquet \
    --model /path/to/chronos-3-small:db823149c223b1c164acac77a93ad1878589a5ba95d89d74ca56c6f2e97dd6d4 \
    --shard 0/3 --out build/chronos_grid
# score against the published linear-v0 / models-v1 / models-v2 March–June forecasts
python experiments/chronos/score_grid.py --forecasts build/linear-v0 build/models-v1 build/models-v2
```

## Files

- `run_grid.py`: the full-grid pooled runner (pinned dataset and weights); `--month 2021-07` runs July.
- `score_grid.py`: merges Chronos with the published forecasts, scores the 5% rule and draws the figure.
- `results/grid_h{5,15,30}_chronos.csv.gz`: every Chronos forecast (timestamp, asset, context length,
  median), and `grid_h{5,15,30}_chronos_2021-07.csv.gz` for July; `results/grid_runs.json`: how each
  horizon was run; `results/grid_summary.json` and `results/july_posthoc_summary.json`: the tables above.
