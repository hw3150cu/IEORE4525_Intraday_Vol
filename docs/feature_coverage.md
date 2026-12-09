# Assignment requirements → implementation (feature coverage)

How each item of the assignment handout (§2–§7) maps to code, and which optional ("Type 3") features we added and why. Moved here from the top-level README; feature definitions are in [`features.md`](features.md) and [`feature_appendix.md`](feature_appendix.md).

Features are bifurcated into three types: **1) explicitly requested** (verbatim PDF §4 bullets),
**2) indirectly implied** (required by PDF §2/§5/§6/§7 but not listed as features), and
**3) optional** (consistent with the spirit; add only with justification). The PDF does not
prohibit additional features — §4.3 says predictors "*include*…", §4.4 asks for "*flexible*"
time-of-day variables, and window sizes are explicitly experimental. The one absolute rule is
no future information.

Status legend: ✅ implemented and reviewed · ⚠️ covered with caveats · ❌ gap

### Type 1 — Explicitly requested

**4.1 Price and volatility**

| PDF bullet | Implementation | Status | Notes |
|---|---|---|---|
| log returns 1/5/15/30 min | `ret_1m/5m/15m/30m` | ✅ | within-session, minute-exact |
| realized volatility over same windows | `rv_5m/15m/30m` | ✅⚠️ | `rv_1m` degenerates to `\|ret_1m\|` — trivially derivable |
| rolling high–low ranges | `range_5m/15m/30m` | ✅ | normalized by close |
| distance from recent highs/lows | `dist_from_high/low_5m/15m/30m` | ✅ | |
| short/long volatility ratios | `vol_ratio_5_15`, `vol_ratio_5_30` | ✅⚠️ | `15/30` variant absent; sweepable in tuning |

**4.2 Trading activity**

| PDF bullet | Implementation | Status | Notes |
|---|---|---|---|
| trade volume, dollar value, ticks | rolling versions | ⚠️ | raw levels in panel, not duplicated as feature columns — assembly-time decision |
| rolling totals and moving averages | `{volume,value,ticks}_{sum,mean}_{5,15,30}m` | ✅ | 18 columns |
| volume acceleration | `volume_accel_{5,15,30}m` | ✅ | short/long mean ratio − 1 |
| volume vs typical same-time-of-day | `volume_tod_ratio` | ✅ | expanding prior-days-only mean, no lookahead |

**4.3 Quote and liquidity**

| PDF bullet | Implementation | Status | Notes |
|---|---|---|---|
| relative spread `(A−B)/M` | `spread` | ✅ | |
| changes in spread | `spread_chg_1m/5m` | ✅ | |
| rolling spread statistics | `spread_mean/std_{5,15,30}m` | ✅ | |
| midpoint returns | `mid_ret_1m/5m/15m` | ✅ | |
| bid-vs-ask activity imbalances | `qa_volume_imbalance`, `qa_ticks_imbalance`, rolling means | ✅ | NaN when both sides zero |

**4.4 Calendar and cross-asset**

| PDF bullet | Implementation | Status | Notes |
|---|---|---|---|
| minutes since open | `minutes_since_open` | ✅ | 09:30→0, 16:00→390 |
| day-of-week | `day_of_week` | ✅ | |
| flexible time-of-day | `tod_sin`, `tod_cos` | ✅ | one harmonic of 390-min session |
| cross-asset mean return excl. self | `xasset_ret_mean` | ✅ | exact-time, self-excluded |
| cross-asset mean RV excl. self | `xasset_rv_mean` | ✅ | backward 15-min default |

**Type 1 verdict: all bullets covered.**

### Type 2 — Indirectly implied

| Requirement | Source | Implementation | Status |
|---|---|---|---|
| forward RV targets `y=log(RV+ε)`, H=5/15/30 | §2 | `intraday_vol/targets/forward_rv.py` | ✅ |
| target validity flags (windows crossing close/gaps) | §3.7, issues #2/#3 | `target_valid_h*` | ✅ |
| historical-volatility baseline predictor | §5.1 | `evaluation.historical_vol_baseline` | ✅ |
| walk-forward folds + embargo + leave-one-asset-out | §6 | `intraday_vol/validation/walk_forward.py` | ✅ |
| metrics: MAE/RMSE/R²/QLIKE/rank corr, PR-AUC/recall/calibration | §7 | `intraday_vol/evaluation/metrics.py` | ✅ |
| high-volatility decile labels | §2 secondary | `modeling_support.decile_threshold` / `high_vol_labels` | ✅ |
| asset identifier encoding (16 dummy columns) | §5 pipeline 3 | `modeling_support.encode_asset_ids` | ✅ |
| asset-specific normalized features | §5 pipeline 3 | `intraday_vol.modeling.normalization.fit_asset_normalizer` (`PerAssetNormalizer`; legacy `AssetNormalizer` delegates to it) | ✅ |
| time-of-day / vol-regime reporting buckets | §7 | `modeling_support.time_of_day_bucket` / `vol_regime_labels` | ✅ |

**Type 2 verdict: fully covered.**

### Type 3 — Optional candidates (add only with justification)

Evidence base: the `papers/README.md` index lists 20 verified high-citation intraday-volatility papers using minute-bar/OHLC/tick data, indexed in `papers/README.md` with per-paper feature implications and replication feasibility. Core anchors: Andersen–Bollerslev 1997/1998 (diurnal periodicity, Fourier flexible form), Engle–Sokalska 2012 (multiplicative decomposition, pooled > per-asset), Corsi 2009 (HAR cascade), Barndorff-Nielsen & Shephard 2004 / Andersen–Bollerslev–Diebold 2007 (bipower variation & HAR-RV-CJ jump separation), Barndorff-Nielsen–Kinnebrock–Shephard 2010 / Patton–Sheppard 2015 (realized semivariances & signed jump asymmetry), Bollerslev–Patton–Quaedvlieg 2016 (HARQ realized quarticity), Zhang–Mykland–Aït-Sahalia 2005 (microstructure noise separation), Dumitru–Hizmeri–Izzeldin 2025 (periodicity filtering cuts forecast losses ~7%), Zhang et al. 2024 (ML + intraday commonality — closest analog to this project), Jones–Kaul–Lipson 1994 (transaction frequency drives volatility, not trade size).

| Candidate | Status | Evidence / caution |
|---|---|---|
| periodicity-normalized RV (`rv_tod_ratio_{w}m`) | ✅ implemented, reviewed — PR #11 | strongest evidence: Engle–Sokalska decomposition + Dumitru 2025 ~7% loss reduction + Yan's persistence-of-clustering finding |
| extra time-of-day harmonics (`tod_sin2/cos2/sin3/cos3`) | ✅ implemented, reviewed — PR #11 | Andersen–Bollerslev Fourier flexible form |
| same-time-yesterday RV (`rv{w}m_lag1d`) | ✅ implemented, reviewed — PR #11 | Zhang 2024 past-intraday-RV predictors; HAR cascade logic |
| RV horizon cascade (`rv_60m`, `rv_day_so_far`) | ✅ implemented, reviewed — PR #11 | HAR multi-scale structure |
| `vol_ratio_15_30` | ✅ implemented, reviewed — PR #11 | completes ratio set |
| realized skewness / kurtosis windows (`rskew_{15,30}m`, `rkurt_{15,30}m`) | ✅ implemented — PR #15 | thin direct evidence; included as cheap candidates, validation decides. `vol_of_vol` remains cut |
| spread z-score vs own session history (`spread_zscore_{15,30}m`) | ✅ implemented — PR #15 | plausible but no direct high-citation backing at minute scale |
| 1-min return autocorrelation (`ret1m_autocorr_{15,30}m`) | ✅ implemented — PR #15 | microstructure proxy; indirect evidence only |
| average trade size (`avg_trade_size_mean_{5,15,30}m`) | ✅ implemented — PR #15 | ⚠️ JKL-1994 rejects it; contested at intraday frequency; mechanically redundant given volume+ticks — validation arbitrates |
| cross-asset dispersion (`xasset_ret_dispersion` + `xasset_logrv_dispersion`) | ✅ implemented, reviewed — PR #11 | same-minute return dispersion (co-movement breakdown) + level-free log-RV dispersion |
| overnight/prior-close gap return (`overnight_gap_ret`) | ✅ implemented — PR #15 | causal: prior close and today's open are both known at session start; session-constant |
| close-weighted cross-asset RV (`xasset_rv_mean_x_session`) | ✅ implemented — PR #13 | Zhang 2024 commonality-peaks-at-close; interaction with session progress for linear models |
| jump, semivariance & quarticity decomposition (`log_rs_pos/neg_*`, `signed_sv_ratio_*`, `log_bv_*`, `log_jump_ratio_*`, `log_rq_*`) | ✅ implemented, reviewed — PR #33 | BNS 2004/2010, ABD 2007, Patton–Sheppard 2015, BPQ 2016; `log_rs_neg` > `log_rs_pos` confirmed on Jan–Feb 2021 (`docs/features.md`) |
| quote-midpoint RV & microstructure-noise contrast (`log_mid_rv_*`, `log_noise_ratio_*`, plus optional `panels-v1` quote-intensity helper) | ✅ implemented, reviewed — PR #33 | ZMA 2005, Hansen–Lunde 2006, Bandi–Russell 2008; `log_mid_rv_30m` hits highest per-asset median IC (+0.731) and improves H=5/15/30 Ridge |
| multi-day HAR memory (`log_rv_prev_day`, `log_rv_5d_mean`, `log_rv_20d_mean`, `log_rv_day_vs_5d`) | ✅ implemented, reviewed — PR #33 | Corsi 2009 + Engle–Sokalska 2012; strictly prior sessions with majority `3/5` & `10/20` warmups (zero intraday open NaNs once warmed up); boosts `open_60m` Ridge R² by +0.005–0.021 |
| opening-interaction terms | ❌ modeling-time decision | interaction terms are design-matrix assembly choices, not module features |
| microprice / depth-weighted spread | ❌ impossible | requires depth-at-touch, not in our data |
| ~~signed order-flow imbalance~~ | ❌ impossible | **not computable** from minute OHLCV bars (no trade direction) |
