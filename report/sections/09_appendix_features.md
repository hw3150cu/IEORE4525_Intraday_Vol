## Appendix A. Feature Architecture, Exact Formulas & Worked Visual Example

<!-- Owner: Hao -->
<!-- Cross-references: Section 3, docs/features.md, docs/feature_appendix.md, papers/README.md -->

This appendix provides a self-contained visual and mathematical reference for the **123 engineered candidate features** (`CANDIDATE_FEATURE_COLUMNS`, decomposing into the **109-column full-rank linear basis** `LINEAR_BASIS_FEATURE_COLUMNS` plus **14 exact algebraic difference columns** marked `†`) and the **50 retained raw equivalents** that form the **173-column causal tree pool** (`ALL_173_FEATURE_COLUMNS`) in frozen release **`dataset-v4`**. Every numerical statistic and visual example below uses **January–February 2021** data strictly (zero March–July rows read).

---

### A.1 High-Level Map of Major Feature Groups

**Table A.1** partitions all **123 candidate features** into **12 disjoint economic groups** (summing to `123 = 109 OLS + 14† diffs`; **Figure A.1** visualizes both group composition and strictly train-only Jan–Feb signal strength).

| Economic Group | Cols (OLS + `†`) | Layer | Representative Features | Core Mathematical Idea | Top Feature & Jan–Feb Median $\|{\rm IC}\|$ ($H=15$) |
|---|---:|---|---|---|---|
| 1. Quote-Midpoint RV & Noise Ratio | 6 (`3 + 3†`) | Vol Decomp (PR #33) | `log_mid_rv_{5,15,30}m`, `log_noise_ratio_{5,15,30}m`† | Trade RV vs. midpoint RV separates bid–ask bounce | `log_mid_rv_30m` (**0.731**) |
| 2. Log Realized Vol & Diurnal Ratios | 14 (`11 + 3†`) | Log/Scale (PR #30) | `log_rv_{5,15,30,60}m`, `log_rv_day_rate`, `log_rv_tod_ratio_*`, `log_vol_ratio_*`† | Log-scale vol cascade, clock-adjusted session rate & diurnal ratios | `log_rv_30m` (**0.729**) |
| 3. Jump, Semivariance & Quarticity | 12 (`12 + 0`) | Vol Decomp (PR #33) | `log_rs_{pos,neg}_{15,30}m`, `signed_sv_ratio_*`, `log_bv_*`, `log_jump_ratio_*`, `log_rq_*` | Upside/downside split, diffusive BV vs. jumps, L4 tail level | `log_bv_30m` (**0.717**) |
| 4. Log Price Range & Range/RV | 6 (`3 + 3†`) | Log/Scale (PR #30) | `log_range_{5,15,30}m`, `log_range_to_rv_{5,15,30}m`† | High–low range volatility & range-to-RV jump/bounce contrast | `log_range_15m` (**0.674**) |
| 5. Cross-Asset & Market Factor | 6 (`5 + 1†`) | Raw + PR #30 | `xasset_logrv_mean`, `xasset_{ret,logrv}_dispersion`, `log_rv_rel_market_15m`†, `xasset_logrv_mean_x_session` | Self-excluded market volatility factor, dispersion & close commonality | `xasset_logrv_mean` (**0.658**) |
| 6. Log Trading Activity | 13 (`13 + 0`) | Log/Scale (PR #30) | `log1p_{ticks,volume,value}_sum_{5,15,30}m`, `log_volume_tod_ratio`, `log1p_avg_trade_size_mean_*` | Log-compressed transaction frequency, share/dollar flow & diurnal activity | `log1p_ticks_sum_30m` (**0.620**) |
| 7. Log Spread & Realized Amihud | 10 (`7 + 3†`) | Log/Scale (PR #30) | `log_spread`, `log_spread_{mean,std}_{5,15,30}m`, `log_realized_amihud_{5,15,30}m`† | Log relative bid–ask spread level/dispersion & RV-per-dollar illiquidity | `log_spread_mean_15m` (**0.571**) |
| 8. Distance from Highs/Lows & Returns | 13 (`13 + 0`) | Retained Raw | `dist_from_{high,low}_{5,15,30}m`, `ret_{1,5,15,30}m`, `mid_ret_{1,5,15}m` | Price position inside recent range & signed trade/mid returns | `dist_from_high_30m` (**0.468**) |
| 9. Downside Leverage & $\|{\rm Returns}\|$ | 8 (`8 + 0`) | Log/Scale (PR #30) | `log_abs_ret_{1,5,15,30}m`, `log_abs_overnight_gap`, `neg_ret_{5,15,30}m` | Unsigned shock magnitude & asymmetric negative-return leverage | `log_abs_ret_15m` (**0.396**) |
| 10. Calendar & Diurnal Harmonics | 8 (`8 + 0`) | Retained Raw | `minutes_since_open`, `day_of_week`, `tod_{sin,cos}{,2,3}` | Flexible Fourier U-shape diurnal seasonality across 390-min session | `minutes_since_open` (**0.380**) |
| 11. Multi-Day HAR Memory | 4 (`3 + 1†`) | Vol Decomp (PR #33) | `log_rv_prev_day`, `log_rv_5d_mean`, `log_rv_20d_mean`, `log_rv_day_vs_5d`† | Strictly prior completed-session HAR cascade (0 NaN at market open) | `log_rv_prev_day` (**0.265**) |
| 12. Quote Imbalance, Moments & Stale | 23 (`23 + 0`) | Retained Raw | `Trade/Bid-Ask Stale Indicator`, `qa_{volume,ticks}_imbalance*`, `spread_chg_*`, `spread_zscore_*`, `volume_accel_*`, `rskew/rkurt/autocorr_*` | Microstructure staleness controls, quote imbalances & higher-moment diagnostics | `Bid-Ask Stale Indicator` (**0.177**) |

*Note: Adding the 50 unlogged raw `dataset-v3` equivalents (raw `rv_*`, `range_*`, `spread*`, `{volume,value,ticks}_{sum,mean}_*`, `vol_ratio_*`, `rv_tod_ratio_*`, `overnight_gap_ret`, `xasset_rv_mean*`, `xasset_count`) to these 123 columns forms the 173-column causal tree pool (`ALL_173_FEATURE_COLUMNS`).*

![High-level map of the 123 dataset-v4 candidate features partitioned into 12 economic groups (left: column composition across the 109-column OLS linear basis and 14† exact algebraic difference columns; right: strictly train-only Jan–Feb 2021 per-asset median |Spearman IC| at H=15 min).](../figures/feat_appendix_architecture_map.png)

---

### A.2 Exact Mathematical Formula Sheet

Let $r_j = \log(P_j / P_{j-1})$ denote the 1-minute trade log return and $r_j^{\text{mid}} = \log(M_j / M_{j-1})$ the 1-minute quote-midpoint log return on the complete 1-minute regular-session grid (09:30–16:00 ET, gaps poisoned to `NaN` rather than bridged), with smoothing constant $\varepsilon = 10^{-5}$ matching the target scale. All rolling sums run strictly over the causal backward window $j \in \{t - w + 1, \dots, t\}$:

1. **Forward Target & Backward Log-RV (`target_h{H}`, `log_rv_{w}m`):**
   $$\text{RV}_{t,w} = \sqrt{\sum_{j=t-w+1}^{t} r_j^2}, \qquad \texttt{log\_rv\_\{w\}m}_t = \log(\text{RV}_{t,w} + \varepsilon), \qquad y_{t,H} = \log\!\left(\sqrt{\sum_{j=t+1}^{t+H} r_j^2} + \varepsilon\right).$$
2. **Clock-Adjusted Cumulative Session Volatility Rate (`log_rv_day_rate`):**
   Under Brownian scaling, cumulative session variance grows linearly with elapsed session minutes $m_t = \max(\texttt{minutes\_since\_open}_t, 1)$, so removing $\frac{1}{2}\log m_t$ turns a mechanical clock trend into a level volatility rate:
   $$\texttt{log\_rv\_day\_rate}_t = \log(\texttt{rv\_day\_so\_far}_t + \varepsilon) - \tfrac{1}{2}\log m_t.$$
3. **Price Range, Term-Structure & Realized Amihud Contrasts (`†` exact log-span diffs):**
   $$\texttt{log\_range\_to\_rv\_\{w\}m}_t = \log(\texttt{range\_\{w\}m}_t + \varepsilon) - \texttt{log\_rv\_\{w\}m}_t, \qquad \texttt{log\_vol\_ratio\_a\_b}_t = \texttt{log\_rv\_am}_t - \texttt{log\_rv\_bm}_t,$$
   $$\texttt{log\_realized\_amihud\_\{w\}m}_t = \texttt{log\_rv\_\{w\}m}_t - \log(1 + \texttt{value\_sum\_\{w\}m}_t).$$
4. **Realized Semivariances & Signed Jump Asymmetry (`log_rs_pos/neg_{w}m`, `signed_sv_ratio_{w}m`, $w \in \{15, 30\}$):**
   $$\text{RS}^+_{t,w} = \sqrt{\sum_{j} r_j^2\,\mathbf{1}_{r_j > 0}}, \qquad \text{RS}^-_{t,w} = \sqrt{\sum_{j} r_j^2\,\mathbf{1}_{r_j < 0}}, \qquad \texttt{signed\_sv\_ratio\_\{w\}m}_t = \frac{(\text{RS}^+_{t,w})^2 - (\text{RS}^-_{t,w})^2}{\text{RV}_{t,w}^2 + 10^{-12}} \in [-1, +1],$$
   with $\texttt{log\_rs\_pos\_\{w\}m}_t = \log(\text{RS}^+_{t,w} + \varepsilon)$ and $\texttt{log\_rs\_neg\_\{w\}m}_t = \log(\text{RS}^-_{t,w} + \varepsilon)$.
5. **Bipower Variation, Truncated Jump Ratio & Realized Quarticity (`log_bv_{w}m`, `log_jump_ratio_{w}m`, `log_rq_{w}m`):**
   $$\text{BV}_{t,w} = \sqrt{\frac{\pi}{2}\frac{w}{w-1}\sum_{j=t-w+2}^{t} |r_j|\,|r_{j-1}|}, \qquad \texttt{log\_bv\_\{w\}m}_t = \log(\text{BV}_{t,w} + \varepsilon),$$
   $$\texttt{log\_jump\_ratio\_\{w\}m}_t = \max\!\big(\texttt{log\_rv\_\{w\}m}_t - \texttt{log\_bv\_\{w\}m}_t,\; 0\big), \qquad \texttt{log\_rq\_\{w\}m}_t = \log\!\left(\left(\frac{w}{3}\sum_{j} r_j^4\right)^{1/4} + \varepsilon\right).$$
6. **Quote-Midpoint RV & Microstructure Noise Contrast (`log_mid_rv_{w}m`, `log_noise_ratio_{w}m`†):**
   $$\text{MidRV}_{t,w} = \sqrt{\sum_{j=t-w+1}^{t} (r_j^{\text{mid}})^2}, \qquad \texttt{log\_mid\_rv\_\{w\}m}_t = \log(\text{MidRV}_{t,w} + \varepsilon), \qquad \texttt{log\_noise\_ratio\_\{w\}m}_t = \texttt{log\_rv\_\{w\}m}_t - \texttt{log\_mid\_rv\_\{w\}m}_t.$$
7. **Multi-Day HAR Memory (`log_rv_prev_day`, `log_rv_5d_mean`, `log_rv_20d_mean`, `log_rv_day_vs_5d`†):**
   For each completed trading day $d$ with $n_d \ge 30$ observed minute returns, define its 390-minute scaled log-RV $L_d = \log\!\big(\sqrt{\frac{390}{n_d}\sum_{j \in d} r_j^2} + \varepsilon\big)$. Shifting strictly by one session (`.shift(1)`) prevents any intraday lookahead and eliminates opening-hour NaNs once warmed up:
   $$\texttt{log\_rv\_prev\_day}_{d} = L_{d-1}, \qquad \texttt{log\_rv\_5d\_mean}_{d} = \frac{1}{|\mathcal{W}_5|}\sum_{k=1}^{5} L_{d-k}\;(\ge 3\text{ valid}), \qquad \texttt{log\_rv\_20d\_mean}_{d} = \frac{1}{|\mathcal{W}_{20}|}\sum_{k=1}^{20} L_{d-k}\;(\ge 10\text{ valid}),$$
   $$\texttt{log\_rv\_day\_vs\_5d}_{d} = \texttt{log\_rv\_prev\_day}_{d} - \texttt{log\_rv\_5d\_mean}_{d}.$$
8. **Self-Excluded Cross-Asset Factor & Relative Idiosyncratic Volatility (`xasset_logrv_mean`, `log_rv_rel_market_15m`†):**
   $$\texttt{xasset\_logrv\_mean}_{a,t} = \frac{1}{|S_t \setminus \{a\}|}\sum_{b \in S_t \setminus \{a\}} \texttt{log\_rv\_15m}_{b,t}, \qquad \texttt{log\_rv\_rel\_market\_15m}_{a,t} = \texttt{log\_rv\_15m}_{a,t} - \texttt{xasset\_logrv\_mean}_{a,t}.$$

---

### A.3 Worked Single-Minute Calculation Example (`TSLA`, February 23, 2021, `10:15 ET`)

To illustrate how raw 1-minute bars map into `dataset-v4` with zero lookahead, **Figure A.2** and **Table A.2** walk through an actual trading session inside the strictly train-only window: **`TSLA` on Tuesday, February 23, 2021** (391 complete regular-session minutes, all multi-day HAR windows fully warmed up), evaluated at minute **$t^* = \text{10:15 ET}$** (`minutes_since_open = 45`).

- **Inputs used at $t^* = \text{10:15 ET}$:** strictly the 30 causal trade and midpoint 1-minute returns in `[09:46, 10:15]` ET (and 15 returns in `[10:01, 10:15]` ET), plus completed prior-day sessions through February 22, 2021.
- **Strictly excluded future window:** the 15-minute forward target uses `(10:15, 10:30]` ET (`rv_h15 = 0.017568`, `target_h15 = -4.0411`), lying strictly to the right of the dashed vertical boundary in **Figure A.2A**.

**Table A.2.** Exact numerical verification at `TSLA`, `2021-02-23 10:15:00 ET` (`minutes_since_open = 45`), recomputed directly from the 30 causal 1-minute returns and matched against frozen `dataset-v4` (`TSLA.parquet`).

| Feature | Exact Calculation at $t^* = \text{10:15 ET}$ | Computed Value | Stored `dataset-v4` | Economic Interpretation |
|---|---|---:|---:|---|
| `rv_15m` / `log_rv_15m` | $\sqrt{\sum_{j=t^*-14}^{t^*} r_j^2} = 0.022359 \;\Rightarrow\; \log(0.022359 + 10^{-5})$ | **−3.800067** | **−3.800067** | Elevated 15-min morning volatility |
| `rv_30m` / `log_rv_30m` | $\sqrt{\sum_{j=t^*-29}^{t^*} r_j^2} = 0.036117 \;\Rightarrow\; \log(0.036117 + 10^{-5})$ | **−3.320709** | **−3.320709** | Wider 30-min window captures the 09:46–10:00 selloff/rebound |
| `log_rs_pos_30m` | $\log(\text{RS}^+_{30m} + 10^{-5}) = \log(0.028833 + 10^{-5})$ | **−3.545883** | **−3.545882** | Upside rebound variance component |
| `log_rs_neg_30m` | $\log(\text{RS}^-_{30m} + 10^{-5}) = \log(0.021751 + 10^{-5})$ | **−3.827639** | **−3.827639** | Downside selloff variance component |
| `signed_sv_ratio_30m` | $(0.028833^2 - 0.021751^2) / 0.036117^2$ | **+0.274634** | **+0.274634** | Positive net bounce dominance over `[09:46, 10:15]` |
| `log_bv_30m` | $\log\!\big(\sqrt{\frac{\pi}{2}\frac{30}{29}\sum \lvert r_j\rvert\,\lvert r_{j-1}\rvert} + 10^{-5}\big)$ | **−3.252171** | **−3.252171** | Smooth diffusive vol ($\text{BV} \ge \text{RV}$ here) |
| `log_jump_ratio_30m` | $\max(-3.320709 - (-3.252171),\; 0)$ | **0.000000** | **0.000000** | No isolated single-minute jump excess at $t^*$ |
| `log_rq_30m` | $\log\!\big((\frac{30}{3}\sum r_j^4)^{1/4} + 10^{-5}\big)$ | **−3.383349** | **−3.383349** | L4 tail-weighted volatility level |
| `log_mid_rv_30m` | $\log\!\big(\sqrt{\sum (r_j^{\text{mid}})^2} + 10^{-5}\big)$ | **−3.323132** | **−3.323132** | Quote-midpoint RV confirms genuine move (not bounce) |
| `log_noise_ratio_30m`† | $-3.320709 - (-3.323132)$ | **+0.002423** | **+0.002423** | Negligible bid–ask bounce on liquid `TSLA` (+24 bps) |
| `log_rv_day_rate` | $\log(\texttt{rv\_day\_so\_far} + 10^{-5}) - \tfrac{1}{2}\log(45)$ | **−4.950768** | **−4.950768** | Per-minute volatility rate since 09:30 open |
| `log_rv_prev_day` / `5d` / `day_vs_5d`† | Prior completed sessions through Feb 22: $-3.482628 - (-3.807738)$ | **+0.325110** | **+0.325110** | Prior day was already elevated (+32.5% log-vol vs. 5-day avg) |
| `log_rv_rel_market_15m`† | $\texttt{log\_rv\_15m} - \texttt{xasset\_logrv\_mean} = -3.800067 - (-4.631586)$ | **+0.831519** | **+0.831519** | `TSLA` trading at $e^{0.83} \approx 2.3\times$ the cross-asset vol average |

![Worked visual walkthrough on TSLA, February 23, 2021 (strictly inside Jan–Feb 2021). Panel A: 1-minute returns with causal 30-minute backward window 09:46–10:15 ET vs. strictly future H=15 target 10:15–10:30 ET. Panel B: Trade RV, midpoint RV, continuous bipower variation, and zero-NaN multi-day HAR memory bridging the 30-minute open warmup. Panel C: Upside vs. downside realized semivariance tracking future target_h15. Panel D: Log-scale Gaussianization on Jan–Feb TSLA rv_30m (skew 2.23 → 0.46, excess kurtosis 7.9 → −0.11) with the concrete t*=10:15 ET calculation snapshot.](../figures/feat_appendix_worked_example.png)
