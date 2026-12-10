<div class="title-page">

# Forecasting Intraday Volatility

<p class="subtitle">Result Report: Simplified Version</p>

<p class="meta">Team "ML Research": Matthew, Hao, Cheryl, Myron, Adam<br/>
Professor Daniel Bienstock · IEOR 4525 · Fall 2026</p>

<p class="note">This is a shorter version of our full report (<code>report/IEOR4525_Final_Report.pdf</code>), with the same
section structure. Every number is taken from the full report or from the result files committed in the
repository; nothing was re-run for this version. Tables and figures are numbered by section (Table 5.2 is the
second table of Section 5).</p>

</div>

<div class="pb"></div>

## 1. Introduction

### 1.1 Objective and forecasting tasks

We forecast how volatile a stock will be over the next 5, 15 and 30 minutes, from one-minute trade and quote data
for 17 U.S. stocks (January–July 2021, regular hours 09:30–16:00 ET).

- **Main task (regression).** For each stock and minute t, forecast y = log(RV<sub>t,H</sub> + 0.00001), where
  RV<sub>t,H</sub> is the realized volatility (square root of the sum of squared one-minute log returns) over the next
  H ∈ {5, 15, 30} minutes.
- **Secondary task (classification).** Flag the minutes whose future volatility will be in the top 10% for that stock.
- **Rules we kept throughout.** No information from the future in any feature or preprocessing step; models chosen
  on March–June 2021 with a monthly walk-forward split; July 2021 scored once, after every choice was frozen.

### 1.2 Summary of key findings

**Table 1.1. July 2021 results, official single pass** (out-of-sample R² against the historical-volatility
benchmark, each of the 17 stocks weighted equally; Section 8).

| Model | H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|
| Historical-volatility benchmark | 0.000 | 0.000 | 0.000 |
| Lasso (linear) | 0.420 | 0.400 | 0.400 |
| Tuned XGBoost, Wave 3 | 0.423 | 0.411 | 0.417 |
| Tuned XGBoost, Wave 4 | 0.425 | 0.410 | 0.417 |
| **Blend-3** (Lasso + Wave 3 + Wave 4, equal weights) | **0.426** | **0.413** | **0.420** |

**Final model: Blend-4** = Blend-3 plus 5% of a zero-shot Chronos-3 forecast (31.67% each to Lasso, Wave 3 and
Wave 4; 5% to Chronos-3). Chronos-3 forecasts once every H minutes per stock, so Blend-4 exists only on those rows.
Table 1.2 therefore re-scores every model on exactly those rows, which makes Blend-4 comparable with all of them.

**Table 1.2. All models on the rows Chronos-3 forecasts** (equal-weight R² against the benchmark; same rows for every
model; Section 8.4).

| Model | Mar–Jun H = 5 | H = 15 | H = 30 | July H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|---:|---:|---:|
| Historical-volatility benchmark | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Lasso | 0.439 | 0.399 | 0.457 | 0.412 | 0.403 | 0.464 |
| Tuned XGBoost, Wave 3 | 0.448 | 0.411 | 0.464 | 0.413 | 0.419 | 0.490 |
| Tuned XGBoost, Wave 4 | 0.450 | 0.413 | 0.465 | 0.416 | 0.417 | 0.491 |
| Chronos-3 alone (zero-shot) | 0.428 | 0.399 | 0.450 | 0.412 | 0.383 | 0.456 |
| Blend-3 | 0.451 | 0.417 | 0.473 | 0.417 | 0.419 | 0.490 |
| **Blend-4 (final)** | **0.451** | **0.420** | **0.476** | **0.419** | **0.420** | **0.492** |

Rows: 109,648 / 35,579 / 17,064 (March–June) and 20,405 / 6,625 / 3,180 (July). Blend-4 is the best model at every
horizon in both periods. Its July numbers were computed after the official pass, so the official July result
(Table 1.1) remains Blend-3.

**Answers to the six project questions** (details in Section 8.3):

1. **Horizon.** Longer horizons are easier in absolute terms, but our gain over the benchmark is about the same at
   every horizon (R² ≈ 0.41–0.43 in July).
2. **Quote data.** Spreads and quote-midpoint volatility help, modestly; order-flow imbalance does not.
3. **Pooling.** One model trained on all 17 stocks, with stock effects, beats one model per stock, and the gap grows
   with the horizon.
4. **Linear vs trees.** Trees win at short horizons and around the open and close; at 30 minutes they tie with the
   Lasso. Averaging both is better than either.
5. **New stocks.** A pooled model forecasts a stock it has never seen at a cost of only about 0.01 in R².
6. **Practice.** A usable volatility input if features are refreshed every few minutes; the models under-react to
   turbulent days, and the two illiquid stocks need separate treatment.

### 1.3 Report contents

Section 2 cleans the data; Section 3 builds the features; Section 4 sets the validation protocol and the benchmark;
Sections 5 and 6 develop the linear and tree models; Section 7 covers the classification task with AdaBoost;
Section 8 reports the July results, answers the six questions and presents the final Blend-4; Section 9 is the
appendix; Section 10 lists references and AI use.

<div class="pb"></div>

## 2. Data Cleaning Methodology

The raw files are one CSV per stock, each holding three blocks (trades, bids, asks) of one-minute bars. We cleaned
them in seven steps:

1. **Parse the blocks.** Each stock's trade, bid and ask blocks are read separately with their own headers.
2. **Attach the stock name and set the clock.** Timestamps are localized to New York time and each trading day is
   placed on a complete one-minute grid.
3. **Merge on the timestamp.** Trade, bid and ask rows are joined by timestamp, never by row position, and only regular
   hours (09:30–16:00 ET) are kept.
4. **Duplicates and missing values.** The grid has no duplicate minutes. Missing prices are carried forward (never
   interpolated, which would use the future); missing activity is set to zero, so no trading is invented; indicator
   columns mark every carried-forward minute for trades and for quotes.
5. **Check bid ≤ ask.** Violations occur only in a tiny, non-systematic fraction of minutes, so they are kept.
6. **Returns.** One-, 5-, 15- and 30-minute log returns are computed within a session, so no return spans the
   overnight gap.
7. **Targets.** A forward target is marked invalid when its window crosses the close or a gap in the data.

**Table 2.1. The cleaned panel.**

| Item | Value |
|---|---|
| Stocks | ABR, AMZN, ASML, BA, COIN, GS, NET, NFLX, NIO, NKE, NVDA, TGP, TSLA, UAL, UBS, USX, ZNGA |
| Period used | January–July 2021, regular hours |
| Special cases | COIN starts trading on 14 April 2021; TGP and USX are illiquid (no price change in 22% and 12% of their 5-minute windows) |
| Final feature panel | 873,103 stock-minutes × 184 columns |

<div class="pb"></div>

## 3. Feature Engineering

### 3.1 Feature taxonomy and literature

Every feature at minute t uses only information up to and including t. Features come in three layers: the
predictors the assignment lists (returns, recent volatility, ranges, activity, spreads, calendar, cross-stock
averages), the infrastructure it implies (targets, validity flags, staleness flags), and literature-based additions
(log transforms, intraday seasonality, jump and up/down decompositions, quote-midpoint volatility, multi-day memory).
Table 3.1 groups them by economic idea.

**Table 3.1. Feature groups.**

| Group | What it measures | Why it should help | Literature |
|---|---|---|---|
| Recent volatility | Log realized volatility over the last 5–60 minutes | Volatility is persistent | Andersen et al. (2003) |
| Session-to-date volatility | Volatility since the open, adjusted for time elapsed | Captures today's level | Andersen & Bollerslev (1997) |
| Multi-day memory | Previous day's and 5- and 20-day average volatility | Slow-moving level | Corsi (2009) |
| Market factor | Average volatility of the other 16 stocks | Volatility moves together | Zhang et al. (2024) |
| Quote-midpoint volatility | Volatility of the bid–ask midpoint | Removes bid–ask bounce | Zhang, Mykland & Aït-Sahalia (2005) |
| Jumps, up/down variance | Smooth vs jump parts; up vs down moves | Jumps and bad news persist differently | Barndorff-Nielsen & Shephard (2004); Patton & Sheppard (2015) |
| Price range | High–low range; position in the recent range | Efficient volatility estimate | Alizadeh, Brandt & Diebold (2002) |
| Trading activity | Trades, volume, dollar volume, trade size | Activity leads volatility | Jones, Kaul & Lipson (1994) |
| Spreads and liquidity | Spread level and variability; price impact per dollar | Illiquidity amplifies moves | Amihud (2002) |
| Returns and shape | Signed and absolute returns, skewness, kurtosis, overnight gap | Large or negative moves raise volatility | Bollerslev et al. (2018) |
| Calendar | Minutes since open, time-of-day waves, weekday | U-shaped intraday pattern | Andersen & Bollerslev (1998a) |
| Imbalance and staleness | Bid vs ask activity; stale-quote flags | Order pressure; data quality | — |

Order-book depth and signed order flow cannot be computed from minute bars with top-of-book quotes and are left out
by design.

### 3.2 The frozen feature dataset

All features are computed once and frozen in one dataset (`dataset-v4`), read by every model through one loader.
Different models use different views of it (Table 3.2).

**Table 3.2. Feature views used by the models.**

| View | Columns | Content | Used by |
|---|---:|---|---|
| Linear basis | 109 | Core features with exact duplicates removed | OLS, Ridge, Lasso (Section 5) |
| Candidate pool | 123 | Linear basis + 14 exact differences | Untuned XGBoost, Waves 1–2 (Section 6) |
| Full tree pool | 173 | Candidate pool + 50 raw (unlogged) levels | Tuned XGBoost, Waves 3–4 (Section 6) |

**Keeping the future out.** Rolling windows never bridge missing minutes; multi-day features use only completed
earlier sessions; every preprocessing statistic (clipping, filling, scaling, per-stock normalization) is fitted on
training rows only. Rebuilding the dataset from data cut off at an earlier date reproduces every earlier value
exactly.

### 3.3 Screening on January–February only

Before any model choice, we screened the features on January–February 2021 alone (no March–July rows read).

**Table 3.3. January → February screening with a simple Ridge model** (R² against the benchmark, February).

| H | Raw features | + log transforms | + decomposition features | Gain at the open from decomposition |
|---:|---:|---:|---:|---:|
| 5 | 0.431 | 0.449 | 0.453 | +0.005 |
| 15 | 0.279 | 0.382 | 0.382 | +0.021 |
| 30 | 0.170 | 0.377 | 0.380 | +0.020 |

- **Log scale matters most.** Putting skewed features on the same log scale as the target gives the biggest jump,
  especially at 15 and 30 minutes.
- **The new decomposition features help most at the open,** when same-day windows are still short and multi-day
  memory fills the gap.
- **Diminishing returns.** The 173 features span only about 31–36 effective dimensions, because they all come from
  the same one-minute tape. Further gains must come from models, not from more hand-made features.

![Feature groups](feat_appendix_architecture_map.png)

<p class="caption">Figure 3.1. The 123 core features by group (left) and each group's strongest link to the 15-minute target on
January–February data (right). Recent and midpoint volatility are the strongest single signals.</p>

<div class="pb"></div>

## 4. Validation Protocol & Historical-Volatility Baseline

### 4.1 Walk-forward validation and the July lockbox

**Table 4.1. Walk-forward design.** Training always ends before validation starts, with a gap of at least H minutes.

| Step | Train on | Score on | Purpose |
|---|---|---|---|
| Fold 1 | January–February | March | Choose features, settings and models |
| Fold 2 | January–March | April | 〃 |
| Fold 3 | January–April | May | 〃 |
| Fold 4 | January–May | June | 〃 |
| Final | January–June | **July, once** | Report the frozen models |

- **No random splits:** they would let a model learn from minutes after the ones it is scored on.
- **Three training pipelines,** as the assignment asks: one model per stock; one pooled model; one pooled model with
  stock effects (each stock's averages removed or its identity given).
- **The July lockbox.** The five frozen models and the blend rule were fixed in writing before July was read and
  scored once on 8 December 2026; a run-once record shows the pass started and completed. Two earlier looks at July
  are disclosed: a linear pass on an earlier feature version (Section 5.3) and the untuned XGBoost pipeline test
  (Section 6.1).

### 4.2 The historical-volatility benchmark

**Forecast.** The realized volatility of the previous H minutes, on the same log scale as the target. It has no
parameters. Every model's out-of-sample R² is measured against it on exactly the same rows:

<p class="formula">R² = 1 − Σ(y − forecast)² / Σ(y − benchmark)²</p>

**Headline metric.** R² is computed for each stock and averaged with weight 1/17 ("equal-weight R²"). Pooling all
rows would let TGP and USX dominate: they make up 74%, 60% and 36% of the benchmark's pooled squared error at
H = 5, 15, 30. We also report pooled R², RMSE, MAE, median QLIKE, rank correlation and the Mincer–Zarnowitz (MZ)
slope (1 = well scaled).

**Table 4.2. Benchmark performance, March–June** (log scale).

| H | Stocks | MAE | RMSE | QLIKE (median) | Rank correlation | MZ slope |
|---:|---|---:|---:|---:|---:|---:|
| 5 | All 17 | 0.617 | 1.128 | 0.286 | 0.600 | 0.40 |
| 5 | Liquid 15 | 0.450 | 0.618 | 0.251 | 0.666 | 0.63 |
| 15 | All 17 | 0.315 | 0.509 | 0.108 | 0.793 | 0.69 |
| 15 | Liquid 15 | 0.269 | 0.345 | 0.095 | 0.827 | 0.81 |
| 30 | All 17 | 0.250 | 0.340 | 0.075 | 0.846 | 0.79 |
| 30 | Liquid 15 | 0.226 | 0.290 | 0.067 | 0.868 | 0.83 |

**What the benchmark gets wrong** (the gaps the models must close):

- **It over-reacts.** The MZ slope is below 1: volatility mean-reverts, so a high recent value overstates the future.
- **Its window is too short.** A 30-minute window rescaled to 5 minutes cuts RMSE by 19% at H = 5.
- **It ignores the time of day** (Figure 4.1) **and the market regime.** It over-predicts after the open and
  under-predicts into the close.
- **Five minutes is mostly noise.** A volatility estimate from five returns has a sampling error of about 0.35 on the
  log scale (0.19 at 15 and 0.13 at 30 minutes), which sets an error floor for every model.

![Benchmark error by time of day](base_error_by_time_of_day.png)

<p class="caption">Figure 4.1. Benchmark error by 30-minute window, liquid stocks. It over-predicts after the open and under-predicts
into the close.</p>

<div class="pb"></div>

## 5. Linear Models: OLS, Ridge & Lasso

### 5.1 Protocol and preprocessing

- **Fixed in advance.** A written protocol fixed the preprocessing, features, penalty grids, metrics and decision
  rules before any model was fitted.
- **Features.** The 109-column linear basis (Table 3.2). The trees' extra columns are near copies (raw levels next to
  their logs, exact differences) that make a linear design singular.
- **Preprocessing, fitted on training rows only.** Clip at the 0.5% and 99.5% quantiles; fill warm-up gaps with the
  stock's training mean plus a missing-value indicator; remove each stock's mean (stock effects); standardize.
- **Choosing the model.** The penalty is chosen by nested walk-forward: for each validation month, every choice is
  re-made using only earlier months. A more complex model replaces a simpler one only if it scores at least 0.002
  higher and wins at least 3 of 4 months.

### 5.2 Performance across horizons

**Table 5.1. Linear models, March–June** (pooled with stock effects; liquid 15 stocks; nested forecasts).

| H | Model | MAE | RMSE | R² | QLIKE (median) | Rank corr. | MZ slope |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | Benchmark | 0.450 | 0.618 | 0 | 0.251 | 0.666 | 0.63 |
| 5 | OLS | 0.337 | 0.462 | 0.441 | 0.152 | 0.784 | 0.99 |
| 5 | **Lasso** | **0.336** | **0.462** | **0.442** | **0.150** | **0.785** | 1.03 |
| 5 | Ridge | 0.338 | 0.465 | 0.433 | 0.151 | 0.781 | 1.06 |
| 15 | Benchmark | 0.269 | 0.345 | 0 | 0.095 | 0.827 | 0.81 |
| 15 | OLS | 0.208 | 0.270 | 0.384 | 0.058 | 0.882 | 1.01 |
| 15 | **Lasso** | 0.209 | 0.271 | 0.383 | 0.058 | 0.882 | 1.03 |
| 15 | Ridge | 0.208 | 0.270 | 0.385 | 0.058 | 0.882 | 1.02 |
| 30 | Benchmark | 0.226 | 0.290 | 0 | 0.067 | 0.868 | 0.83 |
| 30 | OLS | 0.172 | 0.227 | 0.391 | 0.039 | 0.906 | 1.02 |
| 30 | **Lasso** | **0.170** | **0.225** | **0.399** | **0.038** | **0.907** | 1.02 |
| 30 | Ridge | 0.173 | 0.227 | 0.387 | 0.039 | 0.905 | 1.04 |

- **Large gains over the benchmark:** squared error falls by 38–44%, and the MZ slope moves from 0.63–0.83 to about 1.
- **The three estimators are close** (within 0.01 in R²). The Lasso replaced OLS under the rule; Ridge did not
  replace the Lasso.
- **Features matter more than the estimator.** Re-scaling the benchmark alone gives R² ≈ 0.18; adding volatility memory
  gives 0.34; the estimator choice then adds about 0.01.
- **Reliable forecaster, unreliable selector.** Across 200 bootstrap resamples, forecasts barely change (correlation
  ≥ 0.998) but which of two correlated features is kept changes often, so we interpret the model by feature group.

### 5.3 Training pipelines, leave-one-stock-out and classification

**Table 5.2. R² by training pipeline, March–June** (equal-weight, all 17 stocks).

| Pipeline | Model | H = 5 | H = 15 | H = 30 |
|---|---|---:|---:|---:|
| **Pooled with stock effects** | **Lasso (chosen)** | **0.439** | 0.388 | **0.401** |
| Pooled with stock effects | OLS | 0.438 | 0.390 | 0.394 |
| Pooled | OLS | 0.435 | 0.390 | 0.400 |
| Pooled | Lasso | 0.433 | 0.387 | 0.395 |
| One model per stock | Lasso | 0.438 | 0.376 | 0.370 |
| One model per stock | OLS | 0.316 | 0.146 | 0.027 |

Pooling with stock effects is best; per-stock OLS overfits badly (about 120–145 columns on one stock's history).

**Table 5.3. Leave-one-stock-out, chosen Lasso** (R², liquid 15; in brackets the same model trained with the stock).

| Held-out stock receives | H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|
| No information about itself | 0.427 (0.434) | 0.370 (0.380) | 0.379 (0.392) |
| Its own past averages | 0.441 (0.442) | 0.379 (0.383) | 0.394 (0.399) |

All 17 held-out stocks beat the benchmark in both versions; the transfer cost is 0.007–0.013 in R² without any
information and 0.002–0.005 with the stock's own past averages.

**Table 5.4. Top-10% classification from the Lasso, March–June** (all 17 stocks; the forecast is turned into a
probability using the model's error, flagged at p ≥ 0.5).

| H | Base rate | PR-AUC: benchmark / Lasso | Lasso recall / precision at p ≥ 0.5 (flag rate) |
|---:|---:|---:|---|
| 5 | 0.062 | 0.399 / **0.508** | 0.20 / 0.75 (1.7%) |
| 15 | 0.048 | 0.539 / **0.642** | 0.40 / 0.78 (2.4%) |
| 30 | 0.038 | 0.581 / **0.698** | 0.50 / 0.79 (2.4%) |

**Earlier July pass.** The first linear model (earlier feature version) was scored on July once before the other
models froze: Lasso R² = 0.435 / 0.404 / 0.410 on the liquid 15, within about 0.02 of its validation score.

### 5.4 Validation, feature importance and signal decay

**Is the design fit for a linear model?** Yes, with care: the 109 features are linearly independent but highly
correlated (variance inflation up to about 1,500), so single coefficients are not interpreted; residuals are
centred and calibrated by decile within 0.03–0.06. One systematic bias: the model over-predicts calm days (−0.016 to
−0.024) and under-predicts turbulent days (+0.04 to +0.06).

**Table 5.5. Feature-group importance** (increase in March–June error, %, when the group is removed and the Lasso
refitted; groups with no significant effect at any horizon are combined).

| Feature group | H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|
| Session-to-date volatility | 0.68 | 1.85 | 3.46 |
| Recent volatility | 0.65 | 1.74 | 2.80 |
| Market factor | 0.50 | 1.62 | 2.35 |
| Spreads and liquidity | 0.48 | 1.46 | 1.73 |
| Trading activity | 0.42 | 1.29 | 1.51 |
| Multi-day memory | 0.27 | 0.74 | 1.28 |
| Returns and range position | 0.14 | 0.57 | 0.54 |
| Up/down variance, higher moments, jumps, overnight gap, order-flow imbalance | ≤ 0.07 | ≤ 0.07 | ≤ 0.07 |

![Feature-group importance](reg_v4_family_importance.png)

<p class="caption">Figure 5.1. Feature-group importance for the Lasso: error increase when a group is scrambled (left) or removed and the
model refitted (right). Faded bars are not significant.</p>

**Table 5.6. Signal decay: R² when every feature is k minutes old** (rows after 10:30, liquid 15).

| k (minutes) | 0 | 1 | 5 | 15 | 30 | 60 |
|---|---:|---:|---:|---:|---:|---:|
| H = 5 | 0.445 | 0.442 | 0.432 | 0.412 | 0.380 | 0.278 |
| H = 15 | 0.373 | 0.367 | 0.345 | 0.294 | 0.206 | −0.063 |
| H = 30 | 0.353 | 0.346 | 0.320 | 0.253 | 0.127 | −0.201 |

Single features keep most of their information for an hour, but the model's edge over the benchmark comes from the
freshest data and fades within 15–30 minutes.

### 5.5 Discussion

- **Shrinkage helps only a little** with 175k–600k training rows and about 100 columns; it matters most per stock.
- **Selection was honest:** nested scores are within 0.005–0.010 of in-sample choices, and July lands near validation.
- **Remaining errors:** short-horizon noise, late-afternoon over-prediction in July, day-level shifts and stale inputs.
- **Later checks did not change the choice:** using all 173 features changes the score by +0.002 (not significant).

<div class="pb"></div>

## 6. Non-Linear Models (XGBoost), Tuning & Comparisons

### 6.1 Controlled untuned XGBoost comparison

Before tuning, we tested four design assumptions with fixed, simple settings (250 trees, depth 3, learning rate
0.05), 18 configurations per horizon on the earlier feature version, each change compared with everything else
held fixed and scored on the same rows.

**Table 6.1. Results of the controlled comparison** (March–June; a change "wins" when it lowers RMSE).

| Assumption | H = 5 | H = 15 | H = 30 | Conclusion |
|---|---:|---:|---:|---|
| Quote features help | 9 of 9 | 6 of 9 | 9 of 9 | Yes |
| Raw levels + per-stock z-scores beat either alone | 5 of 6 | 2 of 6 | 3 of 6 | Best configuration used both at every horizon |
| Stock identity helps a pooled model | 6 of 6 | 4 of 6 | 3 of 6 | Mostly at 5 minutes |
| Pooling across stocks helps | 10 of 12 | 10 of 12 | 10 of 12 | Yes |

**Table 6.2. Winning untuned configurations** (pooled, with quotes, raw levels + z-scores).

| H | Stock identity | XGBoost RMSE | Benchmark RMSE | RMSE reduction |
|---:|---|---:|---:|---:|
| 5 | On | 0.828 | 1.131 | 26.8% |
| 15 | Off | 0.390 | 0.509 | 23.4% |
| 30 | Off | 0.266 | 0.339 | 21.5% |

These winners were also scored on July once, to test the evaluation pipeline, before any tuning; Section 8.1 shows
where they stand.

### 6.2 Nested walk-forward tuning (Waves 1–4)

Tuning ran in four rounds on the final dataset, each fixing a problem found in the previous one. Each outer month was
tuned with Optuna inside earlier months only (an inner 80/20 time split), then refitted with five seeds and averaged.

**Table 6.3. Tuning rounds** (March–June equal-weight R²).

| Round | What changed | H = 5 | H = 15 | H = 30 |
|---|---|---:|---:|---:|
| Wave 1 (untuned) | Predict log volatility directly; raw features; stock as a category | 0.443 | 0.391 | 0.389 |
| Wave 2 | First Optuna search, 50 trials, 123 features | — | 0.392 | 0.394 |
| Wave 3 | All 173 features; time-ordered inner split; learning-rate decay; 5 seeds | 0.448 | 0.395 | 0.402 |
| Wave 4 | Equal weight per stock in training; wider search; 5% stock dropout | **0.450** | **0.399** | **0.402** |

**Table 6.4. All models on identical March–June rows** (all 17 stocks).

| H | Model | Eq. R² | Eq. RMSE | Pooled R² | QLIKE (median) | Rank corr. | MZ slope |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | Benchmark | 0.000 | 0.862 | 0.000 | 0.286 | 0.600 | 0.40 |
| 5 | Lasso | 0.439 | 0.640 | 0.461 | 0.187 | 0.711 | 1.06 |
| 5 | Per-stock tuned XGBoost | 0.425 | 0.647 | 0.451 | 0.182 | 0.706 | 1.05 |
| 5 | Untuned XGBoost | 0.443 | 0.641 | 0.452 | 0.179 | 0.711 | 1.01 |
| 5 | Wave 3 | 0.448 | 0.638 | 0.455 | 0.175 | 0.716 | 1.01 |
| 5 | Wave 4 | 0.450 | 0.636 | 0.464 | 0.179 | 0.711 | 1.06 |
| 5 | **Blend-3** | **0.450** | **0.635** | **0.465** | 0.179 | **0.717** | 1.07 |
| 15 | Benchmark | 0.000 | 0.435 | 0.000 | 0.108 | 0.793 | 0.69 |
| 15 | Lasso | 0.388 | 0.336 | 0.426 | 0.066 | 0.858 | 1.01 |
| 15 | Per-stock tuned XGBoost | 0.333 | 0.349 | 0.389 | 0.072 | 0.846 | 1.04 |
| 15 | Untuned XGBoost | 0.391 | 0.337 | 0.415 | 0.065 | 0.855 | 1.00 |
| 15 | Wave 3 | 0.395 | 0.335 | 0.421 | 0.065 | 0.857 | 1.01 |
| 15 | Wave 4 | 0.399 | 0.334 | 0.428 | 0.065 | 0.859 | 1.02 |
| 15 | **Blend-3** | **0.403** | **0.333** | **0.432** | **0.064** | **0.860** | 1.02 |
| 30 | Benchmark | 0.000 | 0.325 | 0.000 | 0.075 | 0.846 | 0.79 |
| 30 | Lasso | 0.401 | 0.251 | 0.412 | 0.042 | 0.893 | 1.00 |
| 30 | Per-stock tuned XGBoost | 0.305 | 0.269 | 0.328 | 0.050 | 0.880 | 1.04 |
| 30 | Untuned XGBoost | 0.389 | 0.253 | 0.398 | 0.043 | 0.891 | 1.01 |
| 30 | Wave 3 | 0.402 | 0.251 | 0.409 | 0.042 | 0.893 | 1.01 |
| 30 | Wave 4 | 0.402 | 0.251 | 0.411 | 0.042 | 0.893 | 1.02 |
| 30 | **Blend-3** | **0.413** | **0.249** | **0.421** | **0.041** | **0.895** | 1.02 |

**Table 6.5. Significance tests, March–June** (difference in equal-weight R²; Diebold–Mariano t-statistic on daily
losses; months won out of 4).

| H | Comparison | Δ R² | t | Months won |
|---:|---|---:|---:|---:|
| 5 | Wave 4 vs untuned | +0.0070 | 6.34 | 4 |
| 5 | Wave 4 vs Lasso | +0.0108 | 4.44 | 4 |
| 5 | Blend-3 vs Lasso | +0.0113 | 6.66 | 4 |
| 15 | Wave 4 vs untuned | +0.0076 | 7.35 | 4 |
| 15 | Wave 4 vs Lasso | +0.0108 | 2.74 | 4 |
| 15 | Blend-3 vs Lasso | +0.0152 | 5.30 | 4 |
| 30 | Wave 4 vs untuned | +0.0126 | 3.95 | 4 |
| 30 | Wave 4 vs Lasso | +0.0007 | 0.14 | 2 |
| 30 | Blend-3 vs Lasso | +0.0112 | 3.81 | 4 |

- **Tuning pays off** against the untuned model at every horizon, in every month.
- **Trees beat the Lasso at 5 and 15 minutes; at 30 minutes they tie.** The blend beats the Lasso everywhere.
- **What tuning chose:** leaf-wise trees at 5 and 15 minutes, depth-wise trees at 30 minutes, in every fold.

![Model progression](xgb_model_progression.png)

<p class="caption">Figure 6.1. March–June R² of each model, equal-weight (left) and pooled (right). Tuning and blending each add a step
over the Lasso and the untuned trees.</p>

### 6.3 Pooling, the COIN listing, time of day and blending

**Pooling.** Per-stock trees with the same settings lose 0.018 / 0.059 / 0.094 in R² against the pooled model
(matched single-seed fits): one stock's history is too short for a tree.

**New listing (COIN, April).** With no training history, Wave 4 forecasts April COIN with R² = 0.341 / 0.298 / 0.282,
against 0.282 / 0.256 / 0.195 for the Lasso; the 5% stock dropout teaches the trees to handle an unknown stock.

![Pooling and COIN](xgb_coin_coldstart_and_pooling.png)

<p class="caption">Figure 6.2. Left: pooled vs per-stock trees on matched rows. Right: April COIN, the new listing, by model.</p>

**Table 6.6. Where trees beat the Lasso, by time of day** (March–June R²).

| H | Window | Lasso | Wave 4 | Wave 4 − Lasso |
|---:|---|---:|---:|---:|
| 5 | Open (09:30–10:30) | 0.422 | 0.453 | +0.030 |
| 5 | Midday | 0.442 | 0.448 | +0.007 |
| 5 | Close (15:00–16:00) | 0.437 | 0.453 | +0.016 |
| 15 | Open | 0.451 | 0.481 | +0.030 |
| 15 | Midday | 0.379 | 0.385 | +0.006 |
| 15 | Close | 0.382 | 0.408 | +0.026 |
| 30 | Open | 0.657 | 0.662 | +0.005 |
| 30 | Midday | 0.357 | 0.355 | −0.002 |
| 30 | Close | 0.380 | 0.400 | +0.020 |

**Blending.** We compared eight ways to combine the Lasso, Wave 3 and Wave 4, from equal averages to weights learned
month by month. The equal average was best or within 0.0004 of the best at every horizon; even weights chosen with
hindsight add only 0.0007–0.0011. The value comes from mixing model families, not from tuning weights, so the equal
average (Blend-3) was frozen for July.

![Ensembles](xgb_ensemble_components_and_performance.png)

<p class="caption">Figure 6.3. Left: the three components and the blends (March–June R²). Right: each blend's gain over Wave 4. The
simple equal average is at or near the top.</p>

### 6.4 Model freeze

All March–June forecasts and the June models are published in the GitHub release `final`. Before July we froze five entries:
the benchmark, the Lasso, Wave 3, Wave 4 and Blend-3 (equal one-third weights at every horizon). A post-hoc check of
ElasticNet in place of the Lasso was significantly worse and changed nothing.

<div class="pb"></div>

## 7. Classification Model (AdaBoost)

### 7.1 Task and method

The label is whether a stock's future volatility over H minutes is in its top 10%, with the 90th-percentile
threshold set on each fold's training data only (setting it on validation data would leak the future). AdaBoost
builds many small decision trees in sequence, each focusing on the cases the previous ones got wrong, and weights
better trees more. Our version: 50 trees of depth 1, learning rate 0.05, fixed seed, one model per stock, horizon
and fold, untuned.

### 7.2 Results

We score ranking with PR-AUC (area under the precision–recall curve), plus recall, precision and the Brier score for
calibration. Because AdaBoost's data preparation drops some rows, every model is compared on the rows AdaBoost could
score.

**Table 7.1. PR-AUC, March–June, all 17 stocks, on AdaBoost's rows** (higher is better).

| H | Rows (coverage) | Benchmark | Lasso | Wave 3 | Wave 4 | Blend-3 | AdaBoost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 402,938 (75%) | 0.293 | 0.438 | 0.454 | 0.455 | 0.455 | 0.228 |
| 15 | 402,278 (79%) | 0.470 | 0.611 | 0.612 | 0.611 | 0.619 | 0.345 |
| 30 | 401,288 (86%) | 0.594 | 0.687 | 0.680 | 0.686 | 0.692 | 0.448 |

**Table 7.2. AdaBoost at p ≥ 0.5** (same rows).

| H | Base rate | Recall | Precision | Flag rate | Brier |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.034 | 0.004 | 0.105 | 0.001 | 0.044 |
| 15 | 0.031 | 0.192 | 0.444 | 0.013 | 0.041 |
| 30 | 0.032 | 0.217 | 0.694 | 0.010 | 0.040 |

### 7.3 Review

AdaBoost ranks worse than the simple benchmark at every horizon, and far worse than probabilities built from the
regression forecasts. Likely reasons are the very small, untuned trees, the short ensemble and the per-stock training
sets. It is therefore not part of the final evaluation; the classification results in Section 8 use the regression
models.

<div class="pb"></div>

## 8. Evaluation Results & Performance Discussion

### 8.1 Cross-model comparison: the July 2021 lockbox

**Table 8.1. July 2021, official single pass** (equal-weight R², RMSE, MAE, rank correlation and MZ slope; median QLIKE
on all rows pooled). Rows scored: 100,965 / 95,665 / 87,715 on 21 trading days.

| H | Model | R² | RMSE | MAE | QLIKE (median) | Rank corr. | MZ slope |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | Benchmark | 0.000 | 0.864 | 0.615 | 0.294 | 0.472 | 0.45 |
| 5 | Lasso | 0.420 | 0.647 | 0.475 | 0.192 | 0.618 | 1.04 |
| 5 | Wave 3 | 0.423 | 0.646 | 0.472 | 0.186 | 0.623 | 1.04 |
| 5 | Wave 4 | 0.425 | 0.644 | 0.472 | 0.188 | 0.626 | 1.06 |
| 5 | **Blend-3** | **0.426** | **0.644** | **0.471** | 0.188 | **0.626** | 1.06 |
| 15 | Benchmark | 0.000 | 0.432 | 0.314 | 0.111 | 0.650 | 0.60 |
| 15 | Lasso | 0.400 | 0.330 | 0.239 | 0.067 | 0.736 | 1.02 |
| 15 | Wave 3 | 0.411 | 0.327 | 0.237 | 0.066 | 0.742 | 1.05 |
| 15 | Wave 4 | 0.410 | 0.328 | 0.237 | 0.066 | 0.743 | 1.05 |
| 15 | **Blend-3** | **0.413** | **0.327** | **0.236** | **0.066** | **0.743** | 1.05 |
| 30 | Benchmark | 0.000 | 0.312 | 0.245 | 0.077 | 0.710 | 0.63 |
| 30 | Lasso | 0.400 | 0.241 | 0.186 | 0.044 | 0.761 | 1.05 |
| 30 | Wave 3 | 0.417 | 0.238 | 0.183 | 0.042 | 0.768 | 1.07 |
| 30 | Wave 4 | 0.417 | 0.238 | 0.183 | 0.042 | 0.768 | 1.08 |
| 30 | **Blend-3** | **0.420** | **0.237** | **0.183** | 0.042 | **0.770** | 1.08 |

**Table 8.2. July pooled R², including the untuned XGBoost** (all rows of all 17 stocks together, same July rows). The
untuned model is the Section 6.1 winner, scored once before tuning on the earlier feature version, and only pooled R²
was recorded for it.

| H | Untuned XGBoost | Lasso | Wave 3 | Wave 4 | Blend-3 |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.470 | 0.465 | 0.470 | 0.472 | **0.473** |
| 15 | 0.437 | 0.445 | 0.449 | 0.450 | **0.452** |
| 30 | 0.399 | 0.413 | 0.426 | 0.424 | **0.429** |

**Table 8.3. July significance tests** (difference in equal-weight R²; Diebold–Mariano p-value with 20 degrees of
freedom; stocks won out of 17; p-values not adjusted for the ten pre-registered comparisons per horizon).

| H | Comparison | Δ R² | p | Stocks won |
|---:|---|---:|---:|---:|
| 5 | Blend-3 vs Lasso | +0.0061 | 0.014 | 13 |
| 5 | Blend-3 vs Wave 4 | +0.0008 | 0.250 | 9 |
| 5 | Wave 4 vs Lasso | +0.0053 | 0.061 | 13 |
| 15 | Blend-3 vs Lasso | +0.0126 | 0.022 | 16 |
| 15 | Blend-3 vs Wave 4 | +0.0031 | 0.003 | 10 |
| 15 | Wave 4 vs Lasso | +0.0095 | 0.110 | 14 |
| 30 | Blend-3 vs Lasso | +0.0196 | 0.026 | 15 |
| 30 | Blend-3 vs Wave 4 | +0.0025 | 0.048 | 11 |
| 30 | Wave 4 vs Lasso | +0.0170 | 0.077 | 14 |

**Table 8.4. July top-10% classification** (regression forecasts turned into probabilities, flagged at p ≥ 0.5; base
rates 0.054 / 0.038 / 0.024).

| H | Model | PR-AUC | Recall | Precision | Flag rate | Brier |
|---:|---|---:|---:|---:|---:|---:|
| 5 | Benchmark | 0.328 | 0.406 | 0.350 | 0.063 | — |
| 5 | Lasso | 0.419 | 0.158 | 0.665 | 0.013 | 0.050 |
| 5 | Wave 4 | **0.441** | 0.176 | 0.672 | 0.014 | **0.049** |
| 5 | Blend-3 | 0.435 | 0.171 | **0.680** | 0.014 | 0.049 |
| 15 | Benchmark | 0.368 | 0.564 | 0.351 | 0.061 | — |
| 15 | Lasso | 0.446 | 0.206 | 0.651 | 0.012 | 0.028 |
| 15 | Wave 3 | **0.469** | **0.224** | 0.662 | 0.013 | 0.027 |
| 15 | Blend-3 | 0.465 | 0.213 | 0.664 | 0.012 | 0.027 |
| 30 | Benchmark | 0.358 | 0.633 | 0.258 | 0.059 | — |
| 30 | Lasso | 0.454 | 0.168 | 0.820 | 0.005 | 0.017 |
| 30 | Wave 4 | **0.485** | 0.206 | 0.812 | 0.006 | 0.017 |
| 30 | Blend-3 | 0.482 | 0.193 | **0.823** | 0.006 | 0.017 |

**What July shows.**

- **Every learned model is far ahead of the benchmark,** on all 17 stocks (p ≤ 0.0004).
- **Blend-3 is best at every horizon.** Its lead over the Lasso is significant at all three horizons; its lead over
  the trees is smaller and not always significant.
- **July is close to validation** (Blend-3: −0.024 / +0.010 / +0.007 against March–June), so there is no sign of
  overfitting to the validation months.
- **Tuning matters most at longer horizons** (Table 8.2): the untuned model matches Wave 3 at 5 minutes but trails the
  tuned trees by 0.012–0.027 at 15 and 30 minutes.
- **Classification:** the models rank high-volatility minutes much better than the benchmark (PR-AUC +0.08 to +0.13),
  but at p ≥ 0.5 they flag only 0.5–1.5% of minutes; their probabilities are too moderate and need recalibration.

### 8.2 Error breakdowns: by stock, time of day and volatility regime

**Table 8.5. July R² of Blend-3 by stock** (trading days available in July).

| Stock | Days | H = 5 | H = 15 | H = 30 | Stock | Days | H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| ABR | 21 | 0.481 | 0.446 | 0.494 | NKE | 17 | 0.376 | 0.423 | 0.418 |
| AMZN | 8 | 0.427 | 0.306 | 0.328 | NVDA | 10 | 0.471 | 0.382 | 0.424 |
| ASML | 21 | 0.465 | 0.423 | 0.437 | TGP | 21 | 0.492 | 0.476 | 0.447 |
| BA | 16 | 0.435 | 0.408 | 0.321 | TSLA | 8 | 0.340 | 0.400 | 0.452 |
| COIN | 21 | 0.421 | 0.422 | 0.383 | UAL | 16 | 0.441 | 0.416 | 0.447 |
| GS | 16 | 0.463 | 0.459 | 0.488 | UBS | 21 | 0.476 | 0.423 | 0.423 |
| NET | 8 | 0.123 | 0.284 | 0.360 | USX | 8 | 0.450 | 0.480 | 0.419 |
| NFLX | 21 | 0.460 | 0.427 | 0.454 | ZNGA | 16 | 0.439 | 0.422 | 0.391 |
| NIO | 16 | 0.480 | 0.425 | 0.447 | | | | | |

All 17 stocks have positive July R² for every learned model. NET is weakest; NET, AMZN, TSLA and USX have only 8 July
trading days. TGP and USX score well in relative terms but have very large absolute errors (TGP's RMSE is 2.23 at
H = 5, against 0.48 for the liquid pool). No single model wins on every stock; Blend-3 is best on average.

**Table 8.6. July R² by time of day.**

| H | Window | Blend-3 | Lasso | Wave 4 |
|---:|---|---:|---:|---:|
| 5 | Open (09:30–10:30) | 0.445 | 0.433 | 0.445 |
| 5 | Midday | 0.457 | 0.449 | 0.457 |
| 5 | Close (15:00–16:00) | 0.324 | 0.323 | 0.320 |
| 15 | Open | 0.497 | 0.483 | 0.489 |
| 15 | Midday | 0.407 | 0.395 | 0.405 |
| 15 | Close | 0.405 | 0.390 | 0.400 |
| 30 | Open | 0.655 | 0.643 | 0.649 |
| 30 | Midday | 0.390 | 0.368 | 0.390 |
| 30 | Close | 0.358 | 0.347 | 0.344 |

The close is the hardest window for every model in July, and the trees' March–June advantage there (Table 6.6)
disappears: all models over-predict into the close.

**Table 8.7. July by volatility regime** (days split into thirds by market volatility; R² of Blend-3 and its mean
error y − forecast on the liquid 15, positive = under-prediction).

| H | R² calm | R² normal | R² turbulent | Error calm | Error normal | Error turbulent |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.441 | 0.418 | 0.452 | −0.030 | +0.014 | +0.033 |
| 15 | 0.416 | 0.409 | 0.418 | −0.034 | +0.005 | +0.029 |
| 30 | 0.430 | 0.412 | 0.428 | −0.044 | −0.002 | +0.027 |

The models over-predict calm days and under-predict turbulent ones, as in March–June: they lean toward each stock's
usual level and react too little to a day-level change.

### 8.3 Answers to the six project questions

**Q1. How does predictability change from 5 to 15 to 30 minutes?**
**Longer horizons are easier in absolute terms, but the gain over the benchmark is about the same at every horizon.**
The benchmark's July RMSE falls from 0.864 to 0.432 to 0.312 and its rank correlation rises from 0.47 to 0.71
(Table 8.1): at 30 minutes the past already predicts the future well. Blend-3's R² is nearly flat (0.426 / 0.413 / 0.420
in July, 0.450 / 0.403 / 0.413 in March–June). Five-minute volatility is mostly sampling noise (Section 4.2), so that is
where the naive forecast is worst and the model adds the most.

**Q2. Do quote and liquidity features help beyond trade data?**
**Yes, modestly: spreads and quote-midpoint volatility add real information; order-flow imbalance adds none.**
Removing the spread group raises the Lasso's error by 0.48% / 1.46% / 1.73% (Table 5.5); the 30-minute midpoint volatility
is one of only two new features with measurable unique value; order-flow imbalance adds 0.00%. For XGBoost, adding quote
features won 9 of 9, 6 of 9 and 9 of 9 controlled comparisons (Table 6.1). July cannot test this separately, because only
the full-feature models were scored.

**Q3. Pooled model or one model per stock?**
**Pooling all 17 stocks with stock effects is better, and the advantage grows with the horizon.** For the Lasso, pooled
with stock effects scores 0.439 / 0.388 / 0.401 against 0.438 / 0.376 / 0.370 per stock (Table 5.2); per-stock trees lose
0.018 / 0.059 / 0.094 (Section 6.3); pooling won 10 of 12 untuned comparisons at every horizon (Table 6.1). Volatility
dynamics are shared, so pooling estimates them on 17 times more data while stock effects absorb each stock's level.

**Q4. Linear models or trees?**
**Trees win at short horizons and around the open and close; at 30 minutes they tie with the Lasso; blending both is
best.** In March–June, Wave 4 beats the Lasso by +0.011 at 5 and 15 minutes (significant) and ties at 30 (Table 6.5); the
gain is largest at the open and close (Table 6.6). July agrees in direction (+0.005 / +0.010 / +0.017) but with 21 days
none of these is significant (Table 8.3). Blend-3 beats the Lasso significantly in both periods: non-linearity adds a
small, real premium that is best collected by averaging.

**Q5. Do models transfer to unseen stocks and new listings like COIN?**
**Yes: a pooled model forecasts a stock it has never seen almost as well as one trained on it.** Leaving each stock out
costs only 0.007–0.013 in R², or 0.002–0.005 if its own past averages are used, and every held-out stock beats the
benchmark (Table 5.3). For the new listing, Wave 4 forecast April COIN with R² 0.34 / 0.30 / 0.28 against 0.28 / 0.26 / 0.19
for the Lasso (Section 6.3); by July COIN is at the average of the other stocks at 5 and 15 minutes (Table 8.5).

**Q6. What does this mean for trading and risk?**
**The forecasts are useful volatility inputs, not a trading system on their own.**

- **Freshness:** at 15 minutes the model keeps 93% of its R² with 5-minute-old features, 79% at 15 minutes and 55% at 30
  minutes; after an hour it is worse than the benchmark (Table 5.6). Features must be refreshed intraday.
- **Regime bias:** the models under-state volatility on turbulent days (Table 8.7), the wrong error for a risk limit; a
  market-regime adjustment is needed.
- **Illiquid stocks** (TGP, USX) need separate, wider uncertainty bands.
- **High-volatility flags** are conservative and need recalibration before use (Table 8.4).
- **One regime:** six months of 2021, with 21 July trading days.

### 8.4 Final ensemble: Blend-4 with Chronos-3

After the official pass we added a fourth component: **Chronos-3 small** (`amazon/chronos-3-small`, 156 million
parameters), a pretrained time-series model used zero-shot, i.e. never trained on our data. For each stock it reads that
stock's recent log-volatility series (up to 385 past points on an every-H-minutes grid, through each day's close) plus six
of our features, and its median forecast is used.

<p class="formula">Blend-4 = 0.95 × Blend-3 + 0.05 × Chronos-3 &nbsp;(31.67% each to Lasso, Wave 3 and Wave 4; 5% to Chronos-3)</p>

Table 1.2 compares Blend-4 with every model on the rows Chronos-3 forecasts (one every H minutes per stock); it is the
best model at every horizon in both periods. Table 8.8 gives the gain over Blend-3 with its uncertainty.

**Table 8.8. Gain of Blend-4 over Blend-3** (equal-weight R²; 95% intervals resample whole trading days).

| H | March–June gain | 95% interval | July gain (after the official pass) | 95% interval |
|---:|---:|---|---:|---|
| 5 | +0.0006 | +0.0004 to +0.0008 | +0.0022 | +0.0003 to +0.0046 |
| 15 | +0.0023 | +0.0019 to +0.0027 | +0.0012 | +0.0003 to +0.0023 |
| 30 | +0.0029 | +0.0024 to +0.0036 | +0.0019 | +0.0008 to +0.0031 |

![Chronos gain](eval_chronos_blend_gain.png)

<p class="caption">Figure 8.1. Gain of Blend-4 over Blend-3 by horizon (left; July hatched) and by month (right), with 95% intervals.</p>

- **Small but consistent:** every interval is above zero and every March–June month is positive.
- **Diversification, not a better model:** Chronos-3 alone is slightly weaker than our models, and its errors are highly
  correlated with Blend-3's (0.93–0.97).
- **Caveats:** the 5% weight was fixed before any Chronos-3 result, but its other settings were screened on March–June
  and July was scored after the official pass; Chronos-3's public pretraining data may include 2021 market data.

<div class="pb"></div>

<div class="appendix">

## 9. Appendix

<p><em>To be finalized: this appendix is a placeholder for the checks and details we agree to move here.</em></p>

### 9.1 Checks and tests

- **No look-ahead.** Rebuilding the 75 added features for all 17 stocks from data cut at 2021-04-15 12:00 and
  2021-06-01 09:45 reproduces all 74.6 million earlier cells exactly; the tuning code refuses any row from July 2021 on.
- **Honest selection.** Linear choices are re-made with earlier months only; trees are tuned on an inner time split.
  Significance uses Diebold–Mariano tests on daily losses with Newey–West errors (5 lags).
- **Reproducibility.** The rebuilt dataset matches the published one bit for bit; re-scoring the published July
  forecasts reproduces all 5,965 table cells; refitting the tuned trees reproduces the released forecasts exactly.

### 9.2 Tuning details

Optuna search nested in each training window; inner 80/20 time split with a 30-minute gap; five seeds (42, 137, 2026,
777, 9999). Wave 4 ranges: 1,000–2,500 trees; minimum child weight 20–1,500; column sample 0.12–0.65; L2 penalty up to
300; learning rate 0.003–0.04. July Lasso penalties: λ = 0.010 / 0.0022 / 0.0032.

### 9.3 Feature formulas

With r<sub>j</sub> the one-minute log return and ε = 0.00001, over the last w minutes: recent volatility
log(√(Σ r<sub>j</sub>²) + ε); session rate log(RV since open + ε) − ½ log(minutes since open); bipower
BV = √((π/2)(w/(w−1)) Σ |r<sub>j</sub>||r<sub>j−1</sub>|) and jump ratio max(log RV − log BV, 0); midpoint volatility is
RV of midpoint returns. The full formula sheet and a worked example are in the full report, Appendix A.

### 9.4 How to reproduce

The README and `docs/REPRODUCING.md` give the steps: install the pinned requirements, run the tests, place the course
CSV files in `raw_data/`, rebuild and verify the dataset, download the released forecasts, and re-score July.

</div>

<div class="pb"></div>

## 10. References & AI Usage Disclosure

### 10.1 References

**Volatility and market microstructure.**
Alizadeh, Brandt & Diebold (2002), *J. Finance* 57(3) · Amihud (2002), *J. Financial Markets* 5(1) ·
Anatolyev & Ponomarev (2022), working paper · Andersen & Bollerslev (1997), *J. Empirical Finance* 4(2–3) ·
Andersen & Bollerslev (1998a), *J. Finance* 53(1) · Andersen & Bollerslev (1998b), *Statistica Neerlandica* 52(3) ·
Andersen, Bollerslev & Diebold (2007), *Rev. Econ. Stat.* 89(4) · Andersen, Bollerslev, Diebold & Labys (2003),
*Econometrica* 71(2) · Bandi & Russell (2008), *Rev. Econ. Studies* 75(2) · Barndorff-Nielsen, Kinnebrock & Shephard
(2010), in *Volatility and Time Series Econometrics*, OUP · Barndorff-Nielsen & Shephard (2004), *J. Financial
Econometrics* 2(1) · Bollerslev, Hood, Huss & Pedersen (2018), *Rev. Financial Studies* 31(7) · Bollerslev, Patton &
Quaedvlieg (2016), *J. Econometrics* 192(1) · Christensen, Siggaard & Veliyev (2023), *J. Financial Econometrics*
21(5) · Corsi (2009), *J. Financial Econometrics* 7(2) · Dumitru, Hizmeri & Izzeldin (2025), *J. Banking & Finance*
170 · Engle & Sokalska (2012), *J. Financial Econometrics* 10(1) · Hansen & Lunde (2006), *J. Business & Economic
Statistics* 24(2) · Jones, Kaul & Lipson (1994), *Rev. Financial Studies* 7(4) · Patton & Sheppard (2015), *Rev.
Econ. Stat.* 97(3) · Rahimikia & Poon (2026), *J. Empirical Finance* 88 · Zhang, Zhang, Cucuringu & Qian (2024),
*J. Financial Econometrics* 22(2) · Zhang, Mykland & Aït-Sahalia (2005), *JASA* 100(472).

**Methods and tests.**
Akiba et al. (2019), Optuna, *KDD* · Amazon Web Services (2026), *Chronos-3 small*, Hugging Face ·
Brier (1950), *Monthly Weather Review* 78(1) · Chen & Guestrin (2016), XGBoost, *KDD* · Diebold & Mariano (1995),
*J. Business & Economic Statistics* 13(3) · Freund & Schapire (1997), *J. Computer and System Sciences* 55(1) ·
Friedman, Hastie & Tibshirani (2010), *J. Statistical Software* 33(1) · Harvey, Leybourne & Newbold (1997), *Int. J.
Forecasting* 13(2) · Hoerl & Kennard (1970), *Technometrics* 12(1) · Mincer & Zarnowitz (1969), NBER · Newey & West
(1987), *Econometrica* 55(3) · Patton (2011), *J. Econometrics* 160(1) · Strobl et al. (2008), *BMC Bioinformatics* 9 ·
Tibshirani (1996), *JRSS B* 58(1).

Full citations are in the full report, Section 10.1.

### 10.2 Team contributions

**Table 10.1. Who did what.**

| Member | Main contribution |
|---|---|
| Matthew | Data cleaning (Section 2); AdaBoost classifier (Section 7); introduction |
| Hao | Shared pipeline and features (Section 3); XGBoost tuning and blends (Sections 6.2–6.4); July evaluation and Blend-4 (Section 8); code administration and review |
| Cheryl | Linear-model diagnostics: feature-group importance, signal decay, validation of the Lasso (Section 5.4) |
| Myron | Historical-volatility benchmark (Section 4.2); OLS, Ridge and Lasso across the three pipelines and the July Lasso pass (Sections 5.1–5.3, 5.5) |
| Adam | Controlled untuned XGBoost comparison (Section 6.1) |

### 10.3 AI usage

- **Matthew:** ChatGPT, for code, research and writing on data cleaning, the AdaBoost classifier and his report sections.
- **Hao:** Gemini Neon, Claude Opus 5.5, Devin SWE 2.1, Kimi K3.1 Pro and DeepSeek V4.1 Flash, for pipeline code, XGBoost tuning, blends, the Chronos-3 experiment, figures and drafts of his report sections.
- **Cheryl:** Claude Code, for the regression-validation scripts and the first draft of her report section.
- **Myron:** Claude Code, for the benchmark and linear-model code, its tests and first drafts of his report sections.
- **Adam:** OpenAI Codex, for implementing and debugging the XGBoost comparison, its figures and revising his report section.

This simplified version was condensed from the full report with Claude Opus 5.5 under Hao's direction. The full
statements are in the full report, Section 10.
