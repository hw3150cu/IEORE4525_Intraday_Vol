## 8. Evaluation Results & Performance Discussion

<!-- Key references: tuning/results/final_eval_july_*, tuning/results/JULY_EVAL_SCORED_ONCE.txt, intraday_project.pdf §§7–8 -->

### 8.1 Cross-Model Comparison (July 2021 Lockbox)

**One pass, five models.** On 8 December 2026, we scored the official five-model lineup once on July 2021 data using the frozen artifacts. Section 6.1 documents the earlier preliminary July run with untuned `dataset-v3` XGBoost models. The lineup is the five models that Section 6 froze: the Historical Baseline, the `dataset-v4` Lasso (`linear-v0/v1`, pipeline iii), Wave 3 XGBoost (`models-v1`), Wave 4 XGBoost (`models-v2`) and the zero-parameter Equal-Weight Blend-3 ($\tfrac13$ each, `equal_avg_3`). OLS, Ridge and AdaBoost are **not** July entries; their evidence belongs to the March–June discussion in Sections 4–7 and is not restated here as a July result.

**Provenance.** The pass is auditable from three artifacts:
- `tuning/results/JULY_EVAL_SCORED_ONCE.txt` records both a `STARTED` and a `COMPLETED` line at 2026-12-08 23:03 EST, so scoring did not stop after July was read.
- `tuning/results/final_eval_july_source.json` records script `tuning/july_eval.py` at commit `655653f` (identical code to the pre-squash commit `bb43bc30…` that ran the pass), `"clean": true`, `"tracked_changes": []`, the dataset `dataset_v4_full.parquet` (sha256 `6614b620…`; 103,615 July rows across 17 assets) and the sha256 of all nine forecast files.
- `tuning/results/july_eval_prereg.json` (sha256 `9f431903…`) fixed the blend rule, its $1/3$ weights, the top-decile label and the ten Diebold–Mariano pairs before the official five-model evaluation began.

Scored rows are 100,965, 95,665 and 87,715 at $H=5,15,30$, on 21 July sessions.

**Table 8.1.** July 2021 lockbox (log-RV scale). Every metric column except QLIKE is the Equal-17 slice: each asset is scored separately and the 17 scores are averaged with equal weight, so no single asset dominates. The QLIKE column is a different slice — all 17 assets pooled into one row set, with QLIKE evaluated on the pooled errors and its median reported (`All-17 pooled QLIKE (med)`), following Table 4.1. The two slices are not interchangeable, and no row should be read as a single slice. $R^2_{\text{OOS}}$ is against the Historical Baseline on the same rows. Bold marks the best value in each column among the four learned models (QLIKE lower is better; MZ slope closest to 1).

| $H$ | Model | $R^2_{\text{OOS}}$ | RMSE | MAE | All-17 pooled QLIKE (med) | Spearman | MZ slope |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | Historical Baseline | 0.0000 | 0.8638 | 0.6154 | 0.2943 | 0.4718 | 0.453 |
| 5 | Lasso (`linear-v0/v1`) | 0.4198 | 0.6474 | 0.4748 | 0.1918 | 0.6183 | 1.040 |
| 5 | Wave 3 XGBoost (`models-v1`) | 0.4229 | 0.6456 | 0.4719 | **0.1861** | 0.6233 | **1.035** |
| 5 | Wave 4 XGBoost (`models-v2`) | 0.4251 | 0.6441 | 0.4716 | 0.1879 | 0.6260 | 1.055 |
| 5 | **Equal-Weight Blend-3** | **0.4259** | **0.6438** | **0.4713** | 0.1879 | **0.6264** | 1.060 |
| 15 | Historical Baseline | 0.0000 | 0.4315 | 0.3143 | 0.1110 | 0.6498 | 0.595 |
| 15 | Lasso (`linear-v0/v1`) | 0.4004 | 0.3298 | 0.2386 | 0.0673 | 0.7363 | **1.022** |
| 15 | Wave 3 XGBoost (`models-v1`) | 0.4114 | 0.3274 | 0.2368 | 0.0660 | 0.7419 | 1.045 |
| 15 | Wave 4 XGBoost (`models-v2`) | 0.4099 | 0.3275 | 0.2370 | 0.0664 | 0.7428 | 1.053 |
| 15 | **Equal-Weight Blend-3** | **0.4130** | **0.3268** | **0.2362** | **0.0658** | **0.7434** | 1.049 |
| 30 | Historical Baseline | 0.0000 | 0.3117 | 0.2453 | 0.0765 | 0.7104 | 0.633 |
| 30 | Lasso (`linear-v0/v1`) | 0.3999 | 0.2407 | 0.1859 | 0.0440 | 0.7614 | **1.053** |
| 30 | Wave 3 XGBoost (`models-v1`) | 0.4167 | 0.2378 | 0.1829 | **0.0416** | 0.7680 | 1.069 |
| 30 | Wave 4 XGBoost (`models-v2`) | 0.4170 | 0.2378 | 0.1830 | 0.0419 | 0.7679 | 1.076 |
| 30 | **Equal-Weight Blend-3** | **0.4195** | **0.2371** | **0.1825** | 0.0418 | **0.7696** | 1.076 |

**Table 8.2.** July 2021, pooled $R^2_{\text{OOS}}$ on all 17 assets and on the liquid 15. The two slices re-average the same frozen forecasts; nothing is refitted.

| $H$ | Model | All-17 pooled $R^2$ | Liquid-15 pooled $R^2$ |
|---:|---|---:|---:|
| 5 | Historical Baseline | 0.0000 | 0.0000 |
| 5 | Lasso | 0.4645 | 0.4356 |
| 5 | Wave 3 XGBoost | 0.4699 | 0.4409 |
| 5 | Wave 4 XGBoost | 0.4717 | 0.4421 |
| 5 | Equal-Weight Blend-3 | 0.4725 | 0.4425 |
| 15 | Historical Baseline | 0.0000 | 0.0000 |
| 15 | Lasso | 0.4452 | 0.4027 |
| 15 | Wave 3 XGBoost | 0.4491 | 0.4126 |
| 15 | Wave 4 XGBoost | 0.4500 | 0.4114 |
| 15 | Equal-Weight Blend-3 | 0.4523 | 0.4148 |
| 30 | Historical Baseline | 0.0000 | 0.0000 |
| 30 | Lasso | 0.4133 | 0.4016 |
| 30 | Wave 3 XGBoost | 0.4255 | 0.4198 |
| 30 | Wave 4 XGBoost | 0.4236 | 0.4196 |
| 30 | Equal-Weight Blend-3 | 0.4286 | 0.4217 |

**Table 8.3.** July 2021 Diebold–Mariano tests (`tuning/results/final_eval_july_dm.csv`), daily-averaged squared-error loss, Newey–West HAC with 5 lags, finite-sample Student-$t$ on 20 degrees of freedom. Positive $t$ favours the first model; $\Delta$ is the Equal-17 $R^2$ difference. "Assets won" counts the 17 per-asset $R^2$ comparisons won by the first model. The table shows six of the ten pairs fixed in `tuning/results/july_eval_prereg.json` per horizon; the $p$-values are nominal and unadjusted for multiplicity.

| $H$ | Comparison | $\Delta$ Eq-17 $R^2$ | Eq-17 $t$ | Eq-17 $p$ | Pooled $t$ | Pooled $p$ | Assets won |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | Blend-3 vs. Lasso | +0.0061 | 2.68 | 0.0143 | 5.88 | <0.0001 | 13/17 |
| 5 | Blend-3 vs. Wave 4 | +0.0008 | 1.19 | 0.2495 | 1.45 | 0.1614 | 9/17 |
| 5 | Blend-3 vs. Wave 3 | +0.0030 | 2.28 | 0.0338 | 2.71 | 0.0135 | 12/17 |
| 5 | Wave 4 vs. Lasso | +0.0053 | 1.98 | 0.0611 | 5.44 | <0.0001 | 13/17 |
| 5 | Wave 4 vs. Wave 3 | +0.0022 | 2.90 | 0.0089 | 1.24 | 0.2304 | 11/17 |
| 5 | Blend-3 vs. Baseline | +0.4259 | 4.91 | 0.0001 | 7.30 | <0.0001 | 17/17 |
| 15 | Blend-3 vs. Lasso | +0.0126 | 2.49 | 0.0215 | 2.59 | 0.0176 | 16/17 |
| 15 | Blend-3 vs. Wave 4 | +0.0031 | 3.41 | 0.0027 | 3.00 | 0.0070 | 10/17 |
| 15 | Blend-3 vs. Wave 3 | +0.0017 | 2.11 | 0.0480 | 1.65 | 0.1143 | 13/17 |
| 15 | Wave 4 vs. Lasso | +0.0095 | 1.67 | 0.1104 | 1.53 | 0.1412 | 14/17 |
| 15 | Wave 4 vs. Wave 3 | −0.0014 | −1.70 | 0.1054 | 0.37 | 0.7137 | 8/17 |
| 15 | Blend-3 vs. Baseline | +0.4130 | 4.80 | 0.0001 | 7.96 | <0.0001 | 17/17 |
| 30 | Blend-3 vs. Lasso | +0.0196 | 2.40 | 0.0264 | 2.24 | 0.0364 | 15/17 |
| 30 | Blend-3 vs. Wave 4 | +0.0025 | 2.11 | 0.0480 | 3.09 | 0.0058 | 11/17 |
| 30 | Blend-3 vs. Wave 3 | +0.0028 | 2.03 | 0.0554 | 1.55 | 0.1370 | 12/17 |
| 30 | Wave 4 vs. Lasso | +0.0170 | 1.86 | 0.0771 | 1.24 | 0.2311 | 14/17 |
| 30 | Wave 4 vs. Wave 3 | +0.0003 | 0.43 | 0.6712 | −1.73 | 0.0986 | 9/17 |
| 30 | Blend-3 vs. Baseline | +0.4195 | 4.35 | 0.0003 | 6.19 | <0.0001 | 17/17 |

The three other learned models also beat the baseline decisively: Lasso, Wave 3 and Wave 4 each win 17/17 assets, with Equal-17 $t$ between 4.27 and 4.93 and pooled $t$ between 5.98 and 8.14 ($p \le 0.0004$).

**Table 8.4.** July 2021 top-decile classification, all 17 assets. The pre-registered rule flags $p \ge 0.5$, with $\sigma$ fixed at each model's pooled March–June RMSE. Base rates are 0.0544, 0.0381 and 0.0241 at $H=5,15,30$. Bold marks the best learned value in each column.

| $H$ | Model | PR-AUC | Recall | Precision | Flag rate | Brier |
|---:|---|---:|---:|---:|---:|---:|
| 5 | Historical Baseline | 0.3275 | 0.4061 | 0.3500 | 0.0631 | — |
| 5 | Lasso | 0.4191 | 0.1575 | 0.6649 | 0.0129 | 0.0499 |
| 5 | Wave 3 XGBoost | 0.4358 | 0.1819 | 0.6590 | 0.0150 | 0.0495 |
| 5 | Wave 4 XGBoost | **0.4405** | 0.1756 | 0.6718 | 0.0142 | **0.0487** |
| 5 | Equal-Weight Blend-3 | 0.4350 | 0.1706 | **0.6795** | 0.0137 | 0.0491 |
| 15 | Historical Baseline | 0.3679 | 0.5641 | 0.3507 | 0.0613 | — |
| 15 | Lasso | 0.4455 | 0.2056 | 0.6505 | 0.0121 | 0.0279 |
| 15 | Wave 3 XGBoost | **0.4689** | **0.2240** | 0.6621 | 0.0129 | 0.0271 |
| 15 | Wave 4 XGBoost | 0.4667 | 0.2152 | 0.6669 | 0.0123 | **0.0270** |
| 15 | Equal-Weight Blend-3 | 0.4648 | 0.2133 | 0.6644 | 0.0122 | 0.0271 |
| 30 | Historical Baseline | 0.3583 | 0.6330 | 0.2583 | 0.0590 | — |
| 30 | Lasso | 0.4539 | 0.1681 | 0.8199 | 0.0049 | 0.0172 |
| 30 | Wave 3 XGBoost | 0.4846 | **0.2121** | 0.8145 | 0.0063 | **0.0166** |
| 30 | Wave 4 XGBoost | **0.4852** | 0.2064 | 0.8119 | 0.0061 | **0.0166** |
| 30 | Equal-Weight Blend-3 | 0.4821 | 0.1932 | **0.8226** | 0.0057 | 0.0167 |

**What the July comparison shows.**
- **The learned models are far ahead of the baseline.** Equal-17 $R^2$ moves from 0 to 0.42–0.43 at $H=5$ and from 0 to 0.40–0.42 at $H=15$ and $30$; pooled QLIKE median falls by about 36%, 41% and 45% at the three horizons, and the Mincer–Zarnowitz slope moves from 0.45–0.63 to 1.02–1.08.
- **Blend-3 is the best point estimate on the headline slice at every horizon,** and the best pooled figure at every horizon. Its margin over Lasso is positive at all three horizons (+0.0061, +0.0126, +0.0196) and nominally significant on both the Equal-17 and the pooled tests ($p=0.014$, 0.022, 0.026 on Equal-17; $p<0.0001$, 0.018, 0.036 pooled). The margin over standalone Wave 4 is nominally significant at $H=15$ and $H=30$ ($p=0.003$, 0.048) but not at $H=5$ ($p=0.249$); the margin over Wave 3 is +0.0030 / +0.0017 / +0.0028, nominally significant on the Equal-17 test at $H=5$ and $H=15$ ($p=0.034$, 0.048) but not at $H=30$ ($p=0.055$), and not significant on the pooled test at $H=15$ ($p=0.114$) or $H=30$ ($p=0.137$). All of these $p$-values are nominal and unadjusted: each horizon had ten preregistered pairs, so a per-horizon Bonferroni threshold is $0.005$, and neither the $H=30$ Blend-vs-Wave-4 test ($p=0.0480$) nor the $H=30$ Blend-vs-Lasso test ($p=0.0264$) clears it. The July ranking is therefore a three-way point-estimate ordering — Blend-3 ahead of the trees ahead of Lasso at short horizons — in which the blend-versus-Lasso gap is nominally significant everywhere and the blend-versus-tree gaps are not.
- **Standalone trees versus Lasso is a point-estimate win, not a proven one, in July.** Wave 4 is +0.0053, +0.0095 and +0.0170 over Lasso on Equal-17, but the nominal Equal-17 $p$-values are 0.061, 0.110 and 0.077; only the pooled $H=5$ comparison is significant ($p<0.0001$). This is consistent with March–June, where the standalone tree premium was significant at $H=5$ and $H=15$ but a tie at $H=30$ (Table 6.2).
- **July is close to validation, not better than it.** Blend-3's Equal-17 $R^2$ is 0.4259 / 0.4130 / 0.4195 against 0.4502 / 0.4034 / 0.4125 on March–June: −0.024 at $H=5$, +0.010 at $H=15$, +0.007 at $H=30$. That is no uniform July degradation, which is reassuring, but one 21-session month cannot rule out overfitting: the $H=5$ shortfall is large enough to be consistent with some loss of fit, and July is a single realization.
- **Lower July prevalence explains part of the PR-AUC drop, and the relative edge is intact.** The top-decile base rate is lower in July at every horizon (0.0544 / 0.0381 / 0.0241 against 0.0620 / 0.0480 / 0.0383 on March–June), so a lower raw PR-AUC partly reflects lower prevalence rather than a worse classifier. Within July the four learned models still beat the baseline by 0.0776–0.1269 PR-AUC (baseline 0.3275 / 0.3679 / 0.3583 against 0.4191–0.4405 / 0.4455–0.4689 / 0.4539–0.4852), a ratio of about 1.21–1.35x. At the conservative $p \ge 0.5$ rule they flag only 0.5–1.5% of intervals, at precision 0.66–0.68 ($H=5,15$) and 0.81–0.82 ($H=30$); Brier scores beat the base-rate benchmark at every horizon. We therefore read July as a lower-prevalence month with a similar relative ranking, not as an unqualified sign that classification became harder.

**Small-sample caveat.** July has 21 sessions, and AMZN, NET, TSLA and USX have only 8 (Section 5.5). Every July DM test is therefore a $t$-test on 20 daily observations, and the per-asset July $R^2$ values are estimated on 8–21 sessions. They are reported as point estimates with their uncertainty, not as settled rankings; the March–June tables in Sections 4–6 carry the inferential weight.

### 8.2 Error Breakdowns: Per-Asset, Time-of-Day & Volatility Regimes

**Table 8.5.** July 2021 per-asset $R^2_{\text{OOS}}$ for the Equal-Weight Blend-3, with the number of July sessions available at $H=5$ (`tuning/results/final_eval_july_per_asset.csv`).

| Asset | July sessions | $H=5$ | $H=15$ | $H=30$ |
|---|---:|---:|---:|---:|
| ABR | 21 | 0.4812 | 0.4464 | 0.4937 |
| AMZN | 8 | 0.4271 | 0.3060 | 0.3276 |
| ASML | 21 | 0.4647 | 0.4227 | 0.4374 |
| BA | 16 | 0.4354 | 0.4084 | 0.3211 |
| COIN | 21 | 0.4211 | 0.4216 | 0.3830 |
| GS | 16 | 0.4631 | 0.4586 | 0.4881 |
| NET | 8 | 0.1225 | 0.2844 | 0.3599 |
| NFLX | 21 | 0.4598 | 0.4272 | 0.4542 |
| NIO | 16 | 0.4804 | 0.4253 | 0.4474 |
| NKE | 17 | 0.3760 | 0.4230 | 0.4184 |
| NVDA | 10 | 0.4713 | 0.3819 | 0.4236 |
| TGP | 21 | 0.4916 | 0.4762 | 0.4470 |
| TSLA | 8 | 0.3404 | 0.3998 | 0.4516 |
| UAL | 16 | 0.4409 | 0.4158 | 0.4468 |
| UBS | 21 | 0.4759 | 0.4228 | 0.4229 |
| USX | 8 | 0.4501 | 0.4798 | 0.4185 |
| ZNGA | 16 | 0.4387 | 0.4218 | 0.3907 |

**Per-asset differences.** All 17 assets have positive July $R^2$ for every learned model, which is the strongest single generalization result in the July pass. The spread across assets is nevertheless wide: 0.1225–0.4916 at $H=5$, 0.2844–0.4798 at $H=15$ and 0.3211–0.4937 at $H=30$. NET is the clear outlier at $H=5$ and $H=15$ (0.1225 and 0.2844); TSLA and NKE are next weakest at $H=5$ (0.3404 and 0.3760), and BA and AMZN at $H=30$ (0.3211 and 0.3276). NET, TSLA and AMZN have only 8 July sessions, so their estimates are the least precise. At the other end, ABR, TGP, NIO and GS are consistently strong in $R^2$ terms. No single model dominates per asset: counting the best $R^2$ per asset, Blend-3 wins 3/7/7 assets at $H=5/15/30$, Wave 4 wins 7/6/5, Lasso 4/1/2 and Wave 3 3/3/3. The blend's advantage is therefore a portfolio effect — it is rarely the single best model on a given asset but is the best model on average — not a per-asset dominance.

**Liquid 15 versus TGP/USX.** The configured illiquid pair is TGP/USX, and in July it is a *relative* success but an *absolute* failure. Their per-asset $R^2$ is fully in line with the liquid names (TGP 0.4916 / 0.4762 / 0.4470; USX 0.4501 / 0.4798 / 0.4185, against an Equal-17 average of 0.4259 / 0.4130 / 0.4195), so the models explain their variation as well as anyone's. But their errors are enormous in absolute terms: at $H=5$ TGP's Blend-3 RMSE is 2.2336 and USX's 1.7359, against 0.48 for the liquid pool, and TGP's QLIKE median is 6.2275. This is the Section 4.2 mechanism: TGP and USX have many zero-return windows, so their targets sit at $\log 10^{-5}$ and their squared errors dominate any pooled average. Recomputed on the July rows, the pair accounts for 71.82%, 60.63% and 32.93% of the baseline's pooled July SSE at $H=5,15,30$ (TGP 59.22% + USX 12.60%, 54.61% + 6.02%, and 28.16% + 4.77%; each share is that asset's $n \times \text{RMSE}^2$ over the 17-asset July total), in line with the March–June 74%, 60% and 36% of Section 4.2. The per-asset `bias` field here is $\text{mean}(\hat y - y_{\text{true}})$, so USX's persistent negative bias in July (−0.0708, −0.0663, −0.0682) means *under*-prediction, and TGP's positive bias at $H=5$ (+0.1797) means *over*-prediction. The Equal-17 headline is the right metric here precisely because it does not let these two names dominate the score, and the pooled slice should be read as "mostly TGP and USX" at short horizons.

**Late-IPO COIN.** COIN listed in April 2021, so July is about 2.5 months of history and no longer a true cold start. Its July $R^2$ is 0.4211 / 0.4216 / 0.3830 — at par with the Equal-17 average at $H=5$ and $H=15$, and about 0.04 below it at $H=30$ — with a modest negative bias (−0.0271 / −0.0318 / −0.0321). That is a much better outcome than the April cold-start problem documented in Section 6.3, where Wave 3 routed unseen COIN down arbitrary tree branches; Wave 4's ticker dropout lifted April COIN by +156 / +367 / +76 bps over Wave 3. The July result says the pooled design absorbs a new listing once a few months of its own rows exist, not that it solves the first-day problem.

**Intraday buckets.** Table 8.6 splits July by the Section 6.3 buckets. For Blend-3, midday is the strongest bucket at $H=5$ (0.4571 against 0.4454 at the open), while the open is the strongest at $H=15$ and $H=30$; the close is the weakest at all three horizons. This is not the "opposite" of March–June: the March–June claim that the close was a tree strength referred to Wave 4's *incremental* edge over Lasso (+164 to +259 bps), not to the close's absolute $R^2$. The supported July statement is narrower: midday leads at $H=5$, the open leads at $H=15$ and $H=30$, and the March–June close-tree premium weakens and largely disappears in July (next paragraph).

**Table 8.6.** July 2021 Equal-17 $R^2_{\text{OOS}}$ by intraday bucket (`tuning/results/final_eval_july_regime.csv`).

| $H$ | Bucket | Blend-3 | Lasso | Wave 4 |
|---:|---|---:|---:|---:|
| 5 | `open_60m` | 0.4454 | 0.4329 | 0.4452 |
| 5 | `midday` | 0.4571 | 0.4493 | 0.4572 |
| 5 | `close_60m` | 0.3236 | 0.3233 | 0.3198 |
| 15 | `open_60m` | 0.4972 | 0.4834 | 0.4890 |
| 15 | `midday` | 0.4070 | 0.3945 | 0.4049 |
| 15 | `close_60m` | 0.4053 | 0.3901 | 0.4000 |
| 30 | `open_60m` | 0.6549 | 0.6432 | 0.6486 |
| 30 | `midday` | 0.3901 | 0.3677 | 0.3896 |
| 30 | `close_60m` | 0.3581 | 0.3467 | 0.3442 |

The tree edge over Lasso survives at the open and at midday at every horizon, but it disappears at the close: Wave 4 is *below* Lasso at $H=5$ (0.3198 against 0.3233) and $H=30$ (0.3442 against 0.3467), and ahead only at $H=15$ (0.4000 against 0.3901). Where the edge exists it is smaller at the open (+123 / +56 / +54 bps at $H=5/15/30$) than the March–June +304 bps at $H=5$ and $H=15$, and it is largest at midday at $H=30$ (+219 bps). The close bucket is weak for *all* models in July (0.32–0.41), which is consistent with the July late-afternoon over-prediction of 0.05–0.10 noted in Section 5.5: the models were too high into the close, and no family fixed it. One month and 21 sessions cannot tell us whether that is a July-specific level shift or a durable weakness; it should be treated as an open item, not as a refutation of the March–June regime result.

**Volatility regimes.** July sessions split into three terciles of seven days each. Table 8.7 reports the Equal-17 $R^2$ and the mean liquid-15 residual $y_{\text{true}} - \hat y$ by regime (positive = under-prediction).

**Table 8.7.** July 2021 by session-volatility tercile (`tuning/results/final_eval_july_vol_regime.csv`).

| $H$ | Calm $R^2$ | Normal $R^2$ | Turbulent $R^2$ | Calm resid | Normal resid | Turbulent resid |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.4410 | 0.4175 | 0.4520 | −0.0300 | +0.0138 | +0.0330 |
| 15 | 0.4156 | 0.4091 | 0.4177 | −0.0343 | +0.0048 | +0.0292 |
| 30 | 0.4297 | 0.4118 | 0.4283 | −0.0440 | −0.0015 | +0.0267 |

Turbulent days are the *easiest* in relative terms (highest $R^2$ at every horizon) and normal days the hardest, but the more important pattern is the residual sign: the models over-predict calm days by 0.030–0.044 and under-predict turbulent days by 0.027–0.033. That is the same direction as the March–June linear bias (over-prediction of −0.016 to −0.024 on calm days, under-prediction of +0.04 to +0.06 on turbulent days, Section 5.4.1), with July's calm-day over-prediction somewhat larger and its turbulent-day under-prediction smaller. It says the models still react too little to a day-level volatility shift: they pull toward the asset's usual level. The regime labels are reporting strata computed from realized July volatility, not predictors, so this is a diagnostic and not a causal claim.

### 8.3 Answers to Core Research Questions (Assignment §8)

**1. Horizon predictability: how does predictability change from $H=5$ to $H=15$ and $H=30$?**
Absolute predictability improves with the horizon, but the *relative* gain over the historical benchmark does not. In July the baseline's own RMSE falls from 0.8638 to 0.4315 to 0.3117, and its rank correlation rises from 0.4718 to 0.6498 to 0.7104: at 30 minutes, past realized volatility is already a good forecast. The learned models' Equal-17 $R^2$ is almost flat across horizons (Blend-3: 0.4259 / 0.4130 / 0.4195), and March–June shows the same U-shape (0.4502 / 0.4034 / 0.4125), with $H=15$ the weakest relative point at both times. The reason is the noise floor in Section 4.2: five one-minute returns are a very noisy target and the baseline is correspondingly poor, so the short horizon offers the most room for improvement while remaining the hardest in absolute terms. Practical reading: longer horizons are easier to forecast in absolute terms, but a naive RV benchmark already captures most of that gain; the model's value added is concentrated at short horizons.

**2. Value of quote/liquidity data: do quote, spread, imbalance and midpoint-RV features improve forecasts over trade-only predictors?**
Yes for spread/liquidity and midpoint RV, no for order-flow imbalance — but the increments are modest and horizon-dependent. The March–June family ablation (Table 5.8) gives the liquidity/spread family unique value at every horizon: dropping and refitting raises out-of-sample MSE by 0.48%, 1.46% and 1.73% at $H=5,15,30$, with the permutation index at 0.61%, 2.92% and 3.54%, so its contribution grows with the horizon. Of the 28 columns `dataset-v4` added to the linear basis, the 30-minute midquote RV is one of only two with measurable unique value (+0.23% at $H=15$ and $30$); the other is the 5-day mean of daily log RV. Order-flow imbalance contributes 0.00% at every horizon, and it is one of the five families the linear model can drop at no cost (Section 5.4.2). A within-Lasso check of the trees' 173-column basis, which adds raw/unlogged scale, term-structure and signed-gap columns, moves the Lasso rule score by only +0.00197, with no significant Diebold–Mariano test and 0.999 forecast correlation (Section 5.5, item 6). July cannot isolate the trade-only versus quote-augmented contrast, because only the frozen full-feature models were scored; the claim rests on the March–June ablations, and it is "real but small", not "quote data transforms the forecast".

**3. Pooling versus per-asset modeling: does pooling with asset effects and normalization beat per-asset models?**
Yes, and the advantage grows with the horizon. In the March–June linear comparison (Tables 5.3 and 5.3b) pipeline (iii), pooled with asset effects, is the chosen design: Equal-17 $R^2$ is 0.439 / 0.388 / 0.401 for the Lasso, against 0.438 / 0.376 / 0.370 per asset, and per-asset OLS collapses to 0.316 / 0.146 / 0.027. For trees the gap is much larger: on matched single-seed fits excluding April COIN, per-asset XGBoost scores 0.4300 / 0.3366 / 0.3072 against pooled Wave 3 at 0.4480 / 0.3952 / 0.4014, i.e. pooling is worth +180 / +586 / +943 bps (Section 6.3). The mechanism is sample size and shared dynamics: overlapping forward targets cut the effective independent sample per asset, while pooling estimates the common volatility dynamics on 17 times more rows and lets asset effects absorb each asset's level. July cannot re-run the comparison — only the pooled frozen models were scored — but it is consistent with it: every one of the 17 assets has positive $R^2$ under the pooled models, including the illiquid names and COIN.

**4. Linear versus non-linear models: where do tree ensembles beat penalized linear models, and where do linear models match or lead?**
Trees beat Lasso where intraday regime interactions and short-horizon non-linearity matter, and tie where volatility is persistent and close to linear. March–June is the cleaner evidence: Wave 4 beats Lasso by +108 bps at $H=5$ ($t=+4.44$) and +108 bps at $H=15$ ($t=+2.74$), but only +7 bps at $H=30$ ($t=+0.14$, a tie) (Table 6.2). The regime split explains where: trees lead at the open (+304 bps at $H=5$ and $H=15$) and the close (+164 to +259 bps), while Lasso's smooth global shrinkage edges standalone trees in calm midday at $H=30$ (Section 6.3). July reproduces the direction but weakens the standalone claim: Wave 4's point estimate over Lasso is +53 / +95 / +170 bps, yet the nominal Equal-17 DM $p$-values are 0.061 / 0.110 / 0.077, so only the pooled $H=5$ comparison is significant. The blend is the more robust way to bank the non-linear premium: Blend-3's margin over Lasso is +61 / +126 / +196 bps and nominally significant at all three July horizons ($p=0.014$ / 0.022 / 0.026; pooled $<0.0001$ / 0.018 / 0.036), although with ten preregistered pairs per horizon only the $H=5$ pooled comparison survives a Bonferroni $0.005$ threshold; on March–June the blend is +113 / +152 / +112 bps. The honest summary is "non-linearity adds a small, real, short-horizon premium that is best harvested by blending", not "trees dominate linear models".

**5. Cross-asset generalization (LOAO): how well do pooled models transfer to unseen assets and to new IPOs like COIN?**
Well, with the level being the main asset-specific cost. The transfer evidence is the March–June leave-one-asset-out run, which holds out each asset in turn at the nested penalty: every one of the 17 held-out assets beats the baseline in both variants and at every horizon, and the transfer cost is 0.007–0.013 in $R^2$ with no asset information and only 0.002–0.005 when the held-out asset's own past means are used (Table 5.4). The largest gaps are NIO (−0.04 to −0.05 at $H=15$ and $30$) and ASML (−0.03 to −0.05 without asset information). July is an **out-of-time lockbox, not an unseen-asset test**: all 17 assets were represented in training and COIN contributed April–June rows, so the positive July per-asset $R^2$ under every learned model (NET the weakest at 0.1225 at $H=5$) supports temporal robustness but does not independently corroborate the LOAO result. July COIN scores 0.4211 / 0.4216 / 0.3830, at par with the Equal-17 average at $H=5$ and $H=15$ and about 0.04 below it at $H=30$, but that is a late-IPO check after roughly 2.5 months of history, not a cold-start test; the cold-start evidence is April, where Wave 4's ticker dropout improved COIN by +156 / +367 / +76 bps over Wave 3 (Section 6.3). So March–June LOAO is what shows transfer to unseen assets, and April is what shows the design absorbs a new listing; July shows only that the frozen models hold up out of time.

**6. Practical trading/risk implications and limitations.**
The forecasts are usable as volatility inputs but not as a standalone trading system, and the limitations are as important as the gains.
- **Latency is the binding operational constraint.** At $H=15$ the fitted model keeps 93% of its $R^2$ with 5-minute-old features, 79% at 15 minutes and 55% at 30 minutes; after 60 minutes it is worse than the fresh baseline at $H=15$ and $H=30$ (Table 5.10). A one-minute delay costs under 0.01 in $R^2$, a 15-minute delay costs 0.03–0.10. Any deployment must refresh features intraday; a once-daily refresh is not viable at these horizons.
- **Risk use must respect the regime bias.** The models over-predict calm days by 0.03–0.04 and under-predict turbulent ones by about 0.03 on the log scale in July (Table 8.7), the same direction as March–June. That is exactly the wrong error for a risk limit: the model under-states volatility when markets get turbulent. A production risk overlay should add a regime or market-factor adjustment, or blend with a fast market-volatility signal, rather than use the point forecast directly.
- **Illiquid names need separate treatment.** TGP and USX have large absolute errors and heavy QLIKE tails (TGP median QLIKE 6.2275 at $H=5$) despite competitive $R^2$. Position sizing or margin rules based on these forecasts should use the liquid-15 model and treat the illiquid pair as a separate, wider-uncertainty case.
- **The classifier is conservative, not calibrated.** At $p \ge 0.5$ it flags only 0.5–1.5% of intervals in July at precision 0.66–0.82. Its probabilities remain S-shaped and too moderate, as in March–June: at $H=5$ a predicted 0.14 is realized 0.02 and a predicted 0.54 is realized 0.64 (`tuning/results/final_eval_july_calibration.csv`). A trading or alerting rule would need a recalibration fitted on training months and a transaction-cost study; neither is part of this report, and no P&L backtest is claimed.
- **The evidence is one market regime.** July is 21 sessions of a single 2021 regime, four assets have only 8 of those sessions, and the official July comparison used one scoring pass over the frozen lineup. Per-asset July estimates and July DM tests have limited precision, the Equal-17 and pooled slices can rank models differently when TGP/USX dominate, and the regime buckets are reporting strata rather than causal treatments. The durable conclusions are the ones that agree across March–June and July: the learned models beat the historical baseline by a wide margin, the blend is the most robust specification, pooling with asset effects beats per-asset fitting, and non-linearity pays mainly at short horizons and around regime transitions.

**Final ensemble, Blend-4: a zero-shot foundation model as a fourth blend component (added after the official pass, outside the frozen lineup).** After the official July pass we tested whether a pretrained time-series foundation model, Chronos-3 small (Amazon Web Services, 2026), adds information to the frozen Equal-Weight Blend-3. Chronos is not trained on our data (zero-shot). For each asset it reads the last 385 points of its own log-RV series on a clock grid (every $H$ minutes, through the 16:00 close), plus six of our features, and all 17 assets at the same minute are forecast together. The rule, which we call **Blend-4** and adopt as our final ensemble, is 95% Blend-3 (31.67% each to Lasso, Wave 3 and Wave 4) plus 5% Chronos, scored on the full clock grid (a forecast every $H$ minutes from 09:30 + $H$ to 16:00 − $H$, every asset and session) with the published forecasts of the three models (`experiments/chronos/`).

| $H$ | Period | Rows | Chronos alone | Blend-3 | Gain of Blend-4 over Blend-3 | 95% interval (days resampled) |
|---:|:---|---:|---:|---:|---:|---:|
| 5 | March–June | 109,648 | 0.428 | 0.451 | +6.0 bps | +4.3 to +8.1 |
| 15 | March–June | 35,579 | 0.399 | 0.417 | +22.7 bps | +18.9 to +27.3 |
| 30 | March–June | 17,064 | 0.450 | 0.473 | +29.4 bps | +23.8 to +35.8 |
| 5 | July (post-hoc) | 20,405 | 0.412 | 0.417 | +21.9 bps | +2.5 to +46.1 |
| 15 | July (post-hoc) | 6,625 | 0.383 | 0.419 | +11.8 bps | +2.7 to +23.2 |
| 30 | July (post-hoc) | 3,180 | 0.456 | 0.490 | +18.6 bps | +8.0 to +30.7 |

- **The gain is small but consistent.** Every interval is above zero, March–June is positive in every month at every horizon, and the gain is the same order as the Wave 3 → Wave 4 tuning refinement (+20 / +40 / +4 bps).
- **Chronos alone is close to our models but not better.** Its errors are highly correlated with Blend-3's (0.93–0.97), so the gain is modest diversification.
- **RMSE barely moves.** Pooled RMSE of log volatility changes by −0.24% / −0.13% / +0.08% at $H = 30 / 15 / 5$ in March–June, and by −0.15% / −0.05% / +0.05% in July. At $H = 5$ Chronos improves 15 of the 17 assets, but pooled RMSE is dominated by the two illiquid names (TGP, USX), whose errors are about five times larger and which Chronos does not help; Equal-17 $R^2$ weights each asset equally.
- **Post-hoc July.** The July rows apply the same rule to the frozen July forecasts of the three models after the official single pass, so they are post-hoc and do not replace the official July results in Sections 8.1–8.2: Blend-3 remains the official single-pass July result, and Blend-4 is our final ensemble.
- **Caveats.**
  - *Screening, not a clean holdout.* Only the 5% weight was set before any Chronos result (in the first version of PR #96). The six features, pooled batching, the clock grid and the 385-point context were chosen while screening variants on March–June, so the March–June gains are screened in-sample rather than a clean holdout, and the July rows are post-hoc.
  - *Pretraining overlap.* Chronos-3 was released in 2026 and pretrained on large public time-series collections that may include 2021 market data. Zero-shot rules out training on our data, not that the model saw similar or even the same series from these months, which would flatter both periods.
  - *Coverage.* 28–30 grid rows per horizon have no Chronos forecast: COIN on its first one to three sessions after its 14 April listing, before it has the 32-point minimum context. Both blends are scored without them; every other row is covered.
  - *Corrected errors.* Two errors in earlier versions of this test were found in review and corrected before these numbers were produced: cross-series batching that leaked later data (PR #96's first version), and dropping the 16:00 close from the context series. Feeding 17–18 features instead of six changed the gain by under 1 bp on a sample.

![Gain in Equal-17 OOS R² from blending 5% zero-shot Chronos-3 small into Equal-Weight Blend-3 on the full clock grid. Left: by horizon for March–June and for July (hatched; post-hoc, after the official single pass), with 95% intervals from resampling trading days. Right: the same gain by month.](../figures/eval_chronos_blend_gain.png)
