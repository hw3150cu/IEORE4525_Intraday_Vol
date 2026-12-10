# Preliminary July check of the untuned XGBoost (dataset-v3)

These three files are the July 2021 scores of the untuned XGBoost winners from Section 6.1 of the report,
produced once with `xgb_baseline/final_holdout.py` on `dataset-v3` while the evaluation and reporting workflow
was being tested, before any tuning. They were removed from the tuning handoff at the time so that July could not
guide later choices; Section 6.1 discloses the run. They are restored here, unchanged, because the simplified
report (Table 8.2) and the README use them to show where the untuned model stands in July.

- Rows match the official July rows (100,965 / 95,665 / 87,715 at H = 5 / 15 / 30).
- `OOS R2` is the pooled R² over all rows of all 17 assets (the `all_17` slice of
  `tuning/results/final_eval_july_regression.csv`); no equal-weight R² was recorded.
- Recovered from commit `ce58048` of the pre-submission history.
