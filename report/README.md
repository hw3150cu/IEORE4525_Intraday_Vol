# IEOR 4525 Final Project Report — Parallel Write-Up Workspace

**Team "ML Research" · Professor Daniel Bienstock · IEOR 4525 (Fall 2026)**
**Title:** *Forecasting Intraday Volatility: Result Report*

This directory houses the modular Markdown source of the final project report so every team member can draft and submit PRs **in parallel with zero merge conflicts**. Matthew's original Word drafts (`V1.docx`, `V2.docx`) from `Project-Report` are preserved untouched in `report/archive/`, and `sections/02_data_cleaning.md` is seeded directly from `V2.docx`.

---

## Section Ownership & Parallel Workflow

| File | Section | Owner(s) | Status | Key Source Artifacts |
|---|---|---|---|---|
| `sections/01_introduction.md` | 1. Introduction & Problem Formulation | Matthew / Team | 🟡 scaffolded | `intraday_project.pdf`, `README.md` |
| `sections/02_data_cleaning.md` | 2. Data Cleaning Procedure | Matthew | 🟢 seeded from `V2.docx` | `intraday_vol/data/cleaning.py`, `docs/dataset.md` |
| `sections/03_feature_engineering.md` | 3. Feature Construction & Selection | Hao, Cheryl | ✅ done (3.1–3.3 complete) | `docs/features.md`, `docs/feature_appendix.md`, `papers/README.md`, `regression/validation/` |
| `sections/04_validation_and_baselines.md` | 4. Validation Protocol & Historical-Vol Baseline | Myron, Matthew | 🟡 4.2 ✅ merged (PRs #41/#48); 4.1 pending | `intraday_vol/validation/walk_forward.py`, `baseline/baseline_report.pdf` |
| `sections/05_linear_models.md` | 5. Linear Models: OLS, Ridge & Lasso | Myron, Cheryl | ✅ done (5.1–5.5 merged PRs #41/#42/#48) | `regression/regression_report.pdf`, `regression/v4/results/`, `regression/validation/` |
| `sections/06_tree_models_and_tuning.md` | 6. Non-Linear Models (XGBoost), Tuning & Additional Comparisons | Adam, Hao | 🟡 6.1 pending (Adam, PR #37); 6.2–6.4 ✅ merged (Hao, PR #75: Waves 1–4 + Per-Asset + Blend) | `xgb_baseline/results/`, `tuning/results/`, `models-v1`/`models-v2` |
| `sections/07_classification_model.md` | 7. Classification Using AdaBoost | Matthew | 🟡 draft; fixes requested in Issue #71 | `Classification-Task-V2` branch, Tables 4.2 & 5.5 |
| `sections/08_neural_network_experiment.md` | 8. Experimental Realized Volatility Prediction Using Neural Network Framework | Matthew | 🟡 outline only | — |
| `sections/09_final_evaluation_and_discussion.md` | 9. Final Evaluation, Research Questions & Discussion | Matthew, Team | 🟡 scaffolded | July 2021 lockbox eval, DM tests, assignment §8 #1–#6 |
| `sections/10_appendix_features.md` | Appendix A. Feature Architecture, Formulas & Worked Example | Hao | ✅ done | `docs/features.md`, `analysis/*.csv`, `dataset-v4` (Jan–Feb) |
| `sections/11_references_and_ai_disclosure.md` | 11. References & AI Usage Disclosure | Team | 🟡 §11.3 AI lines from Matthew (cleaning), Hao, Cheryl, Myron ✅; Adam's & Matthew's (classification/assembly) lines and §11.1 bibliography formatting pending | `papers/README.md`, `schedule.md` |

---

## How to Contribute Without Merge Conflicts

1. **Pull latest `main` and create a section branch**:
   ```sh
   git checkout main && git pull --ff-only
   git checkout -b report/<your-section-name>
   ```
2. **Edit only your assigned file(s)** under `report/sections/` (do **not** edit `.docx` files directly in Git — binary files cannot auto-merge).
3. **Add figures** to `report/figures/` using a track prefix to prevent filename collisions:
   - `clean_*.png/pdf` (data cleaning)
   - `feat_*.png/pdf` (feature diagnostics / screening)
   - `base_*.png/pdf` (historical-vol baseline)
   - `reg_*.png/pdf` (OLS / Ridge / Lasso)
   - `xgb_*.png/pdf` (XGBoost / tuning / comparison models)
   - `eval_*.png/pdf` (cross-model & lockbox evaluation)
   Reference figures with relative paths from `report/sections/` (e.g., `![Caption](../figures/reg_lasso_lambda_curve.png)`) so images render directly on GitHub and in Markdown previews; `report/assemble.py` automatically normalizes `../figures/` → `figures/` when building `report/compiled_report.md`.
4. **Preview the full assembled report locally**:
   ```sh
   python report/assemble.py            # writes report/compiled_report.md (gitignored)
   python report/assemble.py --check    # checks section ordering & local figure links
   ```
   **PDF:** `python report/build_pdf.py` rebuilds `report/IEOR4525_Final_Report.pdf` from the same sections (title page, contents, page numbers, PDF bookmarks). It needs `pandoc` ≥ 3 (for example `pip install pypandoc_binary`) and a Chromium or Chrome binary, found on `PATH` or given as `PANDOC=...` / `CHROME=...`. Sections are read as GitHub-flavoured Markdown, so the PDF matches the GitHub preview. Inside table rows, write absolute values in math as `\lvert x \rvert`: a bare `|` splits the cell, and the build stops with the line number.
   *(Optional Word export via pandoc: `pandoc report/compiled_report.md -o "IEOR 4525 Final Project Report.docx"`.)*
5. **Open a small PR targeting `main`** for your section so teammates can review numbers and citations as sections land.

---

## Reporting Standards (from `intraday_project.pdf`)

- **Shared evaluation slices (Issue #44 / PR #48)**: Report cross-model comparisons across three consistent slices on identical scored rows (`542,690 / 514,190 / 471,440` for `H=5/15/30`):
  1. **All-17 Equal-Weight OOS R²** *(headline cross-track ranking — scale-free `1/17` weight per ticker)*
  2. **All-17 Pooled** *(all 17 tickers row-weighted)*
  3. **Liquid-15 Pooled** *(excludes illiquid `TGP` and `USX`)*
- **Lockbox discipline**: Report **March–June 2021** walk-forward validation metrics separately from **July 2021** lockbox metrics; never tune on July.
- **Required metrics (§7)**:
  - Regression (`H ∈ {5, 15, 30}`): MAE, RMSE, OOS R², QLIKE, Spearman rank correlation.
  - Top-decile classification: PR-AUC, recall at top decile, calibration / Brier score.
  - Breakdowns: per-asset (noting illiquid tickers `ABR`/`TGP` and late IPO `COIN`), time-of-day (`open_60m` / `midday` / `close_60m`), and volatility regime.
- **Statistical testing**: Report Diebold–Mariano tests on daily-averaged squared errors (Newey–West HAC SEs, finite-sample `t` p-values).
- **AI disclosure**: Cite every tool/workflow used in `sections/11_references_and_ai_disclosure.md` and ensure the team can explain all methods and code.
