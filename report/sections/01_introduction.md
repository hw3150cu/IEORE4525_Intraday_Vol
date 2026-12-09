## 1. Introduction

Volatility is arguably one of the most important metrics for participants in the stock market. Given the level of institutional and retail activity in the market, the ability to predict volatility can be a useful skill to help navigate potentially turbulent market conditions, make investment decisions, or plan for the future.

The purpose of this project is to use a variety of machine learning techniques that we have covered in class, paired with our own curiosity, "boosted" with AI assistance, to predict the future realized volatility over a future time horizon, `rv_{H}`.

According to the project overview provided via PDF for the project, we are tasked with determining how well we can quantitatively predict the value of `rv_{H}` given a variety of features that we observe. We also conducted an additional classification experiment to complement our research. We employ a variety of machine learning methods covered in our class to answer this key question.

### 1.1 Overview Of Sources & Tools
As part of this project, we used materials, teachings, experience, and knowledge from a variety of sources. We implement these sources across our project code and project report. We also utilized AI for assistance and support to develop our project, and our entire collection of deliverables may include AI assistance, outputs, and input. We also used GitHub, AI tools, Google products, and other resources to complete this project. We acknowledge and give credit for any source used for this project. For further citation detail, see our section on citations towards the end of the report.

### 1.2 Objective & Forecasting Tasks
- **Primary regression task**: Forecast forward log realized volatility $y_{t,H} = \log(\mathrm{RV}_{t,H} + \varepsilon)$ with $\varepsilon = 10^{-5}$ over horizons $H \in \{5, 15, 30\}$ minutes using strictly past one-minute trade and quote information across 17 U.S. equities (regular trading hours 09:30–16:00 ET, January–July 2021).
- **Secondary classification task**: Predict top-decile high-volatility intervals (threshold fitted strictly on training folds).
- **Guiding constraints**: Zero lookahead in cleaning, feature construction, normalization, and validation; expanding monthly walk-forward validation with embargo $\ge H$; one official July 2021 evaluation of the frozen five-model lineup (Section 8). Section 6.1 documents an earlier July run with untuned XGBoost models.

### 1.3 Summary of Key Findings
After implementing a variety of machine learning techniques, we reached the following conclusions, which are discussed in more detail in the accompanying sections:
* Linear machine learning models coupled with rigorous feature engineering can produce useful models for quantitatively predicting `rv_{H}` across different horizons with performance that exceeds baselines.
* AdaBoost models provide poorly in the classification sub-task, while other models produced during the linear regression research perform better.
* Model tuning and construction, as well as feature engineering and selection, are critical to model performance and utility of models for potential regression tasks.

### 1.4 Report Contents

|Item|Section|
|---|---|
|1|Introduction|
|2|Data Cleaning Methodology|
|3|Feature Engineering|
|4|Validation Protocol & Historical-Volatility Baseline|
|5|Linear Models: OLS, Ridge, & Lasso|
|6|Non-Linear Models (XGBoost), Tuning, & Comparisons|
|7|Classification Model (Sub-Task)|
|8|Evaluation Results & Performance Discussion|
|9|Appendix|
|10|References, Disclosures, & Citations|
