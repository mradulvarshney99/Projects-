# Jamboree Education Graduate Admissions Prediction & Counseling Engine

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-OLS%20Regression-3F51B5)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Ridge%20%7C%20Lasso-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Pipeline-150458?logo=pandas&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-EdTech%20%26%20Admissions%20Analytics-2E86AB)

An end-to-end statistical modeling and predictive analytics pipeline built for **Jamboree Education's** overseas graduate admissions platform. The project develops a validated, interpretable **OLS Linear Regression** model (benchmarked against **Ridge** and **Lasso**) to estimate an applicant's graduate admission probability ($\text{Chance of Admit} \in [0, 1]$), rigorously tests all five classical linear regression assumptions, and translates standardized feature coefficients into an interactive "What-If" counseling simulator and a deployable three-tier shortlisting framework (*Safe*, *Target*, and *Ambitious*).

---


An end-to-end Exploratory Data Analysis (EDA) and Linear Regression case study built to estimate graduate admission chances (`Chance of Admit`) for Indian applicants targeting top international and Ivy League universities.

---

## Business Problem

Jamboree Education helps thousands of students prepare for the GRE, GMAT, and SAT and navigate overseas graduate admissions. To power an interactive **Admission Probability Estimator** on their website, this project addresses two core objectives:

1. **Prediction:** Build a well-generalized, interpretable regression model to accurately predict an applicant's `Chance of Admit` (continuous target between `0` and `1`) from their academic and profile credentials.
2. **Inference:** Quantify which applicant factors carry the strongest independent weight in admissions decisions so counselors can deliver data-backed guidance on the highest-ROI levers.

---

## Dataset Overview

The dataset (`Jamboree_Admission.csv`) contains **500 complete applicant records** across **9 columns** with **zero missing values** and **zero duplicate rows**.

| Feature | Type | Observed Range | Description |
| :--- | :--- | :--- | :--- |
| `Serial No.` | Identifier | 1 – 500 | Unique row ID (dropped prior to modeling) |
| `GRE Score` | Continuous | 290 – 340 | Standardized graduate test score |
| `TOEFL Score` | Continuous | 92 – 120 | English proficiency test score |
| `University Rating` | Discrete Ordinal | 1 – 5 | Target university tier |
| `SOP` | Discrete Ordinal | 1.0 – 5.0 | Statement of Purpose strength (0.5 increments) |
| `LOR` | Discrete Ordinal | 1.0 – 5.0 | Letter of Recommendation strength (0.5 increments) |
| `CGPA` | Continuous | 6.80 – 9.92 | Undergraduate GPA on a 10-point scale |
| `Research` | Binary Categorical | 0 or 1 | Research experience (`0` = No, `1` = Yes) |
| `Chance of Admit` | Continuous Target | 0.34 – 0.97 | Probability of graduate admission |

---

## Project Workflow

1. **Exploratory Data Analysis (EDA):** Inspected structure, stripped hidden trailing whitespace in raw headers (`'LOR '`, `'Chance of Admit '`), analyzed univariate distributions/outliers, and mapped bivariate relationships and pairwise correlations.
2. **Data Preprocessing:** Dropped `Serial No.`, verified zero duplicates and zero missing values, retained genuine lower-tail records (`|z| < 3` across all features), performed an **80/20 train-test split** (`random_state=42`), and applied `StandardScaler` strictly on the training set to prevent data leakage.
3. **Model Building:** Fitted an Ordinary Least Squares (OLS) model via `statsmodels` for full statistical inference ($p$-values, $F$-statistic, confidence intervals) and benchmarked against 5-fold cross-validated **Ridge (L2)** and **Lasso (L1)** regression.
4. **Assumption Testing:** Systematically validated all five classical linear regression assumptions (Multicollinearity via VIF, Mean of Residuals, Linearity, Homoscedasticity, and Normality of Residuals).
5. **Evaluation & Business Strategy:** Assessed generalization using MAE, RMSE, $R^2$, and Adjusted $R^2$ on train vs. test sets and translated statistical findings into product and counseling recommendations.

---

## Key Results & Model Diagnostics

### 1. Model Performance (OLS — 80/20 Split)

| Metric | Train Set ($n=400$) | Test Set ($n=100$) | Interpretation |
| :--- | :---: | :---: | :--- |
| **MAE** | ~0.0425 | ~0.0427 | Average error of ~4.3 percentage points |
| **RMSE** | ~0.0594 | ~0.0609 | Low incidence of large misses |
| **$R^2$** | ~0.821 | ~0.819 | Explains ~82% of variance in admission chances |
| **Adjusted $R^2$** | ~0.818 | ~0.805 | Strong generalization; virtually zero overfitting |

*Ridge and Lasso converged to nearly identical Test $R^2$ and RMSE, confirming model stability. Under moderate L1 regularization, Lasso zeroed out `SOP` and `University Rating` first—aligning with OLS $p$-value inference.*

### 2. Linear Regression Assumptions Scorecard

| Assumption | Diagnostic Check | Verdict |
| :--- | :--- | :--- |
| **No Severe Multicollinearity** | Iterative VIF (with constant) | **Pass** — All 7 features have $\text{VIF} < 5$ (max `CGPA` $\approx 4.6\text{–}4.8$) |
| **Mean of Residuals $\approx 0$** | Sample mean of training residuals | **Pass** — $\approx 10^{-16}$ (no systematic bias) |
| **Linearity** | Residuals vs. Fitted + LOWESS | **Pass** — Random scatter around 0 with no curvature |
| **Homoscedasticity** | Scale-Location, Breusch-Pagan, Goldfeld-Quandt, HC3 | **Pass with Caution** — Mild ceiling compression near `1.0`; HC3 robust SEs confirm identical significance |
| **Normality of Residuals** | Histogram/KDE, Q-Q Plot, Shapiro-Wilk | **Approximate Pass** — Bell-shaped core hugging Q-Q diagonal; mild left tail of over-predicted outliers (robust via CLT at $n=400$) |

### 3. Predictor Importance Ranking

1. **CGPA ($p \ll 0.001$):** Dominant predictor (+11 to +12% lift per `+1.0` CGPA).
2. **GRE Score ($p < 0.01$):** Strongest controllable lever for graduates (+2.0 to +2.4% per `+10` pts).
3. **TOEFL Score ($p < 0.05$):** Significant positive contributor (+2.5 to +3.0% per `+10` pts).
4. **LOR ($p < 0.05$):** Strongest independent qualitative signal (+1.5 to +1.8% per `+1.0` rating).
5. **Research ($p < 0.05$):** Independent tie-breaker (+2.4% discrete lift for `Research = 1`).
6. **University Rating & SOP ($p > 0.05$):** Statistically insignificant once core academic scores are controlled for, due to collinear overlap and coarse 1–5 rating scales.

---

## Actionable Business Recommendations

* **Interactive "What-If" Web Calculator:** Deploy the OLS model with live sliders so students can lock their fixed `CGPA` and simulate how raising `GRE`, `TOEFL`, or adding `Research` shifts their odds. Clip outputs strictly to `[0.01, 0.99]` and display a realistic **`±6%` confidence band** categorized into *Safe ($\ge 80\%$)*, *Target ($60\text{–}79\%$)*, and *Ambitious ($<60\%$)*.
* **Automated CRM Lead Routing:** Route high-CGPA / low-GRE users directly into GRE/TOEFL prep funnels, and high-score / low-research users into Admissions Counseling packages.
* **Data Expansion for v2:** Capture **target department/major**, **undergraduate college tier (IIT/NIT vs. Tier-2/3)**, **peer-reviewed publications**, **relevant work experience**, **NLP-scored SOP/resume quality**, and **GRE-optional policy flags** to explain the remaining ~18% variance and eliminate left-tail misses.

---

## Tech Stack

* **Language:** Python 3
* **Data & Numerical:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Modeling & Statistics:** `statsmodels`, `scikit-learn`, `scipy`

---

## Repository Structure

```text
├── Jamboree_Admission.csv             # Raw dataset (500 records, 9 columns)
├── Jamboree_Linear_Regression.ipynb   # Full Jupyter / Google Colab notebook (Stages 1–6)
└── README.md                          # Project documentation and summary
