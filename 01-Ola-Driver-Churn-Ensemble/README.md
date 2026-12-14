# Ola Driver Churn Prediction — Ensemble Machine Learning

## Project Overview

Driver attrition is a major operational challenge for Ola, as drivers can easily stop working or switch to competitors like Uber for better rates. Because acquiring new drivers is significantly more expensive than retaining existing ones, this project builds an end-to-end binary classification pipeline using **Bagging (Random Forest)** and **Boosting (Gradient Boosting)** ensembles to predict driver churn from 2019–2020 monthly panel data.

The model enables Ola to:

* **Score active drivers monthly** to flag high-risk leavers early.
* **Target retention budgets** with tailored incentives, coaching, or grade reviews instead of blanket spending.
* **Profile attrition drivers** across ratings, tenure, business value, and income to improve onboarding and pay progression.



---

## Dataset Summary

* **Raw Data:** 19,104 monthly records across 13 columns with 0 duplicate rows.


* **Unique Drivers:** 2,381 drivers, each with 1 to 24 monthly entries (median: 5 months).


* **Timeframe:** Reporting window from Jan 2019 to Dec 2020 (joining dates: Jan 2013–Dec 2020; last working dates: Dec 2018–Dec 2020).


* **Target Distribution (Driver Level):** 1,616 Left (`1`, 67.9%) vs. 765 Stayed (`0`, 32.1%).


* **Missing Values:** `Age` (61) and `Gender` (52) had minor missingness; `LastWorkingDate` had 17,488 blanks, intentionally preserved to identify active drivers.



---

## Key EDA Insights

* **Quarterly Rating is the strongest churn signal ($r = -0.51$):** Churn drops monotonically from **82%** at Rating 1 to **9%** at Rating 4 (no drivers held a Rating 5). Drivers whose rating improved churned at just **22.9%** compared to **75.8%** for the rest.


* **Churn peaks across the entire first year:** Attrition is **70.3%** at 1–3 months, **78.6%** at 4–6 months, and **79.7%** at 7–12 months, before dropping sharply to **35.6%** after 13+ months.


* **Low business value drives exits:** `Total Business Value` is heavily right-skewed (row skew: 6.97; driver-level skew: 3.36). Drivers with zero or negative lifetime business (30.6% of the base) churn at **77.1%**, versus **41.3%** in the top business quartile.


* **Pay progression is rare but powerful:** Churn falls from **78.4%** in the lowest income quartile to **54.5%** in the highest. Only 43 drivers (1.8%) ever received a raise, and just **7%** of them left.


* **Weak predictors:** `Gender` ($p = 0.69$) and `Education_Level` ($p = 0.47$) show no meaningful relationship with churn, and `City` (29 codes) has only a weak, noisy effect.



---

## Methodology & Pipeline

1. **Date Parsing & Cleaning:** Explicitly parsed mixed date formats (`MMM-YY` as month-first; `Dateofjoining` and `LastWorkingDate` as day-first) and retained 684 records where reporting preceded the joining month for aggregation handling.


2. **KNN Imputation:** Imputed missing `Age` and `Gender` values using `KNNImputer(n_neighbors=5, weights='distance')` on scaled numeric features (excluding `Driver_ID`, dates, and `City`), then rounded back to valid integer codes.


3. **Driver-Level Aggregation:** Collapsed the 19,104 monthly rows into 2,381 unique driver records (first value for static attributes, last/max for evolving attributes, sum for `Total Business Value`, and row count for `Months_Reported`).


4. **Feature Engineering:** Created `target` (presence of `LastWorkingDate`), `Quarterly_Rating_Increased`, and `Income_Increased`.


5. **Encoding & Leakage Prevention:** Dropped `Driver_ID`, `LastWorkingDate`, `Income_First`, and `Quarterly_Rating_First`, and one-hot encoded `City`, `Gender`, and `Education_Level` (`drop_first=True`), producing **40 features**.


6. **Split, Scaling & Resampling:** Performed a stratified 80/20 split (1,904 train / 477 test). Fit `StandardScaler` on the 7 continuous/ordinal features using training data only, then applied `SMOTE(k_neighbors=5)` exclusively to the training set—adding 680 synthetic `Stayed` records for a 50/50 balance while keeping the test set untouched.



---

## Model Performance & Comparison

Both models were tuned using 5-fold Stratified `GridSearchCV` optimizing `roc_auc`.

| Metric (Untouched Test Set, $n = 477$) | Random Forest (Bagging) | Gradient Boosting (Selected) |
| --- | --- | --- |
| **Best Hyperparameters** | `n_estimators=300`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1` | `n_estimators=200`, `learning_rate=0.1`, `max_depth=4`, `subsample=0.85` |
| **Test ROC AUC** | 0.884 | **0.890** |
| **Leak-Free CV ROC AUC (Cautious Estimate)** | ~0.85 | ~0.84 |
| **Recall — Left (Class 1)** | 0.898 | **0.907** |
| **Recall — Stayed (Class 0)** | 0.712 | 0.712 |
| **Macro F1** | 0.811 | **0.817** |
| **PR-AUC — Stayed (Minority Class)** | 0.838 | **0.851** |

(Note: Grid-search CV AUCs of 0.939 for RF and 0.929 for GB were inflated because SMOTE was applied before cross-validation; leak-free CV scores of 0.84–0.85 provide the realistic benchmark.)

### Threshold Tuning & Feature Importance

* **Recommended Threshold (0.37–0.40):** Moving Gradient Boosting from the default `0.50` threshold to `0.37–0.40` lifts leaver recall to **0.93–0.94** with **0.86–0.87** precision, cutting missed leavers from 30 to 22 (at `0.40`) for only 2 additional false positives.


* **Top Predictors:** `Quarterly Rating` (0.293), `Months_Reported` (0.223), and `Total Business Value` account for **59.7%** of impurity-based importance. Permutation importance on the untouched test set confirms `Months_Reported` (0.168), `Quarterly Rating` (0.089), `Total Business Value` (0.049), and `Joining Designation` (0.047) as the primary drivers.



---

## Actionable Business Recommendations

* **Deploy Probability-Based Risk Tiers:** Rank active drivers monthly by predicted churn probability and tier retention offers by risk band to keep false-positive costs low (~29% of stayers are flagged).


* **Intervene on Low/Stagnant Ratings:** Trigger coaching, trip-quality feedback, or mentorship when a driver remains at Rating 1–2, and reward rating improvements with bonuses or badges.


* **Build First-Year Checkpoints:** Schedule structured check-ins, earnings reviews, and milestone bonuses at **months 3, 6, and 12** to cover the peak attrition window.


* **Support Low-Business Drivers:** Flag flat or negative monthly business early to offer peak-hour guidance, better ride allocation, and reviews of cancellation or car-EMI adjustments.


* **Clarify Pay & Promotion Paths:** Review pay-progression criteria to promote deserving drivers sooner, and provide extra onboarding support for younger drivers (age $\le 28$, who churn at 75.5%).



---

## Limitations & Next Steps

* **Feature Leakage in Live Scoring:** `Months_Reported` and cumulative `Total Business Value` span each driver's full observed history, partially encoding tenure/exit; rebuild these as rolling-window features (e.g., last 3 months) for production.


* **Pipeline Refinements:** Move SMOTE inside each CV fold (or test `SMOTENC` / `class_weight='balanced'`), benchmark **XGBoost** and **LightGBM**, and tune thresholds on a dedicated validation split.


* **Additional Data:** Incorporate trip-level metrics (cancellations, idle time, acceptance rate), vehicle/EMI status, competitor city rates, and exit-survey reasons.



---

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Imbalanced-learn (SMOTE)` · `SciPy` · `Matplotlib` · `Seaborn`
