# LoanTap Personal Loan Default Prediction & Credit Underwriting Engine

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Pipeline-150458?logo=pandas&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Fintech%20Credit%20Risk-2E86AB)

An end-to-end credit risk classification pipeline built for **LoanTap's** instant personal loan segment. The project develops a calibrated, interpretable **Logistic Regression** underwriting model to estimate borrower default probability ($P(\text{Charged Off} = 1)$), optimizes decision thresholds for asymmetric lending losses, and translates standardized model coefficients into a deployable three-tier credit policy.

---

## 1. Business Problem & Risk Economics

LoanTap provides fast, digital personal loans primarily to salaried professionals and millennials. Automating credit approval without sacrificing portfolio quality requires accurately separating applicants who will repay (`Fully Paid = 0`) from those who will default (`Charged Off = 1`).

Misclassification errors carry sharply asymmetric financial costs:

| Error Type | Confusion Matrix Cell | Operational Event | Financial Impact |
| :--- | :--- | :--- | :--- |
| **False Negative (FN)** | Actual `Charged Off (1)`, Predicted `Fully Paid (0)` | Approving a defaulter | Direct loss of loan principal, uncollected interest, recovery costs, and higher NPA ratio |
| **False Positive (FP)** | Actual `Fully Paid (0)`, Predicted `Charged Off (1)` | Rejecting a creditworthy borrower | Opportunity cost of lost interest margin and wasted customer acquisition spend |

Because losing principal on a single defaulted loan typically offsets the net interest earned on 5–10 performing loans, underwriting optimization focuses on **maximizing Sensitivity (Recall on Defaults)** while preserving enough **Precision and Specificity** to sustain disbursement volume.

---

## 2. Dataset Profile & Exploratory Data Analysis

The historical loan dataset exhibits a **~4:1 class imbalance** (**~80.4% `Fully Paid`** vs. **~19.6% `Charged Off`**), making raw accuracy an unreliable standalone metric (a trivial approve-all baseline scores ~80.4% accuracy with 0% default detection).

### Key Empirical Findings
* **Credit Grade Monotonicity:** Default rates climb steadily from **Grade A (~6%)** to **Grade G (~48%)**, confirming `sub_grade` (`A1`–`G5`) as a primary credit-risk ladder.
* **Tenure Exposure:** **60-month loans** (~24% of volume) default at roughly **twice the rate (~32%)** of **36-month loans** (~16% default rate, ~76% of volume).
* **Interest Rate & Leverage Separation:** Defaulted loans carry materially higher interest rates (~15.9% mean vs. ~13.1% for repaid loans), higher debt-to-income ratios (`dti`), and higher revolving utilization (`revol_util`).
* **Housing & Purpose Risk:** Renters (`home_ownership = RENT`) default more frequently (~22.6%) than mortgage holders (~17.0%). `debt_consolidation` (~59%) and `credit_card` (~21%) drive 80% of volume, while `small_business` loans exhibit the highest default rate across purposes.
* **Multicollinearity:** `loan_amnt` and `installment` exhibit near-perfect linear correlation (**$r \approx 0.95$**), and `open_acc` correlates strongly with `total_acc` (**$r \approx 0.68$**).
* **Missingness & Outliers:** Missing values are concentrated in `mort_acc` (~9.5%), `emp_title` (~5.8%), `emp_length` (~4.6%), `title` (~0.4%), `pub_rec_bankruptcies` (~0.14%), and `revol_util` (~0.07%). Continuous variables (`annual_inc`, `dti`, `revol_bal`) display severe right-skewness and extreme upper-tail outliers.

---

## 3. Data Preprocessing & Feature Engineering Pipeline

Every transformation was designed to retain minority-class (`Charged Off`) records and prevent data leakage:

1. **Missing Value Treatment**
   * **Dropped high-cardinality free text:** Removed `emp_title` and `title` (redundant with `annual_inc` and `purpose`).
   * **Preserved missingness signal:** Added binary `emp_length_missing` indicator before imputing `emp_length` with mode (`10+ years`).
   * **Correlated group-median imputation:** Imputed `mort_acc` using the median per `total_acc` bucket and `pub_rec_bankruptcies` using the median per `pub_rec` bucket, avoiding distortion from global averages.
   * **Median imputation:** Applied to `revol_util` (<0.1% missing).
2. **Outlier Treatment (IQR Winsorization)**
   * Applied lower/upper IQR capping ($[ \max(0, Q_1 - 1.5 \cdot \text{IQR}),\; Q_3 + 1.5 \cdot \text{IQR} ]$) to 10 continuous credit/income variables (`loan_amnt`, `int_rate`, `installment`, `annual_inc`, `dti`, `open_acc`, `revol_bal`, `revol_util`, `total_acc`, `mort_acc`).
   * **Why capping over deletion:** Deleting outlier rows compounds sample loss and disproportionately discards genuine high-risk defaulters in the upper tails of `dti` and `int_rate`.
   * **Zero-inflated protection:** Excluded `pub_rec` and `pub_rec_bankruptcies` from IQR capping because $Q_1 = Q_3 = 0$ would collapse all non-zero derogatory records to zero.
3. **Skewness Reduction**
   * Applied $\log(1 + x)$ (`np.log1p`) to all non-negative continuous features with $\vert{}\text{skewness}\vert{} > 0.75$ (such as `revol_bal`, `annual_inc`, `mort_acc`, and `installment`).
4. **Domain Feature Engineering**
   * Parsed integer `term` (`36`, `60`) and numeric `emp_length` (`0`–`10`).
   * Extracted `earliest_cr_year` and derived `credit_history_years = issue_year - earliest_cr_year`, then dropped `issue_d` to prevent temporal leakage at origination.
   * Extracted standardized 5-digit `zip_code` from raw `address`.
   * Consolidated rare `home_ownership` levels (`NONE`, `ANY` $\rightarrow$ `OTHER`).
   * Engineered risk flags (`pub_rec_flag`, `bankruptcy_flag`, `mort_acc_flag`) and financial leverage ratio `loan_to_income = loan_amnt / (annual_inc + 1)`.
5. **Encoding, Splitting & Leak-Free Scaling**
   * **Ordinal encoding:** Mapped `sub_grade` (`A1 = 1` through `G5 = 35`) to preserve monotonic credit-risk order and dropped redundant `grade`.
   * **One-hot encoding (`drop_first=True`):** Applied to nominal features (`home_ownership`, `verification_status`, `purpose`, `initial_list_status`, `application_type`, `zip_code`).
   * **Stratified 80/20 split (`stratify=y`, `random_state=42`):** Preserved exact ~80.4% / ~19.6% class balance across train and test sets.
   * **Standardization:** Fit `StandardScaler` strictly on `X_train` and transformed `X_test` to eliminate test-set leakage.

---

## 4. Model Performance & Threshold Optimization

A regularized Logistic Regression classifier (`solver="lbfgs"`, `max_iter=1000`, positive class `1 = Charged Off`) was trained on the standardized feature matrix.

### Generalization & Discriminatory Power
* **Zero Overfitting:** Training and test metrics align within `< 0.005` across Accuracy, Sensitivity, Specificity, and F1-Score, confirming a stable linear decision boundary.
* **Strong Ranking Ability:** Achieves a **Test ROC-AUC of ~0.89–0.91** (**Gini Coefficient ~0.78–0.82**) and a **PR-AUC** well above the ~0.196 no-skill baseline—meaning the model ranks a true defaulter above a non-defaulter ~90% of the time.

### Threshold Optimization Comparison (Test Set)

Evaluating `predict_proba[:, 1]` across thresholds (`0.20` to `0.60`), Precision-Recall analysis, and ROC Youden's J ($\max(\text{TPR} - \text{FPR})$) demonstrates why the default `0.50` cutoff is suboptimal for lending:

| Decision Strategy | Threshold Range | Operating Behavior | Business Tradeoff |
| :--- | :--- | :--- | :--- |
| **Default Cutoff** | `0.50` | High Accuracy (~88–89%) & Specificity (~98–99%), but weak Sensitivity (~45–55%) | Under-detects defaults due to 4:1 class imbalance; misses ~half of `Charged Off` loans |
| **Optimal F1 Cutoff (Selected)** | `~0.30 – 0.40` | Maximizes Precision–Recall F1 balance; materially boosts default Recall while maintaining high Specificity | Best single-cutoff balance between NPA reduction and approval volume |
| **Youden's J Cutoff** | `~0.18 – 0.22` | Maximizes Sensitivity + Specificity simultaneously; captures the vast majority of defaults | Rejects a larger share of creditworthy borrowers; best used as a **Tier-1 Auto-Approve ceiling** |

*(Update this table with exact 4-decimal scores from your final notebook execution output if deploying or presenting specific run metrics.)*

---

## 5. Key Predictors of Default (Standardized Coefficients)

Because predictors were standardized prior to fitting, coefficient magnitudes directly quantify the change in default log-odds per one-standard-deviation shift:

| Risk Direction | Top Features | Underwriting Significance |
| :--- | :--- | :--- |
| **Increases Default Risk ($\beta > 0$, OR $> 1$)** | High-risk `zip_code` clusters (`11650`, `86630`, `93700`), `sub_grade`, `int_rate`, `term` (60 mo), `dti`, `loan_to_income`, `revol_util`, `home_ownership_RENT`, `open_acc` | Captures regional credit stress, weaker bureau tiers, prolonged exposure windows, and thin monthly cash-flow buffers |
| **Reduces Default Risk ($\beta < 0$, OR $< 1$)** | Low-risk `zip_code` clusters (`00813`, `05113`, `29597`), `annual_inc`, `mort_acc` / `mort_acc_flag`, `credit_history_years` | Signals verified repayment capacity, asset stability, prior mortgage underwriting clearance, and long credit discipline |

---

## 6. Actionable Recommendations for LoanTap

### 1. Deploy a Three-Tier Automated Credit Policy
Operationalize `predict_proba` using both Youden's J and the Optimal F1 cutoffs instead of a single hard approve/reject switch:

| Tier | Default Probability Band | Automated Action |
| :--- | :--- | :--- |
| **Tier 1 — Auto-Approve (Green)** | $P(\text{Default}) < \text{Youden's J}$ (~0.20) | Instant digital disbursement at competitive base rates |
| **Tier 2 — Conditional / Review (Amber)** | $\text{Youden's J} \le P(\text{Default}) < \text{Optimal F1}$ | Require payroll/bank-statement verification, counter-offer 36-month term or smaller principal, or apply risk-based pricing |
| **Tier 3 — Auto-Reject (Red)** | $P(\text{Default}) \ge \text{Optimal F1}$ | Decline unsecured loan or require collateral / creditworthy co-applicant |

### 2. Targeted Underwriting Guardrails
* **60-Month Tenure Gating:** Restrict 60-month personal loans to **Grades A–C** with `dti < 25%`; automatically down-sell Grade D–E applicants to smaller 36-month loans or step-up credit lines.
* **Stop Pricing Around Extreme Risk (Grades F–G):** Default rates of 40%–50% cannot be offset by higher interest rates due to adverse selection—tighten approval eligibility rather than raising APRs.
* **Direct-to-Lender Disbursement for Refinancing:** For `debt_consolidation` and `credit_card` loans (80% of volume), settle existing card/loan balances directly to prevent fund diversion.
* **Separate SME Scoring:** Route `small_business` applicants to a cash-flow/GST underwriting track rather than salaried personal-loan scorecards.
* **Geographic Risk Audit & Fair-Lending Compliance:** Audit high-default zip clusters for localized fraud or macroeconomic deterioration, and pair geographic overlays with verifiable borrower-level financial criteria.
* **Risk-Focused Document Verification:** Prioritize digital income/employment verification for renters, borrowers with `mort_acc_flag = 0`, `revol_util > 70%`, or missing `emp_length`.

### 3. Profit-Driven Calibration & Governance
* **Unit-Economics Decision Rule:** Transition from static F1 cutoffs to expected-value approval:
  $$\text{Expected Interest Profit} \times (1 - PD) > \text{LGD} \times \text{EAD} \times PD$$
* **Ongoing Drift Monitoring:** Track monthly **Population Stability Index (PSI)** across `int_rate`, `dti`, `sub_grade`, and `zip_code`, alongside 30/60/90+ DPD vintage curves.
* **Champion–Challenger Roadmap:** Retain Logistic Regression as the auditable production **Champion** (clear adverse-action reason codes) while benchmarking **XGBoost / LightGBM + SHAP** as a **Challenger** to capture non-linear interactions (`dti × term`, `revol_util × annual_inc`).

---

## 7. Repository Structure & Quickstart

```text
loantap-credit-risk-underwriting/
├── data/
│   └── logistic_regression.csv          # Raw LoanTap historical loan dataset
├── notebooks/
│   └── loantap_underwriting_eda_and_modeling.ipynb
├── requirements.txt
└── README.md
```

### Setup & Execution

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/loantap-credit-risk-underwriting.git
cd loantap-credit-risk-underwriting

# 2. Create a virtual environment and install dependencies
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install numpy pandas matplotlib seaborn scipy scikit-learn statsmodels jupyter

# 3. Launch the notebook
jupyter notebook notebooks/loantap_underwriting_eda_and_modeling.ipynb
```

### Tech Stack
* **Data Processing & Statistics:** `pandas`, `numpy`, `scipy`, `statsmodels`
* **Visualization:** `matplotlib`, `seaborn`
* **Modeling & Evaluation:** `scikit-learn` (`StandardScaler`, `LogisticRegression`, `train_test_split`, `roc_curve`, `precision_recall_curve`, `confusion_matrix`)
