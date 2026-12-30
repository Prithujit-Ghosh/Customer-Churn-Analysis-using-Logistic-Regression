# Telecom Customer Churn Prediction & Retention Analysis

A data-driven machine learning and statistical modeling project designed to predict telecom customer churn, uncover the key drivers behind customer attrition, and provide actionable insights for targeted retention strategies.

---

## 📌 Problem Statement & Business Context

Customer acquisition in the telecom industry costs **5× to 7× more** than retaining an existing customer. Rather than offering blanket discounts, telecom providers need to identify **high-risk customers** early and understand *why* they are leaving.

This project analyzes customer demographics, account information, billing habits, and subscribed services to:
1. Build an interpretable predictive model for customer churn.
2. Quantify the directional impact of each feature on churn risk.
3. Equip retention teams with clear, segment-level insights.

---

## 📂 Data Overview

The dataset combines three relational tables merged on `customerID`:
- **Churn Data:** Customer ID and target label (`Churn`: Yes/No)
- **Customer Demographics:** `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
- **Internet & Phone Services:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`

### Key Data Quality Fixes
- **Hidden Missing Values:** `TotalCharges` was initially stored as text (`object`) with 11 blank/whitespace entries (`' '`), which standard `isnull()` checks miss. These are converted via `pd.to_numeric(..., errors='coerce')` and handled appropriately.
- **Safe Merging:** Enforced `validate='one_to_one'` on inner joins with row-count assertions to ensure no silent record drops.
- **Feature Hygiene:** Standardized column names, mapped `SeniorCitizen` (`0`/`1` → `No`/`Yes`) for EDA visuals, and checked multicollinearity (VIF) across numeric predictors.

---

## ⚙️ Methodology & Modeling Pipeline

1. **Exploratory Data Analysis (EDA):**
   - Analyzed churn rates across contract types, internet services, payment methods, and customer tenure.
2. **Feature Selection (RFE):**
   - Applied **Recursive Feature Elimination (RFE)** using a baseline scikit-learn `LogisticRegression` estimator to isolate the top **15 high-signal features**.
3. **Statistical Modeling (Statsmodels GLM):**
   - Fitted a **Binomial Generalized Linear Model (GLM) with a Logit link** (`sm.GLM(..., family=sm.families.Binomial())`) on the selected features.
   - Validated feature stability and multicollinearity using **Variance Inflation Factor (VIF)**.
4. **Model Interpretability (SHAP):**
   - Used `shap.LinearExplainer` in **log-odds space** to generate a **SHAP Beeswarm Plot**, translating model weights into clear customer-level risk and retention drivers.

---

## 🔍 Key Insights from SHAP Analysis

Using the tuned GLM Logit model, positive SHAP values indicate **higher churn log-odds (increased risk)**, while negative values indicate **lower churn log-odds (retention)**:

| Driver | Direction | Business Insight |
| :--- | :--- | :--- |
| **`tenure`** | 📉 Lower Risk (High Tenure) | **Strongest retention anchor.** Newer customers exhibit the highest churn risk; early-lifecycle onboarding is critical. |
| **`Contract_Two year` / `One year`** | 📉 Lower Risk | Multi-year commitments strongly reduce churn compared to month-to-month plans. |
| **`InternetService_Fiber optic`** | 📈 Higher Risk | Fiber optic subscribers show elevated churn log-odds, pointing to potential pricing or service-expectation friction. |
| **`InternetService_No`** | 📉 Lower Risk | Phone-only customers have simpler plans and fewer switching triggers. |
| **`TechSupport_Yes`** | 📉 Lower Risk | Active technical support correlates with noticeably better retention. |
| **`PaymentMethod_Credit card (automatic)`** | 📉 Lower Risk | Auto-pay reduces billing friction and lowers attrition. |
| **`PaperlessBilling`** | 📈 Higher Risk | Associated with slightly higher churn risk. |
| **`SeniorCitizen`** | 📈 Higher Risk | Senior subscribers tilt toward higher churn log-odds and may benefit from tailored support or plan reviews. |

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed along with the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels shap
```

### Running the Project
1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Place the raw CSV data files in the designated data directory.
3. Open and run the Jupyter Notebook top-to-bottom:
   ```bash
   jupyter notebook
   ```

---

## 📊 Visualizations Included
- Categorical & numeric churn distribution plots (EDA)
- **SHAP Beeswarm Plot** (`SHAP_Churn.png`) illustrating global feature ranking and directional log-odds impact
