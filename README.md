# Credit Scoring Model

An end-to-end, leak-free machine learning pipeline and interactive Streamlit web application for predicting individual creditworthiness using historical financial records from the **UCI Statlog (German Credit Data)** dataset.

> **Disclaimer:** This project is an educational machine learning demonstration built for the CodeAlpha Machine Learning Internship using a historical 1994 dataset (monetary values in Deutsche Marks, DM). It is **not** a production financial underwriting or credit-decision system.

---

## 1. Project Overview

Financial institutions rely on credit scoring models to estimate the likelihood that a loan applicant will repay debt obligations on time. This project implements a complete, reproducible tabular classification workflow covering dataset acquisition, quality verification, exploratory data analysis (EDA), domain feature engineering, leak-free preprocessing pipelines, stratified cross-validated hyperparameter tuning across three classification algorithms (**Logistic Regression**, **Decision Tree**, and **Random Forest**), comprehensive evaluation, model serialization, and interactive deployment via Streamlit.

---

## 2. Problem Statement

Given 20 historical financial, credit, employment, and demographic attributes of a loan applicant, predict whether the applicant represents **Good Credit (Low Risk, class `0`)** or **Bad Credit (High Risk / Default, class `1`)**, along with calibrated class probabilities to support transparent risk-tiering.

---

## 3. Objectives

- Acquire, decode, and verify the integrity of the UCI Statlog German Credit dataset.
- Perform Exploratory Data Analysis (EDA) to uncover class imbalance, feature distributions, and default drivers.
- Design leak-free scikit-learn preprocessing pipelines with missing-value imputation, ordinal/nominal encoding, numerical scaling, and domain-specific feature engineering.
- Train, tune, and benchmark Logistic Regression, Decision Tree, and Random Forest classifiers using 5-fold Stratified Cross-Validation.
- Evaluate models on an untouched stratified held-out test set using Accuracy, Precision, Recall, F1-Score, ROC-AUC (with 95% bootstrap confidence intervals), PR-AUC, and Confusion Matrices.
- Serialize the complete best-performing preprocessing + classification pipeline and serve it through an interactive Streamlit application.

---

## 4. Dataset Source and Description

- **Dataset:** Statlog (German Credit Data)
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))
- **Direct Data URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data`
- **Samples:** 1,000 applicants (0 missing values, 0 exact duplicates after verification)
- **Features:** 20 raw input attributes (7 numerical, 13 categorical decoded from UCI `A`-codes to human-readable labels)
- **Target Variable (`credit_risk`):**
  - `0` — Good Credit (Low Risk): **700 samples (70.0%)**
  - `1` — Bad Credit (High Risk): **300 samples (30.0%)**
- **Data Split:** Stratified 80% training (`800` samples) / 20% held-out test (`200` samples), fixed `random_state=42`.

---

## 5. Technology Stack

| Component | Libraries / Tools |
|---|---|
| Language | Python 3.11 |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn (`Pipeline`, `ColumnTransformer`, `GridSearchCV`, `StratifiedKFold`) |
| Visualization | Matplotlib, Seaborn |
| Serialization | Joblib, JSON |
| Web Application | Streamlit |
| Testing | Python `unittest`, Streamlit `AppTest` |

---

## 6. Project Architecture

```text
UCI German Credit Dataset (german.data)
        │
        ▼
[src/data_loader.py] ──► Schema check, A-code decoding, sanity checks
        │
        ▼
Stratified Train/Test Split (80% / 20%)  ◄── Split strictly BEFORE fitting
        │
        ▼
[src/preprocessing.py] (Inside scikit-learn Pipeline)
  ├─► CreditFeatureEngineer (8 row-wise domain features)
  └─► ColumnTransformer
        ├─► Numeric (15 cols): Median Imputer (+ StandardScaler for Logistic Regression)
        ├─► Ordinal (2 cols):  Most-Frequent Imputer + OrdinalEncoder
        └─► Nominal (11 cols): Most-Frequent Imputer + OneHotEncoder
        │
        ▼
[src/train.py] ──► 5-Fold Stratified GridSearchCV (Logistic Regression, Decision Tree, Random Forest)
        │
        ├──► Best Pipeline Saved: models/best_credit_scoring_pipeline.joblib
        ├──► [src/evaluate.py] ──► Held-out metrics (JSON/CSV) + 7 PNG figures
        └──► [src/predict.py]  ──► [app.py] Streamlit Risk Assessment Web App
```

---

## 7. Directory Structure

```text
CodeAlpha_CreditScoringModel/
├── data/
│   └── README.md                         # Dataset documentation (raw files auto-downloaded & gitignored)
├── models/
│   ├── best_credit_scoring_pipeline.joblib  # Serialized end-to-end preprocessing + Random Forest pipeline
│   └── model_metadata.json               # Model hyperparameters, schema, and verified metrics
├── notebooks/
│   └── eda_and_modeling.ipynb            # Executed exploratory analysis and modeling walkthrough
├── results/
│   ├── figures/
│   │   ├── 01_class_distribution.png
│   │   ├── 02_feature_analysis.png
│   │   ├── 03_correlation_heatmap.png
│   │   ├── 04_confusion_matrices.png
│   │   ├── 05_roc_curves.png
│   │   ├── 06_model_comparison.png
│   │   └── 07_feature_importance.png
│   └── metrics/
│       ├── evaluation_summary.json
│       └── model_comparison.csv
├── src/
│   ├── __init__.py
│   ├── config.py                         # Paths, feature schemas, UCI code mappings
│   ├── data_loader.py                    # Automatic download, decoding, verification
│   ├── preprocessing.py                  # Custom feature engineer + leak-free ColumnTransformer
│   ├── train.py                          # Stratified CV GridSearchCV training & model selection
│   ├── evaluate.py                       # Metric reporting & visualization generation
│   └── predict.py                        # Inference API for CLI and Streamlit
├── tests/
│   └── test_pipeline.py                  # Automated unit tests
├── app.py                                # Streamlit web application
├── requirements.txt                      # Pinned Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## 8. Preprocessing Methodology

To guarantee zero data leakage, all transformations are encapsulated inside a single scikit-learn `Pipeline` fitted exclusively on the training folds:

1. **Data Cleaning & Decoding:** Raw UCI categorical codes (`A11`..`A202`) are validated against known schemas and decoded into human-readable labels. Numeric columns are coerced and checked for positive domain constraints (`age_years > 0`, `duration_months > 0`, `credit_amount > 0`).
2. **Feature Engineering (`CreditFeatureEngineer`):** Computes 8 row-wise domain features without cross-row aggregation:
   - `monthly_burden` = `credit_amount / duration_months`
   - `log_credit_amount` = `log1p(credit_amount)`
   - `credit_per_age` = `credit_amount / age_years`
   - `credit_to_existing_ratio` = `credit_amount / (existing_credits + 1)`
   - `burden_installment_index` = `monthly_burden * installment_rate_pct`
   - Binary risk flags: `has_no_checking`, `has_low_savings`, `is_young_borrower` (`age < 25`)
3. **Missing Value Handling:** Even though the raw UCI file has 0 missing values, production/inference inputs may omit fields. `SimpleImputer(strategy="median")` handles numeric columns and `SimpleImputer(strategy="most_frequent")` handles categorical columns inside the pipeline.
4. **Encoding & Scaling:**
   - **Ordinal features** (`employment_since`, `job`): encoded with `OrdinalEncoder` respecting natural order.
   - **Nominal features** (11 attributes including `checking_status`, `credit_history`, `purpose`, `savings_status`, `housing`, etc.): encoded with `OneHotEncoder(handle_unknown="ignore")`.
   - **Numerical scaling:** `StandardScaler()` applied for Logistic Regression; raw unscaled values preserved for tree-based models (`DecisionTreeClassifier`, `RandomForestClassifier`).

---

## 9. Model Architecture and Algorithms

Three distinct classifier families were implemented and compared:

1. **Logistic Regression:** Linear baseline with L2 regularization (`lbfgs` solver, tuned over `C` and `class_weight`).
2. **Decision Tree Classifier:** Interpretable non-linear tree tuned over `max_depth`, `min_samples_split`, `min_samples_leaf`, and `class_weight` to control variance.
3. **Random Forest Classifier:** Bagged ensemble of decision trees tuned over `n_estimators`, `max_depth`, `min_samples_leaf`, and `class_weight`.

---

## 10. Training Methodology

- **Split Strategy:** Stratified 80/20 train/test split (`800` train / `200` test), maintaining the exact 70%/30% class ratio in both partitions.
- **Hyperparameter Optimization:** 5-fold Stratified Cross-Validation (`GridSearchCV`) optimizing **ROC-AUC** strictly on the 800 training samples.
- **Model Selection Criterion:** Highest 5-fold CV ROC-AUC (avoiding test-set leakage during model selection).
- **Naive Baseline:** Majority-class predictor achieves `0.7000` test accuracy and `0.5000` ROC-AUC.

---

## 11. Actual Evaluation Metrics

All metrics below are measured on the untouched held-out test set (`n = 200`, `140` Good Credit, `60` Bad Credit). Positive class = `1` (Bad Credit / High Risk).

| Model | 5-Fold CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC (95% Bootstrap CI) | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Selected)** | **0.8009 ± 0.0422** | **0.7500** | **0.5735** | 0.6500 | 0.6094 | 0.8046 `[0.7373, 0.8699]` | **0.6882** |
| Logistic Regression | 0.7769 ± 0.0473 | 0.7350 | 0.5385 | **0.8167** | **0.6490** | **0.8146** `[0.7467, 0.8761]` | 0.6468 |
| Decision Tree | 0.7258 ± 0.0400 | 0.6800 | 0.4688 | 0.5000 | 0.4839 | 0.7156 `[0.6349, 0.7895]` | 0.5461 |
| *Naive Majority Baseline* | *—* | *0.7000* | *0.0000* | *0.0000* | *0.0000* | *0.5000* | *0.3000* |

### Selected Best Model Details
- **Model:** Random Forest (`n_estimators=300`, `max_depth=None`, `min_samples_leaf=2`, `class_weight="balanced"`)
- **Confusion Matrix (Test Set):** `TN = 111`, `FP = 29`, `FN = 21`, `TP = 39`
- **Analytical Note:** Random Forest won model selection cleanly via 5-fold CV ROC-AUC (`0.8009` vs `0.7769` for Logistic Regression) and achieved the highest test Accuracy (`0.7500`), Precision (`0.5735`), and PR-AUC (`0.6882`). Logistic Regression (`C=0.05`, `class_weight="balanced"`) also generalized strongly on the 200-sample test split with higher Recall (`0.8167`) and slightly higher test ROC-AUC (`0.8146`), making threshold adjustment in the Streamlit app valuable when lenders prioritize minimizing False Negatives (missed defaults).

---

## 12. Visualizations

### Class Distribution & Exploratory Feature Analysis
![Class Distribution](results/figures/01_class_distribution.png)
![Exploratory Feature Analysis](results/figures/02_feature_analysis.png)

### Correlation Heatmap
![Correlation Heatmap](results/figures/03_correlation_heatmap.png)

### Model Evaluation: Confusion Matrices, ROC Curves, and Metric Comparison
![Confusion Matrices](results/figures/04_confusion_matrices.png)
![ROC Curves](results/figures/05_roc_curves.png)
![Model Comparison](results/figures/06_model_comparison.png)

### Feature Importance (Selected Random Forest Model)
![Feature Importance](results/figures/07_feature_importance.png)

---

## 13. Installation Instructions

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/CodeAlpha_CreditScoringModel.git
cd CodeAlpha_CreditScoringModel

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 14. Execution Commands

```bash
# Verify dataset download and integrity
python -m src.data_loader

# Run full training, 5-fold CV model selection, evaluation metrics, and visualization generation
python -m src.evaluate

# Run a sample CLI prediction using the saved pipeline
python -m src.predict

# Run automated unit tests
python -m unittest discover -s tests -v
```

---

## 15. Streamlit Application Instructions

Launch the interactive Credit Scoring web application:

```bash
streamlit run app.py
```

### App Capabilities
- Interactive form covering all 20 financial and applicant attributes, plus one-click **Low-Risk**, **Balanced**, and **High-Risk** sample presets.
- Adjustable decision threshold slider in the sidebar to inspect sensitivity vs. specificity trade-offs.
- Displays predicted credit decision, Risk Tier (`Low`, `Moderate`, `High`), Good/Bad credit probabilities, and derived financial ratios (`monthly_burden`, `credit_per_age`).
- Dedicated **Model Performance & Visualizations** tab showing test comparison tables and all generated plots.
- Prominent educational demonstration disclaimer.

---

## 16. Limitations

- **Historical & Geographic Scope:** Data reflects German credit records from 1994 denominated in Deutsche Marks (DM) and does not reflect modern economic conditions or regulatory definitions.
- **Sample Size:** With 1,000 rows (`200` test samples), test metric estimates carry moderate sampling variance (e.g., 95% bootstrap ROC-AUC CI spans `[0.7373, 0.8699]`).
- **Fairness & Protected Attributes:** The original UCI dataset includes `personal_status_sex` and `foreign_worker`. In regulated production lending (e.g., ECOA, EU AI Act), protected attributes and proxy variables must be excluded and audited for disparate impact.
- **Cost Asymmetry:** Defaulting loans typically cost far more than rejecting a creditworthy applicant (the classic UCI Statlog cost matrix penalizes False Negatives 5× more than False Positives); production systems should calibrate probabilities and tune cost-sensitive thresholds.

---

## 17. Future Improvements

- Evaluate gradient boosting models (XGBoost, LightGBM, CatBoost) with nested cross-validation.
- Apply post-hoc probability calibration (Platt scaling / isotonic regression) and cost-sensitive threshold optimization using the UCI 5:1 cost matrix.
- Remove protected attributes (`personal_status_sex`, `foreign_worker`) and conduct subgroup fairness audits.
- Add SHAP local explanations inside the Streamlit app so users can see per-applicant factor contributions.

---

## 18. References and Dataset Attribution

- Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
- CodeAlpha Machine Learning Internship Program.
