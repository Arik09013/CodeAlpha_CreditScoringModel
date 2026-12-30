"""Configuration constants, schema definitions, and label mappings for Credit Scoring Model."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "german.data"
PROCESSED_DATA_PATH = DATA_DIR / "german_credit_clean.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_credit_scoring_pipeline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"

UCI_GERMAN_CREDIT_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

RAW_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_since",
    "installment_rate_pct",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property_magnitude",
    "age_years",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
    "target_raw",
]

TARGET_COLUMN = "credit_risk"
# Target encoding: 0 = Good Credit (Low Risk), 1 = Bad Credit (High Risk)
TARGET_LABELS = {0: "Good Credit (Low Risk)", 1: "Bad Credit (High Risk)"}

NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate_pct",
    "residence_since",
    "age_years",
    "existing_credits",
    "num_dependents",
]

ENGINEERED_NUMERIC_FEATURES = [
    "monthly_burden",
    "log_credit_amount",
    "credit_per_age",
    "credit_to_existing_ratio",
    "burden_installment_index",
    "has_no_checking",
    "has_low_savings",
    "is_young_borrower",
]

ORDINAL_FEATURES = [
    "employment_since",
    "job",
]

ORDINAL_CATEGORIES = [
    [
        "Unemployed",
        "< 1 year",
        "1 <= ... < 4 years",
        "4 <= ... < 7 years",
        ">= 7 years",
    ],
    [
        "Unemployed / Unskilled non-resident",
        "Unskilled resident",
        "Skilled employee / Official",
        "Management / Self-employed / Highly qualified",
    ],
]

NOMINAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "personal_status_sex",
    "other_debtors",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "own_telephone",
    "foreign_worker",
]

CATEGORICAL_CODE_MAPS = {
    "checking_status": {
        "A11": "< 0 DM",
        "A12": "0 <= ... < 200 DM",
        "A13": ">= 200 DM / Salary assignment",
        "A14": "No checking account",
    },
    "credit_history": {
        "A30": "No credits / All paid duly",
        "A31": "All credits at this bank paid duly",
        "A32": "Existing credits paid duly till now",
        "A33": "Delay in paying off in the past",
        "A34": "Critical account / Other credits existing",
    },
    "purpose": {
        "A40": "Car (new)",
        "A41": "Car (used)",
        "A42": "Furniture / Equipment",
        "A43": "Radio / Television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A47": "Vacation",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Others",
    },
    "savings_status": {
        "A61": "< 100 DM",
        "A62": "100 <= ... < 500 DM",
        "A63": "500 <= ... < 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "Unknown / No savings account",
    },
    "employment_since": {
        "A71": "Unemployed",
        "A72": "< 1 year",
        "A73": "1 <= ... < 4 years",
        "A74": "4 <= ... < 7 years",
        "A75": ">= 7 years",
    },
    "personal_status_sex": {
        "A91": "Male: divorced / separated",
        "A92": "Female: divorced / separated / married",
        "A93": "Male: single",
        "A94": "Male: married / widowed",
        "A95": "Female: single",
    },
    "other_debtors": {
        "A101": "None",
        "A102": "Co-applicant",
        "A103": "Guarantor",
    },
    "property_magnitude": {
        "A121": "Real estate",
        "A122": "Building society savings / Life insurance",
        "A123": "Car or other",
        "A124": "Unknown / No property",
    },
    "other_payment_plans": {
        "A141": "Bank",
        "A142": "Stores",
        "A143": "None",
    },
    "housing": {
        "A151": "Rent",
        "A152": "Own",
        "A153": "For free",
    },
    "job": {
        "A171": "Unemployed / Unskilled non-resident",
        "A172": "Unskilled resident",
        "A173": "Skilled employee / Official",
        "A174": "Management / Self-employed / Highly qualified",
    },
    "own_telephone": {
        "A191": "None",
        "A192": "Yes, registered under customer name",
    },
    "foreign_worker": {
        "A201": "Yes",
        "A202": "No",
    },
}

DEFAULT_INPUT_EXAMPLE = {
    "checking_status": "0 <= ... < 200 DM",
    "duration_months": 24,
    "credit_history": "Existing credits paid duly till now",
    "purpose": "Radio / Television",
    "credit_amount": 3200,
    "savings_status": "100 <= ... < 500 DM",
    "employment_since": "1 <= ... < 4 years",
    "installment_rate_pct": 3,
    "personal_status_sex": "Male: single",
    "other_debtors": "None",
    "residence_since": 2,
    "property_magnitude": "Car or other",
    "age_years": 34,
    "other_payment_plans": "None",
    "housing": "Own",
    "existing_credits": 1,
    "job": "Skilled employee / Official",
    "num_dependents": 1,
    "own_telephone": "Yes, registered under customer name",
    "foreign_worker": "Yes",
}
