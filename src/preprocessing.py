"""Feature engineering and leak-free scikit-learn preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    ENGINEERED_NUMERIC_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_FEATURES,
)


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific feature engineering transformer for credit risk modeling.

    All engineered features are computed row-wise without aggregating across samples,
    preventing any train-test data leakage.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Coerce numeric columns safely in case inference input arrives with object types
        for col in NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        duration_safe = df["duration_months"].clip(lower=1)
        age_safe = df["age_years"].clip(lower=18)
        existing_safe = df["existing_credits"].fillna(1).clip(lower=0)
        amount_safe = df["credit_amount"].clip(lower=0)

        # Monthly repayment burden proxy
        df["monthly_burden"] = amount_safe / duration_safe
        # Log-scaled credit amount to reduce right skewness
        df["log_credit_amount"] = np.log1p(amount_safe)
        # Credit exposure relative to applicant age
        df["credit_per_age"] = amount_safe / age_safe
        # Concentration of requested credit across existing lines
        df["credit_to_existing_ratio"] = amount_safe / (existing_safe + 1.0)
        # Combined monthly burden and installment rate pressure
        df["burden_installment_index"] = df["monthly_burden"] * df["installment_rate_pct"].fillna(2)

        # Domain binary indicators
        df["has_no_checking"] = (df["checking_status"] == "No checking account").astype(float)
        df["has_low_savings"] = (
            df["savings_status"].isin(["< 100 DM", "Unknown / No savings account"])
        ).astype(float)
        df["is_young_borrower"] = (df["age_years"] < 25).astype(float)

        return df


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Build a complete leak-free preprocessing pipeline.

    Steps:
    1. Row-wise domain feature engineering (`CreditFeatureEngineer`).
    2. Column-wise imputation, encoding, and scaling (`ColumnTransformer`):
       - Numeric & engineered features: median imputation (+ optional StandardScaler).
       - Ordinal categorical features: most-frequent imputation + OrdinalEncoder.
       - Nominal categorical features: most-frequent imputation + OneHotEncoder.
    """
    all_numeric_features = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=numeric_steps)

    ordinal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    nominal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, all_numeric_features),
            ("ord", ordinal_transformer, ORDINAL_FEATURES),
            ("nom", nominal_transformer, NOMINAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", CreditFeatureEngineer()),
            ("column_transform", column_transformer),
        ]
    )
