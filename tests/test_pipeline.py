"""Automated validation tests for the Credit Scoring Model project."""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    DEFAULT_INPUT_EXAMPLE,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_METADATA_PATH,
    TARGET_COLUMN,
)
from src.data_loader import load_and_clean_dataset, verify_dataset
from src.predict import load_model_and_metadata, predict_credit_risk
from src.preprocessing import CreditFeatureEngineer, build_preprocessor


class TestCreditScoringPipeline(unittest.TestCase):
    def test_dataset_loads_and_verifies(self):
        df = load_and_clean_dataset(save_cleaned=False)
        report = verify_dataset(df)
        self.assertEqual(report["n_rows"], 1000)
        self.assertEqual(report["n_features"], 20)
        self.assertEqual(report["total_missing_values"], 0)
        self.assertEqual(report["class_distribution"]["good_credit_0"], 700)
        self.assertEqual(report["class_distribution"]["bad_credit_1"], 300)

    def test_feature_engineer_and_missing_value_imputation(self):
        df = load_and_clean_dataset(save_cleaned=False)
        X = df.drop(columns=[TARGET_COLUMN])
        y = df[TARGET_COLUMN]

        eng = CreditFeatureEngineer()
        X_eng = eng.transform(X.head(10))
        self.assertIn("monthly_burden", X_eng.columns)
        self.assertIn("has_no_checking", X_eng.columns)

        # Inject missing values to verify imputation inside preprocessor
        X_with_na = X.head(20).copy()
        X_with_na.loc[0, "credit_amount"] = np.nan
        X_with_na.loc[1, "checking_status"] = None

        prep = build_preprocessor(scale_numeric=True)
        prep.fit(X.iloc[20:], y.iloc[20:])
        transformed = prep.transform(X_with_na)
        self.assertFalse(np.isnan(transformed).any())

    def test_saved_model_and_artifacts_exist(self):
        self.assertTrue(BEST_MODEL_PATH.exists(), "Best pipeline joblib artifact missing")
        self.assertTrue(MODEL_METADATA_PATH.exists(), "Model metadata JSON missing")
        self.assertTrue((METRICS_DIR / "evaluation_summary.json").exists())
        self.assertTrue((METRICS_DIR / "model_comparison.csv").exists())

        expected_figures = [
            "01_class_distribution.png",
            "02_feature_analysis.png",
            "03_correlation_heatmap.png",
            "04_confusion_matrices.png",
            "05_roc_curves.png",
            "06_model_comparison.png",
            "07_feature_importance.png",
        ]
        for fig in expected_figures:
            self.assertTrue((FIGURES_DIR / fig).exists(), f"Missing figure: {fig}")

    def test_prediction_on_sample_inputs(self):
        pipeline, metadata = load_model_and_metadata()
        self.assertIn("best_model_name", metadata)

        low_risk_sample = dict(DEFAULT_INPUT_EXAMPLE)
        low_risk_sample.update(
            {
                "checking_status": "No checking account",
                "duration_months": 12,
                "credit_amount": 1500,
                "savings_status": ">= 1000 DM",
                "age_years": 45,
            }
        )
        high_risk_sample = dict(DEFAULT_INPUT_EXAMPLE)
        high_risk_sample.update(
            {
                "checking_status": "< 0 DM",
                "duration_months": 48,
                "credit_amount": 12000,
                "savings_status": "< 100 DM",
                "age_years": 21,
            }
        )

        outputs = predict_credit_risk([low_risk_sample, high_risk_sample], pipeline=pipeline)
        self.assertEqual(len(outputs), 2)
        for out in outputs:
            self.assertIn(out["predicted_class"], {0, 1})
            self.assertAlmostEqual(
                out["probability_good_credit"] + out["probability_bad_credit"],
                1.0,
                places=3,
            )
        # Sanity check: clearly riskier profile should have higher bad-credit probability
        self.assertGreater(
            outputs[1]["probability_bad_credit"],
            outputs[0]["probability_bad_credit"],
        )


if __name__ == "__main__":
    unittest.main()
