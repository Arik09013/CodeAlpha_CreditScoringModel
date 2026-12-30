"""Inference helper for making creditworthiness predictions from saved pipeline artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Union

import joblib
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    DEFAULT_INPUT_EXAMPLE,
    MODEL_METADATA_PATH,
)


def load_model_and_metadata(
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
):
    """Load the serialized scikit-learn pipeline and accompanying metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run `python -m src.evaluate` first."
        )
    pipeline = joblib.load(model_path)
    metadata: Dict[str, Any] = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return pipeline, metadata


def classify_risk_band(bad_credit_prob: float) -> str:
    """Assign an intuitive risk tier from predicted bad-credit probability."""
    if bad_credit_prob < 0.30:
        return "Low Risk"
    if bad_credit_prob < 0.55:
        return "Moderate Risk"
    return "High Risk"


def predict_credit_risk(
    records: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
    pipeline=None,
    threshold: float = 0.50,
) -> List[Dict[str, Any]]:
    """Predict creditworthiness and probabilities for one or more applicant records."""
    if pipeline is None:
        pipeline, metadata = load_model_and_metadata()
        threshold = float(metadata.get("decision_threshold", threshold))

    if isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, list):
        df = pd.DataFrame(records)
    elif isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        raise TypeError("records must be a dict, list of dicts, or pandas DataFrame.")

    probs = pipeline.predict_proba(df)
    results: List[Dict[str, Any]] = []
    for row_probs in probs:
        prob_good = float(row_probs[0])
        prob_bad = float(row_probs[1])
        pred_class = int(prob_bad >= threshold)
        results.append(
            {
                "predicted_class": pred_class,
                "decision": (
                    "High Credit Risk (Not Recommended)"
                    if pred_class == 1
                    else "Creditworthy (Low Risk)"
                ),
                "risk_band": classify_risk_band(prob_bad),
                "probability_good_credit": round(prob_good, 4),
                "probability_bad_credit": round(prob_bad, 4),
            }
        )
    return results


if __name__ == "__main__":
    sample_output = predict_credit_risk(DEFAULT_INPUT_EXAMPLE)[0]
    print("Sample Credit Scoring Prediction:")
    print(json.dumps(sample_output, indent=2))
