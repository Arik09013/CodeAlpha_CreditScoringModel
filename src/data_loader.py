"""Dataset acquisition, verification, and cleaning for UCI Statlog German Credit."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Dict, Any

import pandas as pd

from src.config import (
    CATEGORICAL_CODE_MAPS,
    DATA_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DATA_PATH,
    RAW_COLUMNS,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    UCI_GERMAN_CREDIT_URL,
)

logger = logging.getLogger(__name__)


def download_german_credit(
    destination: Path = RAW_DATA_PATH, force: bool = False
) -> Path:
    """Download the UCI Statlog German Credit dataset if not already cached locally."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force and destination.stat().st_size > 0:
        logger.info("Using cached dataset at %s", destination)
        return destination

    logger.info("Downloading UCI Statlog German Credit dataset from %s", UCI_GERMAN_CREDIT_URL)
    urllib.request.urlretrieve(UCI_GERMAN_CREDIT_URL, destination)
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(f"Failed to download dataset to {destination}")
    logger.info("Saved dataset to %s (%d bytes)", destination, destination.stat().st_size)
    return destination


def load_and_clean_dataset(
    raw_path: Path = RAW_DATA_PATH,
    save_cleaned: bool = True,
) -> pd.DataFrame:
    """Load, verify, decode categorical codes, and clean the German Credit dataset."""
    if not raw_path.exists():
        download_german_credit(raw_path)

    df = pd.read_csv(raw_path, sep=r"\s+", header=None, names=RAW_COLUMNS)

    # Validate basic schema expectations
    if df.shape[1] != len(RAW_COLUMNS):
        raise ValueError(
            f"Expected {len(RAW_COLUMNS)} columns, got {df.shape[1]}"
        )
    if len(df) == 0:
        raise ValueError("Loaded dataset is empty.")

    # Decode UCI A-codes into human-readable category labels
    for col, mapping in CATEGORICAL_CODE_MAPS.items():
        unknown_codes = set(df[col].dropna().unique()) - set(mapping.keys())
        if unknown_codes:
            raise ValueError(f"Unexpected category codes in {col}: {unknown_codes}")
        df[col] = df[col].map(mapping)

    # Enforce numeric dtypes
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Map target: UCI 1 = Good Credit -> 0 (Low Risk), UCI 2 = Bad Credit -> 1 (High Risk)
    if not set(df["target_raw"].unique()).issubset({1, 2}):
        raise ValueError(f"Unexpected raw target values: {df['target_raw'].unique()}")
    df[TARGET_COLUMN] = (df["target_raw"] == 2).astype(int)
    df = df.drop(columns=["target_raw"])

    # Drop exact duplicate rows if any exist
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        logger.warning("Dropping %d exact duplicate rows.", duplicate_count)
        df = df.drop_duplicates().reset_index(drop=True)

    # Sanity-check positive numeric constraints
    for col in ["duration_months", "credit_amount", "age_years"]:
        invalid = int((df[col] <= 0).sum())
        if invalid > 0:
            raise ValueError(f"Found {invalid} non-positive values in {col}")

    if save_cleaned:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_DATA_PATH, index=False)

    return df


def verify_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a structured verification report of dataset quality and class balance."""
    class_counts = df[TARGET_COLUMN].value_counts().sort_index().to_dict()
    missing_counts = df.isna().sum().to_dict()
    total_missing = int(df.isna().sum().sum())

    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "n_features": int(df.shape[1] - 1),
        "total_missing_values": total_missing,
        "missing_by_column": {k: int(v) for k, v in missing_counts.items() if v > 0},
        "duplicate_rows": int(df.duplicated().sum()),
        "class_distribution": {
            "good_credit_0": int(class_counts.get(0, 0)),
            "bad_credit_1": int(class_counts.get(1, 0)),
            "bad_credit_rate": round(float(df[TARGET_COLUMN].mean()), 4),
        },
        "numeric_summary": df[NUMERIC_FEATURES].describe().round(2).to_dict(),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    dataset = load_and_clean_dataset()
    report = verify_dataset(dataset)
    print(f"Dataset verified: {report['n_rows']} rows x {report['n_columns']} columns")
    print(f"Missing values: {report['total_missing_values']}")
    print(f"Class distribution: {report['class_distribution']}")
