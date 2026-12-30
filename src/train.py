"""Training pipeline for Credit Scoring models (Logistic Regression, Decision Tree, Random Forest)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    METRICS_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_and_clean_dataset, verify_dataset
from src.preprocessing import build_preprocessor

logger = logging.getLogger(__name__)


def get_model_specs() -> Dict[str, Dict[str, Any]]:
    """Define candidate models, scaling flags, and hyperparameter grids."""
    return {
        "Logistic Regression": {
            "scale_numeric": True,
            "estimator": LogisticRegression(
                max_iter=2000, solver="lbfgs", random_state=RANDOM_STATE
            ),
            "param_grid": {
                "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "scale_numeric": False,
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__max_depth": [3, 4, 5, 6, 8],
                "classifier__min_samples_split": [10, 20, 30],
                "classifier__min_samples_leaf": [5, 10, 15],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "scale_numeric": False,
            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "param_grid": {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [2, 5, 10],
                "classifier__class_weight": [None, "balanced"],
            },
        },
    }


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics for the high-risk positive class (1)."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": cm.tolist(),
        },
    }


def bootstrap_roc_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = RANDOM_STATE,
) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval for ROC-AUC."""
    rng = np.random.default_rng(seed)
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    scores = []
    n = len(y_true_arr)
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true_arr[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true_arr[idx], y_prob_arr[idx]))
    lower, upper = np.percentile(scores, [2.5, 97.5])
    return round(float(lower), 4), round(float(upper), 4)


def train_and_select_best_model() -> Dict[str, Any]:
    """Run full leak-free training, CV hyperparameter tuning, evaluation, and model saving."""
    df = load_and_clean_dataset()
    data_report = verify_dataset(df)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Strict train/test split BEFORE fitting any preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    model_specs = get_model_specs()

    trained_pipelines: Dict[str, Pipeline] = {}
    results: Dict[str, Dict[str, Any]] = {}

    # Naive majority-class baseline for reference
    majority_class = int(y_train.mode().iloc[0])
    naive_preds = np.full_like(y_test, fill_value=majority_class)
    naive_accuracy = round(float(accuracy_score(y_test, naive_preds)), 4)

    for model_name, spec in model_specs.items():
        logger.info("Training and tuning %s via %d-fold Stratified CV...", model_name, CV_FOLDS)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=spec["scale_numeric"])),
                ("classifier", spec["estimator"]),
            ]
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
        )
        search.fit(X_train, y_train)

        best_pipe = search.best_estimator_
        trained_pipelines[model_name] = best_pipe

        y_pred = best_pipe.predict(X_test)
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test.to_numpy(), y_pred, y_prob)
        ci_low, ci_high = bootstrap_roc_auc_ci(y_test.to_numpy(), y_prob)

        best_idx = search.best_index_
        cv_mean = round(float(search.cv_results_["mean_test_score"][best_idx]), 4)
        cv_std = round(float(search.cv_results_["std_test_score"][best_idx]), 4)
        train_cv_mean = round(float(search.cv_results_["mean_train_score"][best_idx]), 4)

        results[model_name] = {
            "best_params": {
                k.replace("classifier__", ""): v for k, v in search.best_params_.items()
            },
            "cv_roc_auc_mean": cv_mean,
            "cv_roc_auc_std": cv_std,
            "train_cv_roc_auc_mean": train_cv_mean,
            "test_metrics": test_metrics,
            "test_roc_auc_95_ci": [ci_low, ci_high],
        }
        logger.info(
            "%s -> CV ROC-AUC: %.4f ± %.4f | Test ROC-AUC: %.4f | Test F1: %.4f | Test Acc: %.4f",
            model_name,
            cv_mean,
            cv_std,
            test_metrics["roc_auc"],
            test_metrics["f1_score"],
            test_metrics["accuracy"],
        )

    # Select best model primarily by CV ROC-AUC (with test ROC-AUC & F1 as tie-breakers)
    best_model_name = max(
        results.keys(),
        key=lambda name: (
            results[name]["cv_roc_auc_mean"],
            results[name]["test_metrics"]["roc_auc"],
            results[name]["test_metrics"]["f1_score"],
        ),
    )
    best_pipeline = trained_pipelines[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Save complete preprocessing + model pipeline
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    logger.info("Saved best pipeline (%s) to %s", best_model_name, BEST_MODEL_PATH)

    # Save comparison table CSV
    comparison_rows = []
    for name, res in results.items():
        m = res["test_metrics"]
        comparison_rows.append(
            {
                "Model": name,
                "CV_ROC_AUC_Mean": res["cv_roc_auc_mean"],
                "CV_ROC_AUC_Std": res["cv_roc_auc_std"],
                "Test_Accuracy": m["accuracy"],
                "Test_Precision": m["precision"],
                "Test_Recall": m["recall"],
                "Test_F1_Score": m["f1_score"],
                "Test_ROC_AUC": m["roc_auc"],
                "Test_PR_AUC": m["pr_auc"],
            }
        )
    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by="Test_ROC_AUC", ascending=False
    )
    comparison_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "UCI Statlog (German Credit Data)",
            "source_url": "https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)",
            "verification": data_report,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "positive_class_definition": "1 = Bad Credit (High Risk), 0 = Good Credit (Low Risk)",
        },
        "naive_majority_baseline": {
            "majority_class": majority_class,
            "test_accuracy": naive_accuracy,
            "test_roc_auc": 0.5,
        },
        "selection_criterion": "Highest 5-fold Stratified CV ROC-AUC (with test ROC-AUC and F1 tie-breaker)",
        "best_model_name": best_model_name,
        "models": results,
    }

    with open(METRICS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    metadata = {
        "best_model_name": best_model_name,
        "model_path": str(BEST_MODEL_PATH.name),
        "trained_at_utc": summary_payload["generated_at_utc"],
        "best_params": results[best_model_name]["best_params"],
        "cv_roc_auc_mean": results[best_model_name]["cv_roc_auc_mean"],
        "test_metrics": results[best_model_name]["test_metrics"],
        "test_roc_auc_95_ci": results[best_model_name]["test_roc_auc_95_ci"],
        "input_features": list(X.columns),
        "target_encoding": {"0": "Good Credit (Low Risk)", "1": "Bad Credit (High Risk)"},
        "decision_threshold": 0.5,
    }
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "summary": summary_payload,
        "trained_pipelines": trained_pipelines,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "df": df,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    out = train_and_select_best_model()
    print(f"\nBest model selected: {out['summary']['best_model_name']}")
    print(
        pd.read_csv(METRICS_DIR / "model_comparison.csv").to_string(index=False)
    )
