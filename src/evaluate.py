"""Evaluation and visualization generation for the Credit Scoring Model."""

from __future__ import annotations

import logging
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import (
    ENGINEERED_NUMERIC_FEATURES,
    FIGURES_DIR,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.preprocessing import CreditFeatureEngineer
from src.train import train_and_select_best_model

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = ["#2E86AB", "#D9534F"]


def plot_class_distribution(df: pd.DataFrame) -> None:
    """Plot target class balance (Good Credit vs Bad Credit)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Good Credit\n(Low Risk = 0)", "Bad Credit\n(High Risk = 1)"]
    bars = ax.bar(labels, counts.values, color=PALETTE, width=0.55, edgecolor="#222222")

    total = len(df)
    for bar, count in zip(bars, counts.values):
        pct = 100.0 * count / total
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 15,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title("German Credit Dataset — Target Class Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Applicants")
    ax.set_ylim(0, max(counts.values) * 1.16)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)


def plot_feature_analysis(df: pd.DataFrame) -> None:
    """Create a 2x2 EDA panel highlighting key financial predictors of credit risk."""
    plot_df = df.copy()
    plot_df["Risk Label"] = plot_df[TARGET_COLUMN].map({0: "Good Credit", 1: "Bad Credit"})

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1. Credit Amount distribution
    sns.histplot(
        data=plot_df,
        x="credit_amount",
        hue="Risk Label",
        kde=True,
        bins=30,
        palette={"Good Credit": "#2E86AB", "Bad Credit": "#D9534F"},
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Credit Amount Distribution by Risk Class", fontweight="bold")
    axes[0, 0].set_xlabel("Credit Amount (DM)")

    # 2. Loan Duration boxplot
    sns.boxplot(
        data=plot_df,
        x="Risk Label",
        y="duration_months",
        hue="Risk Label",
        legend=False,
        palette={"Good Credit": "#2E86AB", "Bad Credit": "#D9534F"},
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Loan Duration (Months) by Risk Class", fontweight="bold")
    axes[0, 1].set_ylabel("Duration (Months)")

    # 3. Applicant Age distribution
    sns.kdeplot(
        data=plot_df,
        x="age_years",
        hue="Risk Label",
        fill=True,
        common_norm=False,
        alpha=0.35,
        palette={"Good Credit": "#2E86AB", "Bad Credit": "#D9534F"},
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Applicant Age Density by Risk Class", fontweight="bold")
    axes[1, 0].set_xlabel("Age (Years)")

    # 4. Default rate by Checking Account Status
    chk_risk = (
        df.groupby("checking_status")[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=True)
        * 100.0
    )
    chk_risk.plot(kind="barh", color="#E07A5F", edgecolor="#222222", ax=axes[1, 1])
    axes[1, 1].set_title("Bad Credit Rate (%) by Checking Account Status", fontweight="bold")
    axes[1, 1].set_xlabel("Bad Credit Rate (%)")
    axes[1, 1].set_ylabel("")
    for idx, val in enumerate(chk_risk.values):
        axes[1, 1].text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=9.5)
    axes[1, 1].set_xlim(0, max(chk_risk.values) + 12)

    fig.suptitle("Exploratory Feature Analysis — German Credit Dataset", fontsize=15, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_feature_analysis.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Plot correlation heatmap of raw numeric, engineered features, and credit risk target."""
    eng_df = CreditFeatureEngineer().transform(df.drop(columns=[TARGET_COLUMN]))
    eng_df[TARGET_COLUMN] = df[TARGET_COLUMN].values
    cols = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES + [TARGET_COLUMN]
    corr = eng_df[cols].corr()

    fig, ax = plt.subplots(figsize=(12, 9.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap — Numerical, Engineered Features & Credit Risk", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_correlation_heatmap.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    trained_pipelines: Dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series
) -> None:
    """Plot side-by-side confusion matrices for all evaluated models."""
    n_models = len(trained_pipelines)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.6))
    if n_models == 1:
        axes = [axes]

    for ax, (name, pipe) in zip(axes, trained_pipelines.items()):
        y_pred = pipe.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Good (0)", "Bad (1)"],
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.grid(False)

    fig.suptitle("Test Set Confusion Matrices Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    trained_pipelines: Dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series
) -> None:
    """Plot ROC curves for all candidate models on the held-out test set."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2E86AB", "#F18F01", "#2A9D8F"]

    for color, (name, pipe) in zip(colors, trained_pipelines.items()):
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, lw=2.3, color=color, label=f"{name} (AUC = {auc_score:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", lw=1.4, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    ax.set_title("ROC Curves Comparison — Held-Out Test Set (n = 200)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_roc_curves.png", dpi=150)
    plt.close(fig)


def plot_model_comparison(summary: dict) -> None:
    """Plot grouped bar chart comparing core evaluation metrics across models."""
    rows = []
    for name, res in summary["models"].items():
        m = res["test_metrics"]
        for metric_label, key in [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1-Score", "f1_score"),
            ("ROC-AUC", "roc_auc"),
        ]:
            rows.append({"Model": name, "Metric": metric_label, "Score": m[key]})

    comp_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(
        data=comp_df,
        x="Metric",
        y="Score",
        hue="Model",
        palette=["#2E86AB", "#F18F01", "#2A9D8F"],
        edgecolor="#222222",
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)

    ax.set_ylim(0, 1.08)
    ax.set_title("Model Performance Comparison — Held-Out Test Set", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(title="Model", loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(best_model_name: str, best_pipeline: Pipeline) -> None:
    """Plot top 15 most influential features for the selected best model."""
    column_transformer = best_pipeline.named_steps["preprocessor"].named_steps["column_transform"]
    feature_names = [
        name.replace("num__", "").replace("ord__", "").replace("nom__", "")
        for name in column_transformer.get_feature_names_out()
    ]
    clf = best_pipeline.named_steps["classifier"]

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        xlabel = "Feature Importance (Gini)"
        order = np.argsort(importances)[-15:]
        vals = importances[order]
        names = [feature_names[i] for i in order]
        colors = ["#2A9D8F"] * len(vals)
    elif hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        order = np.argsort(np.abs(coefs))[-15:]
        vals = coefs[order]
        names = [feature_names[i] for i in order]
        xlabel = "Standardized Log-Odds Coefficient (+ increases Bad Credit Risk)"
        colors = ["#D9534F" if v > 0 else "#2E86AB" for v in vals]
    else:
        return

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(names, vals, color=colors, edgecolor="#222222")
    if hasattr(clf, "coef_"):
        ax.axvline(0, color="#222222", linewidth=1.0)
    ax.set_title(f"Top 15 Most Influential Features — {best_model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_feature_importance.png", dpi=150)
    plt.close(fig)


def run_full_evaluation() -> dict:
    """Execute training and generate all evaluation figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = train_and_select_best_model()

    df = artifacts["df"]
    trained_pipelines = artifacts["trained_pipelines"]
    X_test = artifacts["X_test"]
    y_test = artifacts["y_test"]
    summary = artifacts["summary"]
    best_name = summary["best_model_name"]

    logger.info("Generating EDA and evaluation visualizations in %s...", FIGURES_DIR)
    plot_class_distribution(df)
    plot_feature_analysis(df)
    plot_correlation_heatmap(df)
    plot_confusion_matrices(trained_pipelines, X_test, y_test)
    plot_roc_curves(trained_pipelines, X_test, y_test)
    plot_model_comparison(summary)
    plot_feature_importance(best_name, trained_pipelines[best_name])
    logger.info("All 7 visualizations saved successfully.")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary_data = run_full_evaluation()
    print(f"Evaluation complete. Best model: {summary_data['best_model_name']}")
