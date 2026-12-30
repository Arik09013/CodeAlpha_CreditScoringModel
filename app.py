"""Streamlit web application for the Credit Scoring Model."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    CATEGORICAL_CODE_MAPS,
    DEFAULT_INPUT_EXAMPLE,
    FIGURES_DIR,
    METRICS_DIR,
)
from src.predict import load_model_and_metadata, predict_credit_risk

st.set_page_config(
    page_title="Credit Scoring Model — CodeAlpha",
    page_icon="💳",
    layout="wide",
)


@st.cache_resource
def get_pipeline():
    return load_model_and_metadata()


PRESETS = {
    "Custom / Balanced Example": DEFAULT_INPUT_EXAMPLE,
    "Low-Risk Profile Example": {
        "checking_status": "No checking account",
        "duration_months": 12,
        "credit_history": "Critical account / Other credits existing",
        "purpose": "Radio / Television",
        "credit_amount": 1800,
        "savings_status": ">= 1000 DM",
        "employment_since": ">= 7 years",
        "installment_rate_pct": 2,
        "personal_status_sex": "Male: single",
        "other_debtors": "Guarantor",
        "residence_since": 4,
        "property_magnitude": "Real estate",
        "age_years": 45,
        "other_payment_plans": "None",
        "housing": "Own",
        "existing_credits": 1,
        "job": "Skilled employee / Official",
        "num_dependents": 1,
        "own_telephone": "Yes, registered under customer name",
        "foreign_worker": "Yes",
    },
    "High-Risk Profile Example": {
        "checking_status": "< 0 DM",
        "duration_months": 48,
        "credit_history": "Delay in paying off in the past",
        "purpose": "Business",
        "credit_amount": 11500,
        "savings_status": "< 100 DM",
        "employment_since": "< 1 year",
        "installment_rate_pct": 4,
        "personal_status_sex": "Male: divorced / separated",
        "other_debtors": "None",
        "residence_since": 1,
        "property_magnitude": "Unknown / No property",
        "age_years": 22,
        "other_payment_plans": "Bank",
        "housing": "Rent",
        "existing_credits": 2,
        "job": "Unskilled resident",
        "num_dependents": 2,
        "own_telephone": "None",
        "foreign_worker": "Yes",
    },
}


def main():
    st.title("Credit Scoring & Creditworthiness Prediction")
    st.caption(
        "Trained on the UCI Statlog German Credit Dataset | CodeAlpha Machine Learning Internship"
    )

    st.warning(
        "**Educational Demonstration Disclaimer:** This application is built strictly as an "
        "academic and educational machine learning demonstration using the historical 1994 UCI "
        "Statlog German Credit dataset (amounts in Deutsche Marks, DM). It must **NOT** be used "
        "for real-world lending, underwriting, or financial credit decisions."
    )

    try:
        pipeline, metadata = get_pipeline()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.header("Model Overview")
        st.markdown(f"**Selected Model:** `{metadata.get('best_model_name', 'Unknown')}`")
        test_m = metadata.get("test_metrics", {})
        if test_m:
            st.metric("Test ROC-AUC", f"{test_m.get('roc_auc', 0):.4f}")
            st.metric("Test F1-Score (Bad Credit)", f"{test_m.get('f1_score', 0):.4f}")
            st.metric("Test Accuracy", f"{test_m.get('accuracy', 0):.4f}")
        st.divider()
        threshold = st.slider(
            "High-Risk Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(metadata.get("decision_threshold", 0.50)),
            step=0.05,
            help="Applicants with predicted bad-credit probability >= threshold are flagged as High Credit Risk.",
        )

    tab_predict, tab_eval = st.tabs(["Risk Assessment", "Model Performance & Visualizations"])

    with tab_predict:
        preset_name = st.selectbox(
            "Load Sample Applicant Profile (optional)",
            options=list(PRESETS.keys()),
            index=0,
        )
        defaults = PRESETS[preset_name]

        with st.form("credit_scoring_form"):
            st.subheader("Applicant Financial & Credit Details")
            col1, col2, col3 = st.columns(3)

            with col1:
                checking_opts = list(CATEGORICAL_CODE_MAPS["checking_status"].values())
                checking_status = st.selectbox(
                    "Checking Account Status",
                    checking_opts,
                    index=checking_opts.index(defaults["checking_status"]),
                )

                savings_opts = list(CATEGORICAL_CODE_MAPS["savings_status"].values())
                savings_status = st.selectbox(
                    "Savings Account / Bonds",
                    savings_opts,
                    index=savings_opts.index(defaults["savings_status"]),
                )

                credit_history_opts = list(CATEGORICAL_CODE_MAPS["credit_history"].values())
                credit_history = st.selectbox(
                    "Credit History",
                    credit_history_opts,
                    index=credit_history_opts.index(defaults["credit_history"]),
                )

                purpose_opts = list(CATEGORICAL_CODE_MAPS["purpose"].values())
                purpose = st.selectbox(
                    "Loan Purpose",
                    purpose_opts,
                    index=purpose_opts.index(defaults["purpose"]),
                )

                credit_amount = st.number_input(
                    "Credit Amount (DM)",
                    min_value=250,
                    max_value=25000,
                    value=int(defaults["credit_amount"]),
                    step=100,
                )

                duration_months = st.slider(
                    "Loan Duration (Months)",
                    min_value=4,
                    max_value=72,
                    value=int(defaults["duration_months"]),
                )

                installment_rate_pct = st.slider(
                    "Installment Rate (% of Disposable Income)",
                    min_value=1,
                    max_value=4,
                    value=int(defaults["installment_rate_pct"]),
                )

            with col2:
                employment_opts = list(CATEGORICAL_CODE_MAPS["employment_since"].values())
                employment_since = st.selectbox(
                    "Present Employment Since",
                    employment_opts,
                    index=employment_opts.index(defaults["employment_since"]),
                )

                job_opts = list(CATEGORICAL_CODE_MAPS["job"].values())
                job = st.selectbox(
                    "Job Category",
                    job_opts,
                    index=job_opts.index(defaults["job"]),
                )

                property_opts = list(CATEGORICAL_CODE_MAPS["property_magnitude"].values())
                property_magnitude = st.selectbox(
                    "Primary Property / Asset",
                    property_opts,
                    index=property_opts.index(defaults["property_magnitude"]),
                )

                housing_opts = list(CATEGORICAL_CODE_MAPS["housing"].values())
                housing = st.selectbox(
                    "Housing Status",
                    housing_opts,
                    index=housing_opts.index(defaults["housing"]),
                )

                other_plans_opts = list(CATEGORICAL_CODE_MAPS["other_payment_plans"].values())
                other_payment_plans = st.selectbox(
                    "Other Installment Plans",
                    other_plans_opts,
                    index=other_plans_opts.index(defaults["other_payment_plans"]),
                )

                other_debtors_opts = list(CATEGORICAL_CODE_MAPS["other_debtors"].values())
                other_debtors = st.selectbox(
                    "Other Debtors / Guarantors",
                    other_debtors_opts,
                    index=other_debtors_opts.index(defaults["other_debtors"]),
                )

                existing_credits = st.slider(
                    "Existing Credits at This Bank",
                    min_value=1,
                    max_value=4,
                    value=int(defaults["existing_credits"]),
                )

            with col3:
                age_years = st.slider(
                    "Applicant Age (Years)",
                    min_value=19,
                    max_value=75,
                    value=int(defaults["age_years"]),
                )

                residence_since = st.slider(
                    "Years at Current Residence",
                    min_value=1,
                    max_value=4,
                    value=int(defaults["residence_since"]),
                )

                num_dependents = st.selectbox(
                    "Number of Dependents",
                    options=[1, 2],
                    index=[1, 2].index(int(defaults["num_dependents"])),
                )

                personal_opts = list(CATEGORICAL_CODE_MAPS["personal_status_sex"].values())
                personal_status_sex = st.selectbox(
                    "Personal Status (Historical Dataset Field)",
                    personal_opts,
                    index=personal_opts.index(defaults["personal_status_sex"]),
                )

                phone_opts = list(CATEGORICAL_CODE_MAPS["own_telephone"].values())
                own_telephone = st.selectbox(
                    "Registered Telephone",
                    phone_opts,
                    index=phone_opts.index(defaults["own_telephone"]),
                )

                foreign_opts = list(CATEGORICAL_CODE_MAPS["foreign_worker"].values())
                foreign_worker = st.selectbox(
                    "Foreign Worker",
                    foreign_opts,
                    index=foreign_opts.index(defaults["foreign_worker"]),
                )

            submitted = st.form_submit_button(
                "Evaluate Creditworthiness", type="primary", width="stretch"
            )

        if submitted:
            record = {
                "checking_status": checking_status,
                "duration_months": duration_months,
                "credit_history": credit_history,
                "purpose": purpose,
                "credit_amount": credit_amount,
                "savings_status": savings_status,
                "employment_since": employment_since,
                "installment_rate_pct": installment_rate_pct,
                "personal_status_sex": personal_status_sex,
                "other_debtors": other_debtors,
                "residence_since": residence_since,
                "property_magnitude": property_magnitude,
                "age_years": age_years,
                "other_payment_plans": other_payment_plans,
                "housing": housing,
                "existing_credits": existing_credits,
                "job": job,
                "num_dependents": num_dependents,
                "own_telephone": own_telephone,
                "foreign_worker": foreign_worker,
            }

            result = predict_credit_risk(record, pipeline=pipeline, threshold=threshold)[0]
            st.divider()
            st.subheader("Prediction Result")

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Decision", "Low Risk" if result["predicted_class"] == 0 else "High Risk")
            r2.metric("Risk Tier", result["risk_band"])
            r3.metric("Good Credit Probability", f"{result['probability_good_credit'] * 100:.1f}%")
            r4.metric("Bad Credit (Risk) Probability", f"{result['probability_bad_credit'] * 100:.1f}%")

            if result["predicted_class"] == 0:
                st.success(
                    f"**{result['decision']}** — Estimated probability of creditworthiness is "
                    f"**{result['probability_good_credit'] * 100:.1f}%** (threshold = {threshold:.2f})."
                )
            else:
                st.error(
                    f"**{result['decision']}** — Estimated probability of default / bad credit is "
                    f"**{result['probability_bad_credit'] * 100:.1f}%** (threshold = {threshold:.2f})."
                )

            st.progress(
                min(max(result["probability_bad_credit"], 0.0), 1.0),
                text=f"Estimated Default Risk Score: {result['probability_bad_credit'] * 100:.1f}%",
            )

            # Show derived engineered ratios
            monthly_burden = credit_amount / max(duration_months, 1)
            credit_per_age = credit_amount / max(age_years, 18)
            st.caption(
                f"Derived Financial Indicators — Estimated Monthly Burden: **{monthly_burden:.1f} DM/month** | "
                f"Credit-to-Age Ratio: **{credit_per_age:.1f} DM/year**"
            )

    with tab_eval:
        st.subheader("Held-Out Test Set Model Comparison")
        comp_path = METRICS_DIR / "model_comparison.csv"
        if comp_path.exists():
            st.dataframe(pd.read_csv(comp_path), width="stretch", hide_index=True)

        summary_path = METRICS_DIR / "evaluation_summary.json"
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            best_name = summary["best_model_name"]
            ci = summary["models"][best_name]["test_roc_auc_95_ci"]
            st.info(
                f"**Selected Model:** {best_name} | "
                f"**Test ROC-AUC 95% Bootstrap CI:** [{ci[0]:.4f}, {ci[1]:.4f}] | "
                f"**Naive Majority Baseline Accuracy:** {summary['naive_majority_baseline']['test_accuracy']:.4f}"
            )

        st.subheader("Generated Evaluation Figures")
        figure_files = [
            ("05_roc_curves.png", "ROC Curves Comparison"),
            ("06_model_comparison.png", "Metric Comparison Across Models"),
            ("04_confusion_matrices.png", "Confusion Matrices"),
            ("07_feature_importance.png", "Top Influential Features"),
            ("01_class_distribution.png", "Target Class Distribution"),
            ("02_feature_analysis.png", "Exploratory Feature Analysis"),
            ("03_correlation_heatmap.png", "Correlation Heatmap"),
        ]
        cols = st.columns(2)
        for idx, (fname, caption) in enumerate(figure_files):
            fpath = Path(FIGURES_DIR) / fname
            if fpath.exists():
                with cols[idx % 2]:
                    st.image(str(fpath), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
