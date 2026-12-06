
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# BANKWISE-AI: STREAMLIT DASHBOARD
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TEST_DATA_FILE = (
    DATA_DIR / "application_test_enriched.csv"
)

CALIBRATED_MODEL_FILE = (
    MODEL_DIR / "enriched_logistic_calibrated.joblib"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="BankWise-AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    .main-title {
        font-size: 34px;
        font-weight: 750;
        color: #60a5fa;
        margin-bottom: 0;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 15px;
        margin-top: 5px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 650;
        margin-top: 15px;
    }

    .notice {
        background-color: #172554;
        border-left: 4px solid #3b82f6;
        padding: 13px;
        border-radius: 6px;
        color: #dbeafe;
        margin: 12px 0;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# FILE HELPERS
# ============================================================

def report_file(filename):
    return REPORT_DIR / filename


def load_report(filename):

    path = report_file(filename)

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception as error:
        st.warning(f"Could not read {filename}: {error}")
        return None


def show_missing_report(filename):

    st.info(
        f"Report not found: {filename}. "
        "Run the corresponding analysis script first."
    )


def show_page_header(title, description):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True,
    )

    st.divider()


# ============================================================
# CACHED MODEL AND DATA
# ============================================================

@st.cache_resource
def load_model():

    if not CALIBRATED_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {CALIBRATED_MODEL_FILE}"
        )

    return joblib.load(CALIBRATED_MODEL_FILE)


@st.cache_resource
def load_test_applicants():

    if not TEST_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DATA_FILE}"
        )

    df = pd.read_csv(
        TEST_DATA_FILE,
        low_memory=False,
    )

    if "SK_ID_CURR" not in df.columns:
        raise ValueError(
            "SK_ID_CURR is missing from the test dataset."
        )

    if df["SK_ID_CURR"].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in test dataset."
        )

    df["SK_ID_CURR"] = df["SK_ID_CURR"].astype("int64")

    df = df.set_index(
        "SK_ID_CURR",
        drop=True,
    )

    return df


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("## 🏦 BankWise-AI")

    st.caption(
        "AI-Powered Credit Risk & Loan Underwriting Research Platform"
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Applicant Assessment",
            "Model Performance",
            "Fairness & Calibration",
            "Explainable AI",
        ],
    )

    st.divider()

    st.markdown("### Project Information")

    st.caption("Dataset: Home Credit Default Risk")

    st.caption("Model: Calibrated Logistic Regression")

    st.caption("Features: 390")

    st.caption("Validation: 80/20 stratified split")

    st.divider()

    st.caption("BankWise-AI | Research Prototype")


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    show_page_header(
        "BankWise-AI Dashboard",
        "AI-powered credit risk assessment and model monitoring",
    )

    st.markdown(
        """
        This platform combines applicant information and historical
        credit records to estimate the probability of recorded
        payment difficulties.
        """
    )

    comparison = load_report(
        "calibrated_model_comparison.csv"
    )

    model_comparison = load_report(
        "model_comparison.csv"
    )

    if comparison is not None:

        enriched = comparison[
            (comparison["model"] == "enriched_logistic")
            &
            (comparison["probability_type"] == "calibrated")
        ]

        if not enriched.empty:

            metrics = enriched.iloc[0]

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "ROC-AUC",
                f"{metrics['roc_auc']:.4f}",
            )

            col2.metric(
                "Average Precision",
                f"{metrics['average_precision']:.4f}",
            )

            col3.metric(
                "Brier Score",
                f"{metrics['brier_score']:.4f}",
            )

            col4.metric(
                "Log Loss",
                f"{metrics['log_loss']:.4f}",
            )

    else:
        st.warning(
            "Run model calibration before viewing model metrics."
        )

    st.markdown("### Platform Capabilities")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 📊 Predictive Analytics")

        st.write(
            "Uses application and historical credit features "
            "to estimate payment-difficulty probability."
        )

        st.markdown("#### 🧠 Explainable AI")

        st.write(
            "Uses SHAP to identify influential features "
            "and explain individual model predictions."
        )

    with col2:

        st.markdown("#### ⚖️ Fairness Monitoring")

        st.write(
            "Examines prediction performance and probability "
            "calibration across demographic groups."
        )

        st.markdown("#### 📈 Model Evaluation")

        st.write(
            "Displays ROC-AUC, Average Precision, Brier score, "
            "threshold sensitivity and log loss."
        )

    st.divider()

    st.markdown("### Model Comparison")

    if model_comparison is not None:

        display_columns = [
            "model",
            "roc_auc",
            "average_precision",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1_score",
        ]

        available = [
            column
            for column in display_columns
            if column in model_comparison.columns
        ]

        st.dataframe(
            model_comparison[available],
            use_container_width=True,
            hide_index=True,
        )

    else:
        show_missing_report("model_comparison.csv")

    st.markdown(
        """
        <div class="notice">
        <b>Responsible AI notice:</b>
        This is an educational research prototype.
        Its output estimates recorded payment-difficulty risk.
        It does not predict actual bank approval or rejection and
        must not be used as an autonomous lending decision.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE 2: APPLICANT ASSESSMENT
# ============================================================

elif page == "Applicant Assessment":

    show_page_header(
        "Applicant Risk Assessment",
        "Look up an existing applicant from the Home Credit test dataset",
    )

    st.info(
        "This demonstration scores existing test-dataset applicants. "
        "It does not create a new applicant profile from manually "
        "entered information."
    )

    if not CALIBRATED_MODEL_FILE.exists():
        st.error(
            "Calibrated model file is missing. "
            "Run the calibration pipeline first."
        )

    else:

        st.markdown("### Applicant Lookup")

        with st.form("applicant_lookup_form"):

            applicant_id_input = st.text_input(
                "Applicant ID (SK_ID_CURR)",
                placeholder="Enter an applicant ID",
            )

            submitted = st.form_submit_button(
                "Assess Applicant",
                type="primary",
                use_container_width=True,
            )

        if submitted:

            if not applicant_id_input.strip():

                st.error("Please enter an applicant ID.")

            else:

                try:

                    applicant_id = int(
                        applicant_id_input.strip()
                    )

                    with st.spinner(
                        "Loading model and applicant records..."
                    ):

                        model = load_model()
                        applicants = load_test_applicants()

                    if applicant_id not in applicants.index:

                        st.error(
                            "Applicant ID not found in the test dataset."
                        )

                    else:

                        applicant = applicants.loc[
                            [applicant_id]
                        ]

                        if applicant.shape[1] != 390:
                            st.error(
                                "Feature count mismatch. "
                                f"Expected 390, received "
                                f"{applicant.shape[1]}."
                            )

                        else:

                            # Calibrated probability prediction.
                            probability = float(
                                model.predict_proba(
                                    applicant
                                )[0, 1]
                            )

                            st.divider()

                            st.markdown("### Assessment Result")

                            col1, col2 = st.columns(2)

                            with col1:

                                st.metric(
                                    "Predicted Payment-Difficulty Probability",
                                    f"{probability:.2%}",
                                )

                            with col2:

                                st.metric(
                                    "Applicant ID",
                                    str(applicant_id),
                                )

                            st.progress(
                                min(
                                    max(probability, 0.0),
                                    1.0,
                                )
                            )

                            st.markdown(
                                """
                                **Interpretation:** The displayed value
                                estimates the probability of the dataset's
                                recorded payment-difficulty outcome.
                                It is not a loan approval probability.
                                """
                            )

                            st.divider()

                            st.markdown(
                                "### Applicant Feature Information"
                            )

                            # Display a few available application fields.
                            display_fields = [
                                "AMT_INCOME_TOTAL",
                                "AMT_CREDIT",
                                "AMT_ANNUITY",
                                "AMT_GOODS_PRICE",
                                "DAYS_BIRTH",
                                "NAME_EDUCATION_TYPE",
                                "OCCUPATION_TYPE",
                                "NAME_INCOME_TYPE",
                                "NAME_HOUSING_TYPE",
                            ]

                            present_fields = [
                                column
                                for column in display_fields
                                if column in applicant.columns
                            ]

                            details = applicant[
                                present_fields
                            ].T.reset_index()

                            details.columns = [
                                "Feature",
                                "Value",
                            ]

                            st.dataframe(
                                details,
                                use_container_width=True,
                                hide_index=True,
                            )

                            st.success(
                                "Applicant assessment completed."
                            )

                            st.caption(
                                "Prediction generated using "
                                "the calibrated enriched logistic model."
                            )

                            st.divider()

                            st.markdown(
                                "### Applicant-specific SHAP explanation"
                            )

                            if st.button(
                                "Generate SHAP Explanation",
                                key=f"live_shap_{applicant_id}",
                                use_container_width=True,
                            ):

                                with st.spinner(
                                    "Calculating applicant-specific explanations..."
                                ):

                                    from src.evaluation.live_shap import (
                                        explain_applicant,
                                    )

                                    explanation = explain_applicant(
                                        calibrated_model=model,
                                        applicant=applicant,
                                    )

                                shap_features = explanation["features"]

                                st.success(
                                    "Applicant explanation generated."
                                )

                                st.metric(
                                    "Underlying average logistic decision score",
                                    f"{explanation['mean_decision_score']:.4f}",
                                )

                                st.caption(
                                    "This score is on the raw logistic scale, "
                                    "not the calibrated probability."
                                )

                                positive_features = (
                                    shap_features[
                                        shap_features[
                                            "mean_shap_contribution"
                                        ] > 0
                                    ]
                                    .head(10)
                                )

                                negative_features = (
                                    shap_features[
                                        shap_features[
                                            "mean_shap_contribution"
                                        ] < 0
                                    ]
                                    .head(10)
                                )

                                st.markdown(
                                    "#### Features pushing the score higher"
                                )

                                if not positive_features.empty:

                                    st.bar_chart(
                                        positive_features
                                        .sort_values(
                                            "mean_shap_contribution"
                                        )
                                        .set_index("feature")[
                                            "mean_shap_contribution"
                                        ]
                                    )

                                else:
                                    st.info(
                                        "No positive contributions found."
                                    )

                                st.markdown(
                                    "#### Features pushing the score lower"
                                )

                                if not negative_features.empty:

                                    st.bar_chart(
                                        negative_features
                                        .sort_values(
                                            "mean_shap_contribution"
                                        )
                                        .set_index("feature")[
                                            "mean_shap_contribution"
                                        ]
                                    )

                                else:
                                    st.info(
                                        "No negative contributions found."
                                    )

                                st.markdown(
                                    "#### Detailed SHAP contributions"
                                )

                                st.dataframe(
                                    shap_features.head(25),
                                    use_container_width=True,
                                    hide_index=True,
                                )

                                st.caption(
                                    "Contributions are averaged across "
                                    "the five underlying logistic models. "
                                    "They explain the raw logistic decision "
                                    "score, not direct changes in calibrated "
                                    "probability. They do not establish causation."
                                )


                except ValueError:

                    st.error(
                        "Applicant ID must be a valid integer."
                    )

                except FileNotFoundError as error:

                    st.error(str(error))

                except Exception as error:

                    st.exception(error)


# ============================================================
# PAGE 3: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    show_page_header(
        "Model Performance",
        "Compare predictive performance before and after calibration",
    )

    raw_comparison = load_report(
        "model_comparison.csv"
    )

    calibrated_comparison = load_report(
        "calibrated_model_comparison.csv"
    )

    if raw_comparison is not None:

        st.markdown("### Application-only vs Enriched Models")

        st.dataframe(
            raw_comparison,
            use_container_width=True,
            hide_index=True,
        )

    else:

        show_missing_report("model_comparison.csv")

    st.divider()

    if calibrated_comparison is not None:

        st.markdown("### Probability Calibration Results")

        st.dataframe(
            calibrated_comparison,
            use_container_width=True,
            hide_index=True,
        )

        chart_data = calibrated_comparison[
            [
                "model",
                "probability_type",
                "brier_score",
            ]
        ].copy()

        chart_data["model_type"] = (
            chart_data["model"]
            + " - "
            + chart_data["probability_type"]
        )

        st.markdown("#### Brier Score Comparison")

        st.bar_chart(
            chart_data.set_index("model_type")[
                "brier_score"
            ]
        )

    else:

        show_missing_report(
            "calibrated_model_comparison.csv"
        )

    st.divider()

    st.markdown("### Threshold Sensitivity")

    threshold_data = load_report(
        "calibrated_threshold_comparison.csv"
    )

    if threshold_data is not None:

        metric = st.selectbox(
            "Choose evaluation metric",
            [
                "f1_score",
                "precision",
                "recall",
                "balanced_accuracy",
                "false_positive_rate",
                "risk_flag_rate",
            ],
        )

        if metric in threshold_data.columns:

            chart_data = threshold_data.pivot(
                index="threshold",
                columns="model",
                values=metric,
            )

            st.line_chart(chart_data)

            st.dataframe(
                threshold_data[
                    [
                        "model",
                        "threshold",
                        metric,
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    else:

        show_missing_report(
            "calibrated_threshold_comparison.csv"
        )

    st.caption(
        "Thresholds are experimental analysis settings, "
        "not approved lending decision cutoffs."
    )


# ============================================================
# PAGE 4: FAIRNESS AND CALIBRATION
# ============================================================

elif page == "Fairness & Calibration":

    show_page_header(
        "Fairness & Calibration Monitoring",
        "Compare probability calibration and prediction differences across groups",
    )

    calibration_data = load_report(
        "calibrated_subgroup_calibration.csv"
    )

    fairness_data = load_report(
        "calibrated_fairness_thresholds.csv"
    )

    if calibration_data is not None:

        st.markdown("### Subgroup Calibration")

        model_options = sorted(
            calibration_data["model"].unique()
        )

        selected_model = st.selectbox(
            "Select model",
            model_options,
            key="fairness_model",
        )

        filtered = calibration_data[
            calibration_data["model"] == selected_model
        ]

        attribute_options = sorted(
            filtered["attribute"].unique()
        )

        selected_attribute = st.selectbox(
            "Select demographic attribute",
            attribute_options,
        )

        selected = filtered[
            filtered["attribute"] == selected_attribute
        ]

        display_columns = [
            "group",
            "applicants",
            "positive_cases",
            "actual_event_rate",
            "mean_predicted_probability",
            "calibration_gap",
            "brier_score",
            "small_group_warning",
        ]

        available = [
            column
            for column in display_columns
            if column in selected.columns
        ]

        st.dataframe(
            selected[available],
            use_container_width=True,
            hide_index=True,
        )

        chart = selected.set_index("group")[
            [
                "actual_event_rate",
                "mean_predicted_probability",
            ]
        ]

        st.markdown("#### Actual vs Predicted Event Rates")

        st.bar_chart(chart)

    else:

        show_missing_report(
            "calibrated_subgroup_calibration.csv"
        )

    st.divider()

    st.markdown("### Fairness Threshold Analysis")

    if fairness_data is not None:

        selected_model_threshold = st.selectbox(
            "Model for threshold analysis",
            sorted(fairness_data["model"].unique()),
            key="threshold_model_fairness",
        )

        selected_attribute_threshold = st.selectbox(
            "Demographic attribute",
            sorted(fairness_data["attribute"].unique()),
            key="threshold_attribute_fairness",
        )

        selected_threshold = st.select_slider(
            "Classification threshold",
            options=sorted(
                fairness_data["threshold"].unique()
            ),
            value=0.10,
        )

        result = fairness_data[
            (
                fairness_data["model"]
                == selected_model_threshold
            )
            &
            (
                fairness_data["attribute"]
                == selected_attribute_threshold
            )
            &
            (
                fairness_data["threshold"]
                == selected_threshold
            )
        ]

        if not result.empty:

            display_columns = [
                "group",
                "applicants",
                "actual_event_rate",
                "risk_flag_rate",
                "recall_tpr",
                "false_positive_rate",
                "precision",
                "small_group_warning",
            ]

            available = [
                column
                for column in display_columns
                if column in result.columns
            ]

            st.dataframe(
                result[available],
                use_container_width=True,
                hide_index=True,
            )

    else:

        show_missing_report(
            "calibrated_fairness_thresholds.csv"
        )

    st.warning(
        "Subgroup differences require further investigation. "
        "This dashboard does not certify legal or statistical fairness "
        "and does not apply demographic-specific thresholds."
    )


# ============================================================
# PAGE 5: EXPLAINABLE AI
# ============================================================

elif page == "Explainable AI":

    show_page_header(
        "Explainable AI",
        "SHAP feature importance and individual applicant explanations",
    )

    shap_report = load_report(
        "shap_global_importance.csv"
    )

    if shap_report is not None:

        st.markdown("### Global SHAP Feature Importance")

        st.image(
            str(
                REPORT_DIR
                / "shap_global_importance.png"
            ),
            use_container_width=True,
        )

        st.markdown("### Top 25 Influential Features")

        st.dataframe(
            shap_report.head(25),
            use_container_width=True,
            hide_index=True,
        )

    else:

        show_missing_report(
            "shap_global_importance.csv"
        )

    st.divider()

    st.markdown("### Individual Applicant Explanations")

    cases = {
        "Lowest predicted probability": (
            "shap_waterfall_lowest_probability.png",
            "shap_local_lowest_probability.csv",
        ),
        "Median predicted probability": (
            "shap_waterfall_median_probability.png",
            "shap_local_median_probability.csv",
        ),
        "Highest predicted probability": (
            "shap_waterfall_highest_probability.png",
            "shap_local_highest_probability.csv",
        ),
    }

    selected_case = st.selectbox(
        "Select an explanation case",
        list(cases.keys()),
    )

    image_name, csv_name = cases[selected_case]

    image_path = REPORT_DIR / image_name

    if image_path.exists():

        st.image(
            str(image_path),
            use_container_width=True,
        )

    else:

        show_missing_report(image_name)

    local_data = load_report(csv_name)

    if local_data is not None:

        st.markdown("### Individual Feature Contributions")

        st.dataframe(
            local_data.head(20),
            use_container_width=True,
            hide_index=True,
        )

    else:

        show_missing_report(csv_name)

    st.info(
        "SHAP explanations describe contributions to the underlying "
        "logistic decision score. They are not causal explanations "
        "or direct percentage-point contributions to calibrated "
        "ensemble probability."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "BankWise-AI | AI-Powered Credit Risk & Loan Underwriting "
    "Research Prototype"
)

st.caption(
    "The model estimates recorded payment difficulties from "
    "historical data. It does not determine actual loan approval "
    "or rejection. Human review and responsible-use safeguards "
    "are required for any real-world application."
)
