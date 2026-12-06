
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.decision.affordability import calculate_loan_affordability
from src.decision.policy import create_human_review_recommendation
from src.demo.scenarios import DEMO_PROFILES, run_demo_scenario
from src.inference.model_registry import align_features, read_model_metadata, resolve_active_model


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

BENCHMARK_MODEL_FILE = MODEL_DIR / "final_benchmark_calibrated.joblib"
LEGACY_MODEL_FILE = MODEL_DIR / "enriched_logistic_calibrated.joblib"
ACTIVE_MODEL_INFO = resolve_active_model(ROOT)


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


def load_json_report(filename):
    path = report_file(filename)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError) as error:
        st.warning(f"Could not read {filename}: {error}")
        return None


def load_public_benchmark_summary():
    path = ROOT / "assets" / "public_benchmark_summary.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError) as error:
        st.warning(f"Could not read public benchmark summary: {error}")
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
def load_model(model_path: str):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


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
            "Portfolio Demo",
            "Applicant Assessment",
            "Model Performance",
            "Fairness & Calibration",
            "Explainable AI",
            "Affordability & Human Review",
        ],
    )

    st.divider()

    st.markdown("### Project Information")

    st.caption("Dataset: Home Credit Default Risk")

    st.caption("Baseline: Calibrated Logistic Regression")

    st.caption("Advanced candidates: Logistic, Random Forest, Gradient Boosting")

    st.caption("Benchmark split: 70/15/15")

    if ACTIVE_MODEL_INFO is None:
        st.caption("Local inference model: not installed")
    else:
        st.caption(f"Active inference model: {ACTIVE_MODEL_INFO.label}")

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

    benchmark_results = (
        load_json_report("final_benchmark_metrics.json")
        or load_public_benchmark_summary()
    )
    final_metrics = (
        benchmark_results.get("final_test_metrics", {})
        if benchmark_results else {}
    )

    if final_metrics:
        st.markdown("### Latest benchmark · final holdout")
        metric_source = (
            "Local final-test report"
            if report_file("final_benchmark_metrics.json").exists()
            else "Published aggregate benchmark summary"
        )
        st.caption(
            f"Selected model: {benchmark_results.get('selected_model', 'Not recorded')} "
            f"· {metric_source}. These are advanced benchmark final-test metrics."
        )
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROC-AUC", f"{final_metrics.get('roc_auc', float('nan')):.4f}")
        col2.metric("Average Precision", f"{final_metrics.get('average_precision', float('nan')):.4f}")
        col3.metric("Brier Score", f"{final_metrics.get('brier_score', float('nan')):.5f}")
        col4.metric("Log Loss", f"{final_metrics.get('log_loss', float('nan')):.5f}")
        if ACTIVE_MODEL_INFO is None:
            st.warning(
                "The final benchmark report is available, but its local model artifact "
                "is not installed. Local applicant inference is unavailable; the "
                "Portfolio Demo remains available."
            )
        elif ACTIVE_MODEL_INFO.source != "final_benchmark":
            st.warning(
                "The local inference artifact is the earlier baseline, not the "
                "advanced benchmark model shown above."
            )
    else:
        comparison = load_report("calibrated_model_comparison.csv")
        if comparison is not None:
            st.warning("Advanced benchmark metrics are unavailable. Showing the earlier enriched baseline results.")
            enriched = comparison[
                (comparison["model"] == "enriched_logistic")
                & (comparison["probability_type"] == "calibrated")
            ]
            if not enriched.empty:
                metrics = enriched.iloc[0]
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Baseline ROC-AUC", f"{metrics['roc_auc']:.4f}")
                col2.metric("Baseline Average Precision", f"{metrics['average_precision']:.4f}")
                col3.metric("Baseline Brier Score", f"{metrics['brier_score']:.5f}")
                col4.metric("Baseline Log Loss", f"{metrics['log_loss']:.5f}")
        else:
            st.info("Run the local benchmark to populate model evaluation metrics.")

    model_comparison = load_report("model_comparison.csv")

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

    st.markdown("### Earlier baseline model comparison")
    st.caption(
        "This table is retained as a historical comparison from the earlier "
        "baseline experiment; the latest advanced benchmark metrics are shown above."
    )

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
        st.info(
            "The earlier baseline comparison table is kept in local research reports "
            "and is not bundled with the public portfolio demo."
        )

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
        "Look up an existing applicant and explain the model prediction",
    )

    st.info(
        "This local workflow uses the enriched Home Credit test dataset and "
        "the active local model artifact. It does not approve or reject loans."
    )
    if ACTIVE_MODEL_INFO is None:
        st.warning(
            "No local inference model is installed. Use Portfolio Demo for a "
            "self-contained synthetic walkthrough, or install the local model "
            "artifact and enriched applicant file for real model inference."
        )
    else:
        st.caption(f"Active inference artifact: {ACTIVE_MODEL_INFO.label}")

    # Keep the selected applicant and SHAP output across Streamlit reruns.
    if "selected_applicant_id" not in st.session_state:
        st.session_state.selected_applicant_id = None

    if "live_shap_result" not in st.session_state:
        st.session_state.live_shap_result = None

    if "risk_candidate_table" not in st.session_state:
        st.session_state.risk_candidate_table = None

    st.markdown("### Find applicants by predicted probability")

    with st.expander(
        "Browse the test dataset (no need to guess applicant IDs)",
        expanded=True,
    ):
        st.caption(
            "Choose a minimum predicted probability, then search the "
            "existing test applicants. This is an exploratory lookup, "
            "not a lending decision threshold."
        )

        minimum_probability_percent = st.slider(
            "Minimum payment-difficulty probability",
            min_value=0,
            max_value=100,
            value=40,
            step=5,
            format="%d%%",
            key="candidate_minimum_probability",
        )
        minimum_probability = minimum_probability_percent / 100.0

        if st.button(
            "Find matching applicants",
            key="find_risk_candidates",
            use_container_width=True,
        ):
            try:
                with st.spinner(
                    "Scoring the test applicants and finding matches..."
                ):
                    if ACTIVE_MODEL_INFO is None:
                        raise FileNotFoundError(
                            "No local model artifact is installed. Use Portfolio Demo."
                        )
                    candidate_model = load_model(str(ACTIVE_MODEL_INFO.path))
                    candidate_applicants = load_test_applicants()
                    candidate_model_inputs = align_features(
                        candidate_applicants, ACTIVE_MODEL_INFO
                    )
                    candidate_probabilities = candidate_model.predict_proba(
                        candidate_model_inputs
                    )[:, 1]

                    candidate_table = pd.DataFrame(
                        {
                            "Applicant ID": candidate_applicants.index.to_numpy(),
                            "Predicted probability": candidate_probabilities,
                        }
                    )

                    candidate_table = (
                        candidate_table[
                            candidate_table["Predicted probability"]
                            >= minimum_probability
                        ]
                        .sort_values(
                            "Predicted probability",
                            ascending=False,
                        )
                        .head(100)
                        .reset_index(drop=True)
                    )

                    st.session_state.risk_candidate_table = candidate_table

            except Exception as error:
                st.error("Could not search the test applicants.")
                st.exception(error)

        candidate_table = st.session_state.risk_candidate_table

        if candidate_table is not None:
            if candidate_table.empty:
                st.warning(
                    "No applicants matched that probability level. "
                    "Try a lower minimum and search again."
                )
            else:
                st.success(
                    f"Found matching applicants. Showing up to "
                    f"{len(candidate_table)} candidates, sorted from "
                    "highest to lowest predicted probability."
                )

                display_candidates = candidate_table.head(10).copy()
                display_candidates["Predicted probability"] = (
                    display_candidates["Predicted probability"].map(
                        lambda value: f"{value:.2%}"
                    )
                )
                st.dataframe(
                    display_candidates,
                    use_container_width=True,
                    hide_index=True,
                )

                candidate_options = {
                    (
                        f"{int(row['Applicant ID'])} — "
                        f"{row['Predicted probability']:.2%}"
                    ): int(row["Applicant ID"])
                    for _, row in candidate_table.iterrows()
                }

                selected_candidate_label = st.selectbox(
                    "Choose an applicant to assess",
                    options=list(candidate_options.keys()),
                    key="risk_candidate_selection",
                )

                if st.button(
                    "Assess selected applicant",
                    key="assess_selected_candidate",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state.selected_applicant_id = (
                        candidate_options[selected_candidate_label]
                    )
                    st.session_state.live_shap_result = None

    st.divider()

    with st.form("applicant_lookup_form"):
        applicant_id_input = st.text_input(
            "Applicant ID (SK_ID_CURR)",
            placeholder="Enter a valid test applicant ID",
        )
        submitted = st.form_submit_button(
            "Assess Applicant",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            new_applicant_id = int(applicant_id_input.strip())
            if new_applicant_id <= 0:
                st.error("Enter a positive applicant ID.")
            else:
                st.session_state.selected_applicant_id = new_applicant_id
                st.session_state.live_shap_result = None
        except ValueError:
            st.error("Applicant ID must be a valid integer.")

    applicant_id = st.session_state.selected_applicant_id

    if applicant_id is None:
        st.info("Enter an applicant ID and click Assess Applicant to begin.")
    else:
        try:
            with st.spinner("Loading applicant and calibrated model..."):
                if ACTIVE_MODEL_INFO is None:
                    raise FileNotFoundError(
                        "No local model artifact is installed. Use Portfolio Demo."
                    )
                model = load_model(str(ACTIVE_MODEL_INFO.path))
                applicants = load_test_applicants()

            if applicant_id not in applicants.index:
                st.error(
                    "Applicant ID not found in the test dataset. "
                    "Please use an ID from application_test_enriched.csv."
                )
                st.session_state.selected_applicant_id = None
                st.session_state.live_shap_result = None
            else:
                applicant_raw = applicants.loc[[applicant_id]]
                applicant = align_features(applicant_raw, ACTIVE_MODEL_INFO)

                expected_features = read_model_metadata(ACTIVE_MODEL_INFO).get(
                    "feature_count", applicant.shape[1]
                )
                if applicant.shape[1] != expected_features:
                    st.error(
                        f"Feature mismatch: expected {expected_features}, "
                        f"received {applicant.shape[1]}."
                    )
                else:
                    probability = float(model.predict_proba(applicant)[0, 1])

                    st.divider()
                    st.markdown("### Assessment Result")

                    col1, col2 = st.columns(2)
                    col1.metric(
                        "Payment-Difficulty Probability",
                        f"{probability:.2%}",
                    )
                    col2.metric("Applicant ID", str(applicant_id))

                    st.progress(min(max(probability, 0.0), 1.0))

                    st.caption(
                        "This estimates the dataset's recorded "
                        "payment-difficulty outcome. It is not a "
                        "loan approval probability."
                    )

                    st.markdown("### Applicant Feature Information")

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
                        column for column in display_fields
                        if column in applicant.columns
                    ]
                    details = applicant[present_fields].T.reset_index()
                    details.columns = ["Feature", "Value"]
                    st.dataframe(
                        details,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.divider()
                    st.markdown("### Applicant-Specific SHAP Explanation")

                    if st.button(
                        "Generate SHAP Explanation",
                        key=f"live_shap_{applicant_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        try:
                            with st.spinner(
                                "Calculating SHAP contributions for the active calibrated model..."
                            ):
                                from src.evaluation.live_shap import explain_applicant

                                result = explain_applicant(
                                    calibrated_model=model,
                                    applicant=applicant,
                                )
                                st.session_state.live_shap_result = result

                            st.success("SHAP explanation generated.")
                        except Exception as error:
                            st.error("Unable to generate the SHAP explanation.")
                            st.exception(error)

                    # Render saved results on every rerun after generation.
                    shap_result = st.session_state.live_shap_result
                    shap_features = (
                        shap_result["features"]
                        if isinstance(shap_result, dict)
                        else shap_result
                    )

                    if shap_features is not None:
                        st.markdown("#### Features pushing the score higher")
                        positive = shap_features[
                            shap_features["mean_shap_contribution"] > 0
                        ].head(10)

                        if not positive.empty:
                            st.bar_chart(
                                positive.sort_values(
                                    "mean_shap_contribution"
                                ).set_index("feature")[
                                    "mean_shap_contribution"
                                ]
                            )
                        else:
                            st.info("No positive contributions found.")

                        st.markdown("#### Features pushing the score lower")
                        negative = shap_features[
                            shap_features["mean_shap_contribution"] < 0
                        ].head(10)

                        if not negative.empty:
                            st.bar_chart(
                                negative.sort_values(
                                    "mean_shap_contribution"
                                ).set_index("feature")[
                                    "mean_shap_contribution"
                                ]
                            )
                        else:
                            st.info("No negative contributions found.")

                        st.markdown("#### Detailed SHAP Contributions")
                        st.dataframe(
                            shap_features.head(25),
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.caption(
                            f"Contributions are averaged across "
                            f"{shap_result.get('ensemble_members', 'the available')} "
                            f"underlying logistic model member(s). They explain "
                            f"the raw logistic decision score, not direct changes "
                            f"in calibrated probability, and do not establish causation."
                        )

        except FileNotFoundError as error:
            st.error(str(error))
        except Exception as error:
            st.error("Applicant assessment failed.")
            st.exception(error)


# ============================================================
# PAGE 3: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    show_page_header(
        "Model Performance",
        "Latest benchmark results, model selection and threshold behaviour",
    )

    final_results = (
        load_json_report("final_benchmark_metrics.json")
        or load_public_benchmark_summary()
    )
    leaderboard = load_report("benchmark_cv_leaderboard.csv")
    if leaderboard is None:
        public_summary = load_public_benchmark_summary()
        if public_summary and public_summary.get("cv_leaderboard"):
            leaderboard = pd.DataFrame(public_summary["cv_leaderboard"])

    if final_results and final_results.get("final_test_metrics"):
        metrics = final_results["final_test_metrics"]
        st.markdown("### Selected model · final holdout")
        st.write(f"**{final_results.get('selected_model', 'Not recorded')}**")
        st.caption(
            "Candidate selection used development-only 5-fold cross-validation. "
            "The F2 threshold was selected on validation data. The final test "
            "partition is for reporting, not further tuning."
        )
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROC-AUC", f"{metrics.get('roc_auc', float('nan')):.4f}")
        col2.metric("Average Precision", f"{metrics.get('average_precision', float('nan')):.4f}")
        col3.metric("Brier Score", f"{metrics.get('brier_score', float('nan')):.5f}")
        col4.metric("Log Loss", f"{metrics.get('log_loss', float('nan')):.5f}")

        operational = [
            ("Selected threshold", f"{metrics.get('threshold', float('nan')):.4f}"),
            ("Precision", f"{metrics.get('precision', float('nan')):.2%}"),
            ("Recall", f"{metrics.get('recall', float('nan')):.2%}"),
            ("Risk-flag rate", f"{metrics.get('risk_flag_rate', float('nan')):.2%}"),
        ]
        cols = st.columns(4)
        for column, (label, value) in zip(cols, operational):
            column.metric(label, value)

        with st.expander("Final-test confusion matrix counts"):
            cm = pd.DataFrame(
                [
                    {"Outcome": "Actual payment difficulty", "Count": metrics.get("true_positive", 0) + metrics.get("false_negative", 0)},
                    {"Outcome": "True positives", "Count": metrics.get("true_positive", 0)},
                    {"Outcome": "False positives", "Count": metrics.get("false_positive", 0)},
                    {"Outcome": "True negatives", "Count": metrics.get("true_negative", 0)},
                    {"Outcome": "False negatives", "Count": metrics.get("false_negative", 0)},
                ]
            )
            st.dataframe(cm, use_container_width=True, hide_index=True)
        st.warning(
            "The selected threshold is an F2-oriented research operating point, "
            "not a bank approval or rejection cutoff. Its precision and false-positive "
            "count must be considered before interpreting risk flags."
        )
    else:
        st.info(
            "The advanced benchmark report is not available. Run the local "
            "benchmark and refresh this page."
        )

    st.divider()
    st.markdown("### Development cross-validation leaderboard")
    if leaderboard is not None:
        st.dataframe(leaderboard, use_container_width=True, hide_index=True)
        if "uncalibrated_brier_score_mean" in leaderboard.columns:
            st.caption(
                "CV Brier scores are calculated from raw, uncalibrated candidate "
                "probabilities. Do not compare them as final calibrated probability quality."
            )
    else:
        st.info("No advanced benchmark leaderboard found in the local reports folder.")

    threshold_curve = load_report("benchmark_validation_threshold_curve.csv")
    if threshold_curve is not None and "f2_score" in threshold_curve.columns:
        st.divider()
        st.markdown("### Validation threshold selection")
        st.line_chart(
            threshold_curve.set_index("threshold")[["precision", "recall", "f2_score"]]
        )
        st.caption(
            "The threshold is chosen on validation data by F2 maximization. "
            "It is a research operating point, not a lending cutoff."
        )

    current_fairness = load_report("final_benchmark_fairness_summary.csv")
    current_groups = load_report("final_benchmark_group_metrics.csv")
    if current_fairness is None:
        public_summary = load_public_benchmark_summary()
        if public_summary and public_summary.get("fairness_summary"):
            current_fairness = pd.DataFrame(public_summary["fairness_summary"])
    if current_fairness is not None:
        st.divider()
        st.markdown("### Current benchmark · final-test subgroup disparities")
        st.dataframe(current_fairness, use_container_width=True, hide_index=True)
        if current_groups is not None:
            with st.expander("Detailed subgroup metrics and sample sizes"):
                st.dataframe(current_groups, use_container_width=True, hide_index=True)

    with st.expander("Earlier baseline experiments (separate model run)"):
        st.caption(
            "The following reports belong to the earlier enriched Logistic Regression "
            "baseline and should not be presented as metrics for the advanced benchmark model."
        )
        raw_comparison = load_report("model_comparison.csv")
        calibrated_comparison = load_report("calibrated_model_comparison.csv")
        threshold_data = load_report("calibrated_threshold_comparison.csv")

        if raw_comparison is not None:
            st.markdown("#### Application-only vs enriched baseline")
            st.dataframe(raw_comparison, use_container_width=True, hide_index=True)
        if calibrated_comparison is not None:
            st.markdown("#### Earlier calibration results")
            st.dataframe(calibrated_comparison, use_container_width=True, hide_index=True)
        if threshold_data is not None:
            st.markdown("#### Earlier threshold sensitivity")
            metric_options = [
                name for name in [
                    "f1_score", "precision", "recall",
                    "balanced_accuracy", "false_positive_rate", "risk_flag_rate"
                ] if name in threshold_data.columns
            ]
            if metric_options:
                metric = st.selectbox(
                    "Earlier baseline metric",
                    metric_options,
                    key="legacy_threshold_metric",
                )
                chart_data = threshold_data.pivot(
                    index="threshold", columns="model", values=metric
                )
                st.line_chart(chart_data)



# ============================================================
# PAGE 4: FAIRNESS AND CALIBRATION
# ============================================================

elif page == "Fairness & Calibration":

    show_page_header(
        "Fairness & Calibration Monitoring",
        "Compare probability calibration and prediction differences across groups",
    )

    current_group_metrics = load_report("final_benchmark_group_metrics.csv")
    current_fairness_summary = load_report("final_benchmark_fairness_summary.csv")
    if current_fairness_summary is None:
        public_summary = load_public_benchmark_summary()
        if public_summary and public_summary.get("fairness_summary"):
            current_fairness_summary = pd.DataFrame(public_summary["fairness_summary"])
    if current_fairness_summary is not None:
        st.markdown("### Current advanced benchmark · final-test subgroup diagnostics")
        st.caption(
            "These reports correspond to the selected advanced benchmark model and "
            "its final-test partition. Group gaps are descriptive diagnostics, not "
            "fairness certification."
        )
        st.dataframe(
            current_fairness_summary,
            use_container_width=True,
            hide_index=True,
        )
        if current_group_metrics is not None:
            with st.expander("Current benchmark group-level metrics and sample counts"):
                st.dataframe(
                    current_group_metrics,
                    use_container_width=True,
                    hide_index=True,
                )
        st.divider()

    with st.expander("Earlier fairness experiments · baseline model and validation split", expanded=False):
        st.markdown("### Earlier fairness research (separate baseline model and validation split)")
        st.caption(
            "The gender sensitivity, gender ablation and 2,000-replicate bootstrap "
            "reports below belong to earlier baseline experiments. They are valuable "
            "research findings but are not measurements of the advanced final benchmark model."
        )

        calibration_data = load_report(
            "calibrated_subgroup_calibration.csv"
        )

        fairness_data = load_report(
            "calibrated_fairness_thresholds.csv"
        )

        st.markdown("### Gender Feature Sensitivity Check")

        st.write(
            "This diagnostic compares each test applicant's calibrated "
            "probability with a counterfactual copy where CODE_GENDER is "
            "switched between F and M while all other input columns are held "
            "fixed. It measures model sensitivity, not causality or legal fairness."
        )

        gender_sensitivity = load_report(
            "gender_sensitivity_summary.csv"
        )
        gender_overall = load_report(
            "gender_sensitivity_overall.csv"
        )

        if gender_overall is not None:
            st.markdown("#### Overall sensitivity")
            st.dataframe(
                gender_overall,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "Sensitivity report not generated yet. Run "
                "`python -m src.evaluation.gender_sensitivity_audit` "
                "from the project root, then refresh this page."
            )

        if gender_sensitivity is not None:
            st.markdown("#### Results by original gender")
            st.dataframe(
                gender_sensitivity,
                use_container_width=True,
                hide_index=True,
            )

        st.divider()

        st.markdown("### Gender-Excluded Model Ablation")

        st.write(
            "Compares the existing enriched calibrated model with an "
            "otherwise equivalent model retrained without CODE_GENDER. "
            "Both are evaluated on the same held-out validation applicants. "
            "Removing one feature does not guarantee fairness because other "
            "features may act as proxies."
        )

        ablation_comparison = load_report(
            "gender_ablation_model_comparison.csv"
        )
        ablation_disparity = load_report(
            "gender_ablation_disparity_summary.csv"
        )
        ablation_subgroups = load_report(
            "gender_ablation_subgroup_metrics.csv"
        )

        if ablation_comparison is not None:
            st.markdown("#### Predictive performance")
            st.dataframe(
                ablation_comparison,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "Ablation results are not available yet. Run "
                "`python -m src.evaluation.gender_ablation_audit` "
                "from the project root, then refresh this page."
            )

        if ablation_disparity is not None:
            st.markdown("#### Between-group disparity ranges")
            st.caption(
                "Each gap is the maximum minus minimum subgroup metric. "
                "Columns ending in 'groups_ge_200' exclude groups with fewer "
                "than 200 applicants and are preferable for cautious comparison. "
                "Columns ending in 'all_groups' retain every group for transparency. "
                "These are descriptive comparisons, not fairness pass/fail tests."
            )
            st.dataframe(
                ablation_disparity,
                use_container_width=True,
                hide_index=True,
            )

        if ablation_subgroups is not None:
            with st.expander("View detailed subgroup results"):
                st.dataframe(
                    ablation_subgroups,
                    use_container_width=True,
                    hide_index=True,
                )

        st.divider()

        st.markdown("### Paired Bootstrap Confidence Interval Audit")

        st.write(
            "This analysis compares the gender-included and gender-excluded "
            "models using paired bootstrap resampling on the same validation "
            "applicants. Confidence intervals summarize uncertainty on this "
            "validation sample; they do not certify fairness or legal compliance."
        )

        bootstrap_performance = load_report(
            "bootstrap_model_performance_ci.csv"
        )
        bootstrap_subgroups = load_report(
            "bootstrap_subgroup_disparity_ci.csv"
        )

        if bootstrap_performance is not None:
            st.markdown("#### Overall predictive performance differences")
            st.caption(
                "Differences are gender-excluded minus gender-included. "
                "For ROC-AUC and Average Precision, positive is better; "
                "for Brier Score and Log Loss, negative is better. "
                "A 95% interval containing zero does not clearly distinguish "
                "the observed difference from zero in this bootstrap analysis. "
                "Holm-adjusted p-values correct for multiple comparisons within "
                "the overall-metric family and subgroup-disparity family. "
                "The displayed confidence intervals remain nominal, unadjusted 95% intervals."
            )
            performance_columns = [
                "metric",
                "with_gender_point_estimate",
                "without_gender_point_estimate",
                "difference_without_minus_with",
                "ci_lower_95",
                "ci_upper_95",
                "ci_excludes_zero",
                "bootstrap_p_value",
                "holm_adjusted_p_value",
                "holm_significant_0_05",
            ]
            available_performance_columns = [
                column for column in performance_columns
                if column in bootstrap_performance.columns
            ]
            st.dataframe(
                bootstrap_performance[available_performance_columns],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "Bootstrap performance intervals are not available yet. Run "
                "`python -m src.evaluation.bootstrap_fairness_audit` "
                "from the project root, then refresh this page."
            )

        if bootstrap_subgroups is not None:
            st.markdown("#### Subgroup disparity-gap differences")

            attribute_options_bootstrap = sorted(
                bootstrap_subgroups["attribute"].dropna().unique()
            )
            selected_bootstrap_attribute = st.selectbox(
                "Demographic attribute for bootstrap results",
                attribute_options_bootstrap,
                key="bootstrap_fairness_attribute",
            )

            selected_bootstrap_rows = bootstrap_subgroups[
                bootstrap_subgroups["attribute"]
                == selected_bootstrap_attribute
            ].copy()

            subgroup_columns = [
                "attribute",
                "metric",
                "threshold",
                "with_gender_disparity_gap",
                "without_gender_disparity_gap",
                "difference_without_minus_with",
                "ci_lower_95",
                "ci_upper_95",
                "ci_excludes_zero",
                "bootstrap_p_value",
                "holm_adjusted_p_value",
                "holm_significant_0_05",
                "groups_included_min_200",
                "groups_excluded_below_200",
                "group_sample_counts",
            ]
            available_subgroup_columns = [
                column for column in subgroup_columns
                if column in selected_bootstrap_rows.columns
            ]
            st.dataframe(
                selected_bootstrap_rows[available_subgroup_columns],
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "A negative disparity-gap difference means the measured "
                "between-group gap is smaller without CODE_GENDER. The primary "
                "bootstrap gap uses groups with at least 200 validation records; "
                "smaller groups are listed as excluded in the report."
            )

        st.divider()

        st.divider()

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

    st.info(
        "Global and saved local SHAP files below were generated for the earlier "
        "enriched Logistic Regression workflow. Live applicant explanations in "
        "Applicant Assessment use the active local model artifact."
    )
    shap_report = load_report(
        "shap_global_importance.csv"
    )

    if shap_report is not None:
        st.markdown("### Global SHAP Feature Importance")
        global_image = REPORT_DIR / "shap_global_importance.png"
        if global_image.exists():
            st.image(str(global_image), use_container_width=True)
        else:
            st.info("The saved global SHAP image is a local research artifact and is not bundled with the public demo.")
        st.markdown("### Top 25 Influential Features")
        st.dataframe(
            shap_report.head(25),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "Saved global SHAP values and images are generated in the local research "
            "workflow and are not bundled with the public demo. Live applicant-level "
            "SHAP is available when the local model and enriched data are installed."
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
    local_data = load_report(csv_name)

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)
    if local_data is not None:
        st.markdown("### Individual Feature Contributions")
        st.dataframe(
            local_data.head(20),
            use_container_width=True,
            hide_index=True,
        )
    if not image_path.exists() and local_data is None:
        st.info(
            "Saved applicant explanation examples are local-only artifacts. "
            "Use Applicant Assessment with the local model and private enriched "
            "test dataset to generate a live explanation."
        )

    st.info(
        "SHAP explanations describe contributions to the underlying "
        "logistic decision score. They are not causal explanations "
        "or direct percentage-point contributions to calibrated "
        "ensemble probability."
    )


# ============================================================
# PAGE 6: AFFORDABILITY & HUMAN REVIEW
# ============================================================

elif page == "Affordability & Human Review":

    show_page_header(
        "Affordability & Human Review",
        "Transparent EMI and debt-to-income scenario analysis with review-only routing",
    )

    st.warning(
        "This calculator uses illustrative assumptions. It does not approve, "
        "reject or determine eligibility for a real loan."
    )

    with st.form("affordability_scenario_form"):
        st.markdown("### Loan and income assumptions")
        col1, col2 = st.columns(2)
        with col1:
            monthly_income = st.number_input(
                "Monthly income (₹)", min_value=1.0, value=50000.0, step=1000.0
            )
            existing_monthly_debt = st.number_input(
                "Existing monthly debt payments (₹)", min_value=0.0, value=5000.0, step=500.0
            )
            requested_loan_amount = st.number_input(
                "Requested loan amount (₹)", min_value=0.0, value=300000.0, step=10000.0
            )
        with col2:
            annual_interest_rate = st.number_input(
                "Annual interest rate (%)", min_value=0.0, max_value=100.0,
                value=10.0, step=0.25
            )
            tenure_months = st.number_input(
                "Loan tenure (months)", min_value=1, max_value=600, value=60, step=1
            )
            max_dti_percent = st.slider(
                "Illustrative maximum DTI (%)", min_value=10, max_value=80,
                value=40, step=5
            )

        st.markdown("### Optional model context")
        include_probability = st.checkbox(
            "I have a calibrated payment-difficulty probability from a separate assessment",
            value=False,
        )
        model_probability = None
        if include_probability:
            model_probability = st.number_input(
                "Payment-difficulty probability (0 to 1)",
                min_value=0.0, max_value=1.0, value=0.10, step=0.01,
            )

        submitted_scenario = st.form_submit_button(
            "Calculate affordability and review priority",
            use_container_width=True,
        )

    if submitted_scenario:
        try:
            affordability = calculate_loan_affordability(
                monthly_income=float(monthly_income),
                existing_monthly_debt=float(existing_monthly_debt),
                requested_loan_amount=float(requested_loan_amount),
                annual_interest_rate_percent=float(annual_interest_rate),
                tenure_months=int(tenure_months),
                max_dti_ratio=float(max_dti_percent) / 100.0,
            )
            recommendation = create_human_review_recommendation(
                payment_difficulty_probability=(
                    float(model_probability) if model_probability is not None else None
                ),
                dti_ratio=affordability["dti_ratio"],
                disposable_monthly_income=affordability["disposable_monthly_income"],
                max_dti_ratio=float(max_dti_percent) / 100.0,
            )

            st.divider()
            st.markdown("### Affordability calculation")
            col1, col2, col3 = st.columns(3)
            col1.metric("Estimated monthly EMI", f"₹{affordability['monthly_emi']:,.2f}")
            col2.metric("Debt-to-income ratio", f"{affordability['dti_percent']:.1f}%")
            col3.metric(
                "Disposable monthly income",
                f"₹{affordability['disposable_monthly_income']:,.2f}",
            )
            col4, col5 = st.columns(2)
            col4.metric("Total repayment", f"₹{affordability['total_repayment']:,.2f}")
            col5.metric("Total interest", f"₹{affordability['total_interest']:,.2f}")

            st.markdown("### Human-review routing")
            st.subheader(recommendation["action"])
            st.write(f"Review priority: **{recommendation['priority']}**")
            for reason in recommendation["reasons"]:
                st.write(f"- {reason}")
            st.info(
                "The policy layer always routes to a human reviewer. It never "
                "produces automatic approval or rejection. Default thresholds "
                "are illustrative and must not be treated as lender standards."
            )
            with st.expander("Calculation assumptions and detailed values"):
                st.json(affordability)
                st.json(recommendation)
        except (ValueError, TypeError) as error:
            st.error(f"Unable to calculate this scenario: {error}")

    st.caption(
        "EMI excludes fees and insurance. DTI is based only on the income and "
        "debt values entered above; living expenses, income stability and other "
        "obligations are not modelled. A low risk estimate does not imply approval."
    )


# ============================================================
# PAGE 7: PORTFOLIO DEMO
# ============================================================

elif page == "Portfolio Demo":

    show_page_header(
        "Interactive Portfolio Demo",
        "Explore fictional borrower affordability and repayment stress scenarios",
    )

    st.success(
        "This page works without private datasets or trained model files. "
        "All profiles are fictional and all outputs are illustrative."
    )
    st.warning(
        "Demo mode does not run machine learning and does not produce a "
        "probability of default, credit score, loan approval or rejection."
    )

    profile_name = st.selectbox(
        "Start with a fictional applicant profile",
        list(DEMO_PROFILES.keys()),
        key="portfolio_demo_profile",
    )
    profile = DEMO_PROFILES[profile_name]
    st.caption(profile["description"])

    with st.form("portfolio_demo_form"):
        st.markdown("### Adjust the scenario")
        left, right = st.columns(2)
        with left:
            demo_income = st.number_input(
                "Monthly net income (₹)",
                min_value=1000.0,
                max_value=2000000.0,
                value=float(profile["monthly_income"]),
                step=1000.0,
                key=f"demo_income_{profile_name}",
            )
            demo_existing_debt = st.number_input(
                "Existing monthly debt payments (₹)",
                min_value=0.0,
                max_value=1000000.0,
                value=float(profile["existing_monthly_debt"]),
                step=500.0,
                key=f"demo_debt_{profile_name}",
            )
            demo_loan_amount = st.number_input(
                "Requested loan amount (₹)",
                min_value=0.0,
                max_value=10000000.0,
                value=float(profile["requested_loan_amount"]),
                step=10000.0,
                key=f"demo_amount_{profile_name}",
            )
        with right:
            demo_rate = st.number_input(
                "Annual nominal interest rate (%)",
                min_value=0.0,
                max_value=25.0,
                value=float(profile["annual_interest_rate_percent"]),
                step=0.25,
                key=f"demo_rate_{profile_name}",
            )
            demo_tenure = st.number_input(
                "Loan tenure (months)",
                min_value=1,
                max_value=600,
                value=int(profile["tenure_months"]),
                step=1,
                key=f"demo_tenure_{profile_name}",
            )
            demo_dti_limit = st.slider(
                "Illustrative DTI reference (%)",
                min_value=10,
                max_value=80,
                value=40,
                step=5,
                key=f"demo_dti_{profile_name}",
            )
            income_shock_percent = st.slider(
                "Stress: income reduction (%)",
                min_value=0,
                max_value=30,
                value=10,
                step=5,
                key=f"demo_income_shock_{profile_name}",
            )
            rate_shock_points = st.slider(
                "Stress: interest-rate increase (percentage points)",
                min_value=0.0,
                max_value=10.0,
                value=2.0,
                step=0.5,
                key=f"demo_rate_shock_{profile_name}",
            )

        run_demo = st.form_submit_button(
            "Run affordability and stress test",
            type="primary",
            use_container_width=True,
        )

    if run_demo:
        try:
            result = run_demo_scenario(
                monthly_income=float(demo_income),
                existing_monthly_debt=float(demo_existing_debt),
                requested_loan_amount=float(demo_loan_amount),
                annual_interest_rate_percent=float(demo_rate),
                tenure_months=int(demo_tenure),
                max_dti_ratio=float(demo_dti_limit) / 100.0,
                stress_income_reduction=float(income_shock_percent) / 100.0,
                stress_rate_increase_percentage_points=float(rate_shock_points),
            )
            base = result["base"]
            stressed = result["stress"]

            st.divider()
            st.markdown("### Baseline scenario")
            top = st.columns(4)
            top[0].metric("Estimated monthly EMI", f"₹{base['monthly_emi']:,.0f}")
            top[1].metric("Debt-to-income", f"{base['dti_percent']:.1f}%")
            top[2].metric("Disposable income", f"₹{base['disposable_monthly_income']:,.0f}")
            top[3].metric("Total interest", f"₹{base['total_interest']:,.0f}")

            pressure_col, details_col = st.columns([1, 2])
            with pressure_col:
                st.metric("Financial pressure indicator", result["base_pressure"]["band"])
            with details_col:
                for reason in result["base_pressure"]["reasons"]:
                    st.write(f"• {reason}")

            st.markdown("### What-if stress test")
            st.caption(
                f"Stress assumptions: monthly income falls by "
                f"{result['stress_assumptions']['monthly_income_reduction_percent']:.0f}% "
                f"and annual interest rate rises by "
                f"{result['stress_assumptions']['annual_interest_rate_increase_percentage_points']:.1f} "
                "percentage points. Loan amount, existing debt and tenure remain unchanged."
            )
            stress_cols = st.columns(4)
            stress_cols[0].metric(
                "Stressed EMI",
                f"₹{stressed['monthly_emi']:,.0f}",
                delta=f"₹{stressed['monthly_emi'] - base['monthly_emi']:,.0f}",
            )
            stress_cols[1].metric(
                "Stressed DTI",
                f"{stressed['dti_percent']:.1f}%",
                delta=f"{result['dti_change_percentage_points']:+.1f} pp",
                delta_color="inverse",
            )
            stress_cols[2].metric(
                "Stressed disposable income",
                f"₹{stressed['disposable_monthly_income']:,.0f}",
                delta=f"₹{stressed['disposable_monthly_income'] - base['disposable_monthly_income']:,.0f}",
                delta_color="inverse",
            )
            stress_cols[3].metric(
                "Stressed pressure",
                result["stress_pressure"]["band"],
            )

            comparison = pd.DataFrame(
                [
                    {"Scenario": "Baseline", "DTI (%)": base["dti_percent"], "EMI (₹)": base["monthly_emi"]},
                    {"Scenario": f"Income −{income_shock_percent}%, rate +{rate_shock_points:g}pp", "DTI (%)": stressed["dti_percent"], "EMI (₹)": stressed["monthly_emi"]},
                ]
            ).set_index("Scenario")
            st.markdown("#### Baseline vs stressed")
            st.bar_chart(comparison[["DTI (%)"]])
            st.dataframe(comparison, use_container_width=True)

            st.info(
                "The pressure indicator is a transparent arithmetic heuristic, "
                "not a learned risk score. A real lending workflow would require "
                "independent verification and human review."
            )
            st.download_button(
                "Download synthetic scenario report (JSON)",
                data=json.dumps(
                    {
                        "profile": profile_name,
                        "inputs": {
                            "monthly_income": float(demo_income),
                            "existing_monthly_debt": float(demo_existing_debt),
                            "requested_loan_amount": float(demo_loan_amount),
                            "annual_interest_rate_percent": float(demo_rate),
                            "tenure_months": int(demo_tenure),
                            "illustrative_dti_reference_percent": int(demo_dti_limit),
                            "stress_income_reduction_percent": int(income_shock_percent),
                            "stress_rate_increase_percentage_points": float(rate_shock_points),
                        },
                        "results": result,
                    },
                    indent=2,
                ),
                file_name="bankwise_synthetic_demo_report.json",
                mime="application/json",
            )
        except (ValueError, TypeError) as error:
            st.error(f"Could not calculate this synthetic scenario: {error}")

    else:
        st.markdown("### What you can explore")
        st.write(
            "Choose one of the fictional profiles, change income or loan "
            "assumptions, and compare the baseline affordability calculation "
            "with a simple adverse stress scenario."
        )
        st.caption(
            "No applicant-level information is collected or saved by this demo page."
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
