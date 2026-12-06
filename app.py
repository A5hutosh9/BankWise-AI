
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.decision.affordability import calculate_loan_affordability
from src.decision.policy import create_human_review_recommendation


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
            "Affordability & Human Review",
        ],
    )

    st.divider()

    st.markdown("### Project Information")

    st.caption("Dataset: Home Credit Default Risk")

    st.caption("Baseline: Calibrated Logistic Regression")

    st.caption("Advanced candidates: Logistic, Random Forest, Gradient Boosting")

    st.caption("Benchmark split: 70/15/15 (after local run)")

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
        "Look up an existing applicant and explain the model prediction",
    )

    st.info(
        "This demonstration uses existing applicants from the "
        "Home Credit test dataset. It does not approve or reject loans."
    )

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
                    candidate_model = load_model()
                    candidate_applicants = load_test_applicants()
                    candidate_probabilities = candidate_model.predict_proba(
                        candidate_applicants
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
                model = load_model()
                applicants = load_test_applicants()

            if applicant_id not in applicants.index:
                st.error(
                    "Applicant ID not found in the test dataset. "
                    "Please use an ID from application_test_enriched.csv."
                )
                st.session_state.selected_applicant_id = None
                st.session_state.live_shap_result = None
            else:
                applicant = applicants.loc[[applicant_id]]

                if applicant.shape[1] != 390:
                    st.error(
                        f"Feature mismatch: expected 390, "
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
                                "Calculating SHAP contributions across "
                                "the five underlying models..."
                            ):
                                from src.evaluation.live_shap import explain_applicant

                                result = explain_applicant(
                                    calibrated_model=model,
                                    applicant=applicant,
                                )
                                st.session_state.live_shap_result = result["features"]

                            st.success("SHAP explanation generated.")
                        except Exception as error:
                            st.error("Unable to generate the SHAP explanation.")
                            st.exception(error)

                    # Render saved results on every rerun after generation.
                    shap_features = st.session_state.live_shap_result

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
                            "Contributions are averaged across the five "
                            "underlying logistic models. They explain the "
                            "raw logistic decision score, not direct changes "
                            "in calibrated probability, and do not establish "
                            "causation."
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

    st.divider()
    st.markdown("### Advanced Model Benchmark")
    st.write(
        "The benchmark uses development-only cross-validation for candidate "
        "selection, a separate validation partition for threshold selection, "
        "and a final held-out test partition for one-time evaluation."
    )
    benchmark_leaderboard = load_report("benchmark_cv_leaderboard.csv")
    if benchmark_leaderboard is not None:
        st.markdown("#### Cross-validation leaderboard")
        st.dataframe(
            benchmark_leaderboard,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "Advanced benchmark not run yet. After syncing the repository, run "
            "`python -m src.evaluation.model_benchmark` from the project root."
        )

    final_test_metrics_path = report_file("final_benchmark_metrics.json")
    if final_test_metrics_path.exists():
        import json
        try:
            final_results = json.loads(
                final_test_metrics_path.read_text(encoding="utf-8")
            )
            st.markdown("#### One-time final test evaluation")
            st.write(f"Selected model: **{final_results.get('selected_model', 'Not recorded')}**")
            st.json(final_results.get("final_test_metrics", {}))
            st.caption(
                "Final test results are read-only after model selection. "
                "Do not use this partition for further tuning."
            )
        except (OSError, ValueError) as error:
            st.warning(f"Could not read final benchmark metrics: {error}")

    final_fairness = load_report("final_benchmark_fairness_summary.csv")
    if final_fairness is not None:
        st.markdown("#### Final-test subgroup disparity summary")
        st.dataframe(
            final_fairness,
            use_container_width=True,
            hide_index=True,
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
