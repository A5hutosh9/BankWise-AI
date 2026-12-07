
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.dashboard.metrics import confusion_matrix_values, operating_point_counts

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
        background-color: #0b1220;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(23, 37, 58, 0.92), rgba(15, 25, 41, 0.92));
        border: 1px solid rgba(96, 165, 250, 0.17);
        border-radius: 14px;
        padding: 15px 18px;
        min-height: 112px;
    }

    [data-testid="stMetricLabel"] {
        color: #a7b6ca;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #f4f8ff;
        font-weight: 720;
    }

    [data-testid="stMetricDelta"] {
        font-weight: 600;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 8px;
    }

    .hero-panel {
        background: linear-gradient(120deg, rgba(18, 39, 66, 0.98), rgba(15, 23, 42, 0.95) 58%, rgba(16, 44, 54, 0.92));
        border: 1px solid rgba(96, 165, 250, 0.25);
        border-radius: 20px;
        padding: 30px 32px;
        margin: 0 0 22px 0;
    }

    .hero-eyebrow {
        color: #7dd3fc;
        font-size: 0.75rem;
        font-weight: 750;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .hero-heading {
        color: #f8fafc;
        font-size: clamp(2rem, 4vw, 3.1rem);
        font-weight: 800;
        letter-spacing: -0.04em;
        line-height: 1.05;
        margin: 0;
    }

    .hero-heading span {
        color: #60a5fa;
    }

    .hero-copy {
        color: #cbd5e1;
        font-size: 1.02rem;
        line-height: 1.6;
        max-width: 850px;
        margin: 14px 0 18px 0;
    }

    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 9px;
    }

    .hero-tag {
        color: #dbeafe;
        background: rgba(30, 64, 100, 0.55);
        border: 1px solid rgba(125, 211, 252, 0.22);
        border-radius: 999px;
        padding: 6px 11px;
        font-size: 0.78rem;
        font-weight: 650;
    }

    .feature-card {
        background: rgba(17, 29, 47, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 17px 18px;
        min-height: 132px;
        margin-bottom: 10px;
    }

    .feature-card h4 {
        color: #e2e8f0;
        font-size: 1rem;
        margin: 0 0 8px 0;
    }

    .feature-card p {
        color: #aebdd0;
        font-size: 0.9rem;
        line-height: 1.5;
        margin: 0;
    }

    .section-kicker {
        color: #7dd3fc;
        font-size: 0.75rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .notice {
        background-color: rgba(30, 58, 90, 0.52);
        border-left: 4px solid #60a5fa;
        padding: 15px 17px;
        border-radius: 9px;
        color: #dbeafe;
        margin: 16px 0;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stForm"] {
        background: rgba(17, 29, 47, 0.48);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 18px 20px;
    }

    [data-testid="stExpander"] {
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        background: rgba(15, 23, 42, 0.35);
    }

    [data-baseweb="input"], [data-baseweb="select"] {
        border-radius: 9px;
    }

    [data-testid="stSlider"] [role="slider"] {
        box-shadow: 0 0 0 4px rgba(96, 165, 250, 0.12);
    }

    hr {
        border-color: rgba(148, 163, 184, 0.15);
    }

    h1, h2, h3 {
        letter-spacing: -0.025em;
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
        '<div class="section-kicker">BANKWISE-AI / WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True,
    )
    st.divider()



def style_plotly_figure(figure, height=350):
    """Apply the shared dark dashboard theme to Plotly figures."""
    figure.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"family": "Arial, sans-serif", "color": "#dbe7f5", "size": 12},
        margin={"l": 24, "r": 20, "t": 38, "b": 42},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    figure.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(148, 163, 184, 0.2)")
    figure.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)", zeroline=False)
    return figure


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
            "Data Drift",
            "Fairness & Calibration",
            "Explainable AI",
            "Affordability & Human Review",
        ],
    )

    st.divider()

    st.markdown("### Project Information")

    st.caption("Dataset: Home Credit Default Risk")

    st.caption("Baseline: Calibrated Logistic Regression")

    st.caption("Candidates: Logistic, Random Forest, Extra Trees, Gradient Boosting, LightGBM")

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

    benchmark_results = (
        load_json_report("final_benchmark_metrics.json")
        or load_public_benchmark_summary()
    )
    final_metrics = (
        benchmark_results.get("final_test_metrics", {})
        if benchmark_results else {}
    )

    leaderboard = load_report("benchmark_cv_leaderboard.csv")
    if leaderboard is None and benchmark_results:
        rows = benchmark_results.get("cv_leaderboard", [])
        leaderboard = pd.DataFrame(rows) if rows else None

    st.markdown(
        """
        <div class="hero-panel">
            <div class="hero-eyebrow">Credit risk research · Portfolio edition</div>
            <h1 class="hero-heading">BankWise<span>-AI</span></h1>
            <p class="hero-copy">
                An explainable credit-risk research platform combining multi-table
                feature engineering, calibrated model evaluation, subgroup diagnostics,
                and human-review-oriented affordability analysis.
            </p>
            <div class="hero-tags">
                <span class="hero-tag">Home Credit Default Risk</span>
                <span class="hero-tag">390 engineered features</span>
                <span class="hero-tag">70 / 15 / 15 evaluation split</span>
                <span class="hero-tag">Human review · no auto decisions</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if final_metrics:
        selected_model = str(
            benchmark_results.get("selected_model", "Not recorded")
        ).replace("_", " ").title()
        metric_source = (
            "Local final-test report"
            if report_file("final_benchmark_metrics.json").exists()
            else "Published aggregate benchmark summary"
        )
        st.markdown('<div class="section-kicker">Latest model snapshot</div>', unsafe_allow_html=True)
        st.markdown(f"### {selected_model}")
        st.caption(
            f"Selected by development-only 5-fold cross-validation · "
            f"Final holdout metrics · {metric_source}"
        )

        metric_cols = st.columns(4)
        metric_cols[0].metric("ROC-AUC", f"{final_metrics.get('roc_auc', float('nan')):.4f}")
        metric_cols[1].metric("Average Precision", f"{final_metrics.get('average_precision', float('nan')):.4f}")
        metric_cols[2].metric("Brier Score", f"{final_metrics.get('brier_score', float('nan')):.5f}")
        metric_cols[3].metric("Log Loss", f"{final_metrics.get('log_loss', float('nan')):.5f}")

        split = benchmark_results.get("split", {})
        st.markdown("### Evaluation design")
        design_cols = st.columns(4)
        design_cols[0].metric("Development rows", f"{split.get('development_rows', 0):,}" if split else "—")
        design_cols[1].metric("Validation rows", f"{split.get('validation_rows', 0):,}" if split else "—")
        design_cols[2].metric("Final holdout rows", f"{int(final_metrics.get('rows', split.get('final_test_rows', 0))):,}")
        design_cols[3].metric("Positive event rate", f"{final_metrics.get('event_rate', float('nan')):.2%}")

        if ACTIVE_MODEL_INFO is None:
            st.warning(
                "The public aggregate benchmark is available, but no local model "
                "artifact is installed. Applicant-level inference is unavailable; "
                "the Portfolio Demo works without private files."
            )
        elif ACTIVE_MODEL_INFO.source != "final_benchmark":
            st.warning(
                "The installed inference artifact is the earlier baseline, not "
                "the advanced benchmark model shown in this report."
            )
    else:
        st.info("Advanced benchmark metrics are not available yet. Run the local benchmark to populate this dashboard.")

    if leaderboard is not None and not leaderboard.empty and "average_precision_mean" in leaderboard:
        if not report_file("benchmark_cv_leaderboard.csv").exists():
            st.info(
                "Showing the published five-candidate benchmark snapshot from seed 20261207. "
                "Your local CV report takes precedence when available; detailed validation "
                "curves and subgroup reports remain local-only."
            )
        st.markdown("### Candidate comparison")
        st.caption(
            "Development cross-validation Average Precision. These are candidate-selection "
            "results, not final holdout scores. Error bars show fold-to-fold standard deviation."
        )
        chart_data = leaderboard.copy()
        chart_data["Model"] = (
            chart_data["model"].astype(str).str.replace("_", " ", regex=False).str.title()
        )
        chart_data = chart_data.sort_values("average_precision_mean", ascending=True)
        figure = go.Figure(
            go.Bar(
                x=chart_data["average_precision_mean"],
                y=chart_data["Model"],
                orientation="h",
                error_x={
                    "type": "data",
                    "array": chart_data.get(
                        "average_precision_std",
                        pd.Series([0.0] * len(chart_data), index=chart_data.index),
                    ).fillna(0).tolist(),
                    "visible": True,
                },
                marker={"color": "#60a5fa"},
                hovertemplate="%{y}<br>Mean Average Precision: %{x:.4f}<extra></extra>",
            )
        )
        figure.update_layout(
            title="5-fold development CV · mean Average Precision",
            xaxis_title="Average Precision",
            yaxis_title="",
            xaxis={"rangemode": "tozero"},
        )
        style_plotly_figure(figure, height=290)
        st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})

    st.markdown("### What the platform brings together")
    card_cols = st.columns(2)
    cards = [
        ("Multi-table credit features", "Combines applicant, bureau, previous-loan and repayment-history information into a structured feature set."),
        ("Expanded model benchmarking", "Compares Logistic Regression, Random Forest, Extra Trees, Gradient Boosting and LightGBM using development-only cross-validation."),
        ("Probability reliability", "Adds calibration bins, ECE, confidence intervals, Brier score and Log Loss to inspect probability quality."),
        ("Explainability and fairness", "Uses model-aware SHAP and subgroup diagnostics to inspect behaviour and expose metric trade-offs."),
        ("Population-shift diagnostics", "Compares enriched train/test feature distributions with PSI and missingness movement."),
        ("Affordability and human review", "Calculates EMI, DTI and disposable income, with explicit review-oriented safeguards."),
    ]
    for index, (title, description) in enumerate(cards):
        with card_cols[index % 2]:
            st.markdown(
                f'<div class="feature-card"><h4>{title}</h4><p>{description}</p></div>',
                unsafe_allow_html=True,
            )

    with st.expander("Earlier baseline experiments · historical comparison"):
        model_comparison = load_report("model_comparison.csv")
        if model_comparison is not None:
            st.caption(
                "These experiments belong to the earlier baseline run and are not "
                "the current advanced benchmark."
            )
            display_columns = [
                column for column in [
                    "model", "roc_auc", "average_precision", "balanced_accuracy",
                    "precision", "recall", "f1_score"
                ] if column in model_comparison.columns
            ]
            st.dataframe(
                model_comparison[display_columns],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Earlier applicant-level baseline reports are local-only and are not included in the public demo.")

    st.markdown(
        """
        <div class="notice">
            <b>Responsible-use boundary</b><br>
            The model estimates the Home Credit dataset's recorded payment-difficulty
            outcome. It does not predict loan approval, and it is not validated for
            Indian borrowers or current lending markets. All real-world use would
            require independent validation, governance and meaningful human oversight.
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

                    model_metadata = read_model_metadata(ACTIVE_MODEL_INFO)
                    research_threshold = model_metadata.get("selected_threshold")

                    st.divider()
                    st.markdown('<div class="section-kicker">INDIVIDUAL MODEL OUTPUT</div>', unsafe_allow_html=True)
                    st.markdown("### Applicant assessment")

                    gauge_col, context_col = st.columns([1.05, 1])
                    with gauge_col:
                        gauge = go.Figure(
                            go.Indicator(
                                mode="gauge+number",
                                value=probability * 100.0,
                                number={"suffix": "%", "font": {"size": 38, "color": "#f8fafc"}},
                                title={"text": "Recorded payment-difficulty estimate"},
                                gauge={
                                    "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#94a3b8"},
                                    "bar": {"color": "#38bdf8", "thickness": 0.25},
                                    "bgcolor": "rgba(15, 23, 42, 0.3)",
                                    "bordercolor": "rgba(148, 163, 184, 0.2)",
                                    "steps": [{"range": [0, 100], "color": "rgba(51, 65, 85, 0.38)"}],
                                },
                            )
                        )
                        gauge.update_layout(
                            template="plotly_dark",
                            height=260,
                            paper_bgcolor="rgba(0,0,0,0)",
                            margin={"l": 28, "r": 28, "t": 48, "b": 8},
                        )
                        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
                    with context_col:
                        st.metric("Applicant record", str(applicant_id))
                        st.metric("Active model", ACTIVE_MODEL_INFO.label)
                        if research_threshold is not None:
                            st.metric(
                                "Validation-selected research threshold",
                                f"{float(research_threshold):.2%}",
                                delta=f"{probability - float(research_threshold):+.2%} vs threshold",
                            )
                        else:
                            st.metric("Model feature count", f"{expected_features:,}")
                        st.caption(
                            "The threshold is an experimental screening operating point, "
                            "not a loan approval or rejection cutoff."
                        )

                    st.info(
                        "This is an estimate of the Home Credit dataset's recorded "
                        "payment-difficulty outcome. It is not a loan approval probability."
                    )

                    st.markdown("### Applicant snapshot")
                    st.caption(
                        "Amounts are displayed in the dataset's recorded units; "
                        "they are not converted to INR."
                    )
                    snapshot_fields = [
                        ("Annual income", "AMT_INCOME_TOTAL"),
                        ("Credit amount", "AMT_CREDIT"),
                        ("Annual annuity", "AMT_ANNUITY"),
                        ("Goods price", "AMT_GOODS_PRICE"),
                    ]
                    present_snapshot = [
                        (label, field) for label, field in snapshot_fields
                        if field in applicant.columns
                    ]
                    snapshot_cols = st.columns(max(1, len(present_snapshot)))
                    for column, (label, field) in zip(snapshot_cols, present_snapshot):
                        value = pd.to_numeric(applicant.iloc[0][field], errors="coerce")
                        column.metric(
                            label,
                            f"{value:,.0f}" if pd.notna(value) else "Not available",
                        )

                    display_fields = [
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
                    if present_fields:
                        with st.expander("Additional applicant attributes"):
                            details = applicant[present_fields].T.reset_index()
                            details.columns = ["Feature", "Value"]
                            st.dataframe(
                                details,
                                use_container_width=True,
                                hide_index=True,
                            )

                    st.divider()
                    st.markdown("### Applicant-specific model explanation")
                    if ACTIVE_MODEL_INFO.source != "final_benchmark":
                        st.info(
                            "Live SHAP is aligned to the advanced benchmark's development "
                            "partition. It is disabled for the legacy fallback artifact "
                            "to avoid using an unrelated explanation background."
                        )
                    elif st.button(
                        "Generate SHAP explanation",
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
                                    split_seed=int(model_metadata.get("split_seed", 42)),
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
                        st.markdown("#### Features increasing the model output")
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

                        st.markdown("#### Features decreasing the model output")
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
                            f"underlying model member(s). They are additive in "
                            f"{shap_result.get('output_scale', 'the model output')} "
                            f"space and are not causal explanations. Probability-space "
                            f"contributions are not guarantees of real-world default risk."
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
        "Holdout quality, candidate selection and the behaviour of the research operating point",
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

    if not final_results or not final_results.get("final_test_metrics"):
        st.info(
            "The advanced benchmark report is not available. Run the local "
            "benchmark and refresh this page."
        )
    else:
        metrics = final_results["final_test_metrics"]
        threshold = float(
            metrics.get(
                "threshold",
                final_results.get("selected_threshold_from_validation", float("nan")),
            )
        )
        selected_model = str(
            final_results.get("selected_model", "Not recorded")
        ).replace("_", " ").title()

        st.markdown('<div class="section-kicker">Final holdout evaluation</div>', unsafe_allow_html=True)
        st.markdown(f"### {selected_model}")
        st.caption(
            "The final test partition is held back for reporting. Candidate selection "
            "uses development-only 5-fold cross-validation; the F2 operating threshold "
            "is selected on validation data."
        )

        quality = st.columns(4)
        quality[0].metric("ROC-AUC", f"{metrics.get('roc_auc', float('nan')):.4f}")
        quality[1].metric("Average Precision", f"{metrics.get('average_precision', float('nan')):.4f}")
        quality[2].metric("Brier Score", f"{metrics.get('brier_score', float('nan')):.5f}")
        quality[3].metric("Log Loss", f"{metrics.get('log_loss', float('nan')):.5f}")

        operating = st.columns(5)
        operating[0].metric("Validation-selected threshold", f"{threshold:.4f}")
        operating[1].metric("Precision", f"{metrics.get('precision', float('nan')):.2%}")
        operating[2].metric("Recall", f"{metrics.get('recall', float('nan')):.2%}")
        operating[3].metric("F2 score", f"{metrics.get('f2_score', float('nan')):.3f}")
        operating[4].metric("Risk-flag rate", f"{metrics.get('risk_flag_rate', float('nan')):.2%}")

        reliability_metrics = st.columns(2)
        reliability_metrics[0].metric(
            "Equal-frequency ECE · 10 bins",
            f"{metrics['equal_frequency_ece_10_bin']:.4f}"
            if "equal_frequency_ece_10_bin" in metrics else "Available after rerun",
        )
        reliability_metrics[1].metric(
            "Maximum bin calibration gap",
            f"{metrics['max_calibration_gap_10_bin']:.4f}"
            if "max_calibration_gap_10_bin" in metrics else "Available after rerun",
        )

        ranking_fields = [
            ("Top 5% precision", "precision_at_top_5_pct"),
            ("Top 10% precision", "precision_at_top_10_pct"),
            ("Top 20% recall captured", "recall_capture_at_top_20_pct"),
            ("Top 10% lift", "lift_at_top_10_pct"),
        ]
        available_ranking = [
            (label, key) for label, key in ranking_fields if key in metrics
        ]
        if available_ranking:
            st.markdown("#### Ranked review capacity")
            st.caption(
                "How many recorded positive cases appear near the top of the model ranking. "
                "These ranking diagnostics do not create an approval or rejection policy."
            )
            ranking_cols = st.columns(len(available_ranking))
            for column, (label, key) in zip(ranking_cols, available_ranking):
                column.metric(label, f"{float(metrics[key]):.2%}" if "lift" not in key else f"{float(metrics[key]):.2f}×")

        counts = operating_point_counts(metrics)
        st.caption(
            f"At this threshold, {counts['flagged_cases']:,} of "
            f"{int(metrics.get('rows', 0)):,} holdout cases are flagged. "
            f"Of these, {counts['true_positive']:,} are true positives and "
            f"{counts['false_positive']:,} are false positives."
        )
        st.warning(
            "This is a research screening point, not a lending cutoff. "
            "The false-positive volume is substantial; a risk flag is not a rejection "
            "and requires careful human assessment."
        )

        left, right = st.columns([1, 1.15])
        with left:
            st.markdown("#### Confusion matrix")
            matrix = confusion_matrix_values(metrics)
            labels = [
                ["True Negative", "False Positive"],
                ["False Negative", "True Positive"],
            ]
            heatmap = go.Figure(
                go.Heatmap(
                    z=matrix,
                    x=["Predicted · No difficulty", "Predicted · Difficulty"],
                    y=["Actual · No difficulty", "Actual · Difficulty"],
                    text=[
                        [f"{value:,}" for value in row]
                        for row in matrix
                    ],
                    texttemplate="%{text}",
                    hovertemplate="%{y}<br>%{x}<br>Count: %{z:,}<extra></extra>",
                    colorscale=[
                        [0.0, "#142238"],
                        [0.45, "#1d4e75"],
                        [1.0, "#38bdf8"],
                    ],
                    showscale=False,
                )
            )
            heatmap.update_layout(
                title="Final-test counts",
                xaxis_title="",
                yaxis_title="",
                yaxis={"autorange": "reversed"},
            )
            style_plotly_figure(heatmap, height=320)
            st.plotly_chart(heatmap, use_container_width=True, config={"displayModeBar": False})
        with right:
            st.markdown("#### What the metrics mean")
            st.markdown(
                f"""
                - **ROC-AUC · {metrics.get('roc_auc', float('nan')):.3f}:** ranking
                  separation across thresholds.
                - **Average Precision · {metrics.get('average_precision', float('nan')):.3f}:**
                  precision-recall performance for the imbalanced target.
                - **Recall · {metrics.get('recall', float('nan')):.1%}:** share of
                  recorded payment-difficulty cases detected at the selected threshold.
                - **Precision · {metrics.get('precision', float('nan')):.1%}:**
                  share of flagged cases that were recorded positive cases.
                """
            )
            st.markdown("#### Evaluation population")
            split = final_results.get("split", {})
            population_cols = st.columns(2)
            population_cols[0].metric("Final-test rows", f"{int(metrics.get('rows', split.get('final_test_rows', 0))):,}")
            population_cols[1].metric("Recorded event rate", f"{metrics.get('event_rate', float('nan')):.2%}")
            if split:
                st.caption(
                    f"Split seed {split.get('seed', '—')} · "
                    f"{split.get('cv_folds', '—')}-fold CV on "
                    f"{int(split.get('cv_rows', 0)):,} development rows · "
                    f"{split.get('feature_count', '—')} model features"
                )

        calibration_bins_report = load_report("final_benchmark_calibration_bins.csv")
        if calibration_bins_report is not None and {
            "mean_predicted_probability", "observed_event_rate",
            "observed_rate_lower_95", "observed_rate_upper_95"
        }.issubset(calibration_bins_report.columns):
            st.divider()
            st.markdown("### Final-test probability reliability")
            st.caption(
                "Equal-frequency bins compare mean predicted probability with the observed "
                "event rate. Error bars show Wilson 95% intervals for the observed bin rate."
            )
            reliability_fig = go.Figure()
            reliability_fig.add_trace(
                go.Scatter(
                    x=calibration_bins_report["mean_predicted_probability"],
                    y=calibration_bins_report["observed_event_rate"],
                    mode="markers+lines",
                    name="Observed event rate",
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": (
                            calibration_bins_report["observed_rate_upper_95"]
                            - calibration_bins_report["observed_event_rate"]
                        ).clip(lower=0).tolist(),
                        "arrayminus": (
                            calibration_bins_report["observed_event_rate"]
                            - calibration_bins_report["observed_rate_lower_95"]
                        ).clip(lower=0).tolist(),
                    },
                    line={"width": 2.5, "color": "#38bdf8"},
                    marker={"size": 8},
                )
            )
            reliability_fig.add_trace(
                go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines",
                    name="Perfect reliability",
                    line={"dash": "dash", "color": "#94a3b8"},
                )
            )
            reliability_fig.update_layout(
                title="Predicted probability vs observed frequency",
                xaxis_title="Mean predicted probability",
                yaxis_title="Observed event rate",
                xaxis={"range": [0, 1]},
                yaxis={"range": [0, 1]},
            )
            style_plotly_figure(reliability_fig, height=360)
            st.plotly_chart(reliability_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info(
                "The reliability diagram is generated by the expanded local benchmark. "
                "It will appear here after that benchmark is run."
            )

        st.divider()
        if not report_file("benchmark_cv_leaderboard.csv").exists():
            st.info(
                "This is the published five-candidate seed-20261207 comparison. "
                "The local CV report takes precedence when available; detailed diagnostics "
                "remain on the machine that holds the private dataset."
            )
        st.markdown("### Cross-validation candidate leaderboard")
        if leaderboard is not None and not leaderboard.empty and "average_precision_mean" in leaderboard:
            cv = leaderboard.copy()
            cv["Model"] = cv["model"].astype(str).str.replace("_", " ", regex=False).str.title()
            cv = cv.sort_values("average_precision_mean", ascending=True)
            cv_fig = go.Figure(
                go.Bar(
                    x=cv["average_precision_mean"],
                    y=cv["Model"],
                    orientation="h",
                    error_x={
                        "type": "data",
                        "array": cv.get(
                            "average_precision_std",
                            pd.Series([0.0] * len(cv), index=cv.index),
                        ).fillna(0).tolist(),
                        "visible": True,
                    },
                    marker={"color": "#38bdf8"},
                    hovertemplate="%{y}<br>Mean AP: %{x:.4f}<extra></extra>",
                )
            )
            cv_fig.update_layout(
                title="Development CV mean Average Precision",
                xaxis_title="Mean Average Precision",
                yaxis_title="",
                xaxis={"rangemode": "tozero"},
            )
            style_plotly_figure(cv_fig, height=290)
            st.plotly_chart(cv_fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "Cross-validation uses development data for model selection. "
                "Its Brier scores are uncalibrated candidate outputs and should "
                "not be compared with the final calibrated holdout Brier score."
            )
            with st.expander("Full cross-validation leaderboard"):
                st.dataframe(leaderboard, use_container_width=True, hide_index=True)
        else:
            st.info("No development cross-validation leaderboard was found.")

        threshold_curve = load_report("benchmark_validation_threshold_curve.csv")
        if threshold_curve is not None and {
            "threshold", "precision", "recall", "f2_score"
        }.issubset(threshold_curve.columns):
            st.divider()
            st.markdown("### Validation threshold trade-off")
            threshold_fig = go.Figure()
            for column, label in [
                ("precision", "Precision"),
                ("recall", "Recall"),
                ("f2_score", "F2 score"),
            ]:
                threshold_fig.add_trace(
                    go.Scatter(
                        x=threshold_curve["threshold"],
                        y=threshold_curve[column],
                        mode="lines",
                        name=label,
                        line={"width": 2.5},
                    )
                )
            if np.isfinite(threshold):
                threshold_fig.add_vline(
                    x=threshold,
                    line_dash="dash",
                    line_color="#f59e0b",
                    annotation_text=f"Selected {threshold:.3f}",
                    annotation_position="top right",
                )
            threshold_fig.update_layout(
                title="Validation-set threshold sensitivity",
                xaxis_title="Classification threshold",
                yaxis_title="Metric value",
                yaxis={"range": [0, 1]},
            )
            style_plotly_figure(threshold_fig, height=360)
            st.plotly_chart(threshold_fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "This curve is calculated on validation data. It is not recomputed "
                "on the final holdout and does not establish a lending decision rule."
            )
        else:
            st.info(
                "The detailed validation threshold curve is a local report. "
                "It is not included in the public aggregate summary."
            )

        current_fairness = load_report("final_benchmark_fairness_summary.csv")
        if current_fairness is None:
            public_summary = load_public_benchmark_summary()
            if public_summary and public_summary.get("fairness_summary"):
                current_fairness = pd.DataFrame(public_summary["fairness_summary"])

        if current_fairness is not None and not current_fairness.empty:
            st.divider()
            st.markdown("### Final-test subgroup disparity diagnostics")
            st.caption(
                "Maximum-minus-minimum gaps across groups with at least 200 records. "
                "These are descriptive differences, not fairness certification."
            )
            metric_choices = list(current_fairness["metric"].dropna().unique())
            preferred = "risk_flag_rate" if "risk_flag_rate" in metric_choices else metric_choices[0]
            selected_gap = st.selectbox(
                "Disparity measure",
                metric_choices,
                index=metric_choices.index(preferred),
                key="performance_fairness_measure",
            )
            gap_data = current_fairness[current_fairness["metric"] == selected_gap].copy()
            gap_data["Attribute"] = gap_data["attribute"].astype(str).str.replace("_", " ", regex=False).str.title()
            gap_data["Gap (percentage points)"] = gap_data["disparity_gap_max_minus_min"] * 100.0
            gap_data = gap_data.sort_values("Gap (percentage points)", ascending=True)
            gap_fig = go.Figure(
                go.Bar(
                    x=gap_data["Gap (percentage points)"],
                    y=gap_data["Attribute"],
                    orientation="h",
                    marker={"color": "#a78bfa"},
                    hovertemplate="%{y}<br>Gap: %{x:.2f} pp<extra></extra>",
                )
            )
            gap_fig.update_layout(
                title=f"{selected_gap.replace('_', ' ').title()} gap",
                xaxis_title="Maximum − minimum (percentage points)",
                yaxis_title="",
                xaxis={"rangemode": "tozero"},
            )
            style_plotly_figure(gap_fig, height=280)
            st.plotly_chart(gap_fig, use_container_width=True, config={"displayModeBar": False})
            with st.expander("Fairness summary table"):
                st.dataframe(current_fairness, use_container_width=True, hide_index=True)
        else:
            st.info(
                "The current seed-20261207 subgroup report is local-only. "
                "Run the benchmark on the private dataset to generate and inspect "
                "final_benchmark_fairness_summary.csv. Older seed-42 subgroup gaps "
                "are intentionally not shown as current results."
            )

    with st.expander("Earlier baseline experiments · separate model run"):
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
# PAGE 4: DATA DRIFT
# ============================================================

elif page == "Data Drift":

    show_page_header(
        "Data Drift Monitoring",
        "Compare feature distributions between the local enriched training and test tables",
    )

    st.warning(
        "This is an offline population-stability diagnostic. PSI bands are "
        "screening heuristics, not proof of model degradation or production monitoring."
    )
    drift_report = load_report("feature_drift_summary.csv")
    if drift_report is None or drift_report.empty:
        st.info(
            "No local drift report was found. This page does not read or upload "
            "applicant data. Generate the report locally with:"
        )
        st.code("python -m src.evaluation.feature_drift", language="powershell")
        st.caption(
            "The script compares application_train_enriched.csv with "
            "application_test_enriched.csv and writes only a local aggregate report."
        )
    else:
        counts = drift_report["monitoring_band"].value_counts()
        high = int(counts.get("HIGH", 0))
        moderate = int(counts.get("MODERATE", 0))
        low = int(counts.get("LOW", 0))
        summaries = st.columns(3)
        summaries[0].metric("High PSI features", f"{high:,}")
        summaries[1].metric("Moderate PSI features", f"{moderate:,}")
        summaries[2].metric("Low PSI features", f"{low:,}")

        psi_measure = st.selectbox(
            "PSI component",
            [
                "Total PSI",
                "Value-distribution PSI",
                "Missingness PSI",
            ],
            key="drift_psi_component",
        )
        psi_column = {
            "Total PSI": "psi",
            "Value-distribution PSI": "psi_value_distribution",
            "Missingness PSI": "psi_missingness",
        }[psi_measure]
        if psi_column not in drift_report.columns:
            st.info(
                "This report was generated by an earlier drift-monitor version. "
                "Run the updated local PSI script to separate value shifts from missingness."
            )
        else:
            top_drift = (
                drift_report.dropna(subset=[psi_column])
                .sort_values(psi_column, ascending=False)
                .head(20)
                .copy()
            )
            st.markdown("### Features with the largest population shifts")
            drift_fig = go.Figure(
                go.Bar(
                    x=top_drift[psi_column],
                    y=top_drift["feature"],
                    orientation="h",
                    marker={"color": "#38bdf8" if psi_measure != "Missingness PSI" else "#f59e0b"},
                    hovertemplate="%{y}<br>PSI: %{x:.4f}<extra></extra>",
                )
            )
            drift_fig.update_layout(
                title=f"Top 20 features · {psi_measure}",
                xaxis_title="Population Stability Index",
                yaxis_title="",
                xaxis={"rangemode": "tozero"},
            )
            style_plotly_figure(drift_fig, height=max(360, 22 * len(top_drift)))
            st.plotly_chart(drift_fig, use_container_width=True, config={"displayModeBar": False})

        attribute_type = st.selectbox(
            "Filter feature type",
            ["All", "numeric", "categorical"],
            key="drift_feature_type",
        )
        selected_drift = (
            drift_report
            if attribute_type == "All"
            else drift_report[drift_report["feature_type"] == attribute_type]
        )
        st.dataframe(
            selected_drift.head(100),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Total PSI combines feature-value and missingness changes. Use the component selector "
            "to distinguish distribution movement from data coverage shifts. PSI < 0.10 is labelled LOW, 0.10–0.25 MODERATE, and ≥ 0.25 HIGH "
            "in this project monitor. Review the feature definition, missingness, "
            "data pipeline and model performance before taking action."
        )


# ============================================================
# PAGE 5: FAIRNESS AND CALIBRATION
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
        metric_options = list(current_fairness_summary["metric"].dropna().unique())
        if metric_options:
            preferred_metric = "risk_flag_rate" if "risk_flag_rate" in metric_options else metric_options[0]
            selected_metric = st.selectbox(
                "Subgroup disparity metric",
                metric_options,
                index=metric_options.index(preferred_metric),
                key="fairness_dashboard_metric",
            )
            chart_data = current_fairness_summary[
                current_fairness_summary["metric"] == selected_metric
            ].copy()
            chart_data["Attribute"] = (
                chart_data["attribute"].astype(str)
                .str.replace("_", " ", regex=False).str.title()
            )
            chart_data["Gap (pp)"] = (
                chart_data["disparity_gap_max_minus_min"] * 100.0
            )
            chart_data = chart_data.sort_values("Gap (pp)", ascending=True)
            fairness_fig = go.Figure(
                go.Bar(
                    x=chart_data["Gap (pp)"],
                    y=chart_data["Attribute"],
                    orientation="h",
                    marker={"color": "#a78bfa"},
                    hovertemplate="%{y}<br>Maximum-minus-minimum gap: %{x:.2f} pp<extra></extra>",
                )
            )
            fairness_fig.update_layout(
                title=f"{selected_metric.replace('_', ' ').title()} · group gap",
                xaxis_title="Maximum − minimum (percentage points)",
                yaxis_title="",
                xaxis={"rangemode": "tozero"},
            )
            style_plotly_figure(fairness_fig, height=300)
            st.plotly_chart(fairness_fig, use_container_width=True, config={"displayModeBar": False})
        with st.expander("Full subgroup disparity summary"):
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
    else:
        st.info(
            "No current aggregate subgroup report is published. The local benchmark "
            "creates final_benchmark_fairness_summary.csv from the private test partition. "
            "The earlier seed-42 report is not reused as a result for this new model."
        )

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
            stress_cols = st.columns(3)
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

            st.markdown("**Stressed financial pressure indicator**")
            st.subheader(result["stress_pressure"]["band"])
            for reason in result["stress_pressure"]["reasons"]:
                st.write(f"• {reason}")

            comparison = pd.DataFrame(
                [
                    {"Scenario": "Baseline", "DTI (%)": base["dti_percent"], "EMI (₹)": base["monthly_emi"]},
                    {"Scenario": "Stressed", "DTI (%)": stressed["dti_percent"], "EMI (₹)": stressed["monthly_emi"]},
                ]
            ).set_index("Scenario")
            st.markdown("#### Baseline vs stressed")
            st.caption("The stress assumptions used for the second bar are listed above.")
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
