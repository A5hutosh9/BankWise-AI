
from pathlib import Path
import gc
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from scipy import sparse


# ============================================================
# BANKWISE-AI
# SHAP EXPLAINABILITY FOR CALIBRATED ENRICHED MODEL
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "application_train_enriched.csv"
)

MODEL_FILE = (
    ROOT / "models"
    / "enriched_logistic_calibrated.joblib"
)

PREDICTIONS_FILE = (
    ROOT / "reports"
    / "enriched_logistic_calibrated_validation_predictions.csv"
)

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"

RANDOM_STATE = 42

BACKGROUND_SIZE = 50
EXPLAIN_SAMPLE_SIZE = 200
TOP_FEATURES = 25

# We explain the raw logistic decision score,
# not the final calibrated ensemble probability.


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading enriched applicant dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(PREDICTIONS_FILE)

    df = pd.read_csv(
        DATA_FILE,
        low_memory=False,
    )

    predictions = pd.read_csv(
        PREDICTIONS_FILE,
    )

    required_prediction_columns = [
        ID_COLUMN,
        "actual_target",
        "calibrated_probability",
    ]

    for column in required_prediction_columns:
        if column not in predictions.columns:
            raise ValueError(
                f"Missing prediction column: {column}"
            )

    if predictions[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in validation predictions."
        )

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in training dataset."
        )

    if not predictions["calibrated_probability"].between(
        0, 1
    ).all():
        raise ValueError(
            "Invalid calibrated probabilities."
        )

    print(f"Dataset shape: {df.shape}")
    print(f"Validation predictions: {len(predictions):,}")

    # Check validation labels against the original dataset.
    actual_targets = df.set_index(ID_COLUMN)[TARGET_COLUMN]

    expected_targets = predictions[ID_COLUMN].map(
        actual_targets
    )

    if expected_targets.isna().any():
        raise ValueError(
            "Some validation applicants were not found in dataset."
        )

    if not np.array_equal(
        expected_targets.to_numpy(),
        predictions["actual_target"].to_numpy(),
    ):
        raise ValueError(
            "Validation target labels do not match original data."
        )

    print("Validation prediction consistency: PASS")

    return df, predictions


# ============================================================
# IDENTIFY MODEL FEATURES
# ============================================================

def identify_features(df):

    excluded = {
        ID_COLUMN,
        TARGET_COLUMN,
    }

    feature_columns = [
        column
        for column in df.columns
        if column not in excluded
    ]

    print(f"Model input features: {len(feature_columns)}")

    return feature_columns


# ============================================================
# PREPARE SHAP BACKGROUND AND EXPLANATION DATA
# ============================================================

def prepare_samples(
    df,
    predictions,
    feature_columns,
):

    print("\nPreparing SHAP samples...")

    # Recreate the same train/validation split.
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(df))

    train_indices, validation_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )

    training_data = df.iloc[
        train_indices
    ][feature_columns]

    # The validation prediction file identifies the
    # exact applicants that were evaluated.
    applicant_data = df.set_index(
        ID_COLUMN,
        drop=False,
    )

    validation_ids = predictions[ID_COLUMN].to_numpy()

    validation_data = applicant_data.loc[
        validation_ids
    ].reset_index(drop=True)

    # Confirm the predictions belong to the recreated split.
    expected_validation_ids = set(
        df.iloc[validation_indices][ID_COLUMN].tolist()
    )

    if set(validation_ids) != expected_validation_ids:
        raise ValueError(
            "Validation IDs do not match the original split."
        )

    # Draw background samples from training data only.
    background = training_data.sample(
        n=min(BACKGROUND_SIZE, len(training_data)),
        random_state=RANDOM_STATE,
    )

    # Select a sample of validation applicants.
    rng = np.random.default_rng(RANDOM_STATE)

    random_positions = rng.choice(
        len(validation_data),
        size=min(
            EXPLAIN_SAMPLE_SIZE,
            len(validation_data),
        ),
        replace=False,
    )

    # Include three illustrative cases:
    # lowest, middle and highest calibrated predictions.
    probabilities = predictions[
        "calibrated_probability"
    ].to_numpy()

    sorted_positions = np.argsort(probabilities)

    special_positions = [
        int(sorted_positions[0]),
        int(sorted_positions[len(sorted_positions) // 2]),
        int(sorted_positions[-1]),
    ]

    selected_positions = np.unique(
        np.concatenate([
            random_positions,
            special_positions,
        ])
    )

    explain_data = validation_data.iloc[
        selected_positions
    ].reset_index(drop=True)

    selected_predictions = predictions.iloc[
        selected_positions
    ].reset_index(drop=True)

    # Identify the three illustrative examples.
    case_names = {
        special_positions[0]: "lowest_probability",
        special_positions[1]: "median_probability",
        special_positions[2]: "highest_probability",
    }

    selected_predictions["case_type"] = [
        case_names.get(position, "random_validation_sample")
        for position in selected_positions
    ]

    print(f"Background samples: {len(background)}")
    print(f"Explanation samples: {len(explain_data)}")

    print("\nSelected individual cases:")

    for position, case_name in case_names.items():

        print(
            f"{case_name}: "
            f"ID={predictions.iloc[position][ID_COLUMN]}, "
            f"probability="
            f"{predictions.iloc[position]['calibrated_probability']:.4f}"
        )

    return (
        background,
        explain_data,
        selected_predictions,
    )


# ============================================================
# CONVERT TRANSFORMED DATA TO DENSE ARRAY
# The samples are deliberately small, so dense conversion
# is safe for this explainability task.
# ============================================================

def to_dense(matrix):

    if sparse.issparse(matrix):
        return matrix.toarray()

    return np.asarray(matrix)


# ============================================================
# EXTRACT CALIBRATED ENSEMBLE MEMBERS
# ============================================================

def get_ensemble_members(calibrated_model):

    members = getattr(
        calibrated_model,
        "calibrated_classifiers_",
        None,
    )

    if members is None:
        raise AttributeError(
            "Could not find calibrated_classifiers_. "
            "Check the installed scikit-learn version."
        )

    if not members:
        raise ValueError(
            "The calibrated model contains no fitted members."
        )

    print(f"\nCalibrated ensemble members: {len(members)}")

    estimators = []

    for number, member in enumerate(members, start=1):

        estimator = getattr(
            member,
            "estimator",
            None,
        )

        if estimator is None:
            estimator = getattr(
                member,
                "base_estimator",
                None,
            )

        if estimator is None:
            raise AttributeError(
                f"Could not extract estimator from ensemble member {number}."
            )

        if not (
            hasattr(estimator, "named_steps")
            and "preprocessor" in estimator.named_steps
            and "classifier" in estimator.named_steps
        ):
            raise ValueError(
                f"Unexpected pipeline structure in member {number}."
            )

        estimators.append(estimator)

    return estimators


# ============================================================
# GLOBAL SHAP ANALYSIS
# Average absolute SHAP importance across all five members.
# ============================================================

def calculate_global_shap(
    estimators,
    background,
    explain_data,
):

    print("\n" + "=" * 70)
    print("GLOBAL SHAP ANALYSIS")
    print("=" * 70)

    global_importance_sum = {}
    global_feature_counts = {}

    first_member_explanation = None
    first_member_features = None
    first_member_expected_value = None
    first_member_transformed_data = None

    for member_number, estimator in enumerate(
        estimators,
        start=1,
    ):

        print(
            f"\nExplaining ensemble member "
            f"{member_number}/{len(estimators)}..."
        )

        preprocessor = estimator.named_steps[
            "preprocessor"
        ]

        classifier = estimator.named_steps[
            "classifier"
        ]

        feature_names = list(
            preprocessor.get_feature_names_out()
        )

        if len(feature_names) != classifier.coef_.shape[1]:
            raise ValueError(
                "Transformed feature names do not match "
                "the logistic regression coefficients."
            )

        background_transformed = to_dense(
            preprocessor.transform(background)
        )

        explain_transformed = to_dense(
            preprocessor.transform(explain_data)
        )

        # Linear SHAP explains the logistic regression's
        # raw decision score on the transformed feature space.
        explainer = shap.LinearExplainer(
            classifier,
            background_transformed,
            feature_perturbation="interventional",
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            shap_values = explainer.shap_values(
                explain_transformed
            )

        if isinstance(shap_values, list):
            shap_values = shap_values[-1]

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]

        if shap_values.shape != explain_transformed.shape:
            raise ValueError(
                f"Unexpected SHAP array shape: {shap_values.shape}"
            )

        mean_absolute_values = np.mean(
            np.abs(shap_values),
            axis=0,
        )

        for feature, importance in zip(
            feature_names,
            mean_absolute_values,
        ):

            global_importance_sum[feature] = (
                global_importance_sum.get(feature, 0.0)
                + float(importance)
            )

            global_feature_counts[feature] = (
                global_feature_counts.get(feature, 0)
                + 1
            )

        # Retain the first fold for individual explanations.
        if member_number == 1:

            first_member_explanation = shap_values
            first_member_features = feature_names

            first_member_expected_value = float(
                np.asarray(
                    explainer.expected_value
                ).reshape(-1)[0]
            )

            first_member_transformed_data = (
                explain_transformed
            )

        del (
            explainer,
            shap_values,
            background_transformed,
            explain_transformed,
        )

        gc.collect()

    # Average mean absolute SHAP values across fold models.
    rows = []

    for feature, total in global_importance_sum.items():

        count = global_feature_counts[feature]

        rows.append({
            "feature": feature,
            "mean_absolute_shap": total / count,
            "ensemble_members_present": count,
        })

    global_results = pd.DataFrame(rows)

    global_results = global_results.sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    print("\nTop 25 global SHAP features:")

    print(
        global_results.head(TOP_FEATURES).to_string(
            index=False
        )
    )

    return (
        global_results,
        first_member_explanation,
        first_member_features,
        first_member_expected_value,
        first_member_transformed_data,
    )


# ============================================================
# SAVE GLOBAL SHAP REPORT
# ============================================================

def save_global_report(global_results):

    output_path = (
        REPORT_DIR / "shap_global_importance.csv"
    )

    global_results.to_csv(
        output_path,
        index=False,
    )

    print(f"\nGlobal SHAP report saved: {output_path}")

    top = global_results.head(
        TOP_FEATURES
    ).sort_values(
        "mean_absolute_shap",
        ascending=True,
    )

    plt.figure(figsize=(12, 9))

    plt.barh(
        top["feature"],
        top["mean_absolute_shap"],
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Transformed Feature")

    plt.title(
        "BankWise-AI: Global SHAP Feature Importance"
    )

    plt.tight_layout()

    chart_path = (
        REPORT_DIR / "shap_global_importance.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Global SHAP chart saved: {chart_path}")


# ============================================================
# INDIVIDUAL EXPLANATIONS
# These explain the first fold's raw logistic decision score.
# ============================================================

def save_local_explanations(
    shap_values,
    feature_names,
    expected_value,
    transformed_data,
    selected_predictions,
):

    print("\n" + "=" * 70)
    print("INDIVIDUAL APPLICANT SHAP EXPLANATIONS")
    print("=" * 70)

    case_rows = selected_predictions[
        selected_predictions["case_type"] !=
        "random_validation_sample"
    ]

    for _, case in case_rows.iterrows():

        applicant_id = int(
            case[ID_COLUMN]
        )

        case_type = case["case_type"]

        position = int(
            selected_predictions.index[
                selected_predictions[ID_COLUMN] == applicant_id
            ][0]
        )

        values = shap_values[position]

        if sparse.issparse(transformed_data):
            feature_values = (
                transformed_data.getrow(position)
                .toarray()
                .ravel()
            )
        else:
            feature_values = np.asarray(
                transformed_data[position]
            ).ravel()

        local_report = pd.DataFrame({
            "feature": feature_names,
            "shap_value_raw_logit": values,
            "transformed_feature_value": feature_values,
        })

        local_report["absolute_shap"] = (
            local_report["shap_value_raw_logit"].abs()
        )

        local_report = local_report.sort_values(
            "absolute_shap",
            ascending=False,
        )

        csv_path = (
            REPORT_DIR
            / f"shap_local_{case_type}.csv"
        )

        local_report.to_csv(
            csv_path,
            index=False,
        )

        # Construct SHAP Explanation for waterfall plot.
        explanation = shap.Explanation(
            values=values,
            base_values=expected_value,
            data=feature_values,
            feature_names=feature_names,
        )

        shap.plots.waterfall(
            explanation,
            max_display=15,
            show=False,
        )

        plt.title(
            f"{case_type.replace('_', ' ').title()}\n"
            f"Applicant ID: {applicant_id}"
        )

        plt.tight_layout()

        chart_path = (
            REPORT_DIR
            / f"shap_waterfall_{case_type}.png"
        )

        plt.savefig(
            chart_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        print(f"\nCase: {case_type}")
        print(f"Applicant ID: {applicant_id}")
        print(
            "Calibrated predicted probability: "
            f"{case['calibrated_probability']:.4f}"
        )

        print(f"Feature report: {csv_path}")
        print(f"Waterfall chart: {chart_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("BANKWISE-AI")
    print("SHAP EXPLAINABILITY")
    print("=" * 70)

    # Load saved calibrated model.
    print("\nLoading calibrated enriched model...")

    calibrated_model = joblib.load(
        MODEL_FILE
    )

    df, predictions = load_data()

    feature_columns = identify_features(df)

    background, explain_data, selected_predictions = (
        prepare_samples(
            df,
            predictions,
            feature_columns,
        )
    )

    estimators = get_ensemble_members(
        calibrated_model
    )

    (
        global_results,
        shap_values,
        feature_names,
        expected_value,
        transformed_data,
    ) = calculate_global_shap(
        estimators,
        background,
        explain_data,
    )

    save_global_report(
        global_results
    )

    save_local_explanations(
        shap_values,
        feature_names,
        expected_value,
        transformed_data,
        selected_predictions,
    )

    print("\n" + "=" * 70)
    print("SHAP EXPLAINABILITY COMPLETED")
    print("=" * 70)

    print("\nGenerated reports:")
    print("shap_global_importance.csv")
    print("shap_global_importance.png")
    print("shap_local_lowest_probability.csv")
    print("shap_local_median_probability.csv")
    print("shap_local_highest_probability.csv")
    print("shap_waterfall_lowest_probability.png")
    print("shap_waterfall_median_probability.png")
    print("shap_waterfall_highest_probability.png")

    print(
        "\nInterpretation note: SHAP contributions explain "
        "the underlying logistic decision score, not the "
        "final calibrated ensemble probability."
    )


if __name__ == "__main__":
    main()
