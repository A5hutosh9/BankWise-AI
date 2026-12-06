
from pathlib import Path
import gc
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# BANKWISE-AI: CROSS-VALIDATED PROBABILITY CALIBRATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "application_train_enriched.csv"
)

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
CV_FOLDS = 5

HISTORICAL_PREFIXES = (
    "bureau__",
    "bureau_balance__",
    "previous_application__",
    "POS_CASH_balance__",
    "installments_payments__",
    "credit_card_balance__",
)

MODELS = {
    "application_only_logistic": "application",
    "enriched_logistic": "enriched",
}

# These are diagnostic thresholds after calibration.
# They are not recommended lending decision thresholds.
CALIBRATED_THRESHOLDS = [
    0.03,
    0.05,
    0.07,
    0.08,
    0.10,
    0.12,
    0.15,
    0.20,
    0.25,
    0.30,
]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading enriched training dataset...")

    df = pd.read_csv(
        DATA_FILE,
        low_memory=False,
    )

    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate applicant IDs found.")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target values found.")

    y = df[TARGET_COLUMN].astype(np.int8)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("TARGET must contain only 0 and 1.")

    print(f"Dataset shape: {df.shape}")
    print(f"Applicants: {len(df):,}")
    print(f"Observed event rate: {y.mean():.4%}")

    return df, y


# ============================================================
# IDENTIFY FEATURE SETS
# ============================================================

def identify_features(df):

    excluded = {
        ID_COLUMN,
        TARGET_COLUMN,
    }

    all_features = [
        column
        for column in df.columns
        if column not in excluded
    ]

    application_features = [
        column
        for column in all_features
        if not column.startswith(HISTORICAL_PREFIXES)
    ]

    enriched_features = all_features

    print("\nFeature sets:")
    print(f"Application-only: {len(application_features)}")
    print(f"Enriched: {len(enriched_features)}")

    return {
        "application_only_logistic": application_features,
        "enriched_logistic": enriched_features,
    }


# ============================================================
# BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(X):

    numeric_columns = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    handled_columns = set(
        numeric_columns + categorical_columns
    )

    unsupported = [
        column
        for column in X.columns
        if column not in handled_columns
    ]

    if unsupported:
        raise ValueError(
            f"Unsupported columns: {unsupported}"
        )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True,
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    dtype=np.float32,
                    sparse_output=True,
                ),
            ),
        ]
    )

    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )

    print(f"Numeric columns: {len(numeric_columns)}")
    print(f"Categorical columns: {len(categorical_columns)}")

    return preprocessor


# ============================================================
# BUILD BASE LOGISTIC REGRESSION PIPELINE
# ============================================================

def build_base_model(X):

    preprocessor = build_preprocessor(X)

    classifier = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=250,
        tol=0.001,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(y_true, probabilities, threshold):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn = int(
        ((y_true == 0) & (predicted == 0)).sum()
    )

    fp = int(
        ((y_true == 0) & (predicted == 1)).sum()
    )

    fn = int(
        ((y_true == 1) & (predicted == 0)).sum()
    )

    tp = int(
        ((y_true == 1) & (predicted == 1)).sum()
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predicted),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predicted
        ),
        "precision": precision_score(
            y_true, predicted, zero_division=0
        ),
        "recall": recall_score(
            y_true, predicted, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, predicted, zero_division=0
        ),
        "false_positive_rate": (
            fp / (fp + tn)
            if (fp + tn) else np.nan
        ),
        "risk_flag_rate": predicted.mean(),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


# ============================================================
# CALIBRATION METRICS
# ============================================================

def probability_metrics(y_true, probabilities):

    baseline_probability = float(np.mean(y_true))

    baseline_predictions = np.full(
        len(y_true),
        baseline_probability,
    )

    return {
        "observed_event_rate": baseline_probability,
        "mean_predicted_probability": float(
            np.mean(probabilities)
        ),
        "brier_score": brier_score_loss(
            y_true, probabilities
        ),
        "baseline_brier_score": brier_score_loss(
            y_true, baseline_predictions
        ),
        "log_loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1],
        ),
        "baseline_log_loss": log_loss(
            y_true,
            baseline_predictions,
            labels=[0, 1],
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
    }


# ============================================================
# CALIBRATION CURVE DATA
# ============================================================

def make_calibration_data(
    y_true,
    probabilities,
    model_name,
    probability_type,
):

    observed, predicted = calibration_curve(
        y_true,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )

    result = pd.DataFrame({
        "observed_fraction": observed,
        "mean_predicted_probability": predicted,
        "model": model_name,
        "probability_type": probability_type,
    })

    return result


# ============================================================
# FIT CALIBRATED MODEL
# ============================================================

def calibrate_one_model(
    model_name,
    feature_columns,
    df,
    y,
    train_indices,
    validation_indices,
):

    print("\n" + "=" * 70)
    print(f"CALIBRATING: {model_name}")
    print("=" * 70)

    X = df[feature_columns]

    X_train = X.iloc[train_indices]
    X_validation = X.iloc[validation_indices]

    y_train = y.iloc[train_indices]
    y_validation = y.iloc[validation_indices]

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")

    # Load original, uncalibrated validation predictions.
    old_prediction_path = (
        REPORT_DIR
        / f"{model_name}_validation_predictions.csv"
    )

    if not old_prediction_path.exists():
        raise FileNotFoundError(old_prediction_path)

    original = pd.read_csv(old_prediction_path)

    expected_ids = df.iloc[
        validation_indices
    ][ID_COLUMN].to_numpy()

    if not np.array_equal(
        original[ID_COLUMN].to_numpy(),
        expected_ids,
    ):
        raise ValueError(
            "Original validation predictions do not match "
            "the current validation split."
        )

    if not np.array_equal(
        original["actual_target"].to_numpy(),
        y_validation.to_numpy(),
    ):
        raise ValueError(
            "Original validation labels do not match."
        )

    raw_probabilities = original[
        "predicted_probability"
    ].to_numpy()

    # Build base model.
    base_model = build_base_model(X_train)

    # Use stratified folds within training data only.
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    calibrated_model = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=cv,
        ensemble=True,
        n_jobs=1,
    )

    print(
        f"\nFitting {CV_FOLDS}-fold sigmoid calibration..."
    )

    start_time = time.time()

    calibrated_model.fit(
        X_train,
        y_train,
    )

    elapsed = time.time() - start_time

    print(
        f"Calibration training completed in "
        f"{elapsed / 60:.2f} minutes."
    )

    # The validation partition is used only for evaluation.
    calibrated_probabilities = (
        calibrated_model.predict_proba(
            X_validation
        )[:, 1]
    )

    # Calculate raw and calibrated probability metrics.
    raw_metrics = probability_metrics(
        y_validation,
        raw_probabilities,
    )

    calibrated_metrics = probability_metrics(
        y_validation,
        calibrated_probabilities,
    )

    comparison_rows = []

    for probability_type, metrics in [
        ("uncalibrated", raw_metrics),
        ("calibrated", calibrated_metrics),
    ]:

        row = {
            "model": model_name,
            "probability_type": probability_type,
            "calibration_training_minutes": round(
                elapsed / 60, 3
            ),
        }

        row.update(metrics)
        comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows)

    print("\nProbability comparison:")

    print(
        comparison[
            [
                "probability_type",
                "observed_event_rate",
                "mean_predicted_probability",
                "brier_score",
                "baseline_brier_score",
                "log_loss",
                "baseline_log_loss",
                "roc_auc",
                "average_precision",
            ]
        ].to_string(index=False)
    )

    # Save calibrated model.
    model_path = (
        MODEL_DIR
        / f"{model_name}_calibrated.joblib"
    )

    joblib.dump(
        calibrated_model,
        model_path,
    )

    print(f"\nCalibrated model saved: {model_path}")

    # Save calibrated validation predictions.
    calibrated_predictions = pd.DataFrame({
        ID_COLUMN: expected_ids,
        "actual_target": y_validation.to_numpy(),
        "uncalibrated_probability": raw_probabilities,
        "calibrated_probability": calibrated_probabilities,
    })

    prediction_path = (
        REPORT_DIR
        / f"{model_name}_calibrated_validation_predictions.csv"
    )

    calibrated_predictions.to_csv(
        prediction_path,
        index=False,
    )

    print(f"Validation predictions saved: {prediction_path}")

    # Threshold sensitivity after calibration.
    threshold_rows = []

    for threshold in CALIBRATED_THRESHOLDS:

        metrics = classification_metrics(
            y_validation,
            calibrated_probabilities,
            threshold,
        )

        metrics["model"] = model_name

        threshold_rows.append(metrics)

    threshold_df = pd.DataFrame(threshold_rows)

    # Calibration curves for raw and calibrated probabilities.
    raw_curve = make_calibration_data(
        y_validation,
        raw_probabilities,
        model_name,
        "uncalibrated",
    )

    calibrated_curve = make_calibration_data(
        y_validation,
        calibrated_probabilities,
        model_name,
        "calibrated",
    )

    curve_df = pd.concat(
        [raw_curve, calibrated_curve],
        ignore_index=True,
    )

    del X, X_train, X_validation
    del calibrated_model, base_model

    gc.collect()

    return comparison, threshold_df, curve_df


# ============================================================
# PLOT CALIBRATION CURVES
# ============================================================

def create_calibration_chart(curves):

    model_names = curves["model"].unique()

    for model_name in model_names:

        selected = curves[
            curves["model"] == model_name
        ]

        plt.figure(figsize=(8, 8))

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Perfect calibration",
        )

        for probability_type, group in selected.groupby(
            "probability_type"
        ):

            plt.plot(
                group["mean_predicted_probability"],
                group["observed_fraction"],
                marker="o",
                label=probability_type,
            )

        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Observed Positive Fraction")

        plt.title(
            f"Calibration: {model_name}"
        )

        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        output_path = (
            REPORT_DIR
            / f"{model_name}_calibration_comparison.png"
        )

        plt.savefig(
            output_path,
            dpi=250,
            bbox_inches="tight",
        )

        plt.close()

        print(f"Chart saved: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("BANKWISE-AI")
    print("CROSS-VALIDATED PROBABILITY CALIBRATION")
    print("=" * 70)

    df, y = load_data()

    feature_sets = identify_features(df)

    indices = np.arange(len(df))

    train_indices, validation_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nValidation split:")
    print(f"Training: {len(train_indices):,}")
    print(f"Validation: {len(validation_indices):,}")

    all_comparisons = []
    all_thresholds = []
    all_curves = []

    for model_name, feature_columns in feature_sets.items():

        comparison, thresholds, curves = calibrate_one_model(
            model_name=model_name,
            feature_columns=feature_columns,
            df=df,
            y=y,
            train_indices=train_indices,
            validation_indices=validation_indices,
        )

        all_comparisons.append(comparison)
        all_thresholds.append(thresholds)
        all_curves.append(curves)

    comparisons = pd.concat(
        all_comparisons,
        ignore_index=True,
    )

    thresholds = pd.concat(
        all_thresholds,
        ignore_index=True,
    )

    curves = pd.concat(
        all_curves,
        ignore_index=True,
    )

    comparisons.to_csv(
        REPORT_DIR / "calibrated_model_comparison.csv",
        index=False,
    )

    thresholds.to_csv(
        REPORT_DIR / "calibrated_threshold_comparison.csv",
        index=False,
    )

    curves.to_csv(
        REPORT_DIR / "calibrated_calibration_curves.csv",
        index=False,
    )

    create_calibration_chart(curves)

    print("\n" + "=" * 70)
    print("FINAL CALIBRATION COMPARISON")
    print("=" * 70)

    print(
        comparisons[
            [
                "model",
                "probability_type",
                "observed_event_rate",
                "mean_predicted_probability",
                "brier_score",
                "baseline_brier_score",
                "log_loss",
                "baseline_log_loss",
                "roc_auc",
                "average_precision",
            ]
        ].to_string(index=False)
    )

    print("\nReports saved in:")
    print(REPORT_DIR)

    print("\nCALIBRATION STAGE COMPLETED.")


if __name__ == "__main__":
    main()
