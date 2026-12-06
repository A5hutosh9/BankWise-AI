
from pathlib import Path
import gc

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


# ============================================================
# BANKWISE-AI
# FAIRNESS AUDIT AFTER PROBABILITY CALIBRATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "application_train_enriched.csv"
)

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "actual_target"
PROBABILITY_COLUMN = "calibrated_probability"

MODELS = [
    "application_only_logistic",
    "enriched_logistic",
]

GROUP_ATTRIBUTES = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "AGE_GROUP",
]

THRESHOLDS = [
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

MIN_GROUP_SIZE = 200


# ============================================================
# LOAD DEMOGRAPHIC INFORMATION
# ============================================================

def load_group_data():

    columns = [
        ID_COLUMN,
        "CODE_GENDER",
        "NAME_EDUCATION_TYPE",
        "DAYS_BIRTH",
    ]

    print("\nLoading applicant demographic information...")

    df = pd.read_csv(
        DATA_FILE,
        usecols=columns,
        low_memory=False,
    )

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in training dataset."
        )

    days_birth = pd.to_numeric(
        df["DAYS_BIRTH"],
        errors="coerce",
    )

    age = -days_birth / 365.25
    age = age.where(age.between(18, 120))

    df["AGE_GROUP"] = pd.cut(
        age,
        bins=[18, 25, 35, 45, 55, 65, 120],
        labels=[
            "18-24",
            "25-34",
            "35-44",
            "45-54",
            "55-64",
            "65+",
        ],
        right=False,
    )

    for column in GROUP_ATTRIBUTES:
        df[column] = (
            df[column]
            .astype("object")
            .fillna("Unknown")
            .astype(str)
        )

    print(f"Applicant records: {len(df):,}")

    return df[
        [ID_COLUMN] + GROUP_ATTRIBUTES
    ]


# ============================================================
# LOAD CALIBRATED PREDICTIONS
# ============================================================

def load_predictions(model_name):

    path = (
        REPORT_DIR
        / f"{model_name}_calibrated_validation_predictions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    predictions = pd.read_csv(path)

    required = [
        ID_COLUMN,
        TARGET_COLUMN,
        PROBABILITY_COLUMN,
    ]

    for column in required:
        if column not in predictions.columns:
            raise ValueError(
                f"Missing column {column} in {path.name}"
            )

    if predictions[ID_COLUMN].duplicated().any():
        raise ValueError(
            f"Duplicate applicant IDs in {path.name}"
        )

    if predictions[required].isna().any().any():
        raise ValueError(
            f"Missing required values in {path.name}"
        )

    probabilities = predictions[PROBABILITY_COLUMN]

    if not probabilities.between(0, 1).all():
        raise ValueError(
            "Calibrated probabilities must be between 0 and 1."
        )

    if not set(predictions[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Invalid target labels.")

    return predictions


# ============================================================
# MANUAL CLASSIFICATION METRICS
# No ROC-AUC or ranking warnings for single-class groups.
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tp = int(
        ((y_true == 1) & (predicted == 1)).sum()
    )

    tn = int(
        ((y_true == 0) & (predicted == 0)).sum()
    )

    fp = int(
        ((y_true == 0) & (predicted == 1)).sum()
    )

    fn = int(
        ((y_true == 1) & (predicted == 0)).sum()
    )

    total = len(y_true)
    positives = tp + fn
    negatives = tn + fp
    predicted_positives = tp + fp

    precision = (
        tp / predicted_positives
        if predicted_positives else np.nan
    )

    recall = (
        tp / positives
        if positives else np.nan
    )

    false_positive_rate = (
        fp / negatives
        if negatives else np.nan
    )

    return {
        "applicants": total,
        "actual_event_rate": (
            positives / total if total else np.nan
        ),
        "risk_flag_rate": (
            predicted_positives / total
            if total else np.nan
        ),
        "precision": precision,
        "recall_tpr": recall,
        "false_positive_rate": false_positive_rate,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


# ============================================================
# SUBGROUP CALIBRATION METRICS
# ============================================================

def calculate_subgroup_calibration(group):

    actual = group[TARGET_COLUMN].to_numpy(dtype=int)

    probabilities = group[
        PROBABILITY_COLUMN
    ].to_numpy(dtype=float)

    observed_rate = float(np.mean(actual))
    mean_probability = float(np.mean(probabilities))

    return {
        "applicants": len(group),
        "positive_cases": int(actual.sum()),
        "negative_cases": int((actual == 0).sum()),
        "actual_event_rate": observed_rate,
        "mean_predicted_probability": mean_probability,
        "calibration_gap": (
            mean_probability - observed_rate
        ),
        "brier_score": brier_score_loss(
            actual,
            probabilities,
        ),
    }


# ============================================================
# AUDIT ONE MODEL
# ============================================================

def audit_model(model_name, group_data):

    print("\n" + "=" * 70)
    print(f"CALIBRATED FAIRNESS AUDIT: {model_name}")
    print("=" * 70)

    predictions = load_predictions(model_name)

    merged = predictions.merge(
        group_data,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int(
        (merged["_merge"] != "both").sum()
    )

    if unmatched:
        raise RuntimeError(
            f"{unmatched} validation applicants were unmatched."
        )

    merged.drop(columns=["_merge"], inplace=True)

    threshold_rows = []
    calibration_rows = []

    for attribute in GROUP_ATTRIBUTES:

        print(f"\nAnalysing attribute: {attribute}")

        grouped = merged.groupby(
            attribute,
            observed=True,
            dropna=False,
        )

        for group_name, group in grouped:

            group_name = str(group_name)

            # Subgroup calibration.
            calibration = calculate_subgroup_calibration(
                group
            )

            calibration.update({
                "model": model_name,
                "attribute": attribute,
                "group": group_name,
                "small_group_warning": (
                    len(group) < MIN_GROUP_SIZE
                ),
            })

            calibration_rows.append(calibration)

            # Subgroup classification at all common thresholds.
            for threshold in THRESHOLDS:

                metrics = calculate_metrics(
                    group[TARGET_COLUMN],
                    group[PROBABILITY_COLUMN],
                    threshold,
                )

                metrics.update({
                    "model": model_name,
                    "attribute": attribute,
                    "group": group_name,
                    "threshold": threshold,
                    "small_group_warning": (
                        len(group) < MIN_GROUP_SIZE
                    ),
                })

                threshold_rows.append(metrics)

    threshold_df = pd.DataFrame(threshold_rows)
    calibration_df = pd.DataFrame(calibration_rows)

    print("\nSubgroup calibration summary:")

    print(
        calibration_df[
            [
                "attribute",
                "group",
                "applicants",
                "positive_cases",
                "actual_event_rate",
                "mean_predicted_probability",
                "calibration_gap",
                "brier_score",
                "small_group_warning",
            ]
        ].to_string(index=False)
    )

    del merged, predictions
    gc.collect()

    return threshold_df, calibration_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("BANKWISE-AI")
    print("CALIBRATED FAIRNESS AUDIT")
    print("=" * 70)

    group_data = load_group_data()

    all_thresholds = []
    all_calibration = []

    for model_name in MODELS:

        threshold_df, calibration_df = audit_model(
            model_name,
            group_data,
        )

        all_thresholds.append(threshold_df)
        all_calibration.append(calibration_df)

    thresholds = pd.concat(
        all_thresholds,
        ignore_index=True,
    )

    calibration = pd.concat(
        all_calibration,
        ignore_index=True,
    )

    threshold_path = (
        REPORT_DIR
        / "calibrated_fairness_thresholds.csv"
    )

    calibration_path = (
        REPORT_DIR
        / "calibrated_subgroup_calibration.csv"
    )

    thresholds.to_csv(
        threshold_path,
        index=False,
    )

    calibration.to_csv(
        calibration_path,
        index=False,
    )

    print("\n" + "=" * 70)
    print("CALIBRATED FAIRNESS AUDIT COMPLETED")
    print("=" * 70)

    print(f"Threshold report: {threshold_path}")
    print(f"Subgroup calibration report: {calibration_path}")

    print(
        "\nAll groups use common thresholds. "
        "No demographic-specific thresholds are applied."
    )

    print(
        "Interpret subgroup gaps carefully, especially "
        "for groups with few positive cases."
    )


if __name__ == "__main__":
    main()
