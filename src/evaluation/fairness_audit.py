
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# BANKWISE-AI: FAIRNESS AND SUBGROUP PERFORMANCE AUDIT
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
PREDICTION_COLUMN = "predicted_class"

THRESHOLD = 0.50
MIN_GROUP_SIZE = 200

MODELS = [
    "application_only_logistic",
    "enriched_logistic",
]

GROUP_ATTRIBUTES = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "AGE_GROUP",
]


# ============================================================
# LOAD DEMOGRAPHIC GROUP INFORMATION
# ============================================================

def load_group_data():

    required_columns = [
        ID_COLUMN,
        "CODE_GENDER",
        "NAME_EDUCATION_TYPE",
        "DAYS_BIRTH",
    ]

    print("\nLoading applicant group information...")

    df = pd.read_csv(
        DATA_FILE,
        usecols=required_columns,
        low_memory=False,
    )

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in the training dataset."
        )

    # Convert days since birth into approximate age in years.
    days_birth = pd.to_numeric(
        df["DAYS_BIRTH"],
        errors="coerce",
    )

    age = -days_birth / 365.25

    # Exclude invalid ages.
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

    print(f"Applicant group records: {len(df):,}")

    return df[
        [ID_COLUMN] + GROUP_ATTRIBUTES
    ]


# ============================================================
# CALCULATE SUBGROUP METRICS
# ============================================================

def calculate_group_metrics(group):

    actual = group[TARGET_COLUMN].astype(int)
    predicted = group[PREDICTION_COLUMN].astype(int)

    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    total = len(group)

    positive_count = int((actual == 1).sum())
    negative_count = int((actual == 0).sum())
    predicted_positive_count = int((predicted == 1).sum())

    return {
        "applicants": total,

        # Actual observed payment-difficulty frequency.
        "actual_event_rate": (
            positive_count / total if total else np.nan
        ),

        # Share flagged as higher risk by the model.
        "risk_flag_rate": (
            predicted_positive_count / total
            if total else np.nan
        ),

        # True positive rate.
        "recall_tpr": (
            tp / positive_count
            if positive_count else np.nan
        ),

        # False positive rate.
        "false_positive_rate": (
            fp / negative_count
            if negative_count else np.nan
        ),

        "precision": (
            tp / predicted_positive_count
            if predicted_positive_count else np.nan
        ),

        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


# ============================================================
# AUDIT ONE DEMOGRAPHIC ATTRIBUTE
# ============================================================

def audit_attribute(
    predictions,
    attribute,
    model_name,
):

    rows = []

    overall = calculate_group_metrics(predictions)

    grouped = predictions.groupby(
        attribute,
        dropna=False,
        observed=True,
    )

    for group_name, group in grouped:

        metrics = calculate_group_metrics(group)

        metrics["model"] = model_name
        metrics["attribute"] = attribute
        metrics["group"] = str(group_name)

        metrics["small_group_warning"] = (
            len(group) < MIN_GROUP_SIZE
        )

        metrics["risk_flag_rate_difference_vs_overall"] = (
            metrics["risk_flag_rate"]
            - overall["risk_flag_rate"]
        )

        metrics["recall_difference_vs_overall"] = (
            metrics["recall_tpr"]
            - overall["recall_tpr"]
        )

        rows.append(metrics)

    return pd.DataFrame(rows)


# ============================================================
# PROCESS ONE MODEL
# ============================================================

def audit_model(model_name, group_data):

    prediction_path = (
        REPORT_DIR
        / f"{model_name}_validation_predictions.csv"
    )

    if not prediction_path.exists():
        raise FileNotFoundError(prediction_path)

    print("\n" + "=" * 65)
    print(f"FAIRNESS AUDIT: {model_name}")
    print("=" * 65)

    predictions = pd.read_csv(prediction_path)

    required = [
        ID_COLUMN,
        TARGET_COLUMN,
        PREDICTION_COLUMN,
    ]

    for column in required:
        if column not in predictions.columns:
            raise ValueError(
                f"Missing column {column} in {prediction_path.name}"
            )

    if predictions[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in validation predictions."
        )

    if not set(predictions[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Invalid target values.")

    if not set(predictions[PREDICTION_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Invalid predicted class values.")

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
            f"{unmatched} validation records could not be matched."
        )

    merged.drop(columns=["_merge"], inplace=True)

    if len(merged) != len(predictions):
        raise RuntimeError(
            "Merging demographic data changed prediction row count."
        )

    print(f"Validation applicants: {len(merged):,}")
    print(f"Classification threshold: {THRESHOLD:.2f}")

    results = []

    for attribute in GROUP_ATTRIBUTES:

        print(f"\nAnalysing: {attribute}")

        attribute_results = audit_attribute(
            predictions=merged,
            attribute=attribute,
            model_name=model_name,
        )

        print(
            attribute_results[
                [
                    "group",
                    "applicants",
                    "actual_event_rate",
                    "risk_flag_rate",
                    "recall_tpr",
                    "false_positive_rate",
                    "precision",
                    "small_group_warning",
                ]
            ].to_string(index=False)
        )

        results.append(attribute_results)

    return pd.concat(
        results,
        ignore_index=True,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BANKWISE-AI")
    print("FAIRNESS AND SUBGROUP PERFORMANCE AUDIT")
    print("=" * 65)

    group_data = load_group_data()

    all_results = []

    for model_name in MODELS:

        result = audit_model(
            model_name,
            group_data,
        )

        all_results.append(result)

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    output_path = REPORT_DIR / "fairness_audit.csv"

    combined.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("FAIRNESS AUDIT COMPLETED")
    print("=" * 65)

    print(f"Report saved: {output_path}")

    print(
        "\nNote: This report measures subgroup differences. "
        "It does not establish that a model is fair or unfair."
    )

    print(
        "Small groups should be interpreted cautiously, "
        "and further legal and domain review is needed."
    )


if __name__ == "__main__":
    main()
