
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
from sklearn.calibration import calibration_curve


# ============================================================
# BANKWISE-AI
# THRESHOLD SENSITIVITY AND PROBABILITY CALIBRATION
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
PROBABILITY_COLUMN = "predicted_probability"

MODELS = [
    "application_only_logistic",
    "enriched_logistic",
]

THRESHOLDS = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]

GROUP_ATTRIBUTES = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "AGE_GROUP",
]

MIN_GROUP_SIZE = 200
CALIBRATION_BINS = 10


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

    print("\nLoading demographic group information...")

    df = pd.read_csv(
        DATA_FILE,
        usecols=required_columns,
        low_memory=False,
    )

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate applicant IDs in application dataset."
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

    print(f"Group records loaded: {len(df):,}")

    return df[
        [ID_COLUMN] + GROUP_ATTRIBUTES
    ]


# ============================================================
# LOAD VALIDATION PREDICTIONS
# ============================================================

def load_predictions(model_name):

    file_path = (
        REPORT_DIR
        / f"{model_name}_validation_predictions.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    required_columns = [
        ID_COLUMN,
        TARGET_COLUMN,
        PROBABILITY_COLUMN,
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing column {column} in {file_path.name}"
            )

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(
            f"Duplicate IDs in {file_path.name}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            f"Missing required values in {file_path.name}"
        )

    y = df[TARGET_COLUMN].astype(int)
    probabilities = df[PROBABILITY_COLUMN].astype(float)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    if not probabilities.between(0, 1).all():
        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    return df


# ============================================================
# CLASSIFICATION METRICS AT A THRESHOLD
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tp = int(
        ((y_true == 1) & (predictions == 1)).sum()
    )

    tn = int(
        ((y_true == 0) & (predictions == 0)).sum()
    )

    fp = int(
        ((y_true == 0) & (predictions == 1)).sum()
    )

    fn = int(
        ((y_true == 1) & (predictions == 0)).sum()
    )

    positive_count = tp + fn
    negative_count = tn + fp
    predicted_positive = tp + fp

    return {
        "threshold": threshold,
        "applicants": len(y_true),

        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "f1_score": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),

        "average_precision": average_precision_score(
            y_true,
            probabilities,
        ),

        "false_positive_rate": (
            fp / negative_count
            if negative_count else np.nan
        ),

        "risk_flag_rate": (
            predicted_positive / len(y_true)
            if len(y_true) else np.nan
        ),

        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


# ============================================================
# THRESHOLD SENSITIVITY
# ============================================================

def analyse_thresholds(model_name, predictions):

    print("\n" + "=" * 65)
    print(f"THRESHOLD ANALYSIS: {model_name}")
    print("=" * 65)

    y = predictions[TARGET_COLUMN].to_numpy()

    probabilities = predictions[
        PROBABILITY_COLUMN
    ].to_numpy()

    results = []

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            y,
            probabilities,
            threshold,
        )

        metrics["model"] = model_name

        results.append(metrics)

    result_df = pd.DataFrame(results)

    output_path = (
        REPORT_DIR
        / f"{model_name}_threshold_metrics.csv"
    )

    result_df.to_csv(
        output_path,
        index=False,
    )

    display_columns = [
        "threshold",
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy",
        "false_positive_rate",
        "risk_flag_rate",
    ]

    print(
        result_df[display_columns].to_string(
            index=False
        )
    )

    print(f"\nSaved: {output_path}")

    return result_df


# ============================================================
# SUBGROUP THRESHOLD ANALYSIS
# ============================================================

def analyse_subgroups(
    model_name,
    predictions,
    group_data,
):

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

    results = []

    for attribute in GROUP_ATTRIBUTES:

        for group_name, group in merged.groupby(
            attribute,
            observed=True,
            dropna=False,
        ):

            y = group[TARGET_COLUMN].to_numpy()

            probabilities = group[
                PROBABILITY_COLUMN
            ].to_numpy()

            for threshold in THRESHOLDS:

                metrics = calculate_metrics(
                    y,
                    probabilities,
                    threshold,
                )

                metrics["model"] = model_name
                metrics["attribute"] = attribute
                metrics["group"] = str(group_name)

                metrics["small_group_warning"] = (
                    len(group) < MIN_GROUP_SIZE
                )

                results.append(metrics)

    return pd.DataFrame(results)


# ============================================================
# PROBABILITY CALIBRATION
# ============================================================

def analyse_calibration(model_name, predictions):

    print("\n" + "=" * 65)
    print(f"CALIBRATION ANALYSIS: {model_name}")
    print("=" * 65)

    y = predictions[TARGET_COLUMN].to_numpy()

    probabilities = predictions[
        PROBABILITY_COLUMN
    ].to_numpy()

    brier = brier_score_loss(
        y,
        probabilities,
    )

    cross_entropy = log_loss(
        y,
        probabilities,
        labels=[0, 1],
    )

    auc = roc_auc_score(
        y,
        probabilities,
    )

    average_precision = average_precision_score(
        y,
        probabilities,
    )

    observed_rate = float(np.mean(y))
    mean_probability = float(np.mean(probabilities))

    calibration_results = {
        "model": model_name,
        "applicants": len(y),
        "observed_event_rate": observed_rate,
        "mean_predicted_probability": mean_probability,
        "brier_score": brier,
        "log_loss": cross_entropy,
        "roc_auc": auc,
        "average_precision": average_precision,
    }

    print(f"Observed event rate: {observed_rate:.4f}")
    print(f"Mean predicted probability: {mean_probability:.4f}")
    print(f"Brier score: {brier:.4f}")
    print(f"Log loss: {cross_entropy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Average Precision: {average_precision:.4f}")

    # Quantile-based calibration curve.
    observed, predicted = calibration_curve(
        y,
        probabilities,
        n_bins=CALIBRATION_BINS,
        strategy="quantile",
    )

    curve_df = pd.DataFrame({
        "observed_fraction": observed,
        "mean_predicted_probability": predicted,
    })

    curve_df["model"] = model_name

    curve_path = (
        REPORT_DIR
        / f"{model_name}_calibration_curve.csv"
    )

    curve_df.to_csv(
        curve_path,
        index=False,
    )

    print(f"Calibration data saved: {curve_path}")

    return calibration_results, curve_df


# ============================================================
# PLOT THRESHOLD COMPARISON
# ============================================================

def create_threshold_chart(all_thresholds):

    metrics_to_plot = [
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy",
    ]

    for metric in metrics_to_plot:

        plt.figure(figsize=(9, 6))

        for model_name, group in all_thresholds.groupby(
            "model"
        ):

            group = group.sort_values("threshold")

            plt.plot(
                group["threshold"],
                group[metric],
                marker="o",
                label=model_name,
            )

        plt.xlabel("Classification Threshold")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(
            f"Threshold Sensitivity: {metric.replace('_', ' ').title()}"
        )

        plt.xticks(THRESHOLDS)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        output_path = (
            REPORT_DIR
            / f"threshold_{metric}_comparison.png"
        )

        plt.savefig(
            output_path,
            dpi=250,
            bbox_inches="tight",
        )

        plt.close()

        print(f"Chart saved: {output_path}")


# ============================================================
# PLOT CALIBRATION CURVES
# ============================================================

def create_calibration_chart(all_curves):

    plt.figure(figsize=(8, 8))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    for model_name, group in all_curves.groupby(
        "model"
    ):

        plt.plot(
            group["mean_predicted_probability"],
            group["observed_fraction"],
            marker="o",
            label=model_name,
        )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Positive Fraction")
    plt.title("BankWise-AI Probability Calibration")

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_path = (
        REPORT_DIR / "calibration_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Calibration chart saved: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BANKWISE-AI")
    print("THRESHOLD AND CALIBRATION ANALYSIS")
    print("=" * 65)

    group_data = load_group_data()

    all_threshold_results = []
    all_subgroup_results = []
    all_calibration_results = []
    all_calibration_curves = []

    for model_name in MODELS:

        print("\nLoading model predictions:", model_name)

        predictions = load_predictions(model_name)

        # Overall threshold analysis.
        threshold_results = analyse_thresholds(
            model_name,
            predictions,
        )

        all_threshold_results.append(
            threshold_results
        )

        # Subgroup analysis at every threshold.
        subgroup_results = analyse_subgroups(
            model_name,
            predictions,
            group_data,
        )

        all_subgroup_results.append(
            subgroup_results
        )

        # Probability calibration.
        calibration_metrics, calibration_curve_df = (
            analyse_calibration(
                model_name,
                predictions,
            )
        )

        all_calibration_results.append(
            calibration_metrics
        )

        all_calibration_curves.append(
            calibration_curve_df
        )

        del predictions
        gc.collect()

    # Combine reports.
    thresholds_df = pd.concat(
        all_threshold_results,
        ignore_index=True,
    )

    subgroups_df = pd.concat(
        all_subgroup_results,
        ignore_index=True,
    )

    calibration_df = pd.DataFrame(
        all_calibration_results
    )

    curves_df = pd.concat(
        all_calibration_curves,
        ignore_index=True,
    )

    # Save final reports.
    thresholds_df.to_csv(
        REPORT_DIR / "threshold_comparison.csv",
        index=False,
    )

    subgroups_df.to_csv(
        REPORT_DIR / "subgroup_threshold_comparison.csv",
        index=False,
    )

    calibration_df.to_csv(
        REPORT_DIR / "calibration_metrics.csv",
        index=False,
    )

    curves_df.to_csv(
        REPORT_DIR / "calibration_curves.csv",
        index=False,
    )

    # Generate charts.
    create_threshold_chart(thresholds_df)
    create_calibration_chart(curves_df)

    print("\n" + "=" * 65)
    print("CALIBRATION SUMMARY")
    print("=" * 65)

    print(
        calibration_df.to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("THRESHOLD AND CALIBRATION ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nReports saved in:")
    print(REPORT_DIR)

    print(
        "\nNote: This is a diagnostic analysis. "
        "It does not select or validate a lending decision threshold."
    )


if __name__ == "__main__":
    main()
