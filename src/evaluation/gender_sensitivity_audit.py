"""Counterfactual sensitivity check for the CODE_GENDER input.

This is a model-sensitivity diagnostic, not a causal or legal fairness test.
It compares each known-gender applicant's prediction with a copy in which
CODE_GENDER is switched between F and M, holding other supplied features fixed.
No applicant-level IDs or predictions are written to disk.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "application_test_enriched.csv"
MODEL_FILE = ROOT / "models" / "enriched_logistic_calibrated.joblib"
REPORT_DIR = ROOT / "reports"

ID_COLUMN = "SK_ID_CURR"
GENDER_COLUMN = "CODE_GENDER"
VALID_GENDERS = {"F", "M"}


def main():
    print("=" * 68)
    print("BANKWISE-AI: GENDER FEATURE SENSITIVITY CHECK")
    print("=" * 68)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)
    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    data = pd.read_csv(DATA_FILE, low_memory=False)

    if GENDER_COLUMN not in data.columns:
        raise ValueError(f"Required feature missing: {GENDER_COLUMN}")
    if ID_COLUMN not in data.columns:
        raise ValueError(f"Required identifier missing: {ID_COLUMN}")
    if data[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate applicant IDs in test data.")

    model = joblib.load(MODEL_FILE)

    features = data.drop(columns=[ID_COLUMN])
    if features.shape[1] != 390:
        raise ValueError(
            f"Expected 390 model features, found {features.shape[1]}."
        )

    original_gender = features[GENDER_COLUMN].astype("string")
    eligible = original_gender.isin(VALID_GENDERS)

    if not eligible.any():
        raise ValueError("No F/M records available for this sensitivity check.")

    original = features.loc[eligible].copy()
    counterfactual = original.copy()
    counterfactual[GENDER_COLUMN] = original_gender.loc[eligible].map(
        {"F": "M", "M": "F"}
    )

    print(f"Test applicants: {len(features):,}")
    print(f"Applicants with F/M values: {len(original):,}")
    print("Scoring original and gender-swapped copies...")

    original_probability = model.predict_proba(original)[:, 1]
    swapped_probability = model.predict_proba(counterfactual)[:, 1]
    delta = swapped_probability - original_probability

    comparisons = pd.DataFrame({
        "original_gender": original_gender.loc[eligible].astype(str).to_numpy(),
        "original_probability": original_probability,
        "swapped_gender_probability": swapped_probability,
        "probability_change_after_swap": delta,
        "absolute_probability_change": np.abs(delta),
    })

    summary_rows = []
    for group_name, group in comparisons.groupby("original_gender"):
        changes = group["probability_change_after_swap"]
        absolute_changes = group["absolute_probability_change"]
        summary_rows.append({
            "original_gender": group_name,
            "applicants": int(len(group)),
            "mean_original_probability": float(group["original_probability"].mean()),
            "mean_swapped_probability": float(group["swapped_gender_probability"].mean()),
            "mean_signed_probability_change": float(changes.mean()),
            "mean_absolute_probability_change": float(absolute_changes.mean()),
            "median_absolute_probability_change": float(absolute_changes.median()),
            "p95_absolute_probability_change": float(absolute_changes.quantile(0.95)),
            "maximum_absolute_probability_change": float(absolute_changes.max()),
            "share_changed_by_at_least_1pp": float((absolute_changes >= 0.01).mean()),
            "share_changed_by_at_least_5pp": float((absolute_changes >= 0.05).mean()),
        })

    summary = pd.DataFrame(summary_rows)
    overall = pd.DataFrame([{
        "original_gender": "ALL_F_M",
        "applicants": int(len(comparisons)),
        "mean_original_probability": float(comparisons["original_probability"].mean()),
        "mean_swapped_probability": float(comparisons["swapped_gender_probability"].mean()),
        "mean_signed_probability_change": float(comparisons["probability_change_after_swap"].mean()),
        "mean_absolute_probability_change": float(comparisons["absolute_probability_change"].mean()),
        "median_absolute_probability_change": float(comparisons["absolute_probability_change"].median()),
        "p95_absolute_probability_change": float(comparisons["absolute_probability_change"].quantile(0.95)),
        "maximum_absolute_probability_change": float(comparisons["absolute_probability_change"].max()),
        "share_changed_by_at_least_1pp": float((comparisons["absolute_probability_change"] >= 0.01).mean()),
        "share_changed_by_at_least_5pp": float((comparisons["absolute_probability_change"] >= 0.05).mean()),
    }])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = REPORT_DIR / "gender_sensitivity_summary.csv"
    overall_path = REPORT_DIR / "gender_sensitivity_overall.csv"
    summary.to_csv(summary_path, index=False)
    overall.to_csv(overall_path, index=False)

    print("\nBy original gender:")
    print(summary.to_string(index=False))
    print("\nOverall:")
    print(overall.to_string(index=False))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {overall_path}")
    print(
        "\nInterpretation: this measures model sensitivity to changing "
        "CODE_GENDER while holding all other input columns fixed. It is "
        "not causal evidence, a complete fairness assessment, or a legal "
        "compliance determination. The counterfactual may be unrealistic."
    )


if __name__ == "__main__":
    main()
