
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# BANKWISE-AI: LOGISTIC REGRESSION EXPLAINABILITY
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    "application_only_logistic",
    "enriched_logistic",
]


# ============================================================
# EXTRACT COEFFICIENTS
# ============================================================

def extract_coefficients(model_name):

    model_path = MODEL_DIR / f"{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    print("\n" + "=" * 65)
    print(f"ANALYSING: {model_name}")
    print("=" * 65)

    model = joblib.load(model_path)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]

    if len(feature_names) != len(coefficients):
        raise ValueError(
            "Feature names and coefficient counts do not match."
        )

    results = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
    })

    results["absolute_coefficient"] = (
        results["coefficient"].abs()
    )

    results["odds_ratio"] = np.exp(
        np.clip(results["coefficient"], -20, 20)
    )

    results["influence"] = np.where(
        results["coefficient"] > 0,
        "Higher predicted payment-difficulty risk",
        "Lower predicted payment-difficulty risk"
    )

    results["model"] = model_name

    results = results.sort_values(
        by="absolute_coefficient",
        ascending=False
    )

    output_path = (
        REPORT_DIR / f"{model_name}_coefficients.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print(f"Total model features: {len(results)}")
    print(f"Saved full coefficient report: {output_path}")

    # Show the strongest positive coefficients.
    positive = results.nlargest(
        15, "coefficient"
    )

    print("\nTop 15 features associated with higher predicted risk:")
    print(
        positive[
            ["feature", "coefficient", "odds_ratio"]
        ].to_string(index=False)
    )

    # Show the strongest negative coefficients.
    negative = results.nsmallest(
        15, "coefficient"
    )

    print("\nTop 15 features associated with lower predicted risk:")
    print(
        negative[
            ["feature", "coefficient", "odds_ratio"]
        ].to_string(index=False)
    )

    return results


# ============================================================
# CREATE FEATURE IMPORTANCE CHART
# ============================================================

def create_chart(results, model_name):

    top_features = results.nlargest(
        20,
        "absolute_coefficient"
    ).sort_values("coefficient")

    plt.figure(figsize=(12, 9))

    plt.barh(
        top_features["feature"],
        top_features["coefficient"]
    )

    plt.axvline(
        x=0,
        linestyle="--",
        linewidth=1
    )

    plt.xlabel("Logistic Regression Coefficient")
    plt.ylabel("Feature")

    plt.title(
        f"Top 20 Model Coefficients\n{model_name}"
    )

    plt.tight_layout()

    chart_path = (
        REPORT_DIR / f"{model_name}_coefficient_chart.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Chart saved: {chart_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BANKWISE-AI")
    print("LOGISTIC REGRESSION EXPLAINABILITY")
    print("=" * 65)

    all_results = []

    for model_name in MODELS:

        results = extract_coefficients(model_name)

        create_chart(
            results,
            model_name
        )

        all_results.append(results)

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    combined_path = (
        REPORT_DIR / "all_model_coefficients.csv"
    )

    combined.to_csv(
        combined_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("EXPLAINABILITY ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"Combined report: {combined_path}")


if __name__ == "__main__":
    main()
