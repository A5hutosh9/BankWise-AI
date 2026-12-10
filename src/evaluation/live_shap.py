
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import train_test_split


# ============================================================
# BANKWISE-AI: LIVE APPLICANT SHAP EXPLANATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_DATA_FILE = (
    ROOT / "data" / "processed"
    / "application_train_enriched.csv"
)

RANDOM_STATE = 42
BACKGROUND_SIZE = 50


# ============================================================
# LOAD A REPRODUCIBLE TRAINING BACKGROUND SAMPLE
# Uses a reproducible sample from the advanced benchmark development partition only.
# ============================================================

@lru_cache(maxsize=2)
def load_background_sample(
    file_path,
    feature_columns,
    split_seed=RANDOM_STATE,
):

    path = Path(file_path)

    print("Preparing SHAP background sample...")

    targets = pd.read_csv(
        path,
        usecols=["TARGET"],
    )["TARGET"]

    indices = np.arange(len(targets))

    # Match the advanced benchmark's 70/15/15 seed-42 split.
    # SHAP background rows are sampled from development only, never from
    # validation or the final-test partition.
    development_validation_indices, _ = train_test_split(
        indices,
        test_size=0.15,
        random_state=split_seed,
        stratify=targets,
    )
    development_indices, _ = train_test_split(
        development_validation_indices,
        test_size=(0.15 / 0.85),
        random_state=split_seed,
        stratify=targets.iloc[development_validation_indices],
    )

    rng = np.random.default_rng(split_seed)

    selected_positions = rng.choice(
        development_indices,
        size=min(BACKGROUND_SIZE, len(development_indices)),
        replace=False,
    )

    selected_positions = sorted(
        int(position)
        for position in selected_positions
    )

    selected_set = set(selected_positions)

    # Keep the CSV header and only the selected data rows.
    def skip_line(line_number):

        if line_number == 0:
            return False

        data_position = line_number - 1

        return data_position not in selected_set

    background = pd.read_csv(
        path,
        usecols=list(feature_columns),
        skiprows=skip_line,
        low_memory=False,
    )

    background = background.reindex(
        columns=list(feature_columns)
    )

    if len(background) != len(selected_positions):
        raise ValueError(
            "Could not load the expected SHAP background rows."
        )

    print(
        f"SHAP background loaded: {len(background)} records"
    )

    return background


# ============================================================
# EXTRACT ENSEMBLE MEMBERS
# ============================================================

def get_ensemble_estimators(calibrated_model):

    members = getattr(
        calibrated_model,
        "calibrated_classifiers_",
        None,
    )

    if not members:
        raise ValueError(
            "Calibrated ensemble members not found."
        )

    estimators = []

    for member in members:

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
            raise ValueError(
                "Could not extract an ensemble estimator."
            )

        if not hasattr(estimator, "named_steps"):
            raise ValueError(
                "Unexpected model pipeline structure."
            )

        estimators.append(estimator)

    return estimators


# ============================================================
# DENSE MATRIX CONVERSION
# ============================================================

def to_dense(matrix):

    from scipy import sparse

    if sparse.issparse(matrix):
        return matrix.toarray()

    return np.asarray(matrix)


def build_member_explainer(classifier, background_transformed):
    """Build a SHAP explainer and return its output scale and optional masker.

    TreeExplainer receives an explicit background dataset and does not need a
    separate masker. Keeping the masker optional avoids a tree-model-only
    UnboundLocalError during cleanup.
    """
    masker = None
    if hasattr(classifier, "coef_"):
        masker = shap.maskers.Independent(background_transformed)
        explainer = shap.LinearExplainer(classifier, masker)
        output_scale = "raw decision score"
    elif hasattr(classifier, "feature_importances_"):
        explainer = shap.TreeExplainer(
            classifier,
            data=background_transformed,
            model_output="probability",
        )
        output_scale = "pre-calibration positive-class probability"
    else:
        raise TypeError(
            f"SHAP support is not configured for {type(classifier).__name__}."
        )
    return explainer, masker, output_scale


# ============================================================
# EXPLAIN ONE APPLICANT
# ============================================================

def explain_applicant(
    calibrated_model,
    applicant,
    split_seed=RANDOM_STATE,
):

    if len(applicant) != 1:
        raise ValueError(
            "Exactly one applicant must be supplied."
        )

    feature_columns = tuple(
        applicant.columns.tolist()
    )

    background = load_background_sample(
        str(TRAIN_DATA_FILE),
        feature_columns,
        int(split_seed),
    )

    estimators = get_ensemble_estimators(
        calibrated_model
    )

    print(
        f"Explaining applicant using "
        f"{len(estimators)} ensemble members..."
    )

    contribution_totals = {}
    base_values = []
    decision_scores = []

    for member_number, estimator in enumerate(
        estimators,
        start=1,
    ):

        preprocessor = estimator.named_steps[
            "preprocessor"
        ]

        classifier = estimator.named_steps[
            "classifier"
        ]

        feature_names = list(
            preprocessor.get_feature_names_out()
        )

        background_transformed = to_dense(
            preprocessor.transform(background)
        )

        applicant_transformed = to_dense(
            preprocessor.transform(applicant)
        )

        # Linear SHAP is additive in raw decision-score space. TreeSHAP is
        # additive in the underlying tree's pre-calibration probability space.
        explainer, masker, output_scale = build_member_explainer(
            classifier, background_transformed
        )

        values = explainer.shap_values(applicant_transformed)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[0, :, -1]
        elif values.ndim == 2:
            values = values[0]
        if len(values) != len(feature_names):
            raise ValueError(
                "SHAP values do not match transformed feature names."
            )

        expected_values = np.asarray(explainer.expected_value).reshape(-1)
        base_value = float(expected_values[-1])
        base_values.append(base_value)

        if output_scale == "raw decision score":
            model_output = float(
                classifier.decision_function(applicant_transformed)[0]
            )
        else:
            model_output = float(
                classifier.predict_proba(applicant_transformed)[0, 1]
            )
        decision_scores.append(model_output)

        # Accumulate signed SHAP values.
        for feature, contribution in zip(
            feature_names,
            values,
        ):

            contribution_totals[feature] = (
                contribution_totals.get(feature, 0.0)
                + float(contribution)
            )

        print(
            f"Completed ensemble member "
            f"{member_number}/{len(estimators)}"
        )

        del (
            explainer,
            masker,
            background_transformed,
            applicant_transformed,
            values,
        )

    # Average SHAP contributions over all ensemble members.
    member_count = len(estimators)

    result = pd.DataFrame([
        {
            "feature": feature,
            "mean_shap_contribution": total / member_count,
        }
        for feature, total in contribution_totals.items()
    ])

    result["absolute_contribution"] = (
        result["mean_shap_contribution"].abs()
    )

    result["direction"] = np.where(
        result["mean_shap_contribution"] > 0,
        "Pushes score higher",
        "Pushes score lower",
    )

    result = result.sort_values(
        "absolute_contribution",
        ascending=False,
    ).reset_index(drop=True)

    average_base_value = float(
        np.mean(base_values)
    )

    average_decision_score = float(
        np.mean(decision_scores)
    )

    additive_score = (
        average_base_value
        + result["mean_shap_contribution"].sum()
    )

    return {
        "features": result,
        "base_value": average_base_value,
        "mean_decision_score": average_decision_score,
        "additive_score": float(additive_score),
        "ensemble_members": member_count,
        "output_scale": output_scale,
    }
