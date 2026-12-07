import numpy as np
import pandas as pd
import pytest

from src.evaluation.feature_drift import calculate_feature_drift


def test_identical_numeric_and_categorical_distributions_have_near_zero_psi():
    reference = pd.DataFrame({
        "income": [10, 20, 30, 40, 50, np.nan],
        "segment": ["A", "B", "A", "B", None, "A"],
        "SK_ID_CURR": [1, 2, 3, 4, 5, 6],
        "TARGET": [0, 1, 0, 0, 1, 0],
    })
    current = reference.copy()

    report = calculate_feature_drift(reference, current)

    assert set(report["feature"]) == {"income", "segment"}
    assert report["psi"].max() < 1e-10


def test_shifted_numeric_distribution_is_detected():
    reference = pd.DataFrame({"income": np.arange(100, dtype=float)})
    current = pd.DataFrame({"income": np.arange(100, dtype=float) + 250.0})

    report = calculate_feature_drift(reference, current, n_bins=10)

    assert report.loc[0, "psi"] > 0.25
    assert report.loc[0, "monitoring_band"] == "HIGH"


def test_value_psi_and_missingness_psi_are_separated():
    reference = pd.DataFrame({"income": [10.0, 20.0, 30.0, 40.0] * 25})
    current = pd.DataFrame({"income": [10.0, 20.0, 30.0, 40.0] * 10 + [np.nan] * 60})

    report = calculate_feature_drift(reference, current, n_bins=4)

    assert report.loc[0, "psi_missingness"] > 0.5
    assert report.loc[0, "psi_value_distribution"] < 1e-10
    assert report.loc[0, "psi"] > 0.5


def test_unseen_categories_and_missingness_are_detected():
    reference = pd.DataFrame({"employment": ["A"] * 80 + ["B"] * 20})
    current = pd.DataFrame({"employment": ["C"] * 75 + [None] * 25})

    report = calculate_feature_drift(reference, current)

    assert report.loc[0, "psi"] > 0.1
    assert report.loc[0, "current_missing_rate"] == 0.25


def test_invalid_empty_frames_are_rejected():
    with pytest.raises(ValueError, match="must both contain rows"):
        calculate_feature_drift(pd.DataFrame(), pd.DataFrame({"x": [1]}))
