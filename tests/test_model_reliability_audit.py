import numpy as np
import pandas as pd
import pytest

from src.evaluation.model_reliability_audit import (
    bootstrap_overall_intervals,
    bootstrap_subgroup_disparity_intervals,
    calculate_overall_metrics,
)
from src.evaluation.threshold_stability_audit import (
    _fixed_threshold_metrics,
    _stratified_sample,
)


def test_overall_metrics_validate_and_score_saved_flags():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    flags = np.array([0, 0, 1, 1])

    metrics = calculate_overall_metrics(y, probabilities, flags)

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["f2_at_validation_threshold"] == pytest.approx(1.0)
    assert metrics["risk_flag_rate"] == pytest.approx(0.5)


def test_overall_bootstrap_returns_confidence_intervals():
    y = np.array([0] * 40 + [1] * 10)
    probabilities = np.concatenate([np.linspace(0.01, 0.3, 40), np.linspace(0.4, 0.9, 10)])
    flags = (probabilities >= 0.35).astype(int)

    result = bootstrap_overall_intervals(
        y, probabilities, flags, n_bootstrap=100, seed=7
    )

    assert {"metric", "point_estimate", "ci_lower_95", "ci_upper_95"} <= set(result.columns)
    assert (result["ci_lower_95"] <= result["ci_upper_95"]).all()


def test_subgroup_bootstrap_handles_two_groups():
    frame = pd.DataFrame({
        "actual_target": [0] * 20 + [1] * 10 + [0] * 20 + [1] * 10,
        "predicted_probability": (
            [0.1] * 20 + [0.6] * 10 + [0.2] * 20 + [0.7] * 10
        ),
        "risk_flag": [0] * 20 + [1] * 10 + [0] * 20 + [1] * 10,
        "CODE_GENDER": ["F"] * 30 + ["M"] * 30,
    })

    result = bootstrap_subgroup_disparity_intervals(
        frame, n_bootstrap=100, seed=9, min_group_size=20
    )
    valid = result.loc[result["status"] == "OK"]

    assert len(valid) == 4
    assert (valid["ci_lower_95"] <= valid["ci_upper_95"]).all()


def test_validation_threshold_resampling_preserves_class_counts():
    y = np.array([0] * 80 + [1] * 20)
    sampled = _stratified_sample(y, np.random.default_rng(13))

    assert len(sampled) == len(y)
    assert int((y[sampled] == 0).sum()) == 80
    assert int((y[sampled] == 1).sum()) == 20
    metrics = _fixed_threshold_metrics(y, np.linspace(0.01, 0.99, len(y)), 0.5)
    assert set(metrics) == {"precision", "recall", "f2_score", "risk_flag_rate"}
