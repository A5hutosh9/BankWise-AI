import numpy as np

from src.evaluation.bootstrap_fairness_audit import (
    outcome_stratified_indices,
    subgroup_metric_values,
)


def test_outcome_stratified_bootstrap_preserves_class_counts():
    y = np.array([0] * 8 + [1] * 2)
    sampled = outcome_stratified_indices(
        y,
        np.random.default_rng(7),
    )

    assert len(sampled) == len(y)
    assert int((y[sampled] == 0).sum()) == 8
    assert int((y[sampled] == 1).sum()) == 2


def test_calibration_gap_can_be_calculated_without_threshold():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.7, 0.8])

    metrics = subgroup_metric_values(
        y,
        probabilities,
        threshold=None,
    )

    assert np.isclose(metrics["calibration_gap"], -0.05)


def test_subgroup_metrics_return_expected_rates():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.8, 0.7, 0.9])

    metrics = subgroup_metric_values(
        y,
        probabilities,
        threshold=0.5,
    )

    assert np.isclose(metrics["risk_flag_rate"], 0.75)
    assert np.isclose(metrics["recall_tpr"], 1.0)
    assert np.isclose(metrics["false_positive_rate"], 0.5)


def test_holm_adjust_is_monotonic_and_preserves_original_order():
    from src.evaluation.bootstrap_fairness_audit import holm_adjust

    adjusted = holm_adjust(np.array([0.03, 0.001, 0.02, 0.50]))

    assert np.allclose(adjusted, np.array([0.04, 0.004, 0.04, 0.50]))


def test_holm_adjust_handles_nan_values():
    from src.evaluation.bootstrap_fairness_audit import holm_adjust

    adjusted = holm_adjust(np.array([0.01, np.nan, 0.04]))

    assert np.isclose(adjusted[0], 0.02)
    assert np.isnan(adjusted[1])
    assert np.isclose(adjusted[2], 0.04)
