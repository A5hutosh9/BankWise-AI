import numpy as np
import pandas as pd
import pytest

from src.evaluation.model_benchmark import (
    choose_f2_threshold,
    build_candidates,
    calibration_bins,
    classification_report,
    split_indices,
    top_k_ranking_metrics,
)


def test_split_indices_are_disjoint_and_stratified():
    y = pd.Series([0] * 900 + [1] * 100)
    dev, validation, test = split_indices(y, seed=42)
    assert len(dev) + len(validation) + len(test) == len(y)
    assert not (set(dev) & set(validation))
    assert not (set(dev) & set(test))
    assert not (set(validation) & set(test))
    assert len(test) == 150
    assert 0.09 < y.iloc[test].mean() < 0.11


def test_f2_threshold_is_a_validation_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.01, 0.10, 0.20, 0.30, 0.70, 0.90])
    threshold, curve = choose_f2_threshold(y, probabilities)
    assert 0 <= threshold <= 1
    assert {"threshold", "precision", "recall", "f2_score"} <= set(curve.columns)


def test_classification_report_contains_ranking_and_threshold_metrics():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.7, 0.8])
    result = classification_report(y, probabilities, 0.5)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["average_precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["rows"] == 4

def test_expanded_benchmark_contains_linear_and_tree_candidates():
    features = pd.DataFrame({
        "income": [10.0, 20.0, np.nan, 40.0],
        "segment": ["A", "B", "A", None],
    })
    candidates = build_candidates(features, seed=20261207)
    assert set(candidates) == {
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
        "lightgbm",
    }
    assert all(
        candidate.named_steps["classifier"].get_params()["random_state"] == 20261207
        for candidate in candidates.values()
    )


def test_lightgbm_candidate_fits_sparse_one_hot_pipeline():
    rng = np.random.default_rng(17)
    rows = 240
    features = pd.DataFrame({
        "income": rng.normal(50000, 12000, size=rows),
        "region": np.where(np.arange(rows) % 3 == 0, "A", "B"),
    })
    labels = ((features["income"] > 51000) | (features["region"] == "A")).astype(int)

    model = build_candidates(features, seed=19)["lightgbm"]
    model.set_params(classifier__n_estimators=12, classifier__min_child_samples=10)
    model.fit(features, labels)

    probabilities = model.predict_proba(features.iloc[:8])[:, 1]
    assert probabilities.shape == (8,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_calibration_bins_are_equal_frequency_and_have_intervals():
    labels = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    probabilities = np.array([0.05, 0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9])
    report = calibration_bins(labels, probabilities, n_bins=4)

    assert report["sample_count"].tolist() == [2, 2, 2, 2]
    assert (report["observed_rate_lower_95"] <= report["observed_event_rate"]).all()
    assert (report["observed_rate_upper_95"] >= report["observed_event_rate"]).all()
    assert report["absolute_gap"].ge(0).all()


def test_top_k_metrics_capture_ranked_positive_cases():
    labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    probabilities = np.array([0.99, 0.95, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    metrics = top_k_ranking_metrics(labels, probabilities)

    assert metrics["precision_at_top_20_pct"] == 1.0
    assert metrics["recall_capture_at_top_20_pct"] == 1.0
    assert metrics["lift_at_top_20_pct"] == 5.0
    assert metrics["recall_capture_at_top_5_pct"] == 0.5


def test_calibration_bins_reject_invalid_probabilities():
    with pytest.raises(ValueError, match="between 0 and 1"):
        calibration_bins(np.array([0, 1]), np.array([-0.1, 1.1]))

