import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import model_reliability_audit as reliability_audit
from src.evaluation.model_reliability_audit import (
    bootstrap_overall_intervals,
    bootstrap_subgroup_disparity_intervals,
    calculate_overall_metrics,
    load_holdout_frames,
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

def test_holdout_loader_rejects_stale_threshold_metadata(tmp_path, monkeypatch):
    data = pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4],
        "TARGET": [0, 0, 1, 1],
        "CODE_GENDER": ["F", "M", "F", "M"],
        "NAME_EDUCATION_TYPE": ["A", "A", "B", "B"],
    })
    predictions = pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4],
        "actual_target": [0, 0, 1, 1],
        "predicted_probability": [0.1, 0.4, 0.6, 0.9],
        "risk_flag_at_validation_selected_threshold": [0, 0, 1, 1],
    })
    data_path = tmp_path / "application_train_enriched.csv"
    predictions_path = tmp_path / "final_benchmark_test_predictions.csv"
    metadata_path = tmp_path / "final_benchmark_metadata.json"
    data.to_csv(data_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    metadata_path.write_text(
        json.dumps({"selected_threshold": 0.5, "final_test_rows": 4}),
        encoding="utf-8",
    )
    monkeypatch.setattr(reliability_audit, "METADATA_FILE", metadata_path)

    joined, metadata = load_holdout_frames(predictions_path, data_path)
    assert len(joined) == 4
    assert metadata["selected_threshold"] == pytest.approx(0.5)

    predictions.loc[0, "risk_flag_at_validation_selected_threshold"] = 1
    predictions.to_csv(predictions_path, index=False)
    with pytest.raises(ValueError, match="do not match the selected threshold"):
        load_holdout_frames(predictions_path, data_path)
\n