import numpy as np
import pandas as pd
import pytest

from src.evaluation.model_benchmark import (
    choose_f2_threshold,
    classification_report,
    split_indices,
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
