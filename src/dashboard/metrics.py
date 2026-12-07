"""Pure helpers for dashboard metric presentation."""
from __future__ import annotations

from typing import Mapping


def _count(metrics: Mapping[str, object], key: str) -> int:
    value = metrics.get(key, 0)
    count = int(round(float(value or 0)))
    if count < 0:
        raise ValueError(f"{key} cannot be negative.")
    return count


def confusion_matrix_values(metrics: Mapping[str, object]) -> list[list[int]]:
    """Return counts in [actual negative, actual positive] row order."""
    true_negative = _count(metrics, "true_negative")
    false_positive = _count(metrics, "false_positive")
    false_negative = _count(metrics, "false_negative")
    true_positive = _count(metrics, "true_positive")
    return [[true_negative, false_positive], [false_negative, true_positive]]


def operating_point_counts(metrics: Mapping[str, object]) -> dict[str, int]:
    """Return transparent case counts derived from a confusion matrix."""
    matrix = confusion_matrix_values(metrics)
    true_negative, false_positive = matrix[0]
    false_negative, true_positive = matrix[1]
    return {
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "flagged_cases": true_positive + false_positive,
        "unflagged_cases": true_negative + false_negative,
        "actual_positive_cases": true_positive + false_negative,
        "actual_negative_cases": true_negative + false_positive,
    }
