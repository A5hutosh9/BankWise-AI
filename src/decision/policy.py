"""Human-review-only policy layer for the BankWise educational prototype."""
from __future__ import annotations

import math
from typing import Any


def create_human_review_recommendation(
    payment_difficulty_probability: float | None,
    dti_ratio: float,
    disposable_monthly_income: float,
    max_dti_ratio: float = 0.40,
    elevated_risk_threshold: float = 0.15,
    standard_risk_threshold: float = 0.05,
) -> dict[str, Any]:
    """Return a review priority and reasons; never approve or reject an application."""
    if not math.isfinite(float(dti_ratio)) or not math.isfinite(float(disposable_monthly_income)):
        raise ValueError("DTI and disposable income must be finite numbers.")
    if not 0 < max_dti_ratio <= 1:
        raise ValueError("max_dti_ratio must be greater than 0 and at most 1.")
    if not 0 <= standard_risk_threshold < elevated_risk_threshold <= 1:
        raise ValueError("Risk thresholds must satisfy 0 <= standard < elevated <= 1.")
    if payment_difficulty_probability is not None:
        if not math.isfinite(float(payment_difficulty_probability)):
            raise ValueError("payment_difficulty_probability must be finite.")
        if not 0 <= payment_difficulty_probability <= 1:
            raise ValueError("payment_difficulty_probability must be between 0 and 1.")

    reasons: list[str] = []
    priority = "ROUTINE"
    if payment_difficulty_probability is None:
        reasons.append("No validated model probability was supplied.")
        priority = "HIGH"
    elif payment_difficulty_probability >= elevated_risk_threshold:
        reasons.append("The estimated payment-difficulty probability meets the configured elevated-review threshold.")
        priority = "HIGH"
    elif payment_difficulty_probability >= standard_risk_threshold:
        reasons.append("The estimated payment-difficulty probability meets the configured standard-review threshold.")
        priority = "STANDARD"

    if dti_ratio > max_dti_ratio:
        reasons.append("The user-defined debt-to-income limit is exceeded.")
        priority = "HIGH"
    if disposable_monthly_income <= 0:
        reasons.append("Estimated disposable monthly income is not positive.")
        priority = "HIGH"

    if not reasons:
        reasons.append("No configured escalation trigger was detected; independent human review is still required.")

    return {
        "action": "REFER FOR HUMAN REVIEW",
        "priority": priority,
        "reasons": reasons,
        "automatic_approval": False,
        "automatic_rejection": False,
        "policy_thresholds_are_illustrative": True,
        "warning": "This prototype does not make lending decisions. A qualified reviewer must independently assess the complete application.",
    }
