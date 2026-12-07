"""Synthetic portfolio demo scenarios independent of private datasets/models.

The output is an affordability pressure indicator, not a trained prediction,
probability of default, credit score, or lending decision.
"""
from __future__ import annotations

from typing import Any

from src.decision.affordability import calculate_loan_affordability


DEMO_PROFILES: dict[str, dict[str, Any]] = {
    "Balanced income": {
        "description": "Fictional profile with steady income and relatively low existing obligations.",
        "monthly_income": 85_000.0,
        "existing_monthly_debt": 7_000.0,
        "requested_loan_amount": 350_000.0,
        "annual_interest_rate_percent": 11.0,
        "tenure_months": 48,
    },
    "Moderate obligations": {
        "description": "Fictional profile with several existing monthly commitments.",
        "monthly_income": 65_000.0,
        "existing_monthly_debt": 10_000.0,
        "requested_loan_amount": 300_000.0,
        "annual_interest_rate_percent": 12.0,
        "tenure_months": 48,
    },
    "High debt burden": {
        "description": "Fictional profile where existing obligations already consume a substantial share of income.",
        "monthly_income": 70_000.0,
        "existing_monthly_debt": 18_000.0,
        "requested_loan_amount": 500_000.0,
        "annual_interest_rate_percent": 13.0,
        "tenure_months": 48,
    },
}


def financial_pressure_indicator(
    affordability: dict[str, Any], max_dti_ratio: float = 0.40
) -> dict[str, Any]:
    """Classify only the arithmetic affordability scenario using demo rules."""
    dti = float(affordability["dti_ratio"])
    income = float(affordability["disposable_monthly_income"]) + float(
        affordability["total_monthly_debt"]
    )
    disposable = float(affordability["disposable_monthly_income"])
    reasons: list[str] = []

    if not 0 < max_dti_ratio <= 1:
        raise ValueError("max_dti_ratio must be greater than 0 and at most 1.")

    moderate_dti_reference = 0.75 * max_dti_ratio
    if disposable <= 0 or dti >= max_dti_ratio:
        band = "HIGHER PRESSURE"
        reasons.append(
            f"Estimated monthly debt reaches or exceeds the selected {max_dti_ratio:.0%} DTI reference, or disposable income is not positive."
        )
    elif dti >= moderate_dti_reference or disposable < 0.25 * income:
        band = "MODERATE PRESSURE"
        reasons.append(
            f"The scenario uses at least {moderate_dti_reference:.0%} of monthly income for debt (75% of the selected {max_dti_ratio:.0%} DTI reference), or leaves less than 25% as disposable income."
        )
    else:
        band = "LOWER PRESSURE"
        reasons.append(
            f"The scenario remains below the illustrative {moderate_dti_reference:.0%} DTI watch level (75% of the selected {max_dti_ratio:.0%} DTI reference) and retains at least 25% of income as disposable income."
        )

    return {
        "band": band,
        "dti_ratio": dti,
        "disposable_monthly_income": disposable,
        "reasons": reasons,
        "is_heuristic": True,
    }


def run_demo_scenario(
    *,
    monthly_income: float,
    existing_monthly_debt: float,
    requested_loan_amount: float,
    annual_interest_rate_percent: float,
    tenure_months: int,
    max_dti_ratio: float = 0.40,
    stress_income_reduction: float = 0.10,
    stress_rate_increase_percentage_points: float = 2.0,
) -> dict[str, Any]:
    """Calculate baseline and stressed affordability for fictional inputs."""
    base = calculate_loan_affordability(
        monthly_income=monthly_income,
        existing_monthly_debt=existing_monthly_debt,
        requested_loan_amount=requested_loan_amount,
        annual_interest_rate_percent=annual_interest_rate_percent,
        tenure_months=tenure_months,
        max_dti_ratio=max_dti_ratio,
    )
    stressed = calculate_loan_affordability(
        monthly_income=monthly_income * (1.0 - stress_income_reduction),
        existing_monthly_debt=existing_monthly_debt,
        requested_loan_amount=requested_loan_amount,
        annual_interest_rate_percent=annual_interest_rate_percent
        + stress_rate_increase_percentage_points,
        tenure_months=tenure_months,
        max_dti_ratio=max_dti_ratio,
    )
    base_pressure = financial_pressure_indicator(base, max_dti_ratio)
    stressed_pressure = financial_pressure_indicator(stressed, max_dti_ratio)
    return {
        "base": base,
        "base_pressure": base_pressure,
        "stress": stressed,
        "stress_pressure": stressed_pressure,
        "stress_assumptions": {
            "monthly_income_reduction_percent": stress_income_reduction * 100.0,
            "annual_interest_rate_increase_percentage_points": stress_rate_increase_percentage_points,
        },
        "dti_change_percentage_points": stressed["dti_percent"] - base["dti_percent"],
        "demo_only": True,
        "trained_model_used": False,
        "prediction_probability": None,
    }
