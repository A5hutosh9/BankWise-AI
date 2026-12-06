"""Transparent loan affordability calculations for the BankWise demo."""
from __future__ import annotations

import math
from typing import Any


def calculate_loan_affordability(
    monthly_income: float,
    existing_monthly_debt: float,
    requested_loan_amount: float,
    annual_interest_rate_percent: float,
    tenure_months: int,
    max_dti_ratio: float = 0.40,
) -> dict[str, Any]:
    """Calculate indicative EMI, DTI and disposable income.

    This is a scenario calculator using user-provided assumptions, not a lender
    affordability rule or guarantee of repayment.
    """
    values = {
        "monthly_income": monthly_income,
        "existing_monthly_debt": existing_monthly_debt,
        "requested_loan_amount": requested_loan_amount,
        "annual_interest_rate_percent": annual_interest_rate_percent,
        "max_dti_ratio": max_dti_ratio,
    }
    for name, value in values.items():
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number.")
    if monthly_income <= 0:
        raise ValueError("monthly_income must be greater than zero.")
    if existing_monthly_debt < 0 or requested_loan_amount < 0:
        raise ValueError("Debt and requested loan amount cannot be negative.")
    if not 0 <= annual_interest_rate_percent <= 100:
        raise ValueError("annual_interest_rate_percent must be between 0 and 100.")
    if not isinstance(tenure_months, int) or not 1 <= tenure_months <= 600:
        raise ValueError("tenure_months must be an integer from 1 to 600.")
    if not 0 < max_dti_ratio <= 1:
        raise ValueError("max_dti_ratio must be greater than 0 and at most 1.")

    monthly_rate = annual_interest_rate_percent / 100 / 12
    if requested_loan_amount == 0:
        emi = 0.0
    elif monthly_rate == 0:
        emi = requested_loan_amount / tenure_months
    else:
        factor = (1 + monthly_rate) ** tenure_months
        emi = requested_loan_amount * monthly_rate * factor / (factor - 1)

    total_repayment = emi * tenure_months
    total_interest = total_repayment - requested_loan_amount
    total_monthly_debt = existing_monthly_debt + emi
    dti_ratio = total_monthly_debt / monthly_income
    disposable_income = monthly_income - total_monthly_debt
    loan_to_annual_income = requested_loan_amount / (monthly_income * 12)

    return {
        "monthly_emi": float(emi),
        "total_repayment": float(total_repayment),
        "total_interest": float(total_interest),
        "total_monthly_debt": float(total_monthly_debt),
        "dti_ratio": float(dti_ratio),
        "dti_percent": float(dti_ratio * 100),
        "disposable_monthly_income": float(disposable_income),
        "loan_to_annual_income": float(loan_to_annual_income),
        "within_user_defined_dti_limit": bool(dti_ratio <= max_dti_ratio),
        "max_dti_ratio": float(max_dti_ratio),
        "assumptions": {
            "rate_type": "Fixed annual nominal rate converted to monthly rate",
            "fees_and_insurance_included": False,
            "income_stability_or_living_expenses_modelled": False,
        },
    }
