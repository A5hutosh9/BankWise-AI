import pytest

from src.decision.affordability import calculate_loan_affordability
from src.decision.policy import create_human_review_recommendation


def test_zero_interest_emi_is_principal_over_tenure():
    result = calculate_loan_affordability(
        monthly_income=50000,
        existing_monthly_debt=5000,
        requested_loan_amount=120000,
        annual_interest_rate_percent=0,
        tenure_months=12,
    )
    assert result["monthly_emi"] == pytest.approx(10000)
    assert result["dti_percent"] == pytest.approx(30)


def test_positive_interest_emi_and_disposable_income():
    result = calculate_loan_affordability(
        monthly_income=60000,
        existing_monthly_debt=5000,
        requested_loan_amount=300000,
        annual_interest_rate_percent=12,
        tenure_months=36,
    )
    assert result["monthly_emi"] > 0
    assert result["total_repayment"] > 300000
    assert result["disposable_monthly_income"] < 55000


def test_affordability_rejects_invalid_income():
    with pytest.raises(ValueError):
        calculate_loan_affordability(0, 0, 10000, 10, 12)


def test_policy_never_automatically_approves_or_rejects():
    result = create_human_review_recommendation(0.02, 0.2, 30000)
    assert result["action"] == "REFER FOR HUMAN REVIEW"
    assert result["automatic_approval"] is False
    assert result["automatic_rejection"] is False


def test_high_risk_or_dti_triggers_high_priority():
    result = create_human_review_recommendation(0.20, 0.55, 10000)
    assert result["priority"] == "HIGH"
    assert len(result["reasons"]) >= 2
