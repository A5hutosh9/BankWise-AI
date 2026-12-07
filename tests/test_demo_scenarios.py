from src.demo.scenarios import (
    DEMO_PROFILES,
    financial_pressure_indicator,
    run_demo_scenario,
)


def test_demo_profiles_are_fictional_scenario_inputs():
    assert len(DEMO_PROFILES) >= 3
    assert all(profile["monthly_income"] > 0 for profile in DEMO_PROFILES.values())


def test_stress_scenario_increases_dti_for_positive_loan():
    result = run_demo_scenario(
        monthly_income=85000,
        existing_monthly_debt=7000,
        requested_loan_amount=350000,
        annual_interest_rate_percent=11,
        tenure_months=48,
    )

    assert result["demo_only"] is True
    assert result["trained_model_used"] is False
    assert result["prediction_probability"] is None
    assert result["stress"]["dti_percent"] > result["base"]["dti_percent"]
    assert result["dti_change_percentage_points"] > 0


def test_pressure_indicator_is_not_a_probability():
    result = financial_pressure_indicator(
        {
            "dti_ratio": 0.50,
            "disposable_monthly_income": -1000,
            "total_monthly_debt": 51000,
        }
    )

    assert result["band"] == "HIGHER PRESSURE"
    assert "dti_ratio" in result
    assert "probability" not in result



def test_pressure_band_respects_selected_dti_reference():
    result = financial_pressure_indicator(
        {
            "dti_ratio": 0.50,
            "disposable_monthly_income": 25000,
            "total_monthly_debt": 25000,
        },
        max_dti_ratio=0.60,
    )

    assert result["band"] == "MODERATE PRESSURE"
    assert "75% of the selected 60% DTI reference" in result["reasons"][0]
