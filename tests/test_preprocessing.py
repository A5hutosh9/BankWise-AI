import pandas as pd

from src.data.preprocessing import add_days_employed_anomaly_flag


def test_days_employed_sentinel_is_flagged_and_masked():
    source = pd.DataFrame({"DAYS_EMPLOYED": [-1000, 365243, None]})
    result = add_days_employed_anomaly_flag(source)

    assert result.loc[0, "DAYS_EMPLOYED_ANOMALY"] == 0
    assert result.loc[1, "DAYS_EMPLOYED_ANOMALY"] == 1
    assert pd.isna(result.loc[1, "DAYS_EMPLOYED"])
    assert pd.isna(result.loc[2, "DAYS_EMPLOYED"])
    assert source.loc[1, "DAYS_EMPLOYED"] == 365243


def test_preprocessing_is_safe_when_column_is_absent():
    source = pd.DataFrame({"AMT_INCOME_TOTAL": [100000.0]})
    result = add_days_employed_anomaly_flag(source)
    assert list(result.columns) == ["AMT_INCOME_TOTAL"]
