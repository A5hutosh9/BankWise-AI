import pandas as pd

from src.data.coverage_audit import audit_source_joins, compare_feature_frames


def test_feature_comparison_flags_large_missingness_shift():
    reference = pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4],
        "TARGET": [0, 1, 0, 1],
        "BURO_ACTIVE_CREDIT_MEAN": [10.0, 20.0, 30.0, 40.0],
    })
    current = pd.DataFrame({
        "SK_ID_CURR": [5, 6, 7, 8],
        "BURO_ACTIVE_CREDIT_MEAN": [10.0, None, None, None],
    })

    report, summary = compare_feature_frames(reference, current)

    assert report.loc[0, "missingness_severity"] == "CRITICAL"
    assert report.loc[0, "absolute_missing_rate_change_pp"] == 75.0
    assert "BURO_ACTIVE_CREDIT_MEAN" in summary["critical_missingness_features"]


def test_bureau_balance_source_join_reports_unmapped_parent_keys(tmp_path):
    reference_ids = pd.Series([1, 2, 3], dtype="int64")
    current_ids = pd.Series([4, 5], dtype="int64")

    pd.DataFrame({
        "SK_ID_BUREAU": [10, 11, 12],
        "SK_ID_CURR": [1, 2, 4],
    }).to_csv(tmp_path / "bureau.csv", index=False)
    pd.DataFrame({
        "SK_ID_BUREAU": [10, 10, 99, None, 12],
    }).to_csv(tmp_path / "bureau_balance.csv", index=False)

    result = audit_source_joins(tmp_path, reference_ids, current_ids)
    bureau_balance = result.loc[result["source_table"] == "bureau_balance.csv"].iloc[0]

    assert bureau_balance["status"] == "OK"
    assert bureau_balance["source_rows_without_parent_mapping"] == 1
    assert bureau_balance["source_rows_with_null_join_key"] == 1
    assert bureau_balance["reference_coverage_rate"] == 1 / 3
    assert bureau_balance["current_coverage_rate"] == 1 / 2
