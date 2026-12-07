from src.dashboard.metrics import confusion_matrix_values, operating_point_counts


def test_confusion_matrix_uses_actual_rows_and_predicted_columns():
    metrics = {
        "true_positive": 2632,
        "false_positive": 12757,
        "true_negative": 29646,
        "false_negative": 1092,
    }
    assert confusion_matrix_values(metrics) == [
        [29646, 12757],
        [1092, 2632],
    ]


def test_operating_point_counts_are_consistent():
    counts = operating_point_counts({
        "true_positive": 2632,
        "false_positive": 12757,
        "true_negative": 29646,
        "false_negative": 1092,
    })
    assert counts["flagged_cases"] == 15389
    assert counts["actual_positive_cases"] == 3724
    assert counts["unflagged_cases"] == 30738


def test_negative_confusion_count_is_rejected():
    try:
        confusion_matrix_values({"true_negative": -1})
    except ValueError as error:
        assert "cannot be negative" in str(error)
    else:
        raise AssertionError("Expected a negative count to raise ValueError")
