import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import threshold_stability_audit as audit
from src.evaluation.model_benchmark import choose_f2_threshold, split_indices


class DeterministicProbabilityModel:
    def predict_proba(self, features):
        probabilities = np.where(features["signal"].to_numpy() > 0.5, 0.77, 0.23)
        return np.column_stack([1.0 - probabilities, probabilities])


def test_threshold_stability_run_audit_executes_and_checks_fingerprint(tmp_path, monkeypatch):
    row_count = 200
    target = np.tile(np.array([0, 1], dtype=np.int64), row_count // 2)
    signal = np.where(target == 1, 0.8, 0.2)
    data = pd.DataFrame({
        "SK_ID_CURR": np.arange(100_000, 100_000 + row_count, dtype=np.int64),
        "TARGET": target,
        "signal": signal,
    })

    data_path = tmp_path / "application_train_enriched.csv"
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "benchmark_metadata.json"
    report_dir = tmp_path / "reports"
    data.to_csv(data_path, index=False)
    model_path.write_bytes(b"mock-model-artifact")

    development_indices, validation_indices, test_indices = split_indices(
        data["TARGET"], seed=42
    )
    model = DeterministicProbabilityModel()
    validation_features = data[["signal"]].iloc[validation_indices]
    validation_probabilities = model.predict_proba(validation_features)[:, 1]
    selected_threshold, _ = choose_f2_threshold(
        target[validation_indices], validation_probabilities
    )
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(
            data[["SK_ID_CURR", "TARGET"]], index=False
        ).to_numpy().tobytes()
    ).hexdigest()

    metadata_path.write_text(
        json.dumps({
            "split_seed": 42,
            "development_rows": len(development_indices),
            "validation_rows": len(validation_indices),
            "final_test_rows": len(test_indices),
            "dataset_fingerprint_sha256": fingerprint,
            "selected_threshold": selected_threshold,
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(audit.joblib, "load", lambda _: model)
    monkeypatch.setattr(audit, "REPORT_DIR", report_dir)

    summary_frame, bootstrap, details = audit.run_audit(
        data_path,
        model_path,
        metadata_path,
        n_bootstrap=100,
        seed=11,
    )

    assert len(bootstrap) == 100
    assert summary_frame.loc[0, "selected_threshold_original_validation"] == pytest.approx(
        selected_threshold
    )
    assert details["bootstrap_replicates"] == 100
    assert (report_dir / "validation_threshold_stability_summary.csv").is_file()
    assert (report_dir / "validation_threshold_stability_bootstrap.csv").is_file()
    assert (report_dir / "validation_threshold_stability_metadata.json").is_file()
