from pathlib import Path

import pandas as pd
import pytest

from src.inference.model_registry import (
    ModelArtifact,
    align_features,
    resolve_active_model,
)


def test_advanced_benchmark_is_preferred_over_legacy(tmp_path: Path):
    models = tmp_path / "models"
    reports = tmp_path / "reports"
    models.mkdir()
    reports.mkdir()
    (models / "final_benchmark_calibrated.joblib").write_bytes(b"model")
    (models / "enriched_logistic_calibrated.joblib").write_bytes(b"legacy")

    artifact = resolve_active_model(tmp_path)

    assert artifact is not None
    assert artifact.source == "final_benchmark"
    assert artifact.path.name == "final_benchmark_calibrated.joblib"


def test_legacy_model_is_used_only_when_benchmark_is_missing(tmp_path: Path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "enriched_logistic_calibrated.joblib").write_bytes(b"legacy")

    artifact = resolve_active_model(tmp_path)

    assert artifact is not None
    assert artifact.source == "legacy_baseline"


def test_no_artifact_returns_none(tmp_path: Path):
    assert resolve_active_model(tmp_path) is None


def test_align_features_uses_metadata_order(tmp_path: Path):
    reports = tmp_path / "reports"
    reports.mkdir()
    metadata_path = reports / "final_benchmark_metadata.json"
    metadata_path.write_text(
        '{"feature_columns": ["second", "first"]}', encoding="utf-8"
    )
    artifact = ModelArtifact(
        path=tmp_path / "models" / "model.joblib",
        label="test",
        source="test",
        metadata_path=metadata_path,
    )
    frame = pd.DataFrame({"first": [1], "second": [2], "extra": [3]})

    aligned = align_features(frame, artifact)

    assert aligned.columns.tolist() == ["second", "first"]
    assert aligned.iloc[0].tolist() == [2, 1]


def test_align_features_reports_missing_metadata_columns(tmp_path: Path):
    reports = tmp_path / "reports"
    reports.mkdir()
    metadata_path = reports / "final_benchmark_metadata.json"
    metadata_path.write_text('{"feature_columns": ["missing"]}', encoding="utf-8")
    artifact = ModelArtifact(
        path=tmp_path / "models" / "model.joblib",
        label="test",
        source="test",
        metadata_path=metadata_path,
    )

    with pytest.raises(ValueError, match="missing model features"):
        align_features(pd.DataFrame({"available": [1]}), artifact)
