"""Resolve and prepare the active BankWise inference artifact.

The advanced benchmark is preferred when its local artifact exists. The earlier
calibrated baseline remains an explicitly labelled fallback.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ModelArtifact:
    """Description of a locally available model artifact."""

    path: Path
    label: str
    source: str
    metadata_path: Path | None = None


def resolve_active_model(root: str | Path) -> ModelArtifact | None:
    """Prefer the final benchmark artifact, then the legacy calibrated model."""
    project_root = Path(root)
    benchmark_metadata_path = project_root / "reports" / "final_benchmark_metadata.json"
    selected_model_label = "Advanced benchmark"
    if benchmark_metadata_path.is_file():
        try:
            metadata = json.loads(benchmark_metadata_path.read_text(encoding="utf-8"))
            selected_name = metadata.get("selected_model")
            if isinstance(selected_name, str) and selected_name.strip():
                selected_model_label = (
                    "Advanced benchmark · "
                    + selected_name.replace("_", " ").title()
                )
        except (OSError, json.JSONDecodeError):
            # Model loading remains possible; metadata validation reports the issue
            # when the application needs its feature schema.
            pass

    candidates = (
        ModelArtifact(
            path=project_root / "models" / "final_benchmark_calibrated.joblib",
            label=selected_model_label,
            source="final_benchmark",
            metadata_path=benchmark_metadata_path,
        ),
        ModelArtifact(
            path=project_root / "models" / "enriched_logistic_calibrated.joblib",
            label="Earlier enriched baseline · calibrated Logistic Regression",
            source="legacy_baseline",
            metadata_path=None,
        ),
    )
    return next((item for item in candidates if item.path.is_file()), None)


def read_model_metadata(artifact: ModelArtifact | None) -> dict[str, Any]:
    """Read optional metadata for an artifact; absent metadata is allowed."""
    if artifact is None or artifact.metadata_path is None:
        return {}
    if not artifact.metadata_path.is_file():
        return {}
    try:
        payload = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read model metadata: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("Model metadata must contain a JSON object.")
    return payload


def align_features(frame: pd.DataFrame, artifact: ModelArtifact | None) -> pd.DataFrame:
    """Return model inputs in the exact metadata feature order when available."""
    if artifact is None:
        raise FileNotFoundError("No local BankWise model artifact is available.")
    metadata = read_model_metadata(artifact)
    feature_columns = metadata.get("feature_columns")
    if not feature_columns:
        return frame.copy()
    if not isinstance(feature_columns, list) or not all(
        isinstance(column, str) for column in feature_columns
    ):
        raise ValueError("Model metadata feature_columns must be a list of strings.")
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(
            "Applicant data is missing model features: " + ", ".join(missing[:10])
        )
    return frame.loc[:, feature_columns].copy()
