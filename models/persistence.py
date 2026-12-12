"""
Zephyr – Model persistence
Save/load trained models with joblib into artifacts/models.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

import joblib

from config import MODEL_ARTIFACTS_DIR

logger = logging.getLogger(__name__)
_ARTIFACT_VERSION = 1


def _model_path(name: str, ticker: str) -> Path:
    return MODEL_ARTIFACTS_DIR / f"{ticker}_{name}.joblib"


def _read_artifact(path: Path) -> dict:
    artifact = joblib.load(path)
    if (
        not isinstance(artifact, dict)
        or artifact.get("artifact_version") != _ARTIFACT_VERSION
        or "model" not in artifact
        or "metadata" not in artifact
    ):
        raise ValueError(f"Incompatible model artifact: {path.name}")
    return artifact


def save_model(
    model: Any,
    name: str,
    ticker: str,
    metadata: Optional[dict] = None,
) -> Path:
    """Persist a fitted model to disk. Returns the artifact path."""
    path = _model_path(name, ticker)
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "artifact_version": _ARTIFACT_VERSION,
        "metadata": metadata,
        "model": model,
    }
    temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        joblib.dump(artifact, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_model(
    name: str,
    ticker: str,
    expected_metadata: Optional[dict] = None,
) -> Any:
    """Load a persisted model from disk."""
    artifact = _read_artifact(_model_path(name, ticker))
    if expected_metadata is not None and artifact["metadata"] != expected_metadata:
        raise ValueError(f"Model artifact metadata does not match: {ticker}_{name}")
    return artifact["model"]


def model_exists(
    name: str,
    ticker: str,
    expected_metadata: Optional[dict] = None,
) -> bool:
    """Check whether a persisted model exists and matches the expected metadata."""
    path = _model_path(name, ticker)
    if not path.is_file():
        return False
    if expected_metadata is None:
        return True
    try:
        return _read_artifact(path)["metadata"] == expected_metadata
    except Exception as error:
        logger.warning("Ignoring incompatible model artifact %s: %s", path, error)
        return False
