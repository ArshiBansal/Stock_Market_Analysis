"""
Zephyr – Experiment registry
Lightweight, append-only JSONL registry of experiment runs.

No database: each run is one JSON line in ``artifacts/experiments/experiments.jsonl``.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import os
import platform
import re
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List

import pandas as pd

from config import EXPERIMENTS_DIR, RANDOM_SEED, VERSION

EXPERIMENTS_FILE = EXPERIMENTS_DIR / "experiments.jsonl"
_SNAPSHOT_INDEX_COLUMN = "__snapshot_timestamp__"
logger = logging.getLogger(__name__)


def _default_run_metadata() -> Dict[str, Any]:
    """Return environment details that help explain how a run was produced."""
    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "yfinance",
        "ta",
        "xgboost",
        "lightgbm",
        "prophet",
        "tensorflow",
        "shap",
        "streamlit",
        "plotly",
        "joblib",
        "python-dotenv",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return {
        "random_seed": RANDOM_SEED,
        "project_version": VERSION,
        "code_revision": os.getenv("GITHUB_SHA"),
        "environment": {
            "python": platform.python_version(),
            **versions,
        },
    }


def runtime_metadata() -> Dict[str, Any]:
    """Return a fresh copy of the runtime metadata used for experiment records."""
    return _default_run_metadata()


def _ensure_file() -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


def _snapshot_path(reference: Dict[str, Any]) -> Path:
    if not isinstance(reference, dict):
        raise ValueError("data snapshot reference must be a dictionary")
    digest = reference.get("sha256")
    relative_path = PurePosixPath(str(reference.get("path", "")))
    if (
        not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or relative_path.parts != ("data_snapshots", f"{digest}.csv.gz")
    ):
        raise ValueError("invalid data snapshot reference")
    return EXPERIMENTS_DIR / "data_snapshots" / f"{digest}.csv.gz"


def _serialize_data_snapshot(df: pd.DataFrame) -> bytes:
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is not None:
        raise ValueError("data snapshots require a timezone-naive DatetimeIndex")
    if (
        df.columns.has_duplicates
        or any(not isinstance(column, str) for column in df.columns)
        or _SNAPSHOT_INDEX_COLUMN in df.columns
    ):
        raise ValueError("data snapshot columns must be unique strings")

    csv_bytes = df.to_csv(
        index=True,
        index_label=_SNAPSHOT_INDEX_COLUMN,
        date_format="%Y-%m-%dT%H:%M:%S.%f",
        float_format="%.17g",
        lineterminator="\n",
    ).encode("utf-8")
    return csv_bytes


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Return a stable SHA-256 fingerprint of the canonical uncompressed CSV."""
    return hashlib.sha256(_serialize_data_snapshot(df)).hexdigest()


def serialize_experiment_report(report: Dict[str, Any]) -> str:
    """Serialize a portable experiment report as readable JSON."""
    if not isinstance(report, dict):
        raise TypeError("experiment report must be a dictionary")
    return json.dumps(
        _json_safe(report),
        indent=2,
        sort_keys=True,
        default=str,
        allow_nan=False,
    ) + "\n"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item") and callable(value.item):
        try:
            scalar = value.item()
        except (TypeError, ValueError):
            scalar = value
        if scalar is not value:
            return _json_safe(scalar)
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def save_data_snapshot(df: pd.DataFrame) -> Dict[str, Any]:
    """Save a replayable, content-addressed CSV snapshot for an experiment."""
    csv_bytes = _serialize_data_snapshot(df)
    data_digest = hashlib.sha256(csv_bytes).hexdigest()
    compressed = gzip.compress(csv_bytes, mtime=0)
    digest = hashlib.sha256(compressed).hexdigest()
    relative_path = f"data_snapshots/{digest}.csv.gz"
    path = _snapshot_path({"path": relative_path, "sha256": digest})
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary_path.write_bytes(compressed)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)

    return {
        "path": relative_path,
        "sha256": digest,
        "data_sha256": data_digest,
        "format": "csv.gz",
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": [str(dtype) for dtype in df.dtypes],
        "index_name": df.index.name,
        "index_dtype": str(df.index.dtype),
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }


def load_data_snapshot(reference: Dict[str, Any]) -> pd.DataFrame:
    """Load a snapshot and verify its content hash before parsing."""
    path = _snapshot_path(reference)
    columns = reference.get("columns")
    dtypes = reference.get("dtypes")
    rows = reference.get("rows")
    if (
        not isinstance(columns, list)
        or not isinstance(dtypes, list)
        or len(columns) != len(dtypes)
        or isinstance(rows, bool)
        or not isinstance(rows, int)
        or rows < 0
    ):
        raise ValueError("invalid data snapshot schema metadata")

    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != reference["sha256"]:
        raise ValueError("data snapshot checksum does not match its registry reference")

    csv_bytes = gzip.decompress(compressed)
    data_digest = reference.get("data_sha256")
    if data_digest is not None and (
        not isinstance(data_digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", data_digest)
        or hashlib.sha256(csv_bytes).hexdigest() != data_digest
    ):
        raise ValueError("data snapshot dataset fingerprint does not match its registry reference")
    dtype_by_column = dict(zip(columns, dtypes))
    frame = pd.read_csv(
        io.BytesIO(csv_bytes),
        index_col=0,
        parse_dates=[0],
        dtype=dtype_by_column,
    )
    if list(frame.columns) != columns:
        raise ValueError("data snapshot columns do not match its registry reference")
    if [str(dtype) for dtype in frame.dtypes] != dtypes:
        raise ValueError("data snapshot dtypes do not match its registry reference")
    if len(frame) != rows:
        raise ValueError("data snapshot row count does not match its registry reference")
    frame.index = pd.DatetimeIndex(frame.index, name=reference["index_name"])
    if str(frame.index.dtype) != reference["index_dtype"]:
        raise ValueError("data snapshot index type does not match its registry reference")
    return frame


def log_experiment(record: Dict[str, Any]) -> str:
    """
    Append a single experiment record to the JSONL registry.

    Injects ``run_id`` (uuid4 hex) and ``timestamp`` (UTC ISO) if absent.
    Returns the run_id.
    """
    _ensure_file()

    run_id = record.get("run_id") or uuid.uuid4().hex
    timestamp = record.get("timestamp") or datetime.now(timezone.utc).isoformat()

    payload = {"run_id": run_id, "timestamp": timestamp}
    payload.update(record)
    payload["run_id"] = run_id
    payload["timestamp"] = timestamp

    supplied_metadata = payload.get("run_metadata") or {}
    if not isinstance(supplied_metadata, dict):
        raise TypeError("run_metadata must be a dictionary")
    run_metadata = _default_run_metadata()
    run_metadata.update(supplied_metadata)
    environment_metadata = supplied_metadata.get("environment", {})
    if not isinstance(environment_metadata, dict):
        raise TypeError("run_metadata.environment must be a dictionary")
    run_metadata["environment"] = {
        **run_metadata["environment"],
        **environment_metadata,
    }
    payload["run_metadata"] = run_metadata

    with EXPERIMENTS_FILE.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                _json_safe(payload),
                separators=(",", ":"),
                default=str,
                allow_nan=False,
            ) + "\n"
        )

    return run_id


def load_experiments() -> pd.DataFrame:
    """
    Load all experiment records into a DataFrame, newest first.
    Returns an empty DataFrame if no records exist.
    """
    if not EXPERIMENTS_FILE.exists():
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    with EXPERIMENTS_FILE.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", ascending=False).reset_index(drop=True)
    return df


def clear_experiments() -> int:
    """
    Remove experiment records and their referenced data snapshots.
    Returns the number of registry rows removed.
    """
    if not EXPERIMENTS_FILE.exists():
        return 0

    experiments = load_experiments()
    snapshot_paths = set()
    if "run_metadata" in experiments.columns:
        for metadata in experiments["run_metadata"]:
            if not isinstance(metadata, dict):
                continue
            data_metadata = metadata.get("data")
            if not isinstance(data_metadata, dict) or "snapshot" not in data_metadata:
                continue
            try:
                snapshot_paths.add(_snapshot_path(data_metadata["snapshot"]))
            except ValueError as error:
                logger.warning("Skipping invalid experiment snapshot reference: %s", error)

    count = sum(1 for line in EXPERIMENTS_FILE.read_text(encoding="utf-8").splitlines() if line.strip())
    EXPERIMENTS_FILE.write_text("", encoding="utf-8")
    for path in snapshot_paths:
        path.unlink(missing_ok=True)
    return count


def summarize_experiments(
    df: pd.DataFrame,
    filters: Dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Apply simple column-equality filters and return a copy.
    """
    if df.empty:
        return df

    out = df.copy()
    for key, value in (filters or {}).items():
        if value is None or value == "" or value == "All":
            continue
        if key in out.columns:
            out = out[out[key] == value]
    return out.reset_index(drop=True)