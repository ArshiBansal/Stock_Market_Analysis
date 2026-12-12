"""
Zephyr – Unit tests for the experiment registry
(models/registry.py)
"""

import json
import pandas as pd
import pytest

import models.registry as registry


@pytest.fixture
def tmp_registry(tmp_path, monkeypatch):
    """Point the registry at a temporary directory."""
    monkeypatch.setattr(registry, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(registry, "EXPERIMENTS_FILE", tmp_path / "experiments.jsonl")
    return tmp_path


def test_log_and_load_roundtrip(tmp_registry):
    run_id = registry.log_experiment({"category": "backtest", "ticker": "AAPL", "model": "XGBoost"})
    assert isinstance(run_id, str) and len(run_id) > 0

    df = registry.load_experiments()
    assert len(df) == 1
    row = df.iloc[0]
    assert row["category"] == "backtest"
    assert row["ticker"] == "AAPL"
    assert "timestamp" in row and "run_id" in row


def test_experiment_report_serializes_settings_and_fingerprint():
    report = {
        "settings": {"validation": "expanding_window_walk_forward"},
        "data": {"dataset_fingerprint": "abc123"},
        "metrics": {"sharpe": float("nan")},
    }

    encoded = registry.serialize_experiment_report(report)
    decoded = json.loads(encoded)

    assert '"dataset_fingerprint": "abc123"' in encoded
    assert '"validation": "expanding_window_walk_forward"' in encoded
    assert decoded["metrics"]["sharpe"] is None
    with pytest.raises(TypeError, match="dictionary"):
        registry.serialize_experiment_report([])


def test_log_experiment_normalizes_non_finite_metrics_to_json_null(tmp_registry):
    registry.log_experiment({"metric": float("nan")})

    record = json.loads(registry.EXPERIMENTS_FILE.read_text(encoding="utf-8"))

    assert record["metric"] is None


def test_load_empty_when_no_file(tmp_registry):
    df = registry.load_experiments()
    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_clear_returns_count(tmp_registry):
    registry.log_experiment({"ticker": "MSFT"})
    registry.log_experiment({"ticker": "TSLA"})
    removed = registry.clear_experiments()
    assert removed == 2
    assert registry.load_experiments().empty


def test_summarize_filters(tmp_registry):
    registry.log_experiment({"ticker": "AAPL", "model": "XGBoost"})
    registry.log_experiment({"ticker": "MSFT", "model": "RandomForest"})
    df = registry.load_experiments()
    filtered = registry.summarize_experiments(df, {"ticker": "AAPL"})
    assert len(filtered) == 1
    assert filtered.iloc[0]["ticker"] == "AAPL"


def test_log_injects_run_id_and_timestamp(tmp_registry):
    registry.log_experiment({"ticker": "NVDA"})
    df = registry.load_experiments()
    assert df.iloc[0]["run_id"]
    assert df.iloc[0]["timestamp"]


def test_log_adds_reproducibility_metadata_and_preserves_custom_metadata(tmp_registry):
    registry.log_experiment({
        "ticker": "NVDA",
        "run_metadata": {"data": {"provider": "fixture"}},
    })

    metadata = registry.load_experiments().iloc[0]["run_metadata"]
    assert metadata["random_seed"] == registry.RANDOM_SEED
    assert metadata["data"] == {"provider": "fixture"}
    assert {"python", "numpy", "pandas", "scikit-learn", "yfinance"} <= set(metadata["environment"])


def test_data_snapshot_roundtrip_is_content_addressed_and_replayable(tmp_registry):
    dates = pd.date_range("2025-01-01", periods=3, freq="B", name="Date")
    frame = pd.DataFrame(
        {
            "Close": [101.25, 102.5, 100.125],
            "Volume": [1000, 1200, 900],
            "Ticker": ["AAPL", "AAPL", "AAPL"],
            "Target": [0.01, -0.02, float("nan")],
        },
        index=dates,
    )

    reference = registry.save_data_snapshot(frame)
    duplicate_reference = registry.save_data_snapshot(frame)

    pd.testing.assert_frame_equal(
        registry.load_data_snapshot(reference), frame, check_freq=False
    )
    assert registry.dataframe_fingerprint(frame) == reference["data_sha256"]
    assert reference["sha256"] == duplicate_reference["sha256"]
    assert reference["path"] == duplicate_reference["path"]


def test_data_snapshot_checksum_and_reference_are_validated(tmp_registry):
    frame = pd.DataFrame(
        {"Close": [10.0, 11.0]},
        index=pd.date_range("2025-01-01", periods=2, name="Date"),
    )
    reference = registry.save_data_snapshot(frame)
    with pytest.raises(ValueError, match="dataset fingerprint"):
        registry.load_data_snapshot({**reference, "data_sha256": "0" * 64})

    path = tmp_registry / reference["path"]
    path.write_bytes(path.read_bytes() + b"corruption")

    with pytest.raises(ValueError, match="checksum"):
        registry.load_data_snapshot(reference)

    with pytest.raises(ValueError, match="invalid data snapshot reference"):
        registry.load_data_snapshot(
            {"path": "../experiments.jsonl", "sha256": reference["sha256"]}
        )
    with pytest.raises(ValueError, match="schema metadata"):
        registry.load_data_snapshot({**reference, "rows": -1})


def test_clear_experiments_removes_snapshots_referenced_by_runs(tmp_registry):
    frame = pd.DataFrame(
        {"Close": [10.0, 11.0]},
        index=pd.date_range("2025-01-01", periods=2, name="Date"),
    )
    reference = registry.save_data_snapshot(frame)
    snapshot_path = tmp_registry / reference["path"]
    registry.log_experiment({
        "run_metadata": {"data": {"snapshot": reference}},
    })

    assert snapshot_path.exists()
    assert registry.clear_experiments() == 1
    assert not snapshot_path.exists()