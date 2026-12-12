import joblib
import pytest

import models.persistence as persistence


@pytest.fixture
def model_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(persistence, "MODEL_ARTIFACTS_DIR", tmp_path)
    return tmp_path


def test_model_artifact_roundtrip_checks_metadata(model_artifacts):
    expected_metadata = {"fingerprint": "current-data", "settings": {"seed": 42}}
    persistence.save_model(
        {"fitted": True}, "RandomForest", "AAPL", expected_metadata
    )

    assert persistence.model_exists("RandomForest", "AAPL", expected_metadata)
    assert not persistence.model_exists(
        "RandomForest", "AAPL", {"fingerprint": "changed-data"}
    )
    assert persistence.load_model(
        "RandomForest", "AAPL", expected_metadata
    ) == {"fitted": True}
    with pytest.raises(ValueError, match="metadata"):
        persistence.load_model(
            "RandomForest", "AAPL", {"fingerprint": "changed-data"}
        )


def test_model_exists_rejects_legacy_and_corrupt_artifacts(model_artifacts):
    legacy_path = model_artifacts / "AAPL_legacy.joblib"
    joblib.dump({"old": "unversioned"}, legacy_path)
    corrupt_path = model_artifacts / "AAPL_corrupt.joblib"
    corrupt_path.write_bytes(b"not a joblib model")

    assert not persistence.model_exists("legacy", "AAPL", {"version": 1})
    assert not persistence.model_exists("corrupt", "AAPL", {"version": 1})
