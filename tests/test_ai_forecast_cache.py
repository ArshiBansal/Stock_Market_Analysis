import pandas as pd
import pytest

from ui.ai_forecast import (
    _forecast_anchor,
    _model_cache_metadata,
    _model_artifact_name,
    _split_calibration_and_evaluation,
    _training_fingerprint,
)


def test_model_artifact_identity_includes_horizon_and_date_window():
    base = _model_artifact_name("XGBoost", 1, "2023-01-01", "2024-01-01")

    assert base != _model_artifact_name("XGBoost", 5, "2023-01-01", "2024-01-01")
    assert base != _model_artifact_name("XGBoost", 1, "2023-02-01", "2024-01-01")
    assert base != _model_artifact_name("XGBoost", 1, "2023-01-01", "2024-02-01")
    assert base == _model_artifact_name("XGBoost", 1, "2023-01-01", "2024-01-01")


def test_calibration_and_evaluation_sets_are_separated_by_horizon():
    X = pd.DataFrame({"feature": range(20)})
    y = pd.Series(range(20))

    split = _split_calibration_and_evaluation(X, y, horizon=2)

    assert split is not None
    X_calibration, X_eval, y_calibration, y_eval = split
    assert X_calibration.index.equals(y_calibration.index)
    assert X_eval.index.equals(y_eval.index)
    assert X_calibration.index.max() < X_eval.index.min()
    assert X_eval.index.min() - X_calibration.index.max() == 3


def test_calibration_split_rejects_too_little_holdout_data():
    X = pd.DataFrame({"feature": range(3)})
    y = pd.Series(range(3))

    assert _split_calibration_and_evaluation(X, y, horizon=2) is None


def test_forecast_anchor_matches_latest_model_input_observation():
    dates = pd.date_range("2024-01-01", periods=2, freq="B")
    history = pd.DataFrame({"Close": [101.0, 107.5]}, index=dates)

    price, timestamp = _forecast_anchor(history)

    assert price == 107.5
    assert timestamp == dates[-1]


def test_forecast_anchor_rejects_invalid_history():
    with pytest.raises(ValueError, match="Close"):
        _forecast_anchor(pd.DataFrame(index=pd.date_range("2024-01-01", periods=1)))


def test_training_fingerprint_changes_when_training_values_change():
    X = pd.DataFrame({"feature": [1.0, 2.0]})
    y = pd.Series([0.1, 0.2], name="target")

    fingerprint = _training_fingerprint(X, y)

    assert fingerprint == _training_fingerprint(X.copy(), y.copy())
    assert fingerprint != _training_fingerprint(X.assign(feature=[1.0, 3.0]), y)
    assert fingerprint != _training_fingerprint(X, y + 0.01)


def test_model_cache_metadata_tracks_data_and_estimator_settings():
    class Estimator:
        def __init__(self, depth):
            self.depth = depth

        def get_params(self, deep=True):
            return {"depth": self.depth}

    X = pd.DataFrame({"feature": [1.0, 2.0]})
    y = pd.Series([0.1, 0.2], name="target")
    metadata = _model_cache_metadata(
        "Example", 1, None, None, Estimator(3), X, y
    )
    updated = _model_cache_metadata(
        "Example", 1, None, None, Estimator(4), X, y
    )

    assert metadata["training_fingerprint"] == _training_fingerprint(X, y)
    assert metadata["model_parameters"] == {"depth": 3}
    assert metadata != updated
