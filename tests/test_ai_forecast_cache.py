import pandas as pd

from ui.ai_forecast import _model_artifact_name, _split_calibration_and_evaluation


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
