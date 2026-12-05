from ui.ai_forecast import _model_artifact_name


def test_model_artifact_identity_includes_horizon_and_date_window():
    base = _model_artifact_name("XGBoost", 1, "2023-01-01", "2024-01-01")

    assert base != _model_artifact_name("XGBoost", 5, "2023-01-01", "2024-01-01")
    assert base != _model_artifact_name("XGBoost", 1, "2023-02-01", "2024-01-01")
    assert base != _model_artifact_name("XGBoost", 1, "2023-01-01", "2024-02-01")
    assert base == _model_artifact_name("XGBoost", 1, "2023-01-01", "2024-01-01")
