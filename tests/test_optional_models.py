import pytest
import numpy as np
import pandas as pd

import models.dl_models as dl_models
import models.ml_models as ml_models
from models.train_eval import run_model_comparison
from config import DEFAULT_ML_MODEL


@pytest.mark.parametrize(
    ("model_name", "availability_flag"),
    [
        ("XGBoost", "_HAS_XGB"),
        ("LightGBM", "_HAS_LGBM"),
        ("Prophet", "_HAS_PROPHET"),
    ],
)
def test_optional_classical_models_fail_with_actionable_import_error(
    monkeypatch, model_name, availability_flag
):
    monkeypatch.setattr(ml_models, availability_flag, False)

    with pytest.raises(ImportError, match="not installed"):
        ml_models.get_ml_model(model_name)


def test_default_model_is_available_without_optional_integrations(monkeypatch):
    monkeypatch.setattr(ml_models, "_HAS_XGB", False)
    monkeypatch.setattr(ml_models, "_HAS_LGBM", False)
    monkeypatch.setattr(ml_models, "_HAS_PROPHET", False)

    model = ml_models.get_ml_model(DEFAULT_ML_MODEL)

    assert model is not None


def test_default_model_comparison_runs_without_optional_integrations(monkeypatch):
    monkeypatch.setattr(ml_models, "_HAS_XGB", False)
    monkeypatch.setattr(ml_models, "_HAS_LGBM", False)
    monkeypatch.setattr(ml_models, "_HAS_PROPHET", False)
    X = pd.DataFrame({
        "return_1d": np.linspace(-0.02, 0.02, 32),
        "feature": np.arange(32, dtype=float),
    })
    y = pd.Series(np.linspace(-0.03, 0.03, 32))

    results = run_model_comparison(X, y, test_size=0.25)

    assert len(results) == 4
    assert not results["Type"].eq("error").any()


@pytest.mark.parametrize("builder", [dl_models.build_lstm, dl_models.build_gru])
def test_optional_sequence_models_fail_with_actionable_import_error(
    monkeypatch, builder
):
    monkeypatch.setattr(dl_models, "_HAS_TF", False)

    with pytest.raises(ImportError, match="TensorFlow is required"):
        builder(seq_len=10, n_features=3)
