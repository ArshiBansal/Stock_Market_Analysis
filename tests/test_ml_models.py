import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import models.ml_models as ml_models


def test_prophet_model_preserves_datetime_index_without_scaling(monkeypatch):
    class FakeProphet:
        def __init__(self, **kwargs):
            self.training_data = None

        def fit(self, data):
            self.training_data = data.copy()
            return self

        def predict(self, data):
            return pd.DataFrame({"yhat": np.arange(len(data), dtype=float)})

    monkeypatch.setattr(ml_models, "_HAS_PROPHET", True)
    monkeypatch.setattr(ml_models, "_Prophet", FakeProphet)

    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    X = pd.DataFrame({"return_1d": [0.01, -0.02, 0.03]}, index=dates)
    y = pd.Series([0.02, -0.01, 0.04], index=dates)

    model = ml_models.get_ml_model("Prophet")

    assert not isinstance(model, Pipeline)
    model.fit(X, y)
    predictions = model.predict(X.iloc[-1:])

    assert model.model.training_data["ds"].equals(pd.Series(dates, index=dates))
    np.testing.assert_array_equal(predictions, np.array([0.0]))
