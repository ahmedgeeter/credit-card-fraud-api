import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

import api.main
from src.config import FEATURES

NORMAL = {name: 0.0 for name in FEATURES}
FRAUD = {**NORMAL, "V1": 5.0}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The API with a tiny model that calls a high V1 fraud."""
    X = pd.DataFrame(np.zeros((20, len(FEATURES))), columns=FEATURES)
    X.loc[10:, "V1"] = 5.0
    model = LogisticRegression().fit(X, [0] * 10 + [1] * 10)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "threshold": 0.7, "name": "test"}, path)
    monkeypatch.setattr(api.main, "MODEL_PATH", path)
    with TestClient(api.main.app) as c:
        yield c


def test_predict_uses_the_saved_threshold(client):
    fraud = client.post("/predict", json=FRAUD).json()
    normal = client.post("/predict", json=NORMAL).json()
    assert fraud["fraud"] is True and normal["fraud"] is False
    assert fraud["threshold"] == 0.7
    client.app.state.artifact["threshold"] = 0.9999
    assert client.post("/predict", json=FRAUD).json()["fraud"] is False


def test_time_is_optional_and_ignored(client):
    a = client.post("/predict", json=FRAUD).json()
    b = client.post("/predict", json={**FRAUD, "Time": 99999}).json()
    assert a == b


@pytest.mark.parametrize(
    "body", [{}, {**NORMAL, "Amount": -1}, {**NORMAL, "V1": "x"}, {**NORMAL, "extra": 1}]
)
def test_bad_input_is_rejected(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_without_a_model_the_api_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(api.main, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(api.main.app) as c:
        assert c.get("/health").json() == {"status": "healthy", "model_loaded": False}
        assert c.post("/predict", json=NORMAL).status_code == 503
