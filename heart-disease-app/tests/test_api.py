"""
Basic smoke tests for the API. Run with: pytest
"""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

LOW_RISK_PATIENT = {
    "age": 37, "sex": 0, "cp": 3, "trestbps": 120, "chol": 215,
    "fbs": 0, "restecg": 0, "thalach": 170, "exang": 0,
    "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3
}

HIGH_RISK_PATIENT = {
    "age": 60, "sex": 1, "cp": 4, "trestbps": 145, "chol": 282,
    "fbs": 0, "restecg": 2, "thalach": 142, "exang": 1,
    "oldpeak": 2.8, "slope": 2, "ca": 2, "thal": 7
}


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_model_info():
    res = client.get("/api/model-info")
    assert res.status_code == 200
    data = res.json()
    assert data["n_trees"] == 200
    assert len(data["feature_names"]) == 13
    assert len(data["feature_importances"]) == 13


def test_low_risk_prediction():
    res = client.post("/api/predict", json=LOW_RISK_PATIENT)
    assert res.status_code == 200
    data = res.json()
    assert data["prediction"] == 0
    assert data["probability"] < 0.10  # ground truth ~0.035
    assert len(data["per_tree_probabilities"]) == 200


def test_high_risk_prediction():
    res = client.post("/api/predict", json=HIGH_RISK_PATIENT)
    assert res.status_code == 200
    data = res.json()
    assert data["prediction"] == 1
    assert data["probability"] > 0.90  # ground truth ~0.960
    assert len(data["per_tree_probabilities"]) == 200


def test_rejects_invalid_input():
    bad_patient = dict(LOW_RISK_PATIENT)
    bad_patient["sex"] = 5  # out of range (must be 0 or 1)
    res = client.post("/api/predict", json=bad_patient)
    assert res.status_code == 422
