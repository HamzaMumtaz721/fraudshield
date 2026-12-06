from fastapi.testclient import TestClient

from src.serving.app import app

client = TestClient(app)

VALID = {"step": 100, "type": "TRANSFER", "amount": 500000, "oldbalanceOrg": 500000,
         "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0}


def test_open_when_no_key_is_configured(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    assert client.post("/predict", json=VALID).status_code == 200


def test_key_is_required_when_configured(monkeypatch):
    monkeypatch.setenv("API_KEY", "s3cret")
    assert client.post("/predict", json=VALID).status_code == 401
    assert client.post("/predict", json=VALID, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=VALID, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/model-info").status_code == 401
    assert client.get("/model-info", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_health_and_metrics_stay_open(monkeypatch):
    monkeypatch.setenv("API_KEY", "s3cret")
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
