import pytest

from src.serving.flask_app import app

VALID = {"step": 100, "type": "TRANSFER", "amount": 500000, "oldbalanceOrg": 500000,
         "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    return app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"


def test_model_info_has_metadata(client):
    j = client.get("/model-info").get_json()
    assert j["threshold"] == 0.9 and "sha256" in j and j["server"] == "flask"


def test_predict_matches_fastapi_score(client):
    j = client.post("/predict", json=VALID).get_json()
    assert j["scored"] is True and abs(j["risk_score"] - 0.9603) < 0.001 and j["alert"] is True


def test_payment_not_scored(client):
    j = client.post("/predict", json=dict(VALID, type="PAYMENT")).get_json()
    assert j["scored"] is False and j["risk_tier"] == "not_scored"


def test_missing_field_is_422_without_echoing_input(client):
    body = {k: v for k, v in VALID.items() if k != "amount"}
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert all("input" not in d for d in r.get_json()["details"])


def test_negative_amount_is_422(client):
    assert client.post("/predict", json=dict(VALID, amount=-1)).status_code == 422


def test_broken_json_is_400(client):
    r = client.post("/predict", data="{not json", content_type="application/json")
    assert r.status_code == 400


def test_unknown_route_404_and_wrong_method_405(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/predict").status_code == 405


def test_api_key_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("API_KEY", "s3cret")
    c = app.test_client()
    assert c.post("/predict", json=VALID).status_code == 401
    assert c.post("/predict", json=VALID, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200
