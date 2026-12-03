from fastapi.testclient import TestClient

from src.serving.app import app

client = TestClient(app)

VALID = {"step": 100, "type": "TRANSFER", "amount": 500000, "oldbalanceOrg": 500000,
         "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0}


def test_text_in_a_numeric_field_is_rejected():
    assert client.post("/predict", json=dict(VALID, amount="abc")).status_code == 422


def test_empty_body_is_rejected():
    assert client.post("/predict").status_code == 422


def test_broken_json_is_rejected():
    r = client.post("/predict", content="{not json",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_step_zero_is_rejected():
    assert client.post("/predict", json=dict(VALID, step=0)).status_code == 422


def test_lowercase_type_is_rejected():
    assert client.post("/predict", json=dict(VALID, type="transfer")).status_code == 422


def test_unknown_route_returns_404():
    assert client.get("/no-such-page").status_code == 404


def test_wrong_method_returns_405():
    assert client.get("/predict").status_code == 405


def test_extra_fields_are_ignored_and_not_echoed():
    r = client.post("/predict", json=dict(VALID, nameOrig="C123456"))
    assert r.status_code == 200
    assert "nameOrig" not in r.json()


def test_huge_amount_does_not_crash_the_service():
    assert client.post("/predict", json=dict(VALID, amount=1e18)).status_code == 200
