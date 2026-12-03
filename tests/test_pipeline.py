from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.features.preprocessing import add_features
from src.serving.app import FEATURES, MODEL, app

client = TestClient(app)
SAMPLE = pd.read_csv(Path(__file__).resolve().parent / "data" / "sample.csv")


def test_api_scores_match_the_model_called_directly():
    rows = SAMPLE.sample(20, random_state=0)
    direct = MODEL.predict_proba(add_features(rows)[FEATURES])[:, 1]
    for (_, r), expected in zip(rows.iterrows(), direct):
        body = {"step": int(r["step"]), "type": r["type"], "amount": float(r["amount"]),
                "oldbalanceOrg": float(r["oldbalanceOrg"]),
                "newbalanceOrig": float(r["newbalanceOrig"]),
                "oldbalanceDest": float(r["oldbalanceDest"]),
                "newbalanceDest": float(r["newbalanceDest"])}
        res = client.post("/predict", json=body).json()
        assert res["scored"] is True
        assert abs(res["risk_score"] - expected) < 1e-3
