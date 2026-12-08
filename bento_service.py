"""BentoML service for FraudShield: same model and feature code as the FastAPI service."""
import json
import sys
from pathlib import Path
from typing import Literal

import bentoml
import pandas as pd
import xgboost as xgb
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.features.preprocessing import add_features  # noqa: E402

MODEL_TAG = "fraudshield_xgb:latest"
IN_SCOPE = {"TRANSFER", "CASH_OUT"}


class Transaction(BaseModel):
    step: int = Field(ge=1)
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)


@bentoml.service(name="fraudshield", traffic={"timeout": 10}, resources={"cpu": "1"})
class FraudShield:
    bento_model = bentoml.models.get(MODEL_TAG)

    def __init__(self):
        path = Path(self.bento_model.path)
        meta = json.loads((path / "meta.json").read_text())
        self.features = meta["features"]
        self.threshold = meta["threshold"]
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(path / "xgb_full.json"))
        self.version = str(self.bento_model.tag)

    def _score(self, transactions):
        rows = [t.model_dump() for t in transactions]
        results = [None] * len(rows)
        idx = [i for i, r in enumerate(rows) if r["type"] in IN_SCOPE]
        if idx:
            X = add_features(pd.DataFrame([rows[i] for i in idx]))[self.features]
            for i, s in zip(idx, self.model.predict_proba(X)[:, 1]):
                s = float(s)
                tier = "high" if s >= self.threshold else "medium" if s >= 0.5 else "low"
                results[i] = {"scored": True, "risk_score": round(s, 4),
                              "alert": s >= self.threshold, "risk_tier": tier,
                              "threshold": self.threshold, "model_version": self.version}
        for i, r in enumerate(results):
            if r is None:
                results[i] = {"scored": False, "alert": False, "risk_tier": "not_scored",
                              "model_version": self.version,
                              "reason": "model was trained only on TRANSFER and CASH_OUT"}
        return results

    @bentoml.api
    def predict(self, transaction: Transaction) -> dict:
        return self._score([transaction])[0]

    @bentoml.api
    def predict_batch(self, transactions: list[Transaction]) -> list[dict]:
        return self._score(transactions)

    @bentoml.api
    def model_info(self) -> dict:
        return {"model_version": self.version, "threshold": self.threshold,
                "features": self.features, "types_in_scope": sorted(IN_SCOPE)}
