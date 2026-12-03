import json
from pathlib import Path

import pandas as pd
import pytest
import xgboost as xgb

from src.features.preprocessing import add_features

ROOT = Path(__file__).resolve().parents[1]
META = json.load(open(ROOT / "artifacts" / "meta.json"))
FEATURES = META["features"]
BASELINE = xgb.XGBClassifier()
BASELINE.load_model(ROOT / "artifacts" / "xgb_full.json")

# Scores recorded from the notebook and the first API test; a change means the model
# (or its features) changed.
GOLDEN = [
    ("missed_fraud_A", dict(step=586, type="TRANSFER", amount=353874.22,
                            oldbalanceOrg=353874.22, newbalanceOrig=353874.22,
                            oldbalanceDest=0.0, newbalanceDest=0.0), 0.0574),
    ("missed_fraud_B", dict(step=646, type="TRANSFER", amount=399045.08,
                            oldbalanceOrg=10399045.08, newbalanceOrig=10399045.08,
                            oldbalanceDest=0.0, newbalanceDest=0.0), 0.1088),
    ("textbook_fraud", dict(step=100, type="TRANSFER", amount=500000.0,
                            oldbalanceOrg=500000.0, newbalanceOrig=0.0,
                            oldbalanceDest=0.0, newbalanceDest=0.0), 0.9603),
    ("empty_sender_cashout", dict(step=300, type="CASH_OUT", amount=150000.0,
                                  oldbalanceOrg=0.0, newbalanceOrig=0.0,
                                  oldbalanceDest=200000.0, newbalanceDest=350000.0), 0.0435),
]


@pytest.mark.parametrize("name,row,expected", GOLDEN, ids=[g[0] for g in GOLDEN])
def test_baseline_scores_have_not_changed(name, row, expected):
    p = BASELINE.predict_proba(add_features(pd.DataFrame([row]))[FEATURES])[:, 1][0]
    assert abs(p - expected) < 0.001


def test_baseline_threshold_is_unchanged():
    assert META["threshold"] == 0.9
