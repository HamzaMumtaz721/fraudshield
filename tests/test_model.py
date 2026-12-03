import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.preprocessing import add_features
from src.serving.app import FEATURES, MODEL, MODEL_FILE, THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = pd.read_csv(ROOT / "tests" / "data" / "sample.csv")


def scores(df):
    return MODEL.predict_proba(add_features(df)[FEATURES])[:, 1]


def test_output_shape_and_range():
    p = scores(SAMPLE)
    assert p.shape == (len(SAMPLE),)
    assert not np.isnan(p).any()
    assert np.all((p >= 0) & (p <= 1))


def test_minimum_quality_on_sample():
    # Regression guard on a 1,000-row sample from the test period.
    p = scores(SAMPLE)
    y = SAMPLE["isFraud"].to_numpy()
    flag = p >= THRESHOLD
    assert flag[y == 1].mean() >= 0.95        # recall
    assert flag[y == 0].mean() <= 0.02        # false-alarm rate


def test_frauds_score_higher_than_normal_rows_on_average():
    p = scores(SAMPLE)
    y = SAMPLE["isFraud"].to_numpy()
    assert p[y == 1].mean() > p[y == 0].mean() + 0.3


def test_registry_champion_file_exists_and_loads():
    reg = ROOT / "artifacts" / "registry.json"
    name = json.load(open(reg))["champion"] if reg.exists() else "xgb_full.json"
    assert name == MODEL_FILE
    m = xgb.XGBClassifier()
    m.load_model(ROOT / "artifacts" / name)
