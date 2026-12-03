from pathlib import Path

import pandas as pd
import pytest

from src.data.ingestion import load_raw
from src.data.validation import DataValidationError, validate, validation_problems

RAW = Path("data/raw/paysim.csv")


def good_frame():
    return pd.DataFrame({
        "step": [1, 2], "type": ["TRANSFER", "CASH_OUT"], "amount": [100.0, 50.0],
        "oldbalanceOrg": [100.0, 50.0], "newbalanceOrig": [0.0, 0.0],
        "oldbalanceDest": [0.0, 10.0], "newbalanceDest": [100.0, 60.0],
        "isFraud": [1, 0]})


def test_valid_frame_passes():
    validate(good_frame())


def test_missing_column_is_reported():
    df = good_frame().drop(columns=["amount"])
    assert "missing columns" in validation_problems(df)[0]


def test_missing_values_are_reported():
    df = good_frame()
    df.loc[0, "amount"] = None
    assert any("missing values" in p for p in validation_problems(df))


def test_non_numeric_column_is_reported():
    df = good_frame()
    df["amount"] = ["a", "b"]
    assert any("not numeric" in p for p in validation_problems(df))


def test_unknown_type_is_reported():
    df = good_frame()
    df.loc[0, "type"] = "BITCOIN"
    assert any("unknown transaction types" in p for p in validation_problems(df))


def test_step_below_one_is_reported():
    df = good_frame()
    df.loc[0, "step"] = 0
    assert any("step" in p for p in validation_problems(df))


def test_negative_money_is_reported():
    df = good_frame()
    df.loc[0, "amount"] = -5.0
    assert any("negative" in p for p in validation_problems(df))


def test_bad_label_is_reported():
    df = good_frame()
    df.loc[0, "isFraud"] = 2
    assert any("isFraud" in p for p in validation_problems(df))


def test_validate_raises_with_a_readable_message():
    df = good_frame()
    df.loc[0, "amount"] = -5.0
    with pytest.raises(DataValidationError, match="negative"):
        validate(df)


@pytest.mark.skipif(not RAW.exists(), reason="dataset not present (run: dvc pull)")
def test_real_dataset_validates_and_fraud_only_in_two_types():
    df = load_raw(str(RAW))
    validate(df)
    assert set(df[df["isFraud"] == 1]["type"]) <= {"TRANSFER", "CASH_OUT"}
