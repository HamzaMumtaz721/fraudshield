import pandas as pd

from src.features.preprocessing import add_features
from src.serving.app import FEATURES, Transaction, build_features


def frame(step=100, ttype="TRANSFER", amount=500.0, old_o=500.0, new_o=0.0,
          old_d=10.0, new_d=510.0):
    return pd.DataFrame([{"step": step, "type": ttype, "amount": amount,
                          "oldbalanceOrg": old_o, "newbalanceOrig": new_o,
                          "oldbalanceDest": old_d, "newbalanceDest": new_d}])


def test_hour_wraps_every_24_steps():
    assert add_features(frame(step=25))["hour"].iloc[0] == 1
    assert add_features(frame(step=24))["hour"].iloc[0] == 0


def test_is_transfer_flag():
    assert add_features(frame(ttype="TRANSFER"))["is_transfer"].iloc[0] == 1
    assert add_features(frame(ttype="CASH_OUT"))["is_transfer"].iloc[0] == 0


def test_sender_error_is_zero_when_books_balance():
    assert add_features(frame())["errorOrig"].iloc[0] == 0


def test_sender_error_is_nonzero_when_balance_unchanged():
    out = add_features(frame(old_o=500.0, new_o=500.0))
    assert out["errorOrig"].iloc[0] == 500.0


def test_receiver_error_is_zero_when_books_balance():
    assert add_features(frame())["errorDest"].iloc[0] == 0


def test_input_is_not_modified():
    df = frame()
    add_features(df)
    assert list(df.columns) == ["step", "type", "amount", "oldbalanceOrg",
                                "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def test_model_features_are_all_produced():
    assert set(FEATURES) <= set(add_features(frame()).columns)


def test_serving_and_training_features_are_identical():
    row = dict(step=100, type="TRANSFER", amount=500.0, oldbalanceOrg=500.0,
               newbalanceOrig=0.0, oldbalanceDest=10.0, newbalanceDest=510.0)
    served = build_features(Transaction(**row)).reset_index(drop=True)
    trained = add_features(pd.DataFrame([row]))[FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(served, trained)
