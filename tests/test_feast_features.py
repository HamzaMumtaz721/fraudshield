import pandas as pd

from src.features.feast_features import prior_stats_direct, receiver_stats, step_to_timestamp


def raw():
    return pd.DataFrame({
        "step":     [1, 1, 2, 3, 2],
        "type":     ["TRANSFER", "CASH_OUT", "TRANSFER", "TRANSFER", "PAYMENT"],
        "amount":   [100.0, 50.0, 5.0, 10.0, 999.0],
        "nameDest": ["A", "A", "B", "A", "A"],
    })


def row(feats, name, step):
    return feats[(feats["nameDest"] == name) & (feats["step"] == step)].iloc[0]


def test_first_appearance_has_no_history():
    f = receiver_stats(raw())
    assert row(f, "A", 1)["prior_txn_count"] == 0
    assert row(f, "B", 2)["prior_amount_mean"] == 0


def test_history_counts_only_earlier_steps():
    a3 = row(receiver_stats(raw()), "A", 3)
    assert a3["prior_txn_count"] == 2           # the two step-1 transfers, not step 3 itself
    assert a3["prior_amount_sum"] == 150.0
    assert a3["prior_amount_mean"] == 75.0


def test_out_of_scope_types_are_ignored():
    f = receiver_stats(raw())
    assert (f["step"] != 2).all() or "A" not in set(f[f["step"] == 2]["nameDest"])


def test_one_row_per_receiver_and_step():
    f = receiver_stats(raw())
    assert not f.duplicated(["nameDest", "step"]).any()
    assert len(f) == 3


def test_timestamps_follow_steps():
    f = receiver_stats(raw())
    assert row(f, "A", 3)["event_timestamp"] == pd.Timestamp("2026-01-01 03:00", tz="UTC")
    assert step_to_timestamp(0) == pd.Timestamp("2026-01-01", tz="UTC")


def test_matches_direct_recomputation():
    df = raw()
    f = receiver_stats(df)
    for _, r in f.iterrows():
        n, amount = prior_stats_direct(df, r["nameDest"], int(r["step"]))
        assert (n, amount) == (r["prior_txn_count"], r["prior_amount_sum"])
