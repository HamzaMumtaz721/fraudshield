"""Receiver-history features for the Feast feature store.

For every (receiver, step) pair the features describe the receiver's TRANSFER/CASH_OUT
history from earlier steps only, so a point-in-time join can never leak the current
transaction or anything after it.
"""
import pandas as pd

BASE_TIME = pd.Timestamp("2026-01-01", tz="UTC")   # step 0; each step is one hour
SCOPED = ("TRANSFER", "CASH_OUT")
COLUMNS = ["nameDest", "step", "event_timestamp", "created_timestamp",
           "prior_txn_count", "prior_amount_sum", "prior_amount_mean"]


def step_to_timestamp(step):
    """Convert a step (hours since the start of the simulation) to a UTC timestamp."""
    return BASE_TIME + pd.to_timedelta(step, unit="h")


def receiver_stats(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (receiver, step) in which the receiver got money.

    Each row holds the receiver's statistics from all earlier steps; transactions in the
    same step are not included, so the value is known before any of them happens.
    """
    d = df[df["type"].isin(SCOPED)]
    g = (d.groupby(["nameDest", "step"], sort=True)["amount"]
          .agg(n="count", amt="sum").reset_index())
    g = g.sort_values(["nameDest", "step"], kind="stable").reset_index(drop=True)
    by = g.groupby("nameDest", sort=False)
    g["prior_txn_count"] = (by["n"].cumsum() - g["n"]).astype("int64")
    g["prior_amount_sum"] = (by["amt"].cumsum() - g["amt"]).round(2)
    count = g["prior_txn_count"].where(g["prior_txn_count"] > 0)
    g["prior_amount_mean"] = (g["prior_amount_sum"] / count).fillna(0.0).round(2)
    g["event_timestamp"] = step_to_timestamp(g["step"])
    g["created_timestamp"] = g["event_timestamp"]
    return g[COLUMNS]


def prior_stats_direct(df: pd.DataFrame, name: str, step: int):
    """Recompute one receiver's history straight from raw rows (used to check for leakage)."""
    d = df[df["type"].isin(SCOPED) & (df["nameDest"] == name) & (df["step"] < step)]
    return int(len(d)), round(float(d["amount"].sum()), 2)
