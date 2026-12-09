"""Feast demo: point-in-time training data, a leakage check, and online lookups."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feast import FeatureStore  # noqa: E402

from src.features.feast_features import (  # noqa: E402
    BASE_TIME, SCOPED, prior_stats_direct, step_to_timestamp)

store = FeatureStore(repo_path=str(ROOT / "feature_repo"))
service = store.get_feature_service("fraud_model_v1")

raw = pd.read_csv(ROOT / "data" / "raw" / "paysim.csv",
                  usecols=["step", "type", "amount", "nameDest", "isFraud"])
raw = raw[raw["type"].isin(SCOPED)]

# 1. Training data with a point-in-time join (transactions from steps 401-450)
sample = raw[(raw["step"] >= 401) & (raw["step"] <= 450)].sample(2000, random_state=1)
entity_df = pd.DataFrame({
    "nameDest": sample["nameDest"].to_numpy(),
    "event_timestamp": step_to_timestamp(sample["step"]).reset_index(drop=True),
    "isFraud": sample["isFraud"].to_numpy(),
})
train = store.get_historical_features(entity_df=entity_df, features=service).to_df()
print("1. historical features:", train.shape)
print(train.head().to_string(index=False))
print("\n   mean prior_txn_count by label:")
print(train.groupby("isFraud")["prior_txn_count"].mean().round(2).to_string())
print("   share with no earlier history, by label:")
print(train.assign(new=train["prior_txn_count"] == 0).groupby("isFraud")["new"].mean().round(3).to_string())

# 2. Leakage check: recompute 25 rows straight from the raw data
check = train.sample(25, random_state=2)
bad = 0
for _, r in check.iterrows():
    step = int((pd.Timestamp(r["event_timestamp"]) - BASE_TIME) / pd.Timedelta(hours=1))
    n, amount = prior_stats_direct(raw, r["nameDest"], step)
    if n != int(r["prior_txn_count"]) or abs(amount - float(r["prior_amount_sum"])) > 0.05:
        bad += 1
        print("   MISMATCH", r["nameDest"], step, (n, amount),
              (r["prior_txn_count"], r["prior_amount_sum"]))
print(f"\n2. leakage check: {25 - bad}/25 rows match the raw-data recomputation")

# 3. Online store: load the last part of the timeline, then look receivers up
start, end = step_to_timestamp(700).to_pydatetime(), step_to_timestamp(744).to_pydatetime()
store.materialize(start_date=start, end_date=end)
names = raw[raw["step"] >= 700]["nameDest"].drop_duplicates().head(5).tolist()
online = store.get_online_features(features=service,
                                   entity_rows=[{"nameDest": n} for n in names]).to_dict()
print("\n3. online features (as a serving API would fetch them):")
print(pd.DataFrame(online).to_string(index=False))
