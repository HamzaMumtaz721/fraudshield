# Feature store (Feast)

Repository: `feature_repo/` (`feature_store.yaml`, `features.py`). Feature logic:
`src/features/feast_features.py`. Feast SDK 0.69.0 (`requirements-feast.txt`).

## What is stored
| Feast object | Definition |
|---|---|
| Entity | `receiver` (join key `nameDest`) |
| Feature view | `receiver_stats`: `prior_txn_count`, `prior_amount_sum`, `prior_amount_mean`, TTL 60 days |
| Feature service | `fraud_model_v1` |
| Offline store | Parquet built by `scripts/feast_build_features.py` (2,610,507 rows, 509,565 receivers) |
| Online store | SQLite (`feature_repo/data/online_store.db`), filled by `materialize` |

## Why these features
A receiver's history cannot be computed from a single API request, so it needs a store that
both training and serving read from. In the point-in-time training sample (2,000 transactions,
steps 401-450), 60% of frauds went to a receiver with no earlier TRANSFER/CASH_OUT, against
18.2% of normal transactions; frauds' receivers had 1.8 earlier transactions on average,
normal receivers 5.7.

## Time and leakage
PaySim has no timestamps, only `step` (hours). Each step is mapped to
2026-01-01 00:00 UTC + step hours. A feature row stamped at the start of step s contains only
transactions from earlier steps. Feast's point-in-time join gives each training row the latest
feature value at or before its own timestamp. `scripts/feast_demo.py` recomputed 25 sampled
rows from the raw data: 25/25 matched, so no transaction sees itself or the future.

## Training and serving consistency
Training: `store.get_historical_features(entity_df, features=fraud_model_v1)`.
Serving: `store.get_online_features(features=fraud_model_v1, entity_rows=[{"nameDest": ...}])`.
Both read the same definitions. The demo materialized steps 700-743 into the online store
and looked up five receivers.

## How to run
    python scripts/feast_build_features.py      # FEAST_DATA_DIR can point the Parquet to another disk
    cd feature_repo; feast apply; cd ..
    python scripts/feast_demo.py

## Limitations
- The deployed API model (`xgb_full`) does not use these features, and the API does not call
  Feast. The notebook's hard-track model used a similar receiver count (`dest_prior_count`),
  which also counted earlier rows within the same step; this store excludes the same step.
- Local only: file offline store, SQLite online store, no feature server, no scheduled
  materialization.
- Timestamps are synthetic (derived from `step`).