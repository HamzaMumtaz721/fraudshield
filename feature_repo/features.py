"""Feast definitions for FraudShield: receiver-history features."""
import os
from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureService, FeatureView, Field, FileSource
from feast.types import Float64, Int64, String
from feast.value_type import ValueType

# The offline Parquet file is large, so it can live outside the repo (for example on D:).
DATA_DIR = Path(os.environ.get("FEAST_DATA_DIR", Path(__file__).parent / "data"))
SOURCE_PATH = (DATA_DIR / "receiver_stats.parquet").resolve().as_posix()

receiver = Entity(
    name="receiver",
    join_keys=["nameDest"],
    value_type=ValueType.STRING,
    description="Account that receives a TRANSFER or CASH_OUT",
)

receiver_stats_source = FileSource(
    name="receiver_stats_source",
    path=SOURCE_PATH,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

receiver_stats = FeatureView(
    name="receiver_stats",
    entities=[receiver],
    ttl=timedelta(days=60),          # the whole 31-day simulation fits inside this window
    schema=[
        Field(name="nameDest", dtype=String),
        Field(name="prior_txn_count", dtype=Int64),
        Field(name="prior_amount_sum", dtype=Float64),
        Field(name="prior_amount_mean", dtype=Float64),
    ],
    online=True,
    source=receiver_stats_source,
    tags={"owner": "fraudshield", "history": "earlier steps only (no leakage)"},
)

fraud_model_v1 = FeatureService(
    name="fraud_model_v1",
    features=[receiver_stats],
    description="Receiver-history features used by the fraud model",
)
