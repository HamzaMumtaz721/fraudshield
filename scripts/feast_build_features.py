"""Build the offline feature file for Feast from the raw PaySim data."""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.feast_features import receiver_stats  # noqa: E402

out_dir = Path(os.environ.get("FEAST_DATA_DIR", ROOT / "feature_repo" / "data"))
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / "receiver_stats.parquet"

raw = pd.read_csv(ROOT / "data" / "raw" / "paysim.csv",
                  usecols=["step", "type", "amount", "nameDest"])
print("raw rows:", len(raw))
feats = receiver_stats(raw)
feats.to_parquet(out, index=False)
print(f"wrote {len(feats)} feature rows for {feats['nameDest'].nunique()} receivers to {out}")
print("share of rows with no earlier history:", round((feats["prior_txn_count"] == 0).mean(), 3))
