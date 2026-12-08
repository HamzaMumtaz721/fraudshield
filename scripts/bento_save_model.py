"""Save the deployed model (xgb_full + meta) into the BentoML model store."""
import json
import shutil
from pathlib import Path

import bentoml

ROOT = Path(__file__).resolve().parents[1]
meta = json.loads((ROOT / "artifacts" / "meta.json").read_text())

with bentoml.models.create(
    name="fraudshield_xgb",
    labels={"project": "fraudshield", "stage": "champion"},
    metadata={"threshold": meta["threshold"], "features": ",".join(meta["features"]),
              "source": "artifacts/xgb_full.json"},
) as model:
    shutil.copy(ROOT / "artifacts" / "xgb_full.json", Path(model.path) / "xgb_full.json")
    shutil.copy(ROOT / "artifacts" / "meta.json", Path(model.path) / "meta.json")

print("saved model:", model.tag)
