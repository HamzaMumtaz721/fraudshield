"""Attach data, feature and code versions to an MLflow run.

    python scripts/log_lineage.py --model-name <registered model>   (champion)
    python scripts/log_lineage.py --run-id <run id>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.lineage import log_lineage  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    parser.add_argument("--model-name")
    parser.add_argument("--alias", default="champion")
    args = parser.parse_args()

    import mlflow
    from mlflow import MlflowClient

    client = MlflowClient()
    run_id = args.run_id
    if not run_id:
        if not args.model_name:
            names = [m.name for m in client.search_registered_models()]
            print(f"Pass --model-name or --run-id. Registered models: {names}")
            return 1
        version = client.get_model_version_by_alias(args.model_name, args.alias)
        run_id = version.run_id
        print(f"{args.model_name}@{args.alias} = version {version.version}")

    with mlflow.start_run(run_id=run_id):
        tags = log_lineage()
    print(f"Logged lineage to run {run_id}:")
    for name, value in sorted(tags.items()):
        print(f"  {name} = {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
