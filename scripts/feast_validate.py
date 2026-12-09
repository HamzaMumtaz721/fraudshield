"""Validate the Feast features and check training/serving skew.

Run from the repo root with the Feast venv active and FEAST_DATA_DIR set:
    python scripts/feast_validate.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.feature_validation import (  # noqa: E402
    FEATURE_REPO,
    ValidationReport,
    compare_offline_online,
    load_feature_spec,
    validate_features,
)


def show(title: str, report: ValidationReport) -> None:
    status = "PASS" if report.ok else "FAIL"
    print(f"\n[{status}] {title}")
    for issue in report.issues:
        print(f"   - {issue}")
    for name, value in report.stats.items():
        print(f"   {name}: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-hours", type=int, default=44)
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--out", default="evidence/12-feast/feature_validation.json")
    args = parser.parse_args()

    from feast import FeatureStore

    spec = load_feature_spec()
    key, ts_col = spec.entity_key, spec.timestamp_field
    print(f"View {spec.view_name} (service {spec.service_name})")
    print(f"Entity {key}, timestamp {ts_col}, TTL {spec.ttl}")
    print(f"Features {spec.feature_names}")

    offline = pd.read_parquet(spec.source_path)
    offline[ts_col] = pd.to_datetime(offline[ts_col], utc=True)
    data_end = offline[ts_col].max()

    # 1. Offline feature table. PaySim time is simulated, so "now" is the
    #    end of the data rather than the wall clock.
    offline_report = validate_features(
        offline, spec, now=data_end + timedelta(hours=1), max_staleness=spec.ttl
    )
    show("offline feature table (schema, types, nulls, ranges, freshness)", offline_report)

    # 2. Load the last window into the online store, then read the same
    #    entities through the training path and the serving path.
    store = FeatureStore(repo_path=str(FEATURE_REPO))
    start = data_end - timedelta(hours=args.window_hours)
    end = data_end + timedelta(hours=1)
    store.materialize(start_date=start.to_pydatetime(), end_date=end.to_pydatetime())

    recent = offline.loc[offline[ts_col] >= start, key].drop_duplicates()
    n = min(args.sample, len(recent))
    entities = recent.sample(n=n, random_state=42).tolist()
    request_time = data_end + timedelta(minutes=30)
    refs = [f"{spec.view_name}:{name}" for name in spec.feature_names]

    entity_df = pd.DataFrame({key: entities, "event_timestamp": [request_time] * n})
    training = store.get_historical_features(entity_df=entity_df, features=refs).to_df()
    serving = store.get_online_features(
        features=refs, entity_rows=[{key: e} for e in entities]
    ).to_df()

    serving_report = validate_features(serving, spec, require_timestamp=False)
    show(f"online serving values ({n} entities)", serving_report)

    skew_report = compare_offline_online(training, serving, spec)
    show("training/serving skew (historical vs online)", skew_report)

    result = {
        "feature_view": spec.view_name,
        "feature_service": spec.service_name,
        "features": spec.feature_names,
        "data_end": str(data_end),
        "offline": offline_report.to_dict(),
        "online": serving_report.to_dict(),
        "skew": skew_report.to_dict(),
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nReport written to {out}")

    all_ok = offline_report.ok and serving_report.ok and skew_report.ok
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
