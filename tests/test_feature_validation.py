from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.features.feature_validation import (
    FeatureSpec,
    compare_offline_online,
    validate_features,
)
from src.models.lineage import collect_lineage

SPEC = FeatureSpec(
    entity_key="nameDest",
    timestamp_field="event_timestamp",
    features={"recv_count_prior": "int", "recv_amount_sum_prior": "float"},
    ttl=timedelta(days=60),
)
NOW = pd.Timestamp("2026-02-01", tz="UTC")


def good_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nameDest": ["C1", "C2", "C3"],
            "event_timestamp": pd.to_datetime(
                ["2026-01-30 00:00", "2026-01-31 00:00", "2026-01-31 12:00"], utc=True
            ),
            "recv_count_prior": [0, 3, 7],
            "recv_amount_sum_prior": [0.0, 150.5, 9000.0],
        }
    )


def check(df, **kwargs):
    kwargs.setdefault("now", NOW)
    kwargs.setdefault("max_staleness", SPEC.ttl)
    return validate_features(df, SPEC, **kwargs)


def issues_text(report) -> str:
    return " | ".join(report.issues)


def test_valid_frame_passes():
    report = check(good_frame())
    assert report.ok, report.issues
    assert report.stats["rows"] == 3


def test_missing_feature_column_fails_schema():
    report = check(good_frame().drop(columns=["recv_amount_sum_prior"]))
    assert "missing columns" in issues_text(report)


def test_wrong_type_fails():
    df = good_frame()
    df["recv_count_prior"] = ["0", "3", "7"]
    assert "expected numeric" in issues_text(check(df))


def test_nulls_fail():
    df = good_frame()
    df.loc[1, "recv_amount_sum_prior"] = np.nan
    assert "null" in issues_text(check(df))


def test_null_entity_key_fails():
    df = good_frame()
    df.loc[0, "nameDest"] = None
    assert "null entity keys" in issues_text(check(df))


@pytest.mark.parametrize(
    ("value", "expected"), [(-1.0, "negative"), (np.inf, "non-finite")]
)
def test_invalid_values_fail(value, expected):
    df = good_frame()
    df.loc[2, "recv_amount_sum_prior"] = value
    assert expected in issues_text(check(df))


def test_non_integer_count_fails():
    df = good_frame()
    df["recv_count_prior"] = [0.0, 1.5, 2.0]
    assert "non-integer" in issues_text(check(df))


def test_future_timestamp_fails():
    df = good_frame()
    df.loc[0, "event_timestamp"] = NOW + pd.Timedelta(days=1)
    assert "future" in issues_text(check(df))


def test_stale_features_fail_freshness():
    report = check(good_frame(), now=NOW + pd.Timedelta(days=90))
    assert "stale" in issues_text(report)


def test_duplicate_rows_fail():
    df = good_frame()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    assert "duplicate" in issues_text(check(df))


def test_empty_frame_fails():
    assert "no rows" in issues_text(check(good_frame().iloc[0:0]))


def test_serving_frame_without_timestamp_passes():
    serving = good_frame().drop(columns=["event_timestamp"])
    assert validate_features(serving, SPEC, require_timestamp=False).ok


def test_no_skew_when_offline_matches_online():
    offline = good_frame()
    online = offline.drop(columns=["event_timestamp"]).sample(frac=1, random_state=0)
    report = compare_offline_online(offline, online, SPEC)
    assert report.ok, report.issues


def test_skew_detected_when_values_differ():
    offline = good_frame()
    online = offline.drop(columns=["event_timestamp"]).copy()
    online.loc[1, "recv_amount_sum_prior"] += 10.0
    report = compare_offline_online(offline, online, SPEC)
    assert "differ" in issues_text(report)
    assert report.stats["recv_amount_sum_prior_mismatches"] == 1


def test_skew_detected_when_entity_missing_online():
    offline = good_frame()
    online = offline.drop(columns=["event_timestamp"]).iloc[:2]
    report = compare_offline_online(offline, online, SPEC)
    assert not report.ok


def test_spec_matches_feature_repo():
    pytest.importorskip("feast")
    from src.features.feature_validation import load_feature_spec

    spec = load_feature_spec()
    assert spec.entity_key == "nameDest"
    assert spec.view_name == "receiver_stats"
    assert spec.service_name == "fraud_model_v1"
    assert spec.ttl == timedelta(days=60)
    assert spec.feature_names


def test_lineage_reads_dvc_files(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "sample.csv.dvc").write_text(
        "outs:\n- md5: abc123\n  size: 10\n  path: sample.csv\n"
    )
    tags = collect_lineage(tmp_path)
    assert tags["data.data/sample.csv.md5"] == "abc123"
