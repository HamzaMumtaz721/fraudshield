"""Data-quality and training/serving skew checks for the Feast features.

The checks are generic: the feature names, types, entity key, timestamp
column and TTL are read from feature_repo/features.py, so they always match
the feature definitions.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_REPO = REPO_ROOT / "feature_repo"


@dataclass
class FeatureSpec:
    """What a valid feature table looks like."""

    entity_key: str
    timestamp_field: str
    features: dict[str, str]
    ttl: timedelta | None = None
    view_name: str = ""
    service_name: str = ""
    source_path: str = ""

    @property
    def feature_names(self) -> list[str]:
        return list(self.features)


@dataclass
class ValidationReport:
    issues: list[str] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "issues": self.issues, "stats": self.stats}


def _kind(dtype: object) -> str:
    name = str(getattr(dtype, "name", dtype)).upper()
    if "INT" in name:
        return "int"
    if "FLOAT" in name or "DOUBLE" in name:
        return "float"
    return name.lower()


def load_feature_spec(repo_dir: Path = FEATURE_REPO) -> FeatureSpec:
    """Build a FeatureSpec from the FeatureView in feature_repo/features.py."""
    from feast import Entity, FeatureService, FeatureView

    path = Path(repo_dir) / "features.py"
    module_spec = importlib.util.spec_from_file_location(
        "_fraudshield_feature_defs", path
    )
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)

    objects = list(vars(module).values())
    views = [o for o in objects if isinstance(o, FeatureView)]
    services = [o for o in objects if isinstance(o, FeatureService)]
    entities = {o.name: o for o in objects if isinstance(o, Entity)}
    if len(views) != 1:
        raise ValueError(f"expected 1 FeatureView in {path}, found {len(views)}")
    view = views[0]

    entity_name = view.entities[0]
    entity = entities.get(entity_name)
    entity_key = entity.join_key if entity is not None else entity_name

    return FeatureSpec(
        entity_key=entity_key,
        timestamp_field=view.batch_source.timestamp_field,
        features={f.name: _kind(f.dtype) for f in view.features},
        ttl=view.ttl if view.ttl else None,
        view_name=view.name,
        service_name=services[0].name if services else "",
        source_path=str(getattr(view.batch_source, "path", "")),
    )


def _check_feature(
    col: pd.Series, name: str, kind: str, non_negative: bool, report: ValidationReport
) -> None:
    if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
        report.issues.append(f"{name}: expected numeric ({kind}), got {col.dtype}")
        return
    n_null = int(col.isna().sum())
    if n_null:
        report.issues.append(f"{name}: {n_null} null values")
    values = col.dropna().astype(float)
    finite_mask = np.isfinite(values)
    if not finite_mask.all():
        report.issues.append(f"{name}: non-finite values (inf)")
    finite = values[finite_mask]
    if non_negative and (finite < 0).any():
        report.issues.append(f"{name}: negative values")
    if kind == "int" and not (finite == finite.round()).all():
        report.issues.append(f"{name}: non-integer values in an integer feature")
    if len(finite):
        report.stats[name] = {
            "min": float(finite.min()),
            "max": float(finite.max()),
            "mean": float(finite.mean()),
        }


def _check_timestamps(
    raw: pd.Series,
    ts_col: str,
    now: pd.Timestamp | None,
    max_staleness: timedelta | None,
    report: ValidationReport,
) -> None:
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    n_bad = int(ts.isna().sum())
    if n_bad:
        report.issues.append(f"{ts_col}: {n_bad} missing or unparseable timestamps")
        ts = ts.dropna()
        if ts.empty:
            return
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    n_future = int((ts > now).sum())
    if n_future:
        report.issues.append(
            f"{ts_col}: {n_future} timestamps in the future (after {now})"
        )
    newest = ts.max()
    report.stats["newest_timestamp"] = str(newest)
    if max_staleness is not None:
        age = now - newest
        report.stats["staleness"] = str(age)
        if age > max_staleness:
            report.issues.append(
                f"stale features: newest row is {age} old (limit {max_staleness})"
            )


def validate_features(
    df: pd.DataFrame,
    spec: FeatureSpec,
    *,
    now: pd.Timestamp | None = None,
    max_staleness: timedelta | None = None,
    require_timestamp: bool = True,
    non_negative: bool = True,
) -> ValidationReport:
    """Check schema, types, nulls, value ranges, duplicates and freshness."""
    report = ValidationReport()
    key, ts_col = spec.entity_key, spec.timestamp_field

    required = [key, *spec.feature_names]
    if require_timestamp:
        required.append(ts_col)
    missing = [c for c in required if c not in df.columns]
    if missing:
        report.issues.append(f"missing columns: {missing}")
        return report

    report.stats["rows"] = int(len(df))
    if df.empty:
        report.issues.append("no rows")
        return report

    if df[key].isna().any():
        report.issues.append(f"{key}: null entity keys")

    for name, kind in spec.features.items():
        _check_feature(df[name], name, kind, non_negative, report)

    subset = [key, ts_col] if require_timestamp else [key]
    n_dup = int(df.duplicated(subset=subset).sum())
    if n_dup:
        report.issues.append(f"{n_dup} duplicate rows for {subset}")

    if require_timestamp:
        _check_timestamps(df[ts_col], ts_col, now, max_staleness, report)
    return report


def compare_offline_online(
    offline: pd.DataFrame,
    online: pd.DataFrame,
    spec: FeatureSpec,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-6,
) -> ValidationReport:
    """Training/serving skew: the same entity must get the same feature values
    from the offline (training) path and the online (serving) path."""
    report = ValidationReport()
    key, feats = spec.entity_key, spec.feature_names
    merged = offline[[key, *feats]].merge(
        online[[key, *feats]], on=key, how="left", suffixes=("_offline", "_online")
    )
    report.stats["entities"] = int(len(merged))
    for name in feats:
        a = pd.to_numeric(merged[f"{name}_offline"], errors="coerce").astype(float)
        b = pd.to_numeric(merged[f"{name}_online"], errors="coerce").astype(float)
        differs = ~np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        n_diff = int(differs.sum())
        report.stats[f"{name}_mismatches"] = n_diff
        if n_diff:
            report.issues.append(
                f"{name}: {n_diff}/{len(merged)} entities differ between "
                "offline (training) and online (serving)"
            )
    return report
