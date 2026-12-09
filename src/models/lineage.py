"""Collect the data, feature and code versions behind a model and log them
to MLflow, so every run can be traced back to exactly what produced it."""

from __future__ import annotations

import hashlib
import os
import subprocess  # nosec B404 - only runs fixed git commands
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {
    ".git",
    ".dvc",
    ".venv",
    "venv",
    "node_modules",
    "mlruns",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
}


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(  # nosec B603 B607 - fixed args, no shell
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _sha256_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def dvc_versions(root: Path = REPO_ROOT) -> dict[str, str]:
    """Map each DVC-tracked output to its md5, read from the .dvc files."""
    import yaml

    root = Path(root)
    versions: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if not name.endswith(".dvc"):
                continue
            path = Path(dirpath) / name
            try:
                data = yaml.safe_load(path.read_text()) or {}
            except (OSError, yaml.YAMLError):
                continue
            for out in data.get("outs", []) or []:
                target = Path(os.path.normpath(path.parent / out.get("path", "")))
                try:
                    rel = target.relative_to(root).as_posix()
                except ValueError:
                    rel = target.as_posix()
                versions[rel] = str(out.get("md5") or out.get("etag") or "")
    return versions


def collect_lineage(root: Path = REPO_ROOT) -> dict[str, str]:
    root = Path(root)
    tags: dict[str, str] = {}

    commit = _git(["rev-parse", "HEAD"], root)
    if commit:
        tags["git.commit"] = commit
        tags["git.branch"] = _git(["rev-parse", "--abbrev-ref", "HEAD"], root) or ""
        status = _git(["status", "--porcelain", "--untracked-files=no"], root)
        tags["git.dirty"] = str(bool(status))

    for rel, md5 in dvc_versions(root).items():
        tags[f"data.{rel}.md5"] = md5
    lock = root / "dvc.lock"
    if lock.exists():
        tags["data.dvc_lock.sha256"] = _sha256_files([lock])

    repo = root / "feature_repo"
    if repo.is_dir():
        files = [p for p in repo.glob("*") if p.suffix in {".py", ".yaml", ".yml"}]
        if files:
            tags["features.repo_hash"] = _sha256_files(files)
        try:
            import feast

            from src.features.feature_validation import load_feature_spec

            spec = load_feature_spec(repo)
            tags["features.view"] = spec.view_name
            tags["features.service"] = spec.service_name
            tags["features.names"] = ",".join(spec.feature_names)
            tags["features.feast_version"] = feast.__version__
        except Exception as exc:  # feast is optional in the training env
            tags["features.view"] = f"unavailable ({type(exc).__name__})"
    return tags


def log_lineage(root: Path = REPO_ROOT) -> dict[str, str]:
    """Log lineage tags plus lineage/lineage.json to the active MLflow run."""
    import mlflow

    tags = collect_lineage(root)
    mlflow.set_tags(tags)
    mlflow.log_dict(tags, "lineage/lineage.json")
    return tags
