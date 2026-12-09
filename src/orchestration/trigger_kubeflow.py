"""Submit the compiled Kubeflow pipeline to a KFP server over its REST API.

Called by the Airflow training DAG after data validation. It needs only the
standard library and PyYAML, so it runs in the Airflow task virtualenv without
the kfp SDK.

Exit codes: 0 = run submitted, 4 = KFP server not reachable (task is skipped),
1 = the server rejected the run.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_HOST = "http://host.docker.internal:8080"
KFP_UNREACHABLE = 4


def find_pipeline_file(root: Path = PROJECT, explicit: str | None = None) -> Path:
    """Return the compiled pipeline YAML (explicit path, or auto-detected)."""
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = Path(root) / path
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    for path in sorted((Path(root) / "pipelines" / "kubeflow").glob("*.yaml")):
        if "pipelineInfo" in path.read_text(encoding="utf-8", errors="ignore"):
            return path
    raise FileNotFoundError(
        "no compiled pipeline (*.yaml containing pipelineInfo) in pipelines/kubeflow"
    )


def load_pipeline_spec(path: Path) -> dict:
    import yaml

    docs = [d for d in yaml.safe_load_all(Path(path).read_text(encoding="utf-8")) if d]
    if not docs:
        raise ValueError(f"{path} is empty")
    return docs[0]


def pipeline_parameters(spec: dict) -> set[str]:
    root = spec.get("root", {}) or {}
    params = (root.get("inputDefinitions", {}) or {}).get("parameters", {}) or {}
    return set(params)


def build_run_body(
    spec: dict,
    run_name: str,
    values: dict[str, object],
    experiment_id: str | None = None,
) -> dict:
    """Request body for POST /apis/v2beta1/runs. Only parameters the
    pipeline actually declares are sent."""
    accepted = pipeline_parameters(spec)
    params = {k: v for k, v in values.items() if k in accepted and v not in (None, "")}
    body: dict[str, object] = {
        "display_name": run_name,
        "pipeline_spec": spec,
        "runtime_config": {"parameters": params},
    }
    if experiment_id:
        body["experiment_id"] = experiment_id
    return body


def _request(url: str, data: dict | None = None, timeout: float = 10) -> dict:
    payload = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 - http(s) only
        text = resp.read().decode() or "{}"
    return json.loads(text)


def is_reachable(host: str) -> bool:
    try:
        _request(f"{host}/apis/v2beta1/healthz", timeout=5)
    except urllib.error.HTTPError:
        return True  # the server answered, even if with an error code
    except (urllib.error.URLError, OSError):
        return False
    except ValueError:
        return True  # answered with non-JSON
    return True


def main(argv: list[str] | None = None) -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("KFP_HOST", DEFAULT_HOST))
    parser.add_argument("--pipeline-file", default=os.environ.get("KFP_PIPELINE_FILE"))
    parser.add_argument("--run-name", default=f"airflow-{stamp}")
    parser.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--experiment-id", default=os.environ.get("KFP_EXPERIMENT_ID"))
    args = parser.parse_args(argv)

    host = args.host.rstrip("/")
    if not host.startswith(("http://", "https://")):
        print(f"KFP host must start with http:// or https://, got {host!r}")
        return 1

    path = find_pipeline_file(explicit=args.pipeline_file)
    spec = load_pipeline_spec(path)
    name = spec.get("pipelineInfo", {}).get("name", "?")
    print(f"Pipeline {name} from {path}")
    print(f"Parameters declared: {sorted(pipeline_parameters(spec))}")

    if not is_reachable(host):
        print(f"Kubeflow Pipelines is not reachable at {host}; skipping the submission.")
        return KFP_UNREACHABLE

    values = {"mlflow_uri": args.mlflow_uri, "run_name": args.run_name}
    body = build_run_body(spec, args.run_name, values, args.experiment_id)
    try:
        run = _request(f"{host}/apis/v2beta1/runs", data=body, timeout=30)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        print(f"Kubeflow rejected the run: HTTP {exc.code}: {detail}")
        return 1
    except (urllib.error.URLError, OSError) as exc:
        print(f"Kubeflow became unreachable while submitting: {exc}")
        return KFP_UNREACHABLE

    run_id = run.get("run_id", "?")
    print(f"Submitted Kubeflow run {run_id} ({args.run_name}), state {run.get('state')}")
    print(f"UI: {host}/#/runs/details/{run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
