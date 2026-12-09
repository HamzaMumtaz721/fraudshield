# FraudShield

End-to-end MLOps project: fraud detection on the PaySim dataset.

## Run the API
    pip install -r requirements.txt
    uvicorn src.serving.app:app --log-level warning
Open http://127.0.0.1:8000/docs

## Run tests
    python -m pytest -q

## Docker
    docker build -f docker/Dockerfile.api -t fraudshield .
    docker run -p 8000:8000 fraudshield

## Layout
- `src/` modules: `features/`, `models/`, `serving/`, `monitoring/`
- `tests/` pytest suite
- `scripts/` analysis and simulation scripts (run from the project root)
- `artifacts/` trained model files and metadata
- `docker/` Dockerfiles
## API
| Endpoint | Purpose |
|---|---|
| GET /health | Application health |
| GET /model-info | Model version, SHA-256, threshold, features |
| POST /predict | Score one transaction (`/score` is an alias) |
| GET /metrics | Prometheus metrics |
| GET /stats | JSON counters |

## Monitoring stack (Docker Compose)
    cp .env.example .env   # then set GRAFANA_ADMIN_PASSWORD
    docker compose up -d --build
- API: http://127.0.0.1:8000
- Prometheus: http://127.0.0.1:9090 (alerts at /alerts)
- Grafana: http://127.0.0.1:3000 (login: admin / password from .env)
Alert rules: `monitoring/alert_rules.yml` (APIDown, HighErrorRate, HighLatencyP95, DataQualityFailures).
Cleanup: `docker compose down`
## Tests and quality gates
    pip install -r requirements-dev.txt
    python -m pytest -q --cov=src      # unit, data, model, API, integration, regression tests
    ruff check .                       # lint
    bandit -r src -ll                  # static security scan
    pip-audit -r requirements.txt      # dependency vulnerability scan
CI (`.github/workflows/ci.yml`) runs lint, tests and security scans in parallel; the Docker
build and container smoke test run only after all three pass.
## Kubeflow
See `docs/kubeflow.md`. Compile: `python -m pipelines.kubeflow.pipeline_definition`
(in an environment with `kfp` installed).
## Feature store (Feast)
See `docs/feast.md`. Build features, register them and run the demo:
    python scripts/feast_build_features.py
    cd feature_repo; feast apply; cd ..
    python scripts/feast_demo.py

## Airflow
    $env:GIT_COMMIT = (git rev-parse HEAD)
    docker compose --profile airflow up -d --build airflow
UI: http://127.0.0.1:8080 (admin / password from .env). See `docs/airflow.md`.
