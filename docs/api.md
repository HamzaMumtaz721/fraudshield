## Flask version (rubric: production Flask server)
`src/serving/flask_app.py` exposes the same three endpoints (`/health`, `/model-info`,
`/predict`) with the same validation, API-key check and model. Errors return JSON: 400 (invalid
JSON), 401 (key), 404, 405, 422 (validation, without echoing input values). It runs under
**waitress** (production WSGI server) in `docker/Dockerfile.flask` as a non-root user, and in
Compose as `flask-api` on port 8001. Tests: `tests/test_flask_api.py`. FastAPI (`src/serving/app.py`)
remains the service deployed to AWS and Kubernetes; both share one model and feature module.