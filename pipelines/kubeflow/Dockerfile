FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pipelines/kubeflow/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY src ./src
COPY configs ./configs
COPY pipelines ./pipelines
COPY scripts/run_pipeline_locally.py ./scripts/
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT PROJECT_DIR=/app PYTHONPATH=/app
