# BentoML serving

Files: `bento_service.py`, `bentofile.yaml`, `scripts/bento_save_model.py`.
BentoML version: see `requirements-bentoml.txt`.

## What it does
- `scripts/bento_save_model.py` stores the deployed model (`artifacts/xgb_full.json` + `meta.json`)
  in the BentoML model store as `fraudshield_xgb` (versioned tag, labels, metadata).
- `bento_service.py` defines the service `fraudshield` with `/predict` (one transaction),
  `/predict_batch` (a list) and `/model_info`. BentoML adds `/healthz`, `/readyz` and `/metrics`.
  It reuses `src/features/preprocessing.py`, so features match training and the FastAPI service.
- `bentoml build` packages code, model and dependencies into a versioned Bento;
  `bentoml containerize` turns it into a Docker image.

## Result
`/predict` on the reference transfer returned risk score 0.9603 with an alert, identical to the
FastAPI service; a PAYMENT in `/predict_batch` came back `not_scored`.

## Relation to the main API
The production path stays FastAPI on ECS. BentoML is demonstrated as an alternative packaging
and serving layer: model versioning in its store, batch endpoint, built-in health and metrics.
Containerization: (write "built" or "skipped: base-image download too slow on this connection").
