"""Flask version of the FraudShield API (served in production by waitress).

Reuses the model, feature code and request schema of src/serving/app.py, so both
services return identical scores.
"""
import hmac
import logging
import os
import time

from flask import Flask, jsonify, request
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException

from src.serving.app import (FEATURES, IN_SCOPE, META, MODEL, MODEL_FILE, MODEL_SHA256,
                             MODEL_VERSION, THRESHOLD, Transaction, build_features, risk_tier)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("fraudshield.flask")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


def _key_ok():
    """True if no key is configured (local use) or the X-API-Key header matches."""
    key = os.environ.get("API_KEY", "")
    if not key:
        return True
    return hmac.compare_digest(request.headers.get("X-API-Key", "").encode(), key.encode())


@app.errorhandler(HTTPException)
def http_error(e):
    return jsonify(error=e.name, status=e.code), e.code


@app.get("/health")
def health():
    return jsonify(status="ok", model_loaded=True, model_version=MODEL_VERSION)


@app.get("/model-info")
def model_info():
    if not _key_ok():
        return jsonify(error="invalid or missing API key", status=401), 401
    return jsonify(model_version=MODEL_VERSION, model_file=MODEL_FILE, sha256=MODEL_SHA256,
                   threshold=THRESHOLD, features=FEATURES, types_in_scope=sorted(IN_SCOPE),
                   train_steps=META.get("train_steps"), val_steps=META.get("val_steps"),
                   server="flask")


@app.post("/predict")
def predict():
    if not _key_ok():
        return jsonify(error="invalid or missing API key", status=401), 401
    body = request.get_json(silent=True)
    if body is None:
        return jsonify(error="request body must be valid JSON", status=400), 400
    try:
        t = Transaction(**body)
    except ValidationError as e:
        # include_input=False: never echo submitted values back or into logs
        return jsonify(error="validation failed", status=422,
                       details=e.errors(include_input=False, include_url=False)), 422
    except TypeError:
        return jsonify(error="request body must be a JSON object", status=400), 400

    if t.type not in IN_SCOPE:
        log.info("predict type=%s scored=false model=%s", t.type, MODEL_VERSION)
        return jsonify(scored=False, alert=False, risk_tier="not_scored",
                       model_version=MODEL_VERSION,
                       reason="model was trained only on TRANSFER and CASH_OUT")

    t0 = time.perf_counter()
    s = float(MODEL.predict_proba(build_features(t))[:, 1][0])
    alert = s >= THRESHOLD
    # Safe logging: no account ids (never received) and no raw balances
    log.info("predict type=%s score=%.4f alert=%s model=%s latency_ms=%.1f",
             t.type, s, alert, MODEL_VERSION, (time.perf_counter() - t0) * 1000)
    return jsonify(scored=True, risk_score=round(s, 4), alert=alert, risk_tier=risk_tier(s),
                   threshold=THRESHOLD, model_version=MODEL_VERSION)
