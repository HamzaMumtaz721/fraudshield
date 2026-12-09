"""Pipeline steps as plain functions.

The Kubeflow components call these inside their containers; the tests and
scripts/run_pipeline_locally.py call them directly.
"""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from src.data.validation import validate
from src.features.preprocessing import add_features
from src.models.evaluate import evaluate, passes_gate

CONFIG = "configs/model_params.yaml"
RAW_COLS = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest", "isFraud"]
MLFLOW_EXPERIMENT = "fraudshield-kubeflow"
MLFLOW_MODEL = "fraudshield-kubeflow"


def _cfg(config_path):
    return yaml.safe_load(open(config_path))


def split_data(source_csv, train_path, val_path, test_path, config_path=CONFIG):
    """Step A: validate, add features, split by time. Raises if the data is bad."""
    cfg = _cfg(config_path)["data"]
    df = pd.read_csv(source_csv, usecols=RAW_COLS)
    validate(df)
    df = add_features(df[df["type"].isin(cfg["types_in_scope"])])
    report = {}
    for name, key, path in (("train", "train_steps", train_path),
                            ("val", "val_steps", val_path),
                            ("test", "test_steps", test_path)):
        lo, hi = cfg[key]
        part = df[(df["step"] >= lo) & (df["step"] <= hi)]
        if part["isFraud"].sum() == 0:
            raise ValueError(f"the {name} split contains no fraud rows")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(path, index=False)
        report[name] = {"rows": int(len(part)), "frauds": int(part["isFraud"].sum())}
    return report


def load_model(model_path):
    model = xgb.XGBClassifier()
    model.load_model(str(model_path))
    return model


def train_candidates(train_path, val_path, model_path, config_path=CONFIG,
                     grid=None, n_estimators=None):
    """Step B: train every configuration of the grid, keep the best by validation PR-AUC."""
    cfg = _cfg(config_path)
    feats = cfg["features"]
    thr, fee = cfg["evaluation"]["threshold"], cfg["evaluation"]["review_cost"]
    s = cfg["search"]
    grid = grid or s["grid"]
    train, val = pd.read_csv(train_path), pd.read_csv(val_path)
    n_pos = int((train["isFraud"] == 1).sum())
    base_w = (len(train) - n_pos) / n_pos

    results, best = [], None
    for depth, lr, mode in itertools.product(grid["max_depth"], grid["learning_rate"],
                                             grid["pos_weight_mode"]):
        weight = base_w if mode == "full" else float(np.sqrt(base_w))
        model = xgb.XGBClassifier(
            n_estimators=n_estimators or s["base"]["n_estimators"], max_depth=depth,
            learning_rate=lr, scale_pos_weight=weight, tree_method="hist",
            eval_metric="aucpr", early_stopping_rounds=s["base"]["early_stopping_rounds"],
            n_jobs=-1, random_state=s["base"]["random_state"])
        model.fit(train[feats], train["isFraud"],
                  eval_set=[(val[feats], val["isFraud"])], verbose=False)
        m = evaluate(val["isFraud"], model.predict_proba(val[feats])[:, 1],
                     val["amount"], thr, fee)
        row = {"max_depth": depth, "learning_rate": lr, "pos_weight_mode": mode,
               "val_pr_auc": round(m["pr_auc"], 4), "val_recall": round(m["recall"], 4),
               "val_cost": m["cost"]}
        results.append(row)
        key = (row["val_pr_auc"], -m["cost"])        # ties broken by lower cost
        if best is None or key > best[0]:
            best = (key, model, row)

    _, model, row = best
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    return {"best": row, "all": results}


def evaluate_candidate(model_path, val_path, test_path, config_path=CONFIG):
    """Step C: score the model and apply the quality gate (validation data only)."""
    cfg = _cfg(config_path)
    feats = cfg["features"]
    thr, fee = cfg["evaluation"]["threshold"], cfg["evaluation"]["review_cost"]
    model = load_model(model_path)
    out = {}
    for name, path in (("val", val_path), ("test", test_path)):
        d = pd.read_csv(path)
        out[name] = evaluate(d["isFraud"], model.predict_proba(d[feats])[:, 1],
                             d["amount"], thr, fee)
    ok, reasons = passes_gate(out["val"], cfg["gate"])
    return {"val": out["val"], "test": out["test"], "gate_passed": ok, "reasons": reasons}


def export_model(model_path, out_dir, config_path=CONFIG, extra=None):
    """Step D: package the approved model (model.json + meta.json)."""
    cfg = _cfg(config_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    load_model(model_path).save_model(str(out / "model.json"))
    meta = {"features": cfg["features"], "threshold": cfg["evaluation"]["threshold"],
            **(extra or {})}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _log_model(mlflow_xgboost, model):
    try:
        return mlflow_xgboost.log_model(model, name="model")
    except TypeError:                          # older MLflow versions
        return mlflow_xgboost.log_model(model, artifact_path="model")


def log_run(tracking_uri, run_name, params, metrics, tags=None):
    """Log a run to MLflow if a tracking URI was given. Returns (ok, message)."""
    if not tracking_uri:
        return False, "MLflow skipped: no tracking URI was given"
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({"pipeline": "kubeflow",
                             "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
                             **(tags or {})})
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        return True, "MLflow: run logged to " + tracking_uri
    except Exception as e:
        return False, f"MLflow FAILED ({type(e).__name__}: {e})"


def register_in_mlflow(tracking_uri, model_path, tags=None):
    """Log the model and register it as 'candidate'. Returns (ok, message)."""
    if not tracking_uri:
        return False, "MLflow skipped: no tracking URI was given"
    try:
        import mlflow
        import mlflow.xgboost
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name="register-candidate"):
            mlflow.set_tags({"pipeline": "kubeflow",
                             "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
                             **(tags or {})})
            info = _log_model(mlflow.xgboost, load_model(model_path))
        version = mlflow.register_model(info.model_uri, MLFLOW_MODEL)
        MlflowClient().set_registered_model_alias(MLFLOW_MODEL, "candidate", version.version)
        return True, f"MLflow: registered {MLFLOW_MODEL} version {version.version} (alias candidate)"
    except Exception as e:
        return False, f"MLflow FAILED ({type(e).__name__}: {e})"
