from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

BASE_IMAGE = "fraudshield-pipeline:v1"


@dsl.component(base_image=BASE_IMAGE, install_kfp_package=False)
def evaluate_model(model: Input[Model], val_set: Input[Dataset], test_set: Input[Dataset],
                   best_config_json: str, metrics: Output[Metrics],
                   mlflow_uri: str = "") -> str:
    """Step C: apply the quality gate. Returns 'pass' or 'fail'."""
    import json
    import os
    import sys

    sys.path.insert(0, os.environ.get("PROJECT_DIR", "/app"))
    from src.pipeline import steps

    r = steps.evaluate_candidate(model.path, val_set.path, test_set.path)
    flat = {}
    for split in ("val", "test"):
        for key in ("pr_auc", "recall", "precision", "missed", "false_alarms", "cost"):
            flat[f"{split}_{key}"] = r[split][key]
            metrics.log_metric(f"{split}_{key}", r[split][key])
    decision = "pass" if r["gate_passed"] else "fail"
    ok, message = steps.log_run(mlflow_uri, "kubeflow-evaluate",
                                json.loads(best_config_json), flat,
                                {"gate_passed": str(r["gate_passed"])})
    print(message)
    print("gate:", decision, r["reasons"])
    metrics.log_metric("mlflow_logged", 1 if ok else 0)
    return decision
