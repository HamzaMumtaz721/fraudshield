from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

BASE_IMAGE = "fraudshield-pipeline:v1"


@dsl.component(base_image=BASE_IMAGE, install_kfp_package=False)
def train_model(train_set: Input[Dataset], val_set: Input[Dataset], model: Output[Model],
                metrics: Output[Metrics]) -> str:
    """Step B: train every configuration of the grid and keep the best one.

    Returns the best configuration as JSON so the next step can log it.
    """
    import json
    import os
    import sys

    sys.path.insert(0, os.environ.get("PROJECT_DIR", "/app"))
    from src.pipeline import steps

    result = steps.train_candidates(train_set.path, val_set.path, model.path)
    metrics.log_metric("configs_tried", len(result["all"]))
    metrics.log_metric("best_val_pr_auc", result["best"]["val_pr_auc"])
    metrics.log_metric("best_val_recall", result["best"]["val_recall"])
    return json.dumps(result["best"])
