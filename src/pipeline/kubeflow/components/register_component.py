from kfp import dsl
from kfp.dsl import Input, Model, Output

BASE_IMAGE = "fraudshield-pipeline:v1"


@dsl.component(base_image=BASE_IMAGE, install_kfp_package=False)
def register_model(model: Input[Model], packaged: Output[Model], mlflow_uri: str = "") -> str:
    """Step D: package the approved model and register it as 'candidate' in MLflow."""
    import os
    import sys

    sys.path.insert(0, os.environ.get("PROJECT_DIR", "/app"))
    from src.pipeline import steps

    steps.export_model(model.path, packaged.path)       # a directory: model.json + meta.json
    ok, message = steps.register_in_mlflow(mlflow_uri, model.path)
    print(message)
    return message
