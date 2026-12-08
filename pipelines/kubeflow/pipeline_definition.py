from kfp import compiler, dsl

from pipelines.kubeflow.components.evaluate_component import evaluate_model
from pipelines.kubeflow.components.preprocess_component import preprocess_data
from pipelines.kubeflow.components.register_component import register_model
from pipelines.kubeflow.components.train_component import train_model

DEFAULT_SOURCE = "/app/pipelines/kubeflow/data/pipeline_sample.csv.gz"


@dsl.pipeline(
    name="fraudshield-training",
    description="Split, train and tune, apply the quality gate, register the model only if it passes.",
)
def fraudshield_pipeline(source_csv: str = DEFAULT_SOURCE, mlflow_uri: str = ""):
    prep = preprocess_data(source_csv=source_csv)
    prep.set_caching_options(False)

    trained = train_model(train_set=prep.outputs["train_set"], val_set=prep.outputs["val_set"])
    trained.set_caching_options(False)

    gate = evaluate_model(model=trained.outputs["model"], val_set=prep.outputs["val_set"],
                          test_set=prep.outputs["test_set"], best_config_json=trained.outputs["Output"],
                          mlflow_uri=mlflow_uri)
    gate.set_caching_options(False)

    with dsl.If(gate.outputs["Output"] == "pass", name="gate-passed"):
        registered = register_model(model=trained.outputs["model"], mlflow_uri=mlflow_uri)
        registered.set_caching_options(False)


if __name__ == "__main__":
    compiler.Compiler().compile(fraudshield_pipeline,
                                package_path="pipelines/kubeflow/compiled_pipeline.yaml")
    print("compiled pipelines/kubeflow/compiled_pipeline.yaml")
