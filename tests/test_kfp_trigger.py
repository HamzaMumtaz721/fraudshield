import pytest

from src.orchestration.trigger_kubeflow import (
    KFP_UNREACHABLE,
    build_run_body,
    find_pipeline_file,
    load_pipeline_spec,
    main,
)

SPEC_YAML = """\
pipelineInfo:
  name: fraudshield-pipeline
root:
  inputDefinitions:
    parameters:
      mlflow_uri:
        parameterType: STRING
"""


@pytest.fixture
def pipeline_file(tmp_path):
    folder = tmp_path / "pipelines" / "kubeflow"
    folder.mkdir(parents=True)
    (folder / "other.yaml").write_text("not: a pipeline\n")
    path = folder / "fraudshield_pipeline.yaml"
    path.write_text(SPEC_YAML)
    return path


def test_finds_compiled_pipeline(pipeline_file, tmp_path):
    assert find_pipeline_file(tmp_path) == pipeline_file


def test_missing_pipeline_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_pipeline_file(tmp_path)


def test_run_body_only_sends_declared_parameters(pipeline_file):
    spec = load_pipeline_spec(pipeline_file)
    body = build_run_body(
        spec, "airflow-test", {"mlflow_uri": "http://mlflow:5000", "unknown": 1}
    )
    assert body["display_name"] == "airflow-test"
    assert body["runtime_config"]["parameters"] == {"mlflow_uri": "http://mlflow:5000"}
    assert body["pipeline_spec"]["pipelineInfo"]["name"] == "fraudshield-pipeline"


def test_empty_parameter_values_are_dropped(pipeline_file):
    spec = load_pipeline_spec(pipeline_file)
    body = build_run_body(spec, "r", {"mlflow_uri": ""})
    assert body["runtime_config"]["parameters"] == {}


def test_unreachable_server_returns_skip_code(pipeline_file):
    code = main(
        ["--host", "http://127.0.0.1:9", "--pipeline-file", str(pipeline_file)]
    )
    assert code == KFP_UNREACHABLE


def test_rejects_non_http_host(pipeline_file):
    assert main(["--host", "file:///etc/passwd", "--pipeline-file", str(pipeline_file)]) == 1


def test_repo_has_compiled_pipeline():
    try:
        path = find_pipeline_file()
    except FileNotFoundError:
        pytest.skip("compiled pipeline YAML is not in the repo")
    assert path.suffix == ".yaml"


def test_dag_runs_kubeflow_after_validation():
    pytest.importorskip("airflow")
    from airflow.models import DagBag

    bag = DagBag(dag_folder="pipelines/airflow/dags", include_examples=False)
    assert not bag.import_errors
    dag = bag.get_dag("fraudshield_training")
    trigger = dag.get_task("trigger_kubeflow_pipeline")
    assert trigger.upstream_task_ids == {"validate_data"}
    assert dag.get_task("train_candidate").upstream_task_ids == {"validate_data"}
