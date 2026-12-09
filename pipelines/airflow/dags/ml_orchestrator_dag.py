"""Airflow DAGs for FraudShield: scheduled training, and a drift check that can trigger retraining.

Tasks run the project's own modules in a separate virtualenv (see docker/Dockerfile.airflow),
so the same code runs from the command line, from DVC and from Airflow.

After data validation, the training DAG also submits the compiled Kubeflow pipeline
(src.orchestration.trigger_kubeflow). If Kubeflow Pipelines is not reachable, that task
is skipped and training continues.
"""
import os
import subprocess
from datetime import timedelta

import pendulum
from airflow.decorators import dag, task
from airflow.exceptions import AirflowFailException, AirflowSkipException
from airflow.models.param import Param
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

PROJECT = os.environ.get("PROJECT_DIR", "/opt/airflow/project")
PYTHON = os.environ.get("PIPELINE_PYTHON", "/home/airflow/mlvenv/bin/python")

# Exit codes used by the project modules
VALIDATION_FAILED = 2   # src.data.prepare (bad data), src.monitoring.drift_check (too few rows)
GATE_FAILED = 3         # src.models.train and src.models.promote (quality gate)
KFP_UNREACHABLE = 4     # src.orchestration.trigger_kubeflow
KFP_REJECTED = 1        # src.orchestration.trigger_kubeflow
DRIFT_DETECTED = 10     # src.monitoring.drift_check

CONFIGS = ["configs/model_params.yaml", "configs/strict_gate.yaml"]
# A future start date: unpausing a DAG does not start a scheduled run immediately.
FIRST_RUN = pendulum.datetime(2026, 12, 1, tz="UTC")

DEFAULT_ARGS = {"owner": "mlops", "retries": 2, "retry_delay": timedelta(minutes=1)}


def run_step(module_args, ok_codes=(0,), fail_codes=None):
    """Run `python -m <module> ...` and stream its output into the Airflow task log.

    Exit codes in `ok_codes` are returned. Codes in `fail_codes` are deliberate decisions
    (bad data, failed quality gate): the task fails at once and is NOT retried.
    Any other code is treated as a crash, so Airflow retries the task.
    """
    fail_codes = fail_codes or {}
    cmd = [PYTHON, "-u", "-m", *module_args]
    print("running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=PROJECT, env={**os.environ, "PYTHONPATH": PROJECT},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
    code = proc.wait()
    if code in ok_codes:
        return code
    if code in fail_codes:
        raise AirflowFailException(fail_codes[code])
    raise RuntimeError(f"{module_args[0]} crashed with exit code {code}")


@dag(
    dag_id="fraudshield_training",
    description="Validate data, tune and train with MLflow, apply the quality gate, "
                "compare the candidate with the champion, and submit the Kubeflow pipeline",
    schedule="0 3 * * 0",              # Sundays 03:00 UTC
    start_date=FIRST_RUN,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={
        "max_train_rows": Param(0, type="integer", minimum=0,
                                description="0 = all training rows. Use 100000 for a quick run."),
        "config": Param(CONFIGS[0], type="string", enum=CONFIGS,
                        description="strict_gate.yaml has an impossible gate, to show a blocked run."),
        "run_kubeflow": Param(True, type="boolean",
                              description="Also submit the Kubeflow pipeline after validation. "
                                          "Skipped automatically if Kubeflow is not reachable."),
    },
    tags=["fraudshield", "training"],
)
def fraudshield_training():
    @task
    def validate_data():
        run_step(["src.data.prepare", "--check-only"],
                 fail_codes={VALIDATION_FAILED: "Raw data failed validation (see the log above). "
                                                "Nothing was trained."})

    @task
    def train_candidate(**context):
        params = context["params"]
        args = ["src.models.train", "--config", params["config"]]
        if int(params["max_train_rows"]) > 0:
            args += ["--max-train-rows", str(int(params["max_train_rows"]))]
        run_step(args, fail_codes={GATE_FAILED: "No model passed the quality gate. Nothing was "
                                                "registered and the pipeline stops here."})

    @task
    def compare_with_champion(**context):
        run_step(["src.models.promote", "promote", "--config", context["params"]["config"]],
                 fail_codes={GATE_FAILED: "The candidate failed the quality gate and was rejected."})

    @task(retries=0)
    def trigger_kubeflow_pipeline(**context):
        if not context["params"]["run_kubeflow"]:
            raise AirflowSkipException("run_kubeflow is off for this run.")
        run_name = f"airflow-{context['ts_nodash']}"
        code = run_step(["src.orchestration.trigger_kubeflow", "--run-name", run_name],
                        ok_codes=(0, KFP_UNREACHABLE),
                        fail_codes={KFP_REJECTED: "Kubeflow rejected the pipeline run "
                                                  "(see the log above)."})
        if code == KFP_UNREACHABLE:
            raise AirflowSkipException("Kubeflow Pipelines is not reachable; the Kubeflow run "
                                       "was skipped and training continues.")

    validated = validate_data()
    validated >> train_candidate() >> compare_with_champion()
    validated >> trigger_kubeflow_pipeline()


fraudshield_training()


@dag(
    dag_id="fraudshield_drift_check",
    description="Compare a recent window with the reference window; "
                "trigger retraining when the money columns drift",
    schedule="@daily",
    start_date=FIRST_RUN,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={
        "data_file": Param("replay_drift.csv", type="string",
                           enum=["replay.csv", "replay_drift.csv"],
                           description="replay_drift.csv has the injected drift from step 600."),
        "max_train_rows": Param(0, type="integer", minimum=0,
                                description="Passed on to the training DAG."),
    },
    render_template_as_native_obj=True,
    tags=["fraudshield", "monitoring"],
)
def fraudshield_drift_check():
    @task.short_circuit
    def drift_detected(**context):
        code = run_step(["src.monitoring.drift_check", "--data", context["params"]["data_file"]],
                        ok_codes=(0, DRIFT_DETECTED),
                        fail_codes={VALIDATION_FAILED: "Not enough rows in the reference or "
                                                       "current window to compare."})
        return code == DRIFT_DETECTED

    trigger = TriggerDagRunOperator(
        task_id="trigger_retraining",
        trigger_dag_id="fraudshield_training",
        conf={"max_train_rows": "{{ params.max_train_rows }}"},
        # SequentialExecutor has one worker slot: waiting here would block the training run.
        wait_for_completion=False,
    )
    drift_detected() >> trigger


fraudshield_drift_check()
