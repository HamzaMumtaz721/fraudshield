# Airflow orchestration

Airflow 2.10.5 runs in one container (`docker compose --profile airflow up -d airflow`,
UI at http://127.0.0.1:8080). DAG file: `pipelines/airflow/dags/ml_orchestrator_dag.py`.

## DAGs
**fraudshield_training** (Sundays 03:00 UTC, or triggered manually)
1. `validate_data`: schema and quality checks on the raw dataset.
2. `train_candidate`: tuning and training, every run logged to MLflow; fails if no model passes
   the quality gate.
3. `compare_with_champion`: compares the candidate with the deployed model on predefined
   criteria; promotes it in the registry only if it passes the gate and is not worse.

**fraudshield_drift_check** (daily, or manual)
`drift_detected` computes PSI on the money columns between a reference window and a recent
window (alarm when 2 or more columns exceed 0.1). If drift is found, `trigger_retraining`
starts the training DAG; otherwise the trigger task is skipped.

## Retries, failures and logs
- Crashes (for example a dropped connection) are retried 2 times, 1 minute apart.
- Deliberate decisions are not retried: bad data (exit code 2) and a failed quality gate
  (exit code 3) fail the task at once, and downstream tasks do not run.
- Each task streams its output into the Airflow task log; MLflow holds the experiment records.

## Automated and manual steps
| Step | |
|---|---|
| Schedule, validation, training, gate, comparison, registry promotion | automated |
| Rebuilding and redeploying the API with the promoted model | manual, after review |
| Overriding a failed champion comparison | manual, `--manual-approve` with a written reason; never overrides the quality gate |

## Limitations
- SQLite and SequentialExecutor: one task at a time; fine for a demo, not for production.
- The drift check compares two windows of the same simulated replay file. In production the
  reference would be the training data and the current window recent logged requests.
- The pipeline retrains on the same static dataset, so a scheduled run mostly reproduces the
  existing candidate. New data would need a new dataset version (DVC).
- Training and promotion each load the full 6.3M-row dataset and need memory in Docker Desktop.
- Promotion changes the registry and `artifacts/registry.json`; the API image must be rebuilt
  and redeployed to serve the promoted model.