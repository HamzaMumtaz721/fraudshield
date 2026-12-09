# Kubeflow Pipelines

Pipeline: `pipelines/kubeflow/pipeline_definition.py` (KFP SDK v2), compiled to
`pipelines/kubeflow/compiled_pipeline.yaml`. Components: `pipelines/kubeflow/components/`.
The logic lives in `src/pipeline/steps.py`, so the same code runs in a container, in the tests
and from a plain script. Container image: `pipelines/kubeflow/Dockerfile`
(`fraudshield-pipeline:v1`). Submission: `scripts/submit_kfp_run.py`.

| Stage | Component | Inputs | Outputs |
|---|---|---|---|
| A | `preprocess_data` | source file path | `train_set`, `val_set`, `test_set` (datasets), row and fraud counts (metrics) |
| B | `train_model` | `train_set`, `val_set` | `model` (artifact), tuning metrics, best configuration (JSON string) |
| C | `evaluate_model` | `model`, `val_set`, `test_set`, best configuration | metrics, decision `pass` or `fail` |
| D | `register_model` | `model` | packaged model (`model.json`, `meta.json`), MLflow registration message |

## How outputs feed later stages
Each artifact output of one task is wired to an input of the next (for example
`prep.outputs["train_set"]` into `train_model`). The decision string from stage C feeds a
condition, `dsl.If(gate.output == "pass")`: stage D runs only for a model that passed the
quality gate, so a failing model is never registered.

## Differences from the Airflow and DVC pipeline
- Airflow trains on the full dataset and registers into `fraudshield-xgb`. This pipeline trains
  on a demo sample (all 8,213 frauds plus 60,000 normal rows) and registers into
  `fraudshield-kubeflow`, so its metrics are not comparable with the real training results.
- The 8-configuration search runs inside one pod; `ParallelFor` is not used.
- Building the serving image is done by GitHub Actions; this pipeline packages and registers.
- MLflow logging is optional per run; if unreachable, the step says so (`mlflow_logged = 0`).

## Results
- Compiled successfully with KFP SDK 2.18.3.
- Step logic tested (`tests/test_pipeline_steps.py`).
- Full A-to-D run inside the container image `fraudshield-pipeline:v1`: val PR-AUC 0.9997,
  test PR-AUC 0.9999, gate pass, model packaged (`evidence/10-kubeflow/container-run-A-to-D.txt`).

## Cluster run
Kubeflow Pipelines 2.18.3 (standalone `env/dev`) was installed on Docker Desktop Kubernetes
(single node, 16 GB laptop). The remote manifests timed out (kustomize's 27-second git fetch),
so the repositories were cloned locally and built with `kubectl kustomize`.

The `env/dev` overlay pulls `:master` images that do not match the 2.18.3 manifests. To get the
control plane running, these fixes were applied by hand:
1. Created the empty `signing-secret` key in `ml-pipeline-ui-tensorboard-proxy`.
2. Changed the `ml-pipeline` and `ml-pipeline-ui` probes from `/apis/v1beta1/healthz` (404) to
   `/apis/v2beta1/healthz`.
3. Created the missing `pipeline-runner.service-account-token` secret.
4. Added a Role giving `pipeline-runner` access to Argo `workflowtasksets` and
   `workflowtaskresults`.

Result: all control-plane pods Running, UI reachable, the compiled pipeline submitted from code
and its graph displayed. The run failed at the first driver node with
`no plugin executed the template`: the newer images run the KFP driver through an Argo executor
plugin that these manifests do not install. Fixing that needs matching image versions, which
was not possible in the time and bandwidth available.

Demonstrated: pipeline defined, compiled, tested, executed A-to-D inside its container image,
and deployed to and scheduled on a Kubeflow cluster. Not demonstrated: steps executing as
Kubeflow pods. Evidence: `evidence/10-kubeflow/`.
