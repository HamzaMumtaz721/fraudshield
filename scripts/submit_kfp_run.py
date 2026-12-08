import argparse

import kfp

ap = argparse.ArgumentParser(description="Submit the compiled FraudShield pipeline to Kubeflow.")
ap.add_argument("--host", default="http://localhost:8081")
ap.add_argument("--package", default="pipelines/kubeflow/compiled_pipeline.yaml")
ap.add_argument("--mlflow-uri", default="")
ap.add_argument("--run-name", default="fraudshield-cluster-run")
args = ap.parse_args()

client = kfp.Client(host=args.host)
run = client.create_run_from_pipeline_package(
    args.package,
    arguments={"mlflow_uri": args.mlflow_uri},
    run_name=args.run_name,
    experiment_name="fraudshield",
)
print("run id:", run.run_id)
print("open  :", f"{args.host}/#/runs/details/{run.run_id}")
