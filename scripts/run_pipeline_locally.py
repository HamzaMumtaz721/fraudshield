import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import tempfile
from pathlib import Path

from src.pipeline import steps

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="pipelines/kubeflow/data/pipeline_sample.csv.gz")
ap.add_argument("--mlflow-uri", default="")
args = ap.parse_args()

with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    print("A. preprocess_data")
    report = steps.split_data(args.source, t / "train.csv", t / "val.csv", t / "test.csv")
    print("  ", json.dumps(report))

    print("B. train_model")
    trained = steps.train_candidates(t / "train.csv", t / "val.csv", t / "model")
    print("   configs tried:", len(trained["all"]), "| best:", json.dumps(trained["best"]))

    print("C. evaluate_model")
    r = steps.evaluate_candidate(t / "model", t / "val.csv", t / "test.csv")
    for split in ("val", "test"):
        m = r[split]
        print(f"   {split}: PR-AUC {m['pr_auc']:.4f} recall {m['recall']:.4f} "
              f"missed {m['missed']} false alarms {m['false_alarms']}")
    flat = {f"{s}_{k}": r[s][k] for s in ("val", "test") for k in ("pr_auc", "recall", "cost")}
    print("  ", steps.log_run(args.mlflow_uri, "kubeflow-evaluate-local",
                              trained["best"], flat)[1])
    decision = "pass" if r["gate_passed"] else "fail"
    print("   gate:", decision, r["reasons"])

    if decision == "pass":
        print("D. register_model")
        steps.export_model(t / "model", t / "packaged")
        print("   packaged:", sorted(p.name for p in (t / "packaged").iterdir()))
        print("  ", steps.register_in_mlflow(args.mlflow_uri, t / "model")[1])
    else:
        print("D. register_model skipped (gate failed)")
