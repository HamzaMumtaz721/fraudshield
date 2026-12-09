from kfp import dsl
from kfp.dsl import Dataset, Metrics, Output

BASE_IMAGE = "fraudshield-pipeline:v1"


@dsl.component(base_image=BASE_IMAGE, install_kfp_package=False)
def preprocess_data(source_csv: str, train_set: Output[Dataset], val_set: Output[Dataset],
                    test_set: Output[Dataset], report: Output[Metrics]):
    """Step A: validate the raw data, build features, split by time."""
    import os
    import sys

    sys.path.insert(0, os.environ.get("PROJECT_DIR", "/app"))
    from src.pipeline import steps

    result = steps.split_data(source_csv, train_set.path, val_set.path, test_set.path)
    for part, counts in result.items():
        report.log_metric(f"{part}_rows", counts["rows"])
        report.log_metric(f"{part}_frauds", counts["frauds"])
