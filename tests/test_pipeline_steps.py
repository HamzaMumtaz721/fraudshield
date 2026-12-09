from pathlib import Path

import pandas as pd
import pytest

from src.data.validation import DataValidationError
from src.pipeline import steps

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "pipelines" / "kubeflow" / "data" / "pipeline_sample.csv.gz"
CONFIG = str(ROOT / "configs" / "model_params.yaml")
SMALL_GRID = {"max_depth": [4], "learning_rate": [0.3], "pos_weight_mode": ["full"]}

pytestmark = pytest.mark.skipif(not SAMPLE.exists(), reason="pipeline sample not present")


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("pipeline")
    report = steps.split_data(str(SAMPLE), d / "train.csv", d / "val.csv", d / "test.csv", CONFIG)
    trained = steps.train_candidates(d / "train.csv", d / "val.csv", d / "model", CONFIG,
                                     grid=SMALL_GRID, n_estimators=40)
    evaluated = steps.evaluate_candidate(d / "model", d / "val.csv", d / "test.csv", CONFIG)
    return d, report, trained, evaluated


def test_split_creates_three_sets_with_frauds(pipeline_run):
    d, report, _, _ = pipeline_run
    for name in ("train", "val", "test"):
        assert (d / f"{name}.csv").exists()
        assert report[name]["frauds"] > 0 and report[name]["rows"] > report[name]["frauds"]


def test_splits_are_separated_in_time(pipeline_run):
    d, _, _, _ = pipeline_run
    train, val, test = (pd.read_csv(d / f"{n}.csv") for n in ("train", "val", "test"))
    assert train["step"].max() < val["step"].min() <= val["step"].max() < test["step"].min()


def test_training_writes_a_loadable_model(pipeline_run):
    d, _, trained, _ = pipeline_run
    assert trained["best"]["val_pr_auc"] > 0.5
    model = steps.load_model(d / "model")
    val = pd.read_csv(d / "val.csv")
    proba = model.predict_proba(val[steps._cfg(CONFIG)["features"]])[:, 1]
    assert len(proba) == len(val) and proba.min() >= 0 and proba.max() <= 1


def test_evaluation_returns_a_gate_decision(pipeline_run):
    _, _, _, evaluated = pipeline_run
    assert isinstance(evaluated["gate_passed"], bool)
    assert {"val", "test", "reasons"} <= set(evaluated)
    for split in ("val", "test"):
        assert 0 <= evaluated[split]["recall"] <= 1


def test_export_writes_model_and_meta(pipeline_run, tmp_path):
    d, _, _, _ = pipeline_run
    steps.export_model(d / "model", tmp_path / "out", CONFIG)
    assert (tmp_path / "out" / "model.json").exists()
    assert (tmp_path / "out" / "meta.json").exists()


def test_bad_data_stops_the_pipeline(tmp_path):
    bad = pd.read_csv(SAMPLE).head(50)
    bad.loc[0, "amount"] = -1.0
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(DataValidationError, match="negative"):
        steps.split_data(str(tmp_path / "bad.csv"), tmp_path / "a.csv", tmp_path / "b.csv",
                         tmp_path / "c.csv", CONFIG)


def test_mlflow_is_skipped_cleanly_without_a_uri():
    ok, message = steps.log_run("", "x", {}, {})
    assert ok is False and "skipped" in message
