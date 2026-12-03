from src.models.evaluate import evaluate, passes_gate

GATE = {"min_val_pr_auc": 0.99, "min_val_recall": 0.95}


def test_gate_passes_a_good_model():
    ok, reasons = passes_gate({"pr_auc": 0.995, "recall": 0.97}, GATE)
    assert ok and reasons == []


def test_gate_blocks_low_pr_auc():
    ok, reasons = passes_gate({"pr_auc": 0.98, "recall": 0.97}, GATE)
    assert not ok and "PR-AUC" in reasons[0]


def test_gate_blocks_low_recall():
    ok, reasons = passes_gate({"pr_auc": 0.995, "recall": 0.90}, GATE)
    assert not ok and "recall" in reasons[0]


def test_gate_reports_every_failure():
    ok, reasons = passes_gate({"pr_auc": 0.5, "recall": 0.1}, GATE)
    assert not ok and len(reasons) == 2


def test_gate_accepts_values_exactly_on_the_limit():
    ok, _ = passes_gate({"pr_auc": 0.99, "recall": 0.95}, GATE)
    assert ok


def test_evaluate_counts_and_cost():
    y = [1, 1, 0, 0, 0]
    p = [0.95, 0.50, 0.95, 0.10, 0.20]
    amount = [100.0, 200.0, 50.0, 10.0, 10.0]
    m = evaluate(y, p, amount, threshold=0.9, review_cost=50)
    assert (m["alerts"], m["missed"], m["false_alarms"]) == (2, 1, 1)
    assert m["recall"] == 0.5 and m["precision"] == 0.5
    assert m["cost"] == 200.0 + 50 * 1       # missed fraud amount + one review fee
