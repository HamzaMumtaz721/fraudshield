import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift_check import DRIFT_EXIT_CODE, check, main


def frame(rng, steps, n, scale=1.0):
    amount = rng.lognormal(10, 1, n) * scale
    old_orig = amount * rng.uniform(1.0, 3.0, n)
    old_dest = rng.lognormal(10, 1.5, n) * scale
    return pd.DataFrame({
        "step": rng.integers(steps[0], steps[1] + 1, n),
        "type": rng.choice(["TRANSFER", "CASH_OUT"], n),
        "amount": amount,
        "oldbalanceOrg": old_orig,
        "newbalanceOrig": old_orig - amount,
        "oldbalanceDest": old_dest,
        "newbalanceDest": old_dest + amount,
    })


def both(current_scale):
    rng = np.random.default_rng(0)
    return pd.concat([frame(rng, (401, 499), 3000),
                      frame(rng, (600, 699), 3000, current_scale)])


def test_no_drift_when_distributions_match():
    assert check(both(1.0))["drift"] is False


def test_drift_when_money_columns_double():
    result = check(both(2.0))
    assert result["drift"] is True
    assert "amount" in result["columns_over_threshold"]


def test_too_few_rows_raises():
    with pytest.raises(ValueError, match="not enough rows"):
        check(both(1.0).head(10))


def test_cli_exit_codes(tmp_path):
    out = str(tmp_path / "out.json")
    clean, drifted = tmp_path / "clean.csv", tmp_path / "drifted.csv"
    both(1.0).to_csv(clean, index=False)
    both(2.0).to_csv(drifted, index=False)
    assert main(["--data", str(clean), "--out", out]) == 0
    assert main(["--data", str(drifted), "--out", out]) == DRIFT_EXIT_CODE
