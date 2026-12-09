import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.preprocessing import add_features

MONEY = ["amount", "oldbalanceOrg", "oldbalanceDest", "newbalanceDest", "errorOrig"]
SCORED_TYPES = ["TRANSFER", "CASH_OUT"]
USECOLS = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
           "oldbalanceDest", "newbalanceDest"]
NOT_ENOUGH_DATA_EXIT_CODE = 2
DRIFT_EXIT_CODE = 10


def psi(ref, cur, bins=10):
    """Population stability index of `cur` against `ref` (quantile bins of the reference)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                      # almost constant column: PSI is not meaningful
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-6, None)
    q = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))


def window(df, steps):
    return df[(df["step"] >= steps[0]) & (df["step"] <= steps[1])]


def check(df, ref_steps=(401, 499), cur_steps=(600, 699), psi_threshold=0.1,
          min_columns=2, min_rows=500):
    df = add_features(df[df["type"].isin(SCORED_TYPES)])
    ref, cur = window(df, ref_steps), window(df, cur_steps)
    if len(ref) < min_rows or len(cur) < min_rows:
        raise ValueError(f"not enough rows to compare (reference {len(ref)}, "
                         f"current {len(cur)}, need {min_rows})")
    scores = {c: round(psi(ref[c].to_numpy(), cur[c].to_numpy()), 4) for c in MONEY}
    over = [c for c, v in scores.items() if v > psi_threshold]
    return {"reference_steps": list(ref_steps), "current_steps": list(cur_steps),
            "reference_rows": int(len(ref)), "current_rows": int(len(cur)),
            "psi": scores, "psi_threshold": psi_threshold, "min_columns": min_columns,
            "columns_over_threshold": over, "drift": len(over) >= min_columns}


def main(argv=None):
    ap = argparse.ArgumentParser(description="PSI drift check on the money columns.")
    ap.add_argument("--data", default="replay_drift.csv")
    ap.add_argument("--ref-steps", type=int, nargs=2, default=[401, 499])
    ap.add_argument("--cur-steps", type=int, nargs=2, default=[600, 699])
    ap.add_argument("--out", default="logs/drift_check.json")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.data, usecols=USECOLS)
    try:
        result = check(df, tuple(args.ref_steps), tuple(args.cur_steps))
    except ValueError as e:
        print("DRIFT CHECK COULD NOT RUN:", e)
        return NOT_ENOUGH_DATA_EXIT_CODE
    result["data"] = args.data
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("DRIFT DETECTED" if result["drift"] else "no drift detected")
    return DRIFT_EXIT_CODE if result["drift"] else 0


if __name__ == "__main__":
    sys.exit(main())
