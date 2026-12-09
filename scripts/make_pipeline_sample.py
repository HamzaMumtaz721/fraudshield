from pathlib import Path

import pandas as pd

COLS = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "isFraud"]

df = pd.read_csv("data/raw/paysim.csv", usecols=COLS)
assert len(df) == 6362620, "run this on the original (v1) dataset"
df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
fraud = df[df["isFraud"] == 1]                                # every fraud row
normal = df[df["isFraud"] == 0].sample(60000, random_state=1)
out = pd.concat([fraud, normal]).sort_values("step")
Path("pipelines/kubeflow/data").mkdir(parents=True, exist_ok=True)
out.to_csv("pipelines/kubeflow/data/pipeline_sample.csv.gz", index=False)
print(len(out), "rows;", int(out["isFraud"].sum()), "frauds")
