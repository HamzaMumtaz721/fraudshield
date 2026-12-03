from pathlib import Path

import pandas as pd

COLS = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "isFraud"]

df = pd.read_csv("data/raw/paysim.csv", usecols=COLS)
assert len(df) == 6362620, "run this on the original (v1) dataset"
df = df[(df["step"] >= 401) & df["type"].isin(["TRANSFER", "CASH_OUT"])]
fraud = df[df["isFraud"] == 1].sample(300, random_state=1)
normal = df[df["isFraud"] == 0].sample(700, random_state=1)
out = pd.concat([fraud, normal]).sort_values("step")
Path("tests/data").mkdir(parents=True, exist_ok=True)
out.to_csv("tests/data/sample.csv", index=False)
print(out["isFraud"].value_counts().to_dict(), "rows written to tests/data/sample.csv")
