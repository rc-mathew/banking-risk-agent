"""Export the fraud graph around the demo sample, for the week 16 graph lookup tool.

Run where the fraud project's artifacts are (Kaggle or Colab), with that repo installed:

    pip install -e /path/to/deep-learning-fraud-detection
    python export_fraud_graph.py --artifacts artifacts --demo demo/transactions.csv --out graph_edges.csv

For each of the 1,000 demo transactions and each entity it has (card, device fingerprint, email
domain + billing address), it keeps the demo transaction and up to 20 EARLIER transactions that
share that entity: the history a fraud analyst could see at the time. Entity values are hashed,
so the file holds no raw card, device or address keys. Labels are kept for history transactions
only (in production these are past chargebacks); demo transactions' labels stay blank.

Writes one row per (transaction, entity): transaction_id, transaction_dt, amount, entity_type,
entity, is_fraud. Copy the file to models/fraud/graph_edges.csv in banking-risk-agent.
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd
from fraud_dl.graph import ENTITIES, entity_key

HISTORY = 20

p = argparse.ArgumentParser()
p.add_argument("--artifacts", default="artifacts")
p.add_argument("--demo", default="demo/transactions.csv")
p.add_argument("--out", default="graph_edges.csv")
args = p.parse_args()

wanted = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}
wanted |= {c for cols in ENTITIES.values() for c in cols}
df = pd.read_parquet(Path(args.artifacts) / "transactions.parquet")
df = df[[c for c in df.columns if c in wanted]]
demo_ids = set(pd.read_csv(args.demo, usecols=["TransactionID"])["TransactionID"])
missing = demo_ids - set(df["TransactionID"])
assert not missing, f"{len(missing)} demo transactions are not in transactions.parquet"

parts = []
for etype, ent_cols in ENTITIES.items():
    key = entity_key(df, ent_cols)
    d = df.assign(entity=key)[key.notna()][["TransactionID", "TransactionDT", "TransactionAmt",
                                             "isFraud", "entity"]]
    is_demo = d["TransactionID"].isin(demo_ids)
    demo_rows = d[is_demo]
    latest = demo_rows.groupby("entity")["TransactionDT"].max().rename("latest")
    hist = d[~is_demo].join(latest, on="entity", how="inner")
    hist = (hist[hist["TransactionDT"] < hist["latest"]].drop(columns="latest")
            .sort_values("TransactionDT", ascending=False).groupby("entity").head(HISTORY))
    part = pd.concat([demo_rows, hist]).drop_duplicates(["TransactionID", "entity"])
    parts.append(part.assign(entity_type=etype))
    print(f"{etype}: {demo_rows['entity'].nunique()} entities, {len(part)} rows")

out = pd.concat(parts)
out["entity"] = out["entity"].map(lambda k: hashlib.sha256(k.encode()).hexdigest()[:12])
out["is_fraud"] = out["isFraud"].where(~out["TransactionID"].isin(demo_ids)).astype("Int64")
out = out.rename(columns={"TransactionID": "transaction_id", "TransactionDT": "transaction_dt",
                          "TransactionAmt": "amount"})
out = out[["transaction_id", "transaction_dt", "amount", "entity_type", "entity", "is_fraud"]]
out.sort_values(["entity_type", "entity", "transaction_dt"]).to_csv(args.out, index=False)
print(f"Wrote {len(out)} rows, {out['transaction_id'].nunique()} transactions, to {args.out}")
