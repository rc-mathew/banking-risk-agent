"""Fraud graph lookups: transactions linked through a shared card, device or email + address.

The graph (models/fraud/graph_edges.csv, exported from the fraud project) is bipartite:
transactions on one side, hashed entities on the other. Every lookup for a transaction sees only
transactions EARLIER than it, as an analyst would have at the time. Labels exist only for those
history transactions (past chargebacks); the demo transactions' own labels are not in the graph.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import networkx as nx
import pandas as pd

EDGES = Path(__file__).resolve().parents[3] / "models" / "fraud" / "graph_edges.csv"
ENTITY_TYPES = ("card", "device", "email_addr")
DAY = 86_400  # TransactionDT is in seconds
CITE = 10  # transaction IDs returned per answer, as citations


@lru_cache(maxsize=1)
def load(path: Path | None = None) -> tuple[nx.Graph, dict]:
    """The bipartite graph, and each transaction's time, amount and label (None if unknown)."""
    df = pd.read_csv(path or EDGES)
    g = nx.Graph()
    for row in df.itertuples(index=False):
        g.add_edge(("txn", int(row.transaction_id)), (row.entity_type, row.entity))
    txns = (df.drop_duplicates("transaction_id").set_index("transaction_id")
            [["transaction_dt", "amount", "is_fraud"]])
    info = {int(t): {"dt": int(r.transaction_dt), "amount": float(r.amount),
                     "is_fraud": None if pd.isna(r.is_fraud) else bool(r.is_fraud)}
            for t, r in txns.iterrows()}
    return g, info


def _summary(ids: list[int], info: dict, before: int) -> dict:
    ids = sorted(ids, key=lambda t: -info[t]["dt"])
    frauds = [t for t in ids if info[t]["is_fraud"]]
    return {
        "transactions": len(ids),
        "known_frauds": len(frauds),
        "fraud_amount": round(sum(info[t]["amount"] for t in frauds), 2),
        "in_last_24h": sum(before - info[t]["dt"] <= DAY for t in ids),
        "in_last_7d": sum(before - info[t]["dt"] <= 7 * DAY for t in ids),
        "fraud_ids": frauds[:CITE],
        "ids": ids[:CITE],
    }


def linked(transaction_id: int) -> dict:
    """Per entity type: the earlier transactions that share this transaction's card, device or
    email + address, with how many were known frauds and how recent they were."""
    g, info = load()
    node = ("txn", transaction_id)
    if node not in g:
        return {"error": f"transaction {transaction_id} is not in the fraud graph"}
    before = info[transaction_id]["dt"]
    out = {"transaction_id": transaction_id}
    for ent in g[node]:
        ids = [t for _, t in g[ent] if t != transaction_id and info[t]["dt"] < before]
        out[ent[0]] = {"entity": ent[1], **_summary(ids, info, before)}
    return out


def ring(transaction_id: int, hops: int = 2) -> dict:
    """The transactions reachable from this one through shared entities, up to `hops`
    transaction-to-transaction steps, using earlier transactions only."""
    g, info = load()
    node = ("txn", transaction_id)
    if node not in g:
        return {"error": f"transaction {transaction_id} is not in the fraud graph"}
    before = info[transaction_id]["dt"]
    seen, frontier, entities = {transaction_id}, {transaction_id}, set()
    for _ in range(max(1, min(hops, 3))):
        nxt = set()
        for t in frontier:
            for ent in g[("txn", t)]:
                entities.add(ent)
                nxt |= {u for _, u in g[ent] if u not in seen and info[u]["dt"] < before}
        seen |= nxt
        frontier = nxt
    ids = list(seen - {transaction_id})
    s = _summary(ids, info, before)
    return {"transaction_id": transaction_id, "hops": hops,
            "entities": {t: sum(e[0] == t for e in entities) for t in ENTITY_TYPES}, **s,
            "fraud_rate": round(s["known_frauds"] / s["transactions"], 3) if ids else 0.0}
