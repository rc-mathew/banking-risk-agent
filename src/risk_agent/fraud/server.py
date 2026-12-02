"""MCP server: the fraud model as tools any MCP client can call.

Run over stdio:  python -m risk_agent.fraud.server

Only the 1,000 transactions in the demo sample can be scored: the transformer needs each card's
preceding transactions, which are precomputed for the sample.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from policy_rag.llm import generate

from . import graph
from .scoring import Scorer

server = MCPServer(
    name="fraud-risk",
    instructions=(
        "Scores card transactions for fraud with a transformer over the card's recent history, "
        "combined with XGBoost and a graph model. Returns the score, the block/allow decision at "
        "the cost-based threshold, the features behind it and similar past frauds. A block "
        "informs a human review; it is not a final decision. The fraud graph links transactions "
        "that share a card, device or email + address, using earlier transactions only."
    ),
)

# The true label is the answer key for evals; the agent must never see it.
HIDDEN = {"actual_label"}


@lru_cache(maxsize=1)
def scorer() -> Scorer:
    return Scorer()


@server.tool()
def score_transaction(transaction_id: int) -> dict:
    """Score one transaction from the demo sample by its TransactionID."""
    try:
        result = scorer().score(transaction_id)
    except KeyError:
        return {"error": f"transaction {transaction_id} is not in the demo sample"}
    return {k: v for k, v in result.items() if k not in HIDDEN}


@server.tool()
def list_transactions(limit: int = 50) -> list[int]:
    """TransactionIDs that can be scored (at most 1,000)."""
    return scorer().transaction_ids()[: max(1, min(limit, 1000))]


@server.tool()
def fraud_links(transaction_id: int) -> dict:
    """Earlier transactions that share this one's card, device or email + address (with known
    frauds and how recent), and the 2-hop ring around it. No LLM."""
    links = graph.linked(transaction_id)
    return links if "error" in links else {"linked": links, "ring": graph.ring(transaction_id)}


class GraphQuery(BaseModel):
    query: Literal["linked", "ring"] = Field(
        description="linked: transactions sharing this one's card, device or email + address "
                    "(counts, known frauds, last 24h / 7 days). ring: the wider network within "
                    "`hops` steps (size, known frauds, fraud rate).")
    hops: int = Field(2, ge=1, le=3, description="Only for ring")


class GraphAnswer(BaseModel):
    answer: str = Field(description="2-3 sentences with the exact numbers from the result")
    cited: list[int] = Field(description="Transaction IDs from the result that back the answer")


PLAN = """A fraud analyst asks about the transaction network of transaction {tid}.
Choose the graph query that answers the question.

Question: {question}"""

ANSWER = """Answer the analyst's question from this graph query result only. Give exact numbers.
Cite transaction IDs that appear in the result (fraud_ids for known frauds, ids otherwise).
Only earlier transactions are in the result; labels are known for those only.

Question: {question}
Query: {query}
Result: {result}"""


@server.tool()
def ask_fraud_graph(question: str, transaction_id: int) -> dict:
    """Answer a question about a transaction's fraud network, citing transaction IDs. Gemini
    picks one of two fixed graph queries; code runs it; Gemini answers from the result only."""
    try:
        q = GraphQuery.model_validate_json(generate(
            PLAN.format(tid=transaction_id, question=question), response_schema=GraphQuery).text)
        result = (graph.linked(transaction_id) if q.query == "linked"
                  else graph.ring(transaction_id, q.hops))
        if "error" in result:
            return result
        a = GraphAnswer.model_validate_json(generate(ANSWER.format(
            question=question, query=q.model_dump_json(), result=json.dumps(result)),
            response_schema=GraphAnswer).text)
    except Exception as e:  # noqa: BLE001 - quota, network: give the caller the reason
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    known = {t for v in [result, *result.values()] if isinstance(v, dict)
             for k in ("ids", "fraud_ids") for t in v.get(k, [])}
    return {"query": q.model_dump(), "answer": a.answer,
            "cited": [t for t in a.cited if t in known],
            "uncited_claims": [t for t in a.cited if t not in known], "result": result}


if __name__ == "__main__":
    server.run("stdio")
