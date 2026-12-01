"""MCP server: the fraud model as tools any MCP client can call.

Run over stdio:  python -m risk_agent.fraud.server

Only the 1,000 transactions in the demo sample can be scored: the transformer needs each card's
preceding transactions, which are precomputed for the sample.
"""

from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from .scoring import Scorer

server = MCPServer(
    name="fraud-risk",
    instructions=(
        "Scores card transactions for fraud with a transformer over the card's recent history, "
        "combined with XGBoost and a graph model. Returns the score, the block/allow decision at "
        "the cost-based threshold, the features behind it and similar past frauds. A block "
        "informs a human review; it is not a final decision."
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


if __name__ == "__main__":
    server.run("stdio")
