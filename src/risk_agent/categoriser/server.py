"""MCP server: the fine-tuned transaction categoriser as a tool any MCP client can call.

Run over stdio:  python -m risk_agent.categoriser.server

Needs Ollama running locally with the `upi-categoriser` model (about 1.5 GB of RAM).
"""

from __future__ import annotations

import json
import os

from mcp.server.mcpserver import MCPServer

from . import client
from .schema import TransactionInput

# shortcut: rows run one at a time on CPU (~1-2 s each), so a call is capped;
# batch or parallelise if the agent needs whole statements.
MAX_ROWS = 50

server = MCPServer(
    name="transaction-categoriser",
    instructions=(
        "Labels Indian bank statement lines (UPI, NEFT, NACH, card, ATM...) with a category, "
        "merchant, channel and UPI type, using a small fine-tuned model running locally. "
        "Use it to find salary, EMIs, rent and other obligations in a statement."
    ),
)


@server.tool()
def categorise_transactions(transactions: list[TransactionInput]) -> dict:
    """Label each statement line. Returns one row per input, in order: the label, or an error
    if the model's output stayed invalid after one retry. At most 50 lines per call."""
    if os.getenv("DEMO_MODE"):
        return _recorded(transactions)
    rows = []
    for t in transactions[:MAX_ROWS]:
        try:
            label, _ = client.categorise(t.narration, t.direction.value, ask=client.ask)
        except OSError:  # URLError, connection refused, timeout
            return {"error": f"local model unreachable at {client.URL}: is Ollama running "
                             f"with the {client.MODEL} model?"}
        rows.append(label.model_dump(mode="json") if label
                    else {"error": "model output invalid after retry"})
    return {"rows": rows, "truncated": len(transactions) > MAX_ROWS}



def _recorded(transactions: list[TransactionInput]) -> dict:
    """Hosted demo: the local model's recorded labels for the example statements."""
    answers = json.loads(client.RECORDED.read_text(encoding="utf-8"))
    rows = [answers.get(client.key(t.narration, t.direction.value),
                        {"error": "demo mode: no recorded label for this line"})
            for t in transactions[:MAX_ROWS]]
    return {"rows": rows, "truncated": len(transactions) > MAX_ROWS}


if __name__ == "__main__":
    server.run("stdio")
