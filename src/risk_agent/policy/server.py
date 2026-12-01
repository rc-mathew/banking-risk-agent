"""MCP server: the lending-policy RAG (its LangGraph agent) as a tool any MCP client can call.

Run over stdio:  python -m risk_agent.policy.server

Each question costs up to 7 Gemini calls (3.3 on average in the RAG project's evals), from the
free tier's 500 a day. Needs GEMINI_API_KEY in .env.
"""

from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from policy_rag import demo
from policy_rag.config import settings

server = MCPServer(
    name="lending-policy",
    instructions=(
        "Answers questions about RBI Master Directions and published bank lending policies, "
        "with a cited source (document and pages) for every claim. It abstains when the "
        "documents do not answer the question. It can do EMI, FOIR and LTV arithmetic."
    ),
)


@lru_cache(maxsize=1)
def retriever():
    from policy_rag.retrieve import Retriever  # loads the embedding model and re-ranker

    return Retriever(mode="rerank")


@server.tool()
def ask_policy(question: str) -> dict:
    """Answer one lending-policy question from the documents, behind the RAG's guardrails.

    `claims`: each statement with the sources it cites. `answerable` is false when the
    documents do not contain the answer, or a guardrail blocked the question (`guardrail`).
    """
    if not settings.gemini_api_key:
        return {"error": "GEMINI_API_KEY is empty: add it to .env in the banking-risk-agent folder"}
    try:
        r = demo.run("graph", question, retriever())
    except Exception as e:  # noqa: BLE001 - quota, network, model download: give the agent the reason
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    return {
        "answerable": r.answerable,
        "claims": [{"text": c["text"], "sources": [r.hits[n - 1].label for n in c["sources"]]}
                   for c in r.claims],
        "guardrail": getattr(r, "guardrail", ""),
        "model_calls": getattr(r, "calls", 0),
    }


if __name__ == "__main__":
    server.run("stdio")
