"""MCP server: the GoodCredit credit-risk model as tools any MCP client can call.

Run over stdio:  python -m risk_agent.credit.server
"""

from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from .glossary import describe
from .scoring import BAND_CUTOFFS, RiskScorer

server = MCPServer(
    name="goodcredit-risk",
    instructions=(
        "Scores credit-card customers for the risk of a 30+ days-past-due bad credit history, "
        "with the features that drove each score. The score informs a human decision; it is "
        "not a lending decision."
    ),
)


@lru_cache(maxsize=1)
def scorer() -> RiskScorer:
    return RiskScorer()


@server.tool()
def score_customer(features: dict) -> dict:
    """Score one customer.

    `features`: the customer's model features by name. Features left out are imputed by the
    model's pipeline (training median or most common value) and reported as not supplied.
    Returns the estimated bad rate, risk band, the top drivers with their contribution to
    the log-odds, and how many features were filled in.
    """
    problems = scorer().validate(features)
    if problems:
        return {"error": "; ".join(problems)}
    return scorer().score(features).as_dict()


@server.tool()
def feature_glossary(features: list[str]) -> dict:
    """Plain-English meaning of each named feature; anonymised features are marked as such."""
    return {f: describe(f) for f in features}


@server.tool()
def risk_bands() -> list[dict]:
    """The risk-band cut-offs applied to the estimated bad rate (illustrative, not policy)."""
    return [{"band": band, "from_probability": cutoff} for cutoff, band in BAND_CUTOFFS]


if __name__ == "__main__":
    server.run("stdio")
