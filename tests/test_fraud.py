"""Fraud tool tests. Offline: the real ONNX model and demo sample, MCP server in-process."""

from risk_agent.fraud.server import scorer, server
from risk_agent.tools import call_tool


def test_scores_a_sample_transaction_without_leaking_the_label():
    tid = call_tool(server, "list_transactions", {"limit": 1})[0]
    r = call_tool(server, "score_transaction", {"transaction_id": tid})
    assert 0 <= r["transformer_score"] <= 1
    assert r["decision"] == ("block" if r["ensemble_score"] > r["threshold"] else "allow")
    assert "actual_label" not in r


def test_unknown_transaction_is_an_error_not_a_score():
    r = call_tool(server, "score_transaction", {"transaction_id": -1})
    assert r == {"error": "transaction -1 is not in the demo sample"}


def test_sample_size():
    assert len(scorer().transaction_ids()) == 1000
