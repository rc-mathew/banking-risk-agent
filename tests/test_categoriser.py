"""Categoriser tool tests. Offline: the Ollama call is faked, the MCP server runs in-process."""

import urllib.error

import pytest

from risk_agent.categoriser import client
from risk_agent.categoriser.server import MAX_ROWS, server
from risk_agent.tools import call_tool

VALID = '{"category":"Food & dining","merchant":"Swiggy","channel":"UPI","upi_type":"P2M"}'
ROW = {"narration": "UPI/DR/412345678901/SWIGGY/YESB/swiggy@ybl", "direction": "debit"}


def fake_model(monkeypatch, *replies):
    calls = []

    def ask(messages):
        calls.append(messages)
        return replies[min(len(calls), len(replies)) - 1]
    monkeypatch.setattr(client, "ask", ask)
    return calls


def test_labels_rows_in_order(monkeypatch):
    fake_model(monkeypatch, VALID)
    out = call_tool(server, "categorise_transactions", {"transactions": [ROW, ROW]})
    assert out["truncated"] is False
    assert out["rows"] == [{"category": "Food & dining", "merchant": "Swiggy",
                            "channel": "UPI", "upi_type": "P2M"}] * 2


def test_invalid_model_output_becomes_a_row_error(monkeypatch):
    calls = fake_model(monkeypatch, "nope")
    out = call_tool(server, "categorise_transactions", {"transactions": [ROW]})
    assert out["rows"] == [{"error": "model output invalid after retry"}] and len(calls) == 2


def test_ollama_down_is_one_clear_error(monkeypatch):
    def down(messages):
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(client, "ask", down)
    out = call_tool(server, "categorise_transactions", {"transactions": [ROW]})
    assert "is Ollama running" in out["error"]


def test_bad_direction_is_rejected_by_the_contract():
    with pytest.raises(RuntimeError, match="categorise_transactions"):
        call_tool(server, "categorise_transactions",
                  {"transactions": [{"narration": "x", "direction": "sideways"}]})


def test_long_statements_are_capped(monkeypatch):
    fake_model(monkeypatch, VALID)
    out = call_tool(server, "categorise_transactions", {"transactions": [ROW] * (MAX_ROWS + 1)})
    assert len(out["rows"]) == MAX_ROWS and out["truncated"] is True


def test_demo_mode_replays_recorded_labels(tmp_path, monkeypatch):
    import json

    from risk_agent.categoriser import server as module
    from risk_agent.categoriser.schema import TransactionInput

    label = {"category": "Salary", "merchant": "ACME TECH", "channel": "NEFT", "upi_type": None}
    recorded = tmp_path / "answers.json"
    recorded.write_text(json.dumps({client.key("NEFT/CR/ACME  TECH/SALARY", "credit"): label}))
    monkeypatch.setattr(client, "RECORDED", recorded)
    monkeypatch.setenv("DEMO_MODE", "1")
    rows = [TransactionInput(narration="neft/cr/acme tech/salary", direction="credit"),
            TransactionInput(narration="UPI/DR/UNKNOWN", direction="debit")]
    out = module.categorise_transactions(rows)["rows"]
    assert out[0] == label and "no recorded label" in out[1]["error"]
