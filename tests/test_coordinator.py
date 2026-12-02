"""Coordinator tests. Offline: Gemini and the four tools are faked."""

import json

import pytest

from policy_rag.llm import LLMResult
from risk_agent import coordinator as co


@pytest.fixture
def fake(monkeypatch):
    """Script Gemini's plan and decision, and the tools' outputs; record the tool calls."""
    calls, script = [], {}

    def generate(prompt, response_schema=None, **kw):
        return LLMResult(text=json.dumps(script[response_schema.__name__]), model="fake",
                         cached=False)

    def call_tool(server, tool, args):
        calls.append((server, tool, args))
        out = script["tools"][server]
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(co, "generate", generate)
    monkeypatch.setattr(co, "call_tool", call_tool)
    return script, calls


APPLICATION = {"enquiry_count": 3}
LOW_RISK = {"probability": 0.02, "risk_band": "Low"}
LTV_ANSWER = {"answerable": True, "claims": [{"text": "LTV cap 80%", "sources": ["RBI, p. 55"]}]}


def test_loan_case_runs_the_plan_with_inputs_from_the_case(fake):
    script, calls = fake
    script.update(
        Plan={"steps": [{"tool": "credit", "why": "risk"},
                        {"tool": "policy", "why": "LTV", "question": "Max LTV for Rs 40 lakh?"}]},
        Decision={"recommendation": "approve", "reasons": ["Low credit risk"]},
        tools={"credit": LOW_RISK, "policy": LTV_ANSWER})
    out = co.run({"case_id": "c1", "application": APPLICATION})
    assert calls == [("credit", "score_customer", {"features": APPLICATION}),
                     ("policy", "ask_policy", {"question": "Max LTV for Rs 40 lakh?"})]
    assert out["recommendation"] == "approve" and out["llm_calls"] == 2
    assert out["results"] == {"credit": LOW_RISK, "policy": LTV_ANSWER}


def test_plan_drops_tools_without_input_and_repeats(fake):
    script, calls = fake
    script.update(
        Plan={"steps": [{"tool": "fraud", "why": "x"}, {"tool": "credit", "why": "x"},
                        {"tool": "credit", "why": "again"}]},
        Decision={"recommendation": "approve", "reasons": ["ok"]},
        tools={"credit": LOW_RISK})
    out = co.run({"application": APPLICATION})  # no transaction_id: fraud is dropped
    assert [c[0] for c in calls] == ["credit"] and len(out["plan"]) == 1


def test_fraud_block_overrides_the_llm(fake):
    script, _ = fake
    script.update(Plan={"steps": [{"tool": "fraud", "why": "x"}]},
                  Decision={"recommendation": "approve", "reasons": ["looks fine"]},
                  tools={"fraud": {"decision": "block", "ensemble_score": 0.58}})
    out = co.run({"transaction_id": 3525759})
    assert out["recommendation"] == "block" and "hard rule" in out["reasons"][-1]


@pytest.mark.parametrize("failure", [{"error": "GEMINI_API_KEY is empty"}, RuntimeError("down")])
def test_failed_tool_means_refer_not_approve(fake, failure):
    script, _ = fake
    script.update(Plan={"steps": [{"tool": "credit", "why": "x"},
                                  {"tool": "policy", "why": "x", "question": "q"}]},
                  Decision={"recommendation": "approve", "reasons": ["Low credit risk"]},
                  tools={"credit": LOW_RISK, "policy": failure})
    out = co.run({"application": APPLICATION})
    assert out["recommendation"] == "refer" and "policy" in out["errors"]
    assert "credit" in out["results"]  # the other tool still ran


def test_step_cap(fake, monkeypatch):
    script, calls = fake
    monkeypatch.setattr(co, "MAX_STEPS", 1)
    script.update(Plan={"steps": [{"tool": "credit", "why": "x"},
                                  {"tool": "categoriser", "why": "x"}]},
                  Decision={"recommendation": "refer", "reasons": ["partial"]},
                  tools={"credit": LOW_RISK, "categoriser": {"rows": []}})
    co.run({"application": APPLICATION, "statement": [{"narration": "x", "direction": "debit"}]})
    assert len(calls) == 1


def test_no_credit_score_means_no_credit_decision(fake):
    script, _ = fake
    script.update(Plan={"steps": [{"tool": "categoriser", "why": "income"}]},
                  Decision={"recommendation": "approve", "reasons": ["Stable salary"]},
                  tools={"categoriser": {"rows": [], "truncated": False}})
    out = co.run({"statement": [{"narration": "NEFT/CR/SALARY", "direction": "credit"}]})
    assert out["recommendation"] == "refer" and "No credit score" in out["reasons"][-1]
