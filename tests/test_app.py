"""The Streamlit UI runs a case and takes a review, with Gemini and the tools scripted."""

import json

from streamlit.testing.v1 import AppTest

from policy_rag.llm import LLMResult
from risk_agent import coordinator as co
from risk_agent import pii

REPLIES = {"Route": {"agents": ["credit"], "why": "loan"},
           "CreditPlan": {"use_statement": False, "policy_question": ""},
           "Finding": {"suggestion": "decline", "reasons": ["High band"]}}


def test_run_a_case_and_decide_the_review(monkeypatch):
    monkeypatch.setattr(pii, "generate", lambda prompt, response_schema=None, **kw: LLMResult(
        text=json.dumps(REPLIES[response_schema.__name__]), model="fake", cached=False))
    monkeypatch.setattr(co, "call_tool", lambda *a: {"risk_band": "High", "probability": 0.9})
    at = AppTest.from_file("../app.py", default_timeout=30).run()
    at.text_area[0].set_value(json.dumps({"application": {"feature_7": 0}}))
    at.button[0].click().run()
    assert not at.exception
    assert "DECLINE" in at.subheader[0].value
    at.text_input[0].set_value("Reuben")
    at.button[1].click().run()  # the form's submit: agree with the agent
    assert "Recorded: decline by Reuben" in at.success[0].value
    assert co.pending() == []
