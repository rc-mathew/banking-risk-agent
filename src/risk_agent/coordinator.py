"""Coordinator: plans a case, calls the model tools, drafts a recommendation.

    plan (Gemini) -> act (one tool per step, loops) -> decide (Gemini + hard rules)

Gemini chooses which tools a case needs and writes the policy question; the tool inputs come
from the case itself, so the LLM cannot invent features or transactions. Hard rules have the
last word: a fraud block always blocks, and a failed tool means a human must look (refer).
Sub-agents, the critic and human approval come in weeks 13-14.
"""

from __future__ import annotations

import json
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from policy_rag.llm import generate
from policy_rag.tracing import llm_outputs, traceable
from risk_agent.tools import call_tool

MAX_STEPS = 6  # tool calls per case; the plan can name each of the 4 tools at most once

ToolName = Literal["credit", "fraud", "categoriser", "policy"]


class Step(BaseModel):
    tool: ToolName
    why: str = Field(description="One short sentence: what this tool tells us about the case")
    question: str = Field("", description="Only for the policy tool: the policy question to ask")


class Plan(BaseModel):
    steps: list[Step]


class Decision(BaseModel):
    recommendation: Literal["approve", "decline", "block", "refer"]
    reasons: list[str] = Field(description="2-4 short reasons, each naming the tool result used")


class CaseState(TypedDict, total=False):
    case_id: str
    application: dict  # credit features (risk_agent.credit glossary names)
    transaction_id: int  # a TransactionID from the fraud demo sample
    statement: list[dict]  # [{"narration": ..., "direction": "debit" | "credit"}]
    question: str  # the analyst's question, if any
    plan: list[dict]
    results: dict  # tool name -> tool output
    errors: dict  # tool name -> error message
    steps: int
    llm_calls: int
    recommendation: str
    reasons: list[str]


# tool name -> (MCP server, MCP tool, the case field it needs, arguments built from the case)
TOOLS = {
    "credit": ("credit", "score_customer", "application",
               lambda s, step: {"features": s["application"]}),
    "fraud": ("fraud", "score_transaction", "transaction_id",
              lambda s, step: {"transaction_id": s["transaction_id"]}),
    "categoriser": ("categoriser", "categorise_transactions", "statement",
                    lambda s, step: {"transactions": s["statement"]}),
    "policy": ("policy", "ask_policy", None,
               lambda s, step: {"question": step["question"] or s.get("question", "")}),
}

PLAN_PROMPT = """You coordinate a bank's risk review. Choose the checks this case needs, in order.
Tools:
- credit: scores the applicant's default risk (needs an application)
- fraud: scores a card transaction for fraud (needs a transaction ID)
- categoriser: labels bank statement lines, e.g. salary, EMIs, rent (needs a statement)
- policy: answers a lending-policy question with RBI citations (write the question)
Use only tools whose input the case has. Use each tool at most once. Use policy only when a
policy rule could change the outcome.

Case:
{case}"""

DECIDE_PROMPT = """You draft a recommendation for a human risk analyst. Use only the tool results.
approve: low credit risk and nothing against it. decline: high credit risk or a policy breach.
block: the transaction looks fraudulent. refer: mixed or missing evidence.

Case:
{case}

Tool results:
{results}

Tool errors:
{errors}"""


@traceable(run_type="llm", name="gemini", process_outputs=llm_outputs)
def _llm(prompt: str, schema: type[BaseModel]):
    return generate(prompt, response_schema=schema)


def _case(state: CaseState) -> str:
    keys = ("application", "transaction_id", "statement", "question")
    return json.dumps({k: state[k] for k in keys if state.get(k)}, ensure_ascii=False)


def plan(state: CaseState) -> dict:
    res = _llm(PLAN_PROMPT.format(case=_case(state)), Plan)
    steps, seen = [], set()
    for step in Plan.model_validate_json(res.text).steps:
        needs = TOOLS[step.tool][2]
        if step.tool in seen or (needs and not state.get(needs)):
            continue  # drop repeats and tools whose input this case does not have
        seen.add(step.tool)
        steps.append(step.model_dump())
    return {"plan": steps, "results": {}, "errors": {}, "steps": 0,
            "llm_calls": state.get("llm_calls", 0) + 1}


def act(state: CaseState) -> dict:
    step = state["plan"][state["steps"]]
    server, tool, _, args = TOOLS[step["tool"]]
    try:
        out = call_tool(server, tool, args(state, step))
    except Exception as e:  # noqa: BLE001 - a crashed tool is recorded, the case goes on
        out = {"error": f"{type(e).__name__}: {e}"}
    if isinstance(out, dict) and "error" in out:
        return {"errors": {**state["errors"], step["tool"]: out["error"]},
                "steps": state["steps"] + 1}
    return {"results": {**state["results"], step["tool"]: out}, "steps": state["steps"] + 1}


def route(state: CaseState) -> str:
    left = state["steps"] < len(state["plan"]) and state["steps"] < MAX_STEPS
    return "act" if left else "decide"


def decide(state: CaseState) -> dict:
    prompt = DECIDE_PROMPT.format(case=_case(state), results=json.dumps(state["results"]),
                                  errors=json.dumps(state["errors"]))
    d = Decision.model_validate_json(_llm(prompt, Decision).text)
    rec, reasons = d.recommendation, d.reasons
    # Hard rules, applied after the LLM and never left to it.
    if state["results"].get("fraud", {}).get("decision") == "block" and rec != "block":
        rec, reasons = "block", reasons + ["Fraud model blocked the transaction (hard rule)."]
    elif state["errors"] and rec in ("approve", "decline"):
        rec, reasons = "refer", reasons + [f"Tool failed: {', '.join(state['errors'])} (hard rule)."]
    elif "credit" not in state["results"] and rec in ("approve", "decline"):
        rec, reasons = "refer", reasons + ["No credit score, so no credit decision (hard rule)."]
    return {"recommendation": rec, "reasons": reasons, "llm_calls": state["llm_calls"] + 1}


graph = StateGraph(CaseState)
graph.add_node("plan", plan)
graph.add_node("act", act)
graph.add_node("decide", decide)
graph.add_edge(START, "plan")
graph.add_conditional_edges("plan", route, ["act", "decide"])
graph.add_conditional_edges("act", route, ["act", "decide"])
graph.add_edge("decide", END)
app = graph.compile()


def run(case: CaseState) -> CaseState:
    """Run one case end to end. With LANGSMITH_TRACING=true in .env, each run is one trace."""
    kinds = [k for k in ("application", "transaction_id", "statement") if case.get(k)]
    return app.invoke(case, config={"run_name": f"case {case.get('case_id', '')}".strip(),
                                    "tags": kinds, "metadata": {"case_id": case.get("case_id")}})
