"""Week 16 gate: ask the 10 fraud-ring questions through the real tool (Gemini).

    python scripts/eval_graph.py

About 20 Gemini calls (cached after the first run). Exits 1 unless all 10 pass.
"""

import re
from pathlib import Path

import yaml

from risk_agent.fraud import graph
from risk_agent.fraud.server import ask_fraud_graph

QUESTIONS = Path(__file__).resolve().parents[1] / "evals" / "graph_questions.yaml"


def truth(q: dict):
    e = q["expect"]
    result = (graph.linked(q["transaction_id"]) if e["query"] == "linked"
              else graph.ring(q["transaction_id"], e.get("hops", 2)))
    for key in e["field"].split("."):
        result = result[key]
    return result


passed = 0
questions = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]
for q in questions:
    out = ask_fraud_graph(q["question"], q["transaction_id"])
    want = truth(q)
    if "error" in out:
        problems = [out["error"]]
    else:
        got_q = out["query"]
        problems = []
        if got_q["query"] != q["expect"]["query"] or (
                got_q["query"] == "ring" and got_q["hops"] != q["expect"].get("hops", 2)):
            problems.append(f"query: expected {q['expect']}, got {got_q}")
        if not re.search(rf"(?<![\d.]){want}(?![\d])", out["answer"]):
            problems.append(f"answer does not state the true value {want}")
        if out["uncited_claims"]:
            problems.append(f"cited IDs not in the result: {out['uncited_claims']}")
    passed += not problems
    print(f"{'PASS' if not problems else 'FAIL'}  {q['id']:<24} true={want}"
          + "".join(f"\n      {p}" for p in problems)
          + (f"\n      answer: {out.get('answer', '')}" if problems and "answer" in out else ""))
print(f"\nGraph questions: {passed}/{len(questions)}")
raise SystemExit(0 if passed == len(questions) else 1)
