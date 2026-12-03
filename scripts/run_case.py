"""Run one sample case through the coordinator.  Run:  python scripts/run_case.py loan

Approvals finish on their own. Anything else stops for your decision as the analyst.

Cases: loan, fraud, statement, documents (the synthetic payslip and statement in evals/documents). Uses real tools and Gemini: 2 Gemini calls for a transaction, 3 for a loan,
plus 3-7 when the credit agent asks the policy tool.
"""

import json
import sys

from risk_agent.coordinator import review, run
from risk_agent.examples import CASES

out = run(CASES[sys.argv[1] if len(sys.argv) > 1 else "loan"])
print(json.dumps({k: out.get(k) for k in ("route", "ran", "errors", "recommendation",
                                          "reasons", "llm_calls")}, indent=2, ensure_ascii=False))
while "review_packet" in out:
    packet = out["review_packet"]
    if packet.get("error"):
        print(f"Not accepted: {packet['error']}")
    print(f"\nNeeds your decision. Past decisions on this subject: {packet['history'] or 'none'}")
    decision, name = input(f"Decision {packet['options']}: "), input("Your name: ")
    code = note = ""
    if decision.strip().lower() != packet["recommendation"]:
        code = input(f"Reason code {packet['reason_codes']}: ")
        note = input("What you checked (3+ words): ")
    out = review(out["case_id"], decision, name, note, code)
print(f"\nRecorded: {json.dumps(out['audit']['decision'])} by {out['audit']['reviewer']}")
