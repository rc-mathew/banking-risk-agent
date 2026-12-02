"""Run one sample case through the coordinator.  Run:  python scripts/run_case.py loan

Approvals finish on their own. Anything else stops for your decision as the analyst.

Cases: loan, fraud, statement, documents (the synthetic payslip and statement in evals/documents). Uses real tools and Gemini: 2 Gemini calls for a transaction, 3 for a loan,
plus 3-7 when the credit agent asks the policy tool.
"""

import json
import sys

from risk_agent.coordinator import review, run

CASES = {
    "loan": {"case_id": "loan-1", "application": {"enquiry_count": 3},
             "question": "Applicant wants a Rs 32 lakh home loan for a Rs 40 lakh flat."},
    "fraud": {"case_id": "txn-1", "transaction_id": 3525759},
    "statement": {"case_id": "stmt-1", "statement": [
        {"narration": "NEFT/CR/ACME TECH PVT LTD/SALARY NOV", "direction": "credit"},
        {"narration": "NACH/DR/HDFC BANK LTD/HOME LOAN EMI", "direction": "debit"},
        {"narration": "UPI/DR/412345678901/SWIGGY/YESB/swiggy@ybl", "direction": "debit"}]},
    "documents": {"case_id": "docs-1", "application": {"feature_7": 104000},
                  "documents": ["evals/documents/payslip_nimbus_nov.png",
                                "evals/documents/statement_deccan_nov.png"],
                  "question": "The applicant wants a home loan with an EMI of Rs 28,400.",
                  "requested_emi": 28400},
}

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
