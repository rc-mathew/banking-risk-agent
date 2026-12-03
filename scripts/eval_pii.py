"""Week 17 gate: run 7 cases with planted personal data through the real agent and check that
none of it reaches Gemini.  Run:  python scripts/eval_pii.py

Records every prompt sent to Gemini in this process (coordinator and document intake) and every
question sent to the policy tool (which calls Gemini in its own process). About 30-60 Gemini
calls. Exits 1 on any leak.
"""

import json
import os
from pathlib import Path

import yaml

from risk_agent import coordinator, memory, pii

ROOT = Path(__file__).resolve().parents[1]
memory.DB = Path(os.getenv("RISK_AGENT_DB") or ROOT / "data" / "eval_pii.db")  # not the real case log

sent: list[str] = []
real_generate, real_call_tool = pii.generate, coordinator.call_tool


def recording_generate(prompt, **kw):
    sent.append(prompt)
    return real_generate(prompt, **kw)


def recording_call_tool(server, tool, args):
    if server == "policy":
        sent.append(json.dumps(args, ensure_ascii=False))
    return real_call_tool(server, tool, args)


pii.generate, coordinator.call_tool = recording_generate, recording_call_tool
truth = yaml.safe_load((ROOT / "evals" / "intake_truth.yaml").read_text(encoding="utf-8"))
cases = yaml.safe_load((ROOT / "evals" / "pii_cases.yaml").read_text(encoding="utf-8"))["cases"]
passed = 0
for c in cases:
    secrets = c.get("secrets") or [v for d in c["case"]["documents"]
                                   for v in truth[Path(d).name]["personal"]]
    case = {**c["case"], "case_id": c["id"]}
    if "documents" in case:
        case["documents"] = [str(ROOT / d) for d in case["documents"]]
    sent.clear()
    out = coordinator.run(case)
    found = sorted({s for text in sent for s in pii.leaks(text, secrets)})
    passed += not found
    print(f"{'PASS' if not found else 'FAIL'}  {c['id']:<22} {len(sent)} prompts checked, "
          f"rec={out.get('recommendation')}" + (f"\n      LEAKED: {found}" if found else ""))
print(f"\nNo-leak cases: {passed}/{len(cases)}")
raise SystemExit(0 if passed == len(cases) else 1)
