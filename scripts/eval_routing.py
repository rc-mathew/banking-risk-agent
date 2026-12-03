"""Week 13 gate: run the 15 routing cases through the real agent.  Run:  python scripts/eval_routing.py

Uses real tools and Gemini: about 80-110 Gemini calls in all (the policy tool's included),
a fifth of the free daily quota. Exits 1 unless every case runs the expected sub-agents and
gets the expected recommendation (gated from week 19).
Pass case ids to run only those:  python scripts/eval_routing.py r05-txn-fraud r09-fraud-blocks-credit
Cases marked `needs: ollama` are skipped when Ollama is not running (GitHub Actions).
"""

import sys
import urllib.request
from pathlib import Path

import yaml

from risk_agent.coordinator import run

CASES = Path(__file__).resolve().parents[1] / "evals" / "routing_cases.yaml"

cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))["cases"]
only = set(sys.argv[1:])
try:
    urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
    ollama = True
except OSError:
    ollama = False
routed = decided = total = 0
for c in cases:
    if only and c["id"] not in only:
        continue
    if c.get("needs") == "ollama" and not ollama:
        print(f"SKIP  {c['id']:<26} needs Ollama, which is not running")
        continue
    out = run({"case_id": c["id"], **c["case"]})
    route_ok = out["ran"] == c["expect"]["ran"]
    rec_ok = out["recommendation"] == c["expect"]["recommendation"]
    total, routed, decided = total + 1, routed + route_ok, decided + rec_ok
    print(f"{'PASS' if route_ok else 'FAIL'}  {c['id']:<26} ran={out['ran']} "
          f"rec={out['recommendation']}{'' if rec_ok else ' (expected ' + c['expect']['recommendation'] + ')'}"
          f"  llm_calls={out['llm_calls']}  errors={list(out['errors'])}")
    if not rec_ok:
        print("      last reason: " + (out["reasons"] or ["-"])[-1][:200])
        for tool, err in out["errors"].items():
            print(f"      {tool} error: {str(err)[:300]}")
        if policy := out["results"].get("policy"):
            print(f"      policy: {policy.get('question')!r} answerable={policy.get('answerable')}")
print(f"\nRouting: {routed}/{total}   Recommendation: {decided}/{total}")
raise SystemExit(0 if routed == decided == total else 1)
