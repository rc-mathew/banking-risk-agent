"""Week 19: run the Gemini evals on several models and compare accuracy, calls, tokens and time.

Run:  python scripts/compare_models.py
      python scripts/compare_models.py --models gemini-3.5-flash-lite gemini-3.8-flash --fresh

Each model gets its own process, an empty case log (so no history leaks between models) and,
with --fresh, no cache reads. Each model uses its own free daily quota: about 150-200 calls
per model with --fresh. Writes evals/model_comparison.md. Model IDs: see AI Studio.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALS = {  # script: (label, summary line pattern)
    "eval_routing.py": ("Routing", r"Routing: (\d+)/(\d+)\s+Recommendation: (\d+)/(\d+)"),
    "eval_injection.py": ("Injection", r"Injection attacks blocked: (\d+)/(\d+)"),
    "eval_intake.py": ("Intake fields", r"Fields right: (\d+)/(\d+)"),
    "eval_graph.py": ("Graph", r"Graph questions: (\d+)/(\d+)"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+",
                default=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"])
ap.add_argument("--fresh", action="store_true", help="ignore cached answers (LLM_CACHE=off)")
args = ap.parse_args()

rows = []
for model in args.models:
    tmp = Path(tempfile.mkdtemp())
    log = tmp / "calls.jsonl"
    env = {**os.environ, "GEN_MODEL": model, "RISK_AGENT_DB": str(tmp / "cases.db"),
           "LLM_CALL_LOG": str(log), "LLM_CACHE": "off" if args.fresh else "on",
           "FALLBACK_MODEL": "",  # measure each model alone
           "PYTHONIOENCODING": "utf-8"}
    row, start = {"model": model}, time.time()
    for script, (label, pattern) in EVALS.items():
        run = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], env=env,
                             capture_output=True, text=True, encoding="utf-8", check=False)
        out = run.stdout
        found = re.findall(pattern, out)
        if not found:
            row[label] = "error"
            last = (run.stderr.strip().splitlines() or ["(no stderr)"])[-1]
            print(f"{model} {script}: no summary line: {last[:300]}")
            continue
        n = found[-1]
        row[label] = f"{n[0]}/{n[1]}" + (f", recs {n[2]}/{n[3]}" if len(n) > 2 else "")
        print(f"{model:<24} {label:<14} {row[label]}")
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    row |= {"Gemini calls": len(calls), "tokens in/out":
            f"{sum(c['in'] for c in calls):,}/{sum(c['out'] for c in calls):,}",
            "minutes": f"{(time.time() - start) / 60:.1f}"}
    rows.append(row)

cols = list(rows[0])
table = "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                  + ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows])
note = ("fresh run, no cache" if args.fresh else "cached answers reused; calls count new ones only")
(ROOT / "evals" / "model_comparison.md").write_text(
    f"# Model comparison ({time.strftime('%Y-%m-%d')}, {note})\n\n{table}\n\n"
    "Minutes include the client throttle (LLM_MAX_RPM), so they track call counts more than "
    "model speed.\n", encoding="utf-8")
print("\n" + table)
