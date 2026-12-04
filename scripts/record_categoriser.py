"""Record the local categoriser's labels for the demo's statement lines, for the hosted demo
(which has no Ollama). Run on the laptop with Ollama running:
    python scripts/record_categoriser.py
Reads the `statement` example and the statement document in the `documents` example
(OCR + one Gemini call, cached), and writes demo/categoriser_answers.json.
"""

import json
from pathlib import Path

from risk_agent.categoriser import client
from risk_agent.examples import CASES
from risk_agent.intake import read_document

ROOT = Path(__file__).resolve().parents[1]
lines = [(r["narration"], r["direction"]) for r in CASES["statement"]["statement"]]
for doc in CASES["documents"]["documents"]:
    out = read_document(ROOT / doc)
    if out.get("error"):
        raise SystemExit(f"{doc}: {out['error']}")
    lines += [(r["narration"], r["direction"]) for r in out.get("rows") or []]

answers = {}
for narration, direction in lines:
    label, _ = client.categorise(narration, direction)
    if label is None:
        raise SystemExit(f"invalid label for {narration!r}")
    answers[client.key(narration, direction)] = label.model_dump(mode="json")
    print(f"{narration[:60]:<60} {answers[client.key(narration, direction)]['category']}")

client.RECORDED.parent.mkdir(exist_ok=True)
client.RECORDED.write_text(json.dumps(answers, indent=1), encoding="utf-8")
print(f"\\nWrote {len(answers)} labels to {client.RECORDED.relative_to(ROOT)}")
