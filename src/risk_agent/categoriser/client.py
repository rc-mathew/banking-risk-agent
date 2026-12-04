"""Call the local Ollama model and only ever return schema-valid labels.

The 4-bit model occasionally emits a value outside the schema (e.g. channel "INTL") or a
junk merchant ("/58"). Outputs are validated against TransactionLabel; an invalid one is
sent back once with the validation error, and a few cheap rules clean up valid-but-wrong fields.
"""
import json
import re
import urllib.request
from pathlib import Path

from .prompt import chat
from .schema import Channel, TransactionLabel

URL = "http://localhost:11434/api/chat"
MODEL = "upi-categoriser"
# Labels the local model gave for the demo's statement lines (scripts/record_categoriser.py).
# The hosted demo has no Ollama, so it replays these (DEMO_MODE=1).
RECORDED = Path(__file__).resolve().parents[3] / "demo" / "categoriser_answers.json"


def key(narration: str, direction: str) -> str:
    """Spacing and case vary between OCR runs; letters and digits do not."""
    return re.sub(r"[^A-Z0-9]", "", narration.upper()) + "|" + direction


def ask(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False,
                       "options": {"temperature": 0, "num_predict": 64}}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"].strip()


def clean(label: TransactionLabel) -> TransactionLabel:
    """Rules the schema can't express: a merchant needs a letter; upi_type only on UPI."""
    merchant = label.merchant if label.merchant and re.search(r"[A-Za-z]", label.merchant) else None
    upi_type = label.upi_type if label.channel == Channel.UPI else None
    return label.model_copy(update={"merchant": merchant, "upi_type": upi_type})


def categorise(narration: str, direction: str, retries: int = 1, ask=ask):
    """Return (label or None, raw outputs). None only if every attempt was invalid."""
    messages = chat({"narration": narration, "direction": direction}, with_answer=False)
    raws = []
    for _ in range(retries + 1):
        raw = ask(messages)
        raws.append(raw)
        try:
            return clean(TransactionLabel.model_validate_json(raw)), raws
        except ValueError as e:  # pydantic ValidationError, incl. malformed JSON
            error = str(e).splitlines()[0]
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That is not valid ({error}). Reply with the JSON only, using allowed values."},
            ]
    return None, raws
