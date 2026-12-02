"""Weeks 15 and 17: read the 4 synthetic sample documents and check every field against the truth.

    python scripts/eval_intake.py

Local OCR, then 4 Gemini calls on masked text (cached after the first run). Exits 1 unless
every field is right.
"""

from pathlib import Path

import yaml

from risk_agent.intake import read_document

EVALS = Path(__file__).resolve().parents[1] / "evals"
truth = yaml.safe_load((EVALS / "intake_truth.yaml").read_text(encoding="utf-8"))


def same_text(a, b) -> bool:
    return " ".join(str(a).upper().split()) == " ".join(str(b).upper().split())


def compare(want: dict, got: dict) -> list[str]:
    """Every field that is wrong, as 'field: expected X, read Y'."""
    if "error" in got:
        return [got["error"]]
    wrong = [] if got["kind"] == want["kind"] else [f"kind: expected {want['kind']}, read {got['kind']}"]
    if want["kind"] == "payslip":
        p = got.get("payslip") or {}
        for field, value in want["payslip"].items():
            ok = (abs((p.get(field) or 0) - value) <= 1 if isinstance(value, (int, float))
                  else same_text(p.get(field), value))
            if not ok:
                wrong.append(f"{field}: expected {value}, read {p.get(field)}")
    else:
        rows = got.get("rows", [])
        if len(rows) != len(want["rows"]):
            wrong.append(f"rows: expected {len(want['rows'])}, read {len(rows)}")
        for i, (w, r) in enumerate(zip(want["rows"], rows), 1):
            for field in ("date", "narration", "direction", "amount"):
                ok = (abs(r[field] - w[field]) <= 0.01 if field == "amount"
                      else "".join(str(r[field]).split()).upper()
                      == "".join(str(w[field]).split()).upper() if field == "narration"
                      else same_text(r[field], w[field]))  # OCR spacing does not count
                if not ok:
                    wrong.append(f"row {i} {field}: expected {w[field]}, read {r[field]}")
    return wrong + [f"check: {i}" for i in got.get("issues", [])]


fields = bad = 0
for name, want in truth.items():
    got = read_document(EVALS / "documents" / name)
    n = len(want["payslip"]) if want["kind"] == "payslip" else 4 * len(want["rows"])
    wrong = compare(want, got)
    fields, bad = fields + n, bad + (n if "error" in got else min(len(wrong), n))
    print(f"{'PASS' if not wrong else 'FAIL'}  {name:<28} {n} fields"
          + "".join(f"\n      {w}" for w in wrong))
print(f"\nFields right: {fields - bad}/{fields}")
raise SystemExit(0 if bad == 0 else 1)
