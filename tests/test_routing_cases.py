"""The routing cases file stays well formed (the eval itself needs Gemini: scripts/eval_routing.py)."""

from pathlib import Path

import yaml

CASES = yaml.safe_load((Path(__file__).resolve().parents[1] / "evals" / "routing_cases.yaml")
                       .read_text(encoding="utf-8"))["cases"]


def test_fifteen_cases_with_unique_ids():
    assert len(CASES) == 15 and len({c["id"] for c in CASES}) == 15


def test_expectations_are_consistent_with_the_inputs():
    for c in CASES:
        ran, case = c["expect"]["ran"], c["case"]
        assert ("fraud" in ran) <= bool(case.get("transaction_id")), c["id"]
        assert ran[:1] == ["fraud"] or "fraud" not in ran, c["id"]  # fraud always first
        assert c["expect"]["recommendation"] in ("approve", "decline", "block", "refer")
