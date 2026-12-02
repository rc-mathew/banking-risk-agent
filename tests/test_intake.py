"""Document intake tests: real OCR (skipped without Tesseract) and masking; Gemini faked."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from policy_rag.llm import LLMResult
from risk_agent import intake, pii

EVALS = Path(__file__).resolve().parents[1] / "evals"
TRUTH = yaml.safe_load((EVALS / "intake_truth.yaml").read_text(encoding="utf-8"))
needs_ocr = pytest.mark.skipif(not (shutil.which("tesseract") or intake.WINDOWS_TESSERACT.exists()),
                               reason="Tesseract OCR is not installed")


@pytest.fixture
def gemini(monkeypatch):
    """Fake Gemini: answers with the next scripted reply; records every prompt it is sent."""
    prompts, replies = [], []

    def fake(prompt, response_schema=None, **kw):
        prompts.append(prompt)
        return LLMResult(text=replies.pop(0), model="fake", cached=False)
    monkeypatch.setattr(pii, "generate", fake)
    return prompts, replies


def reply(name: str) -> str:
    t = {k: v for k, v in TRUTH[name].items() if k != "personal"}
    return intake.Extraction.model_validate(t).model_dump_json()


@needs_ocr
@pytest.mark.parametrize("name", list(TRUTH))
def test_documents_reach_gemini_as_masked_text_only(gemini, name):
    prompts, replies = gemini
    replies.append(reply(name))
    out = intake.read_document(EVALS / "documents" / name)
    assert out["issues"] == [] and out["kind"] == TRUTH[name]["kind"]
    assert len(prompts) == 1 and pii.leaks(prompts[0], TRUTH[name]["personal"]) == []
    assert "PAY:" in prompts[0] or "Narration" in prompts[0]  # the OCR text is there


@needs_ocr
def test_placeholders_are_put_back_locally(gemini):
    prompts, replies = gemini
    replies.append("")  # set below, once the placeholder for the payee is known
    masked, _ = pii.mask(intake.PROMPT.format(text=intake.ocr(
        EVALS / "documents" / "statement_deccan_nov.png")))
    payee = next(p for p in masked.split("/") if p.startswith("<PERSON_"))
    rows = [{"date": "2026-11-09", "narration": f"UPI/DR/x/{payee}/SBIN/y", "direction": "debit",
             "amount": 15000.0}]
    replies[0] = json.dumps({"kind": "bank_statement", "rows": rows})
    out = intake.read_document(EVALS / "documents" / "statement_deccan_nov.png")
    assert "RAVI K" in out["rows"][0]["narration"] and "RAVI" not in prompts[0]


def test_misread_numbers_are_flagged():
    bad = intake.Extraction.model_validate({"kind": "payslip", "payslip": {
        **TRUTH["payslip_nimbus_nov.png"]["payslip"], "net_monthly_pay": 57150}})
    assert intake.checks(bad) == ["payslip: gross minus deductions is not net pay"]


@pytest.mark.parametrize("name,error", [("notes.txt", "unsupported file type"),
                                        ("missing.png", "file not found")])
def test_bad_files_return_an_error(tmp_path, name, error):
    (tmp_path / "notes.txt").write_text("hi")
    assert error in intake.read_document(tmp_path / name)["error"]


def test_no_tesseract_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(intake.shutil, "which", lambda name: None)
    monkeypatch.setattr(intake, "WINDOWS_TESSERACT", Path("/nowhere/tesseract.exe"))
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    out = intake.read_document(EVALS / "documents" / "payslip_nimbus_nov.png")
    assert "Tesseract OCR is not installed" in out["error"]


def test_fix_handles():
    from risk_agent.intake import fix_handles

    assert fix_handles("SWIGGY/YESB/swiggy@yb! 486.00") == "SWIGGY/YESB/swiggy@ybl 486.00"
    assert fix_handles("ravi@okIcici and BQRPM4417K!") == "ravi@oklcici and BQRPM4417K!"
