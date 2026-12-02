"""Document intake tests. Offline: Gemini Vision is faked; the sample documents are real files."""

from pathlib import Path

import pytest
import yaml

from risk_agent import intake

EVALS = Path(__file__).resolve().parents[1] / "evals"
TRUTH = yaml.safe_load((EVALS / "intake_truth.yaml").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def vision(monkeypatch, tmp_path):
    """Fake Gemini Vision: answers with the next scripted JSON; counts the calls."""
    monkeypatch.setattr(intake, "CACHE_DIR", tmp_path / "cache")
    calls = []

    def fake(data, mime):
        calls.append(mime)
        return replies.pop(0)
    replies: list[str] = []
    monkeypatch.setattr(intake, "_vision", fake)
    return replies, calls


def as_json(truth: dict) -> str:
    return intake.Extraction.model_validate(truth).model_dump_json()


def test_reads_a_payslip_and_checks_its_arithmetic(vision):
    replies, calls = vision
    replies.append(as_json(TRUTH["payslip_nimbus_nov.png"]))
    out = intake.read_document(EVALS / "documents" / "payslip_nimbus_nov.png")
    assert out["kind"] == "payslip" and out["payslip"]["net_monthly_pay"] == 75150
    assert out["issues"] == [] and calls == ["image/png"]


def test_misread_numbers_are_flagged(vision):
    replies, _ = vision
    bad = {"kind": "payslip", "payslip": {**TRUTH["payslip_nimbus_nov.png"]["payslip"],
                                          "net_monthly_pay": 57150}}
    replies.append(as_json(bad))
    out = intake.read_document(EVALS / "documents" / "payslip_nimbus_nov.png")
    assert out["issues"] == ["payslip: gross minus deductions is not net pay"]


def test_pdf_statement_and_the_cache(vision):
    replies, calls = vision
    replies.append(as_json(TRUTH["statement_konkan_oct.pdf"]))
    path = EVALS / "documents" / "statement_konkan_oct.pdf"
    first, second = intake.read_document(path), intake.read_document(path)
    assert len(first["rows"]) == 5 and calls == ["application/pdf"]  # second read is cached
    assert second["cached"] is True and second["rows"] == first["rows"]


@pytest.mark.parametrize("name,error", [("notes.txt", "unsupported file type"),
                                        ("missing.png", "file not found")])
def test_bad_files_return_an_error(tmp_path, name, error):
    (tmp_path / "notes.txt").write_text("hi")
    assert error in intake.read_document(tmp_path / name)["error"]


def test_model_failure_returns_an_error(monkeypatch):
    def down(data, mime):
        raise RuntimeError("503 UNAVAILABLE")
    monkeypatch.setattr(intake, "_vision", down)
    out = intake.read_document(EVALS / "documents" / "payslip_nimbus_nov.png")
    assert out == {"file": "payslip_nimbus_nov.png", "error": "RuntimeError: 503 UNAVAILABLE"}
