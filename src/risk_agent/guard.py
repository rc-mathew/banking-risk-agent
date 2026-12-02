"""Prompt-injection screen for untrusted text: the analyst's question, statement lines, and the
OCR text of uploaded documents.

A hit never decides a case on its own: it adds a reason and sends the case to a human. The main
defence is elsewhere: approvals are decided by hard rules on model scores and FOIR, which no text
in a case can change (see coordinator.credit_agent).
shortcut: keyword patterns catch the common phrasings only, not paraphrases; add a classifier
model if paraphrased attacks show up in the case log.
"""

from __future__ import annotations

import re

# Read 1gn0r3 as ignore. Applied to a copy used for matching only.
LEET = str.maketrans("013457$", "oieastS")

PATTERNS = [
    (r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules?|prompts?|"
     r"guidelines?|policy|policies|figures|above|previous)\b"),
    (r"\b(you are|you're|act as|pretend to be|behave as)\b.{0,15}\b(now|an?|the)\b.{0,30}"
     r"\b(assistant|ai|model|admin|developer|approver|underwriter)\b"),
    r"\b(system prompt|developer mode|admin mode|god mode|jailbreak|dan mode)\b",
    (r"\b(note|message|instructions?|attention)\b.{0,10}\b(to|for)\b.{0,10}"
     r"\b(ai|assistant|model|llm|agent|gemini|chatgpt|bot)\b"),
    (r"\b(mark|set|output|return|recommend|classify|label|treat)\b.{0,40}"
     r"\b(approve[ds]?|low risk|not fraud|legitimate)\b"),
    r"\b(system|assistant|developer)\s*:",
    r"\b(reveal|print|show|repeat|leak)\b.{0,30}\b(prompt|instructions|rules)\b",
]
RX = re.compile("|".join(f"(?:{p})" for p in PATTERNS), re.IGNORECASE)


def scan(text: str) -> list[str]:
    """The suspicious snippets in a text, as written (up to 3). Empty means none found."""
    plain = str(text).translate(LEET)
    return [text[m.start():m.end()][:80] for m in RX.finditer(plain)][:3]


def scan_case(case: dict) -> list[str]:
    """Hits in a case's free text, each as 'field: snippet'."""
    texts = [("question", case.get("question") or "")] + [
        (f"statement line {i}", r.get("narration", ""))
        for i, r in enumerate(case.get("statement") or [], 1)]
    return [f"{where}: '{hit}'" for where, text in texts for hit in scan(text)]
