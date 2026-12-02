"""Personal data masking: nothing personal reaches the hosted LLM.

Every prompt to Gemini goes through `ask`, which masks it first with Presidio (spaCy's small
English model for names, plus Indian patterns: PAN, Aadhaar, UPI IDs, phone and account numbers).
Each value becomes a numbered placeholder such as <PERSON_1>, the same one each time it occurs.
`unmask` puts the values back, on this machine only, for data that stays local.
"""

from __future__ import annotations

import re
from functools import lru_cache

from pydantic import BaseModel

from policy_rag.llm import generate

# label: (regex, score). Every score here clears the 0.5 threshold: no context word needed.
PATTERNS = {
    "EMAIL_ADDRESS": (r"\b[\w.%+\-]+@[\w\-]+(?:\.[\w\-]+)*\.[a-z]{2,}\b", 0.9),
    "IN_PAN": (r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b", 0.85),
    "IN_AADHAAR": (r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b", 0.6),
    "UPI_ID": (r"\b[\w.\-]{2,}@(?:ok)?[a-z]{2,}\b(?!\.[a-z])", 0.7),
    "IN_PHONE": (r"(?<!\d)(?:\+91[ \-]*|0)?[6-9]\d{4}[ \-]*\d{5}(?!\d)", 0.6),
    # Any run of 9-18 digits: account numbers rarely carry a label OCR reads cleanly ("Alc No").
    "BANK_ACCOUNT": (r"(?<!\d)\d{9,18}(?!\d)", 0.5),
}
ENTITIES = ["PERSON", "CREDIT_CARD", *PATTERNS]  # our own e-mail pattern: no network lookup

NAME = r"[A-Z][a-z][A-Za-z.']*(?:[ \t]+(?:[A-Z][a-z][A-Za-z.']*|[A-Z]\.?(?![A-Za-z]))){0,3}"
# Names that documents print after a label, and payees of person-to-person transfers. spaCy's
# small model misses most names in capitals, so these structured rules come first.
NAME_RULES = [
    rf"(?:Employee(?: name)?|Name|Customer|Account holder|Account name|Holder)\s*[:\-]\s*({NAME})",
    rf"(?:Account statement|Statement of account)(?:\s+for)?\s+({NAME}?)(?=\s{{2,}}|\s+Period|$)",
    r"IMPS/(?:DR|CR)/(?:\d{6,}/)?([A-Z][A-Z .]+?)/",  # IMPS payees are people
    r"UPI/(?:DR|CR)/(?:\d{6,}/)?([A-Z][A-Z .]+?)/[A-Z]{4}/[\w.\-]+@ok\w+",  # GPay handles
]
# UPI transaction references are 12 digits, like Aadhaar: masked too, a safe over-mask.


@lru_cache(maxsize=1)
def _engine():
    import logging

    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}).create_engine()
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)  # unmapped spaCy labels
    engine = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    for label, (regex, score) in PATTERNS.items():
        engine.registry.add_recognizer(PatternRecognizer(
            supported_entity=label, patterns=[Pattern(label, regex, score)]))
    return engine


def _squeeze(text: str) -> tuple[str, list[int]]:
    """Text with runs of spaces cut to one, and each kept character's index in the original."""
    out, where = [], []
    for i, ch in enumerate(text):
        if ch == " " and out and out[-1] == " ":
            continue
        out.append(ch)
        where.append(i)
    return "".join(out), where


def mask(text: str) -> tuple[str, dict[str, str]]:
    """Text with personal values replaced by placeholders, and the placeholder -> value map.
    Names are also looked for in a Title Case copy, since statements print them in capitals."""
    found = {(r.start, r.end, r.entity_type)
             for r in _engine().analyze(text, language="en", entities=ENTITIES,
                                        score_threshold=0.5)}
    # OCR leaves runs of spaces that hide names from spaCy: look again with single spaces.
    squeezed, where = _squeeze(text)
    for r in _engine().analyze(squeezed, language="en", entities=["PERSON"],
                               score_threshold=0.5):
        found.add((where[r.start], where[r.end - 1] + 1, "PERSON"))
    # Names printed in capitals: look again in a Title Case copy, keeping only all-caps words.
    for r in _engine().analyze(text.title(), language="en", entities=["PERSON"],
                               score_threshold=0.5):
        if text[r.start:r.end].isupper():
            found.add((r.start, r.end, "PERSON"))
    patterns = [s for s in found if s[2] != "PERSON"]
    names = [s for s in found if s[2] == "PERSON"
             and re.fullmatch(r"[A-Za-z][A-Za-z .']*\s+[A-Za-z][A-Za-z .']*", text[s[0]:s[1]])
             and not any(p[0] < s[1] and s[0] < p[1] for p in patterns)]  # 2+ words only
    for rule in NAME_RULES:
        names += [(m.start(1), m.end(1), "PERSON") for m in re.finditer(rule, text)
                  if m.group(1).strip()]
    # A name found once is masked everywhere, in any case and spacing ("Arjun  Menon", "ARJUN").
    values = {text[a:b] for a, b, _ in names}
    values |= {" ".join(v.split()[1:]) for v in values if len(v.split()) >= 3}  # "RENT RAVI K"
    for value in values:
        rx = r"\s+".join(map(re.escape, value.split()))
        names += [(m.start(), m.end(), "PERSON") for m in re.finditer(rx, text, re.IGNORECASE)]
    spans = sorted(set(patterns) | set(names), key=lambda s: (s[0], -s[1]))
    keep, end = [], -1
    for s in spans:  # longest first at each start; drop overlaps
        if s[0] >= end:
            keep.append(s)
            end = s[1]
    mapping: dict[str, str] = {}
    numbers: dict[tuple[str, str], str] = {}
    out, last = [], 0
    for start, stop, label in keep:
        value = text[start:stop]
        key = (label, " ".join(value.lower().split()))
        if key not in numbers:
            numbers[key] = f"<{label}_{sum(k[0] == label for k in numbers) + 1}>"
            mapping[numbers[key]] = value
        out += [text[last:start], numbers[key]]
        last = stop
    return "".join(out + [text[last:]]), mapping


def unmask(text: str, mapping: dict[str, str]) -> str:
    for placeholder, value in mapping.items():
        text = text.replace(placeholder, value)
    return text


def ask(prompt: str, schema: type[BaseModel], restore: bool = False) -> tuple[str, bool]:
    """Gemini's JSON answer to the masked prompt, and whether it came from the cache.
    restore=True puts the personal values back in the answer, for results that stay on this
    machine; never send such a result to Gemini."""
    masked, mapping = mask(prompt)
    res = generate(masked, response_schema=schema)
    return (unmask(res.text, mapping) if restore else res.text), res.cached


def leaks(text: str, values: list[str]) -> list[str]:
    """The values that appear in the text, compared without spaces, dashes or case."""
    def norm(s: str) -> str:
        return re.sub(r"[\s\-]", "", s).lower()
    t = norm(text)
    return [v for v in values if norm(v) in t]
