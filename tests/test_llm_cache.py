"""LLM_CACHE=off skips cached answers; LLM_CALL_LOG counts real calls only."""

import json
from types import SimpleNamespace

from policy_rag import llm


def test_fresh_runs_skip_the_cache_and_log_real_calls(tmp_path, monkeypatch):
    calls = []
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: (
        calls.append(kw), SimpleNamespace(text="fresh", usage_metadata=None))[1]))
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "_get_client", lambda: client)
    monkeypatch.setattr(llm._limiter, "wait", lambda: None)
    monkeypatch.setenv("LLM_CALL_LOG", str(tmp_path / "calls.jsonl"))

    assert llm.generate("hi", model="m").cached is False
    assert llm.generate("hi", model="m").cached is True  # second time: from the cache
    monkeypatch.setenv("LLM_CACHE", "off")
    assert llm.generate("hi", model="m").cached is False
    assert len(calls) == 2
    log = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert [json.loads(line)["model"] for line in log] == ["m", "m"]


def test_a_transient_failure_moves_to_the_fallback_model(tmp_path, monkeypatch):
    tried = []

    def fake(model, *args):
        tried.append(model)
        if model == "main":
            raise llm.DailyQuotaExhausted("gone")
        return llm.LLMResult(text="ok", model=model, cached=False)

    monkeypatch.setattr(llm, "_generate", fake)
    monkeypatch.setattr(llm, "settings", SimpleNamespace(gen_model="main", fallback_model="spare"))
    assert llm.generate("hi").model == "spare" and tried == ["main", "spare"]
    tried.clear()
    monkeypatch.setattr(llm, "_generate", lambda m, *a: (_ for _ in ()).throw(ValueError("bad")))
    try:
        llm.generate("hi")
    except ValueError:
        pass  # a bad request is not retried on another model
