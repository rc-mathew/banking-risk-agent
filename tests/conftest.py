import pytest

from risk_agent import memory


@pytest.fixture(autouse=True)
def case_db(tmp_path, monkeypatch):
    """Every test writes its case log to a fresh temporary database, never to data/."""
    monkeypatch.setattr(memory, "DB", tmp_path / "cases.db")
    return memory.DB
