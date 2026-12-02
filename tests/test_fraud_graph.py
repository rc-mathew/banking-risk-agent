"""Fraud graph tests on a small hand-made graph, and the LLM question tool with Gemini faked."""

import json

import pytest

from policy_rag.llm import LLMResult
from risk_agent.fraud import graph as G
from risk_agent.fraud import server as fraud_server
from risk_agent.tools import call_tool

DAY = 86_400
# 1-4 share card c1; 4 and 5 share device d1; 5 and 6 share email e1. 9 is after 4.
ROWS = """transaction_id,transaction_dt,amount,entity_type,entity,is_fraud
1,0,100,card,c1,1
2,{d6},50,card,c1,0
3,{d6h},20,card,c1,1
4,{d7},70,card,c1,
4,{d7},70,device,d1,
5,{d5},30,device,d1,1
5,{d5},30,email_addr,e1,1
6,{d2},10,email_addr,e1,0
9,{d8},10,card,c1,1
""".format(d6=6 * DAY, d6h=7 * DAY - 3600, d7=7 * DAY, d5=5 * DAY, d2=2 * DAY, d8=8 * DAY)


@pytest.fixture(autouse=True)
def small_graph(tmp_path, monkeypatch):
    (tmp_path / "g.csv").write_text(ROWS)
    monkeypatch.setattr(G, "EDGES", tmp_path / "g.csv")
    G.load.cache_clear()
    yield
    G.load.cache_clear()


def test_linked_sees_only_earlier_transactions():
    out = G.linked(4)
    assert out["card"]["transactions"] == 3  # 1, 2, 3; not 9, which is later
    assert out["card"]["known_frauds"] == 2 and out["card"]["fraud_ids"] == [3, 1]
    assert out["card"]["in_last_24h"] == 2 and out["card"]["fraud_amount"] == 120
    assert out["device"]["transactions"] == 1 and out["device"]["known_frauds"] == 1


def test_ring_grows_with_hops():
    one, two = G.ring(4, hops=1), G.ring(4, hops=2)
    assert one["transactions"] == 4  # 1, 2, 3 by card and 5 by device
    assert two["transactions"] == 5 and 6 in two["ids"]  # 6 via 5's email
    assert two["known_frauds"] == 3 and two["fraud_rate"] == 0.6


def test_unknown_transaction():
    assert "not in the fraud graph" in G.linked(12345)["error"]


def test_ask_fraud_graph_drops_citations_not_in_the_result(monkeypatch):
    replies = [{"query": "linked", "hops": 2},
               {"answer": "Card c1 had 3 earlier transactions, 2 known frauds.", "cited": [3, 1, 777]}]

    def gen(prompt, response_schema=None, **kw):
        return LLMResult(text=json.dumps(replies.pop(0)), model="fake", cached=False)
    monkeypatch.setattr(fraud_server, "generate", gen)
    out = call_tool(fraud_server.server, "ask_fraud_graph",
                    {"question": "Was this card used for fraud before?", "transaction_id": 4})
    assert out["cited"] == [3, 1] and out["uncited_claims"] == [777]
    assert out["query"]["query"] == "linked" and "2 known frauds" in out["answer"]
