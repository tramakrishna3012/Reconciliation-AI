import json

import pandas as pd
from fastapi.testclient import TestClient

import api
from data_ingest import ensure_id, load_path, make_record_text

PEOPLE_B = [
    {"name": "Asha Rao", "email": "asha@example.com", "city": "Pune"},
    {"name": "Vikram Singh", "email": "vikram@example.com", "city": "Delhi"},
]


def test_load_path_normalizes_columns(tmp_path):
    p = tmp_path / "people.csv"
    p.write_text(" Name ,EMAIL\nAsha,asha@example.com\n", encoding="utf-8")
    df = load_path(p)
    assert list(df.columns) == ["name", "email"]


def test_load_path_reads_json_lines(tmp_path):
    p = tmp_path / "people.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in PEOPLE_B), encoding="utf-8")
    assert len(load_path(p)) == 2


def test_record_text_is_canonical_and_sorted():
    row = pd.Series({"name": "Asha", "city": None, "email": "a@x.com"})
    assert make_record_text(row) == "city:  | email: a@x.com | name: Asha"


def test_ensure_id_adds_sequential_ids():
    assert ensure_id(pd.DataFrame([{"a": 1}, {"a": 2}]))["_id"].tolist() == [1, 2]


def test_exact_duplicate_is_auto_merged_and_unrelated_is_not(agent):
    df_a = pd.DataFrame([PEOPLE_B[0], {"name": "Zed Quinn", "email": "zq@other.org", "city": "Oslo"}])
    out = agent.reconcile(df_a, pd.DataFrame(PEOPLE_B))
    decisions = [r["decision"] for r in out["results"]]
    assert decisions == ["auto-merge", "no-merge"]
    assert out["results"][0]["b_id"] == 1
    assert out["summary"] == {"auto_merged_count": 1, "suggest_merge_count": 0, "no_merge_count": 1}


def test_each_request_uses_its_own_b_records(agent):
    """Regression: a persisted index from an earlier call must not leak into the next one."""
    agent.reconcile(pd.DataFrame([PEOPLE_B[0]]), pd.DataFrame(PEOPLE_B))
    new_b = pd.DataFrame([{"name": "Meera Iyer", "email": "meera@example.com", "city": "Chennai"}])
    out = agent.reconcile(pd.DataFrame([new_b.iloc[0].to_dict()]), new_b)
    assert out["results"][0]["decision"] == "auto-merge"
    assert out["results"][0]["suggested_merged_record"]["name"] == "Meera Iyer"


def test_reconcile_endpoint(agent, monkeypatch):
    monkeypatch.setattr(api, "get_agent", lambda: agent)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    res = client.post("/reconcile", json={"records_a": [PEOPLE_B[1]], "records_b": PEOPLE_B})
    assert res.status_code == 200, res.text
    assert res.json()["results"][0]["b_id"] == 2


def test_chat_refuses_off_topic(agent, monkeypatch):
    monkeypatch.setattr(api, "get_agent", lambda: agent)
    client = TestClient(api.app)
    res = client.post("/chat", json={"messages": [{"role": "user", "content": "What's the weather today?"}]})
    assert "reconciliation" in res.json()["reply"].lower()
