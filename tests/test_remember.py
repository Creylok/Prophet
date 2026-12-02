""" "Remember …" in a chat is a confirmed fact at once; one Memory switch, on (Prophet_v2#267)."""

import time

import psycopg
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet import facts


def test_remember_saves_a_confirmed_fact_and_forget_takes_it_back(make_client):
    fake = FakeOllama(
        replies=[
            call("remember", text="Invoices go out on the 1st of each month."),
            say("Saved as fact #1."),
            call("forget_fact", fact_id=1),
            say("Forgotten."),
        ]
    )
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "remember: invoices on the 1st"}).json()
    run = wait_status(client, run_id["run_id"])
    assert run["status"] == "done"
    offered = {t["function"]["name"] for t in fake.chats[0]["tools"]}
    assert {"remember", "forget_fact"} <= offered
    [fact] = client.get("/api/facts").json()["facts"]
    assert fact["status"] == "confirmed" and fact["text"].startswith("Invoices go out")
    assert fact["origin"] == "the owner in a chat" and fact["run_id"] == run["id"]

    run_id = client.post("/api/messages", json={"text": "forget it"}).json()["run_id"]
    wait_status(client, run_id)
    assert client.get("/api/facts").json()["facts"] == []


def test_tasks_and_agents_never_get_remember(make_client):
    fake = FakeOllama(replies=[say("ok")])
    client = make_client(fake)
    task = client.post("/api/tasks", json={"goal": "Count the legs."}).json()["task_id"]
    assert task
    for _ in range(100):
        if fake.chats:
            break
        time.sleep(0.05)
    assert "remember" not in {t["function"]["name"] for t in fake.chats[0].get("tools") or []}


def test_one_switch_and_on_by_default(make_client, database_url, monkeypatch):
    client = make_client(FakeOllama())
    monkeypatch.setattr(facts, "DEFAULT_ON", True)  # as for the owner
    got = client.get("/api/facts").json()
    assert (got["proposing"], got["linking"], got["tidying"]) == (True, True, True)
    assert client.put("/api/settings/memory", json={"on": "yes"}).status_code == 422
    assert client.put("/api/settings/memory", json={"on": False}).json() == {"memory": False}
    got = client.get("/api/facts").json()
    assert (got["proposing"], got["linking"], got["tidying"]) == (False, False, False)
    client.put("/api/settings/memory", json={"on": True})
    with psycopg.connect(database_url) as conn:
        rows = dict(
            conn.execute(
                "SELECT key, value FROM settings"
                " WHERE key IN ('memory_propose', 'memory_links', 'memory_tidy')"
            ).fetchall()
        )
    assert rows == {"memory_propose": True, "memory_links": True, "memory_tidy": True}


def test_a_proposal_that_repeats_a_known_fact_is_dropped():
    assert facts.repeats("Invoices go out on the 1st", "Invoices go out on the 1st of each month.")
    assert not facts.repeats("Anna leads the sales team", "Invoices go out on the 1st.")
