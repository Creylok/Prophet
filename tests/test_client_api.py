"""The HTTP API for clients (/api/v1) and its event stream."""

import json

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from psycopg.rows import dict_row
from test_agent import wait_status

from prophet import memory_files


@pytest.fixture
def keyed(make_client):
    """(owner, client with only a key): the owner's cookie is set aside."""

    def build(fake, scopes=("chat",), name="voice"):
        owner = make_client(fake)
        made = owner.post("/api/clients", json={"name": name, "scopes": list(scopes)}).json()
        cookies = dict(owner.cookies)
        owner.cookies.clear()
        owner.headers["Authorization"] = f"Bearer {made['key']}"

        def as_owner():
            owner.headers.pop("Authorization", None)
            owner.cookies.update(cookies)
            return owner

        return owner, as_owner

    return build


def events(client, path, headers=None):
    """The events of a stream that ends (a run's), as (id, name, data)."""
    out, current = [], {}
    with client.stream("GET", path, headers=headers or {}) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith(":"):
                continue
            if not line:
                if current:
                    out.append((current["id"], current["event"], json.loads(current["data"])))
                current = {}
                continue
            key, _, value = line.partition(": ")
            current[key] = value
    return out


def test_a_client_chats_and_waits_for_the_answer(keyed):
    client, as_owner = keyed(FakeOllama(replies=[say("Hello from Prophet.")]))
    run_id = client.post("/api/v1/chat", json={"text": "Hi"}).json()["run_id"]
    run = client.get(f"/api/v1/runs/{run_id}", params={"wait": 10}).json()
    assert run["status"] == "done" and run["answer"] == "Hello from Prophet."

    messages = client.get("/api/v1/messages").json()
    assert [(m["role"], m["channel"]) for m in messages][0] == ("user", "client:voice")
    # The owner's API stays closed to the key.
    assert client.get("/api/messages").status_code == 401
    assert as_owner().get("/api/messages").json()[0]["channel"] == "client:voice"


def test_refusals_carry_their_status(keyed):
    client, _ = keyed(FakeOllama(), scopes=["chat"])
    assert (
        client.post("/api/v1/tasks", json={"goal": "Count the calls of October"}).status_code == 403
    )
    assert client.get("/api/v1/goals/1").status_code == 403
    nope = client.post("/api/v1/chat", json={"text": "hi", "project": "nope"})
    assert nope.status_code == 404 and 'no project "nope"' in nope.json()["detail"]
    assert client.post("/api/v1/chat", json={"text": "   "}).status_code == 422
    assert client.get("/api/v1/runs/999").status_code == 404
    assert client.post("/api/v1/questions/999/answer", json={"text": "x"}).status_code == 409
    assert client.get("/api/v1/events", params={"run": 999}).status_code == 404


def test_the_event_stream_of_a_run_and_a_reconnect(keyed):
    fake = FakeOllama(replies=[call("current_time"), say("It is morning.")])
    client, as_owner = keyed(fake)
    run_id = client.post("/api/v1/chat", json={"text": "What time is it?"}).json()["run_id"]

    got = events(client, f"/api/v1/events?run={run_id}")
    names = [
        (name, data.get("kind") or data.get("role") or data.get("status")) for _, name, data in got
    ]
    # Connected after the message was sent, the stream still starts at the run's beginning.
    assert ("message", "user") in names and ("message", "assistant") in names
    assert [n for n in names if n[0] == "step"] == [
        ("step", "llm"),
        ("step", "tool"),
        ("step", "llm"),
    ]
    assert names[-1] == ("run", "done")
    answer = next(d for _, n, d in got if n == "message" and d["role"] == "assistant")
    assert answer["content"] == "It is morning." and answer["run_id"] == run_id

    # Back with the id of the second step: only what came after it.
    second = [i for i, n, _ in got if n == "step"][1]
    again = events(client, f"/api/v1/events?run={run_id}", {"Last-Event-ID": second})
    assert [n for _, n, d in again if n == "step"] == ["step"]
    assert ("message", "assistant") in [(n, d.get("role")) for _, n, d in again]
    assert wait_status(as_owner(), run_id)["status"] == "done"


def test_a_question_reaches_the_stream_and_the_client_answers(keyed):
    fake = FakeOllama(replies=[call("ask_owner", question="Which month?"), say("October, then.")])
    client, _ = keyed(fake)
    run_id = client.post("/api/v1/chat", json={"text": "Count calls"}).json()["run_id"]
    asked = client.get(f"/api/v1/runs/{run_id}", params={"wait": 10}).json()
    assert asked["status"] == "waiting"
    [question] = asked["questions"]
    assert [q["id"] for q in client.get("/api/v1/questions").json()] == [question["id"]]

    answered = client.post(f"/api/v1/questions/{question['id']}/answer", json={"text": "Oct"})
    assert answered.status_code == 200
    got = events(client, f"/api/v1/events?run={run_id}")
    kinds = [n for _, n, _ in got]
    assert "question" in kinds and kinds[-1] == "run"
    assert got[-1][2]["status"] == "done"
    assert client.get(f"/api/v1/runs/{run_id}").json()["answer"] == "October, then."


def test_tasks_need_their_scope_and_can_be_followed(keyed):
    client, _ = keyed(FakeOllama(plans=["hang"]), scopes=["tasks"])
    assert client.post("/api/v1/chat", json={"text": "hi"}).status_code == 403
    task_id = client.post("/api/v1/tasks", json={"goal": "Count the calls of October"}).json()[
        "task_id"
    ]
    task = client.get(f"/api/v1/tasks/{task_id}").json()
    assert task["goal"] == "Count the calls of October" and task["project"] is None
    assert client.post(f"/api/v1/tasks/{task_id}/cancel").status_code == 200
    assert client.get(f"/api/v1/tasks/{task_id}").json()["status"] == "cancelled"
    assert client.post(f"/api/v1/tasks/{task_id}/cancel").status_code == 409


# ---- memory: texts a client puts into long-term memory (scope "memory") --------


@pytest.fixture
def no_help(monkeypatch):
    monkeypatch.setattr(memory_files, "help_pages", dict)


def memory_items(database_url):
    with psycopg.connect(database_url, row_factory=dict_row, autocommit=True) as conn:
        return conn.execute(
            "SELECT title, body, kind, trust, distilled_at IS NOT NULL AS read,"
            " happened_at::date::text AS day FROM memory_items WHERE source = 'client'"
            " ORDER BY id"
        ).fetchall()


def test_a_client_puts_texts_into_memory_and_takes_them_out(keyed, database_url, no_help):
    fake = FakeOllama()
    client, as_owner = keyed(fake, scopes=("memory",), name="tg-account")
    key = "chat:42:2026-11-09:1"
    sent = {"key": key, "text": "Анна: пришли отчёт до пятницы", "title": "Work, 2026-11-09"}
    assert client.post("/api/v1/memory", json=sent).json() == {"key": key, "changed": True}
    assert client.post("/api/v1/memory", json=sent).json()["changed"] is False
    old = {
        "key": "chat:42:2026-05-01:1",
        "text": "Старое сообщение",
        "happened_at": "2026-05-01T10:00:00+03:00",
        "news": False,
    }
    assert client.post("/api/v1/memory", json=old).json()["changed"] is True
    [new, history] = memory_items(database_url)
    assert (new["title"], new["kind"], new["trust"], new["read"]) == (
        "Work, 2026-11-09", "episode", "auto", False,
    )  # fmt: skip
    assert (history["title"], history["read"], history["day"]) == (old["key"], True, "2026-05-01")

    # Checked in code.
    bad = [
        {**sent, "key": "-x"},
        {**sent, "key": "a b"},
        {**sent, "text": "   "},
        {**sent, "happened_at": "2026-11-09T10:00:00"},
        {**sent, "happened_at": "2999-01-01T00:00:00Z"},
    ]
    for body in bad:
        assert client.post("/api/v1/memory", json=body).status_code == 422, body
    assert client.post("/api/v1/memory", json={**sent, "project": "nope"}).status_code == 404
    assert client.delete("/api/v1/memory").status_code == 422
    assert client.delete("/api/v1/memory", params={"key": "x", "prefix": "x"}).status_code == 422

    # The indexer cuts them like any text, and search finds them.
    indexer = client.app.state.indexer
    client.portal.call(indexer.run_pass)
    with psycopg.connect(database_url, row_factory=dict_row, autocommit=True) as conn:
        found = conn.execute(
            "SELECT count(*) AS n FROM memory_chunks c JOIN memory_items m ON m.id = c.item_id"
            " WHERE m.source = 'client' AND c.tsv @@ plainto_tsquery('russian', 'отчёт')"
        ).fetchone()
    assert found["n"] == 1

    # A prefix is literal; only the client's own texts go.
    assert client.delete("/api/v1/memory", params={"prefix": "chat:4_"}).json() == {"forgotten": 0}
    assert client.delete("/api/v1/memory", params={"prefix": "chat:42:2026-05"}).json() == {
        "forgotten": 1
    }
    assert [i["title"] for i in memory_items(database_url)] == ["Work, 2026-11-09"]

    # Revoking the key takes the rest out at the next pass.
    owner = as_owner()
    [made] = owner.get("/api/clients").json()["keys"]
    assert owner.delete(f"/api/clients/{made['id']}").is_success
    client.portal.call(indexer.run_pass)
    assert memory_items(database_url) == []


def test_memory_needs_its_scope(keyed):
    client, _ = keyed(FakeOllama(), scopes=("chat",))
    sent = {"key": "a", "text": "b"}
    assert client.post("/api/v1/memory", json=sent).status_code == 403
    assert client.delete("/api/v1/memory", params={"key": "a"}).status_code == 403


def test_news_is_read_for_facts_and_history_is_not(keyed, database_url, no_help):
    fake = FakeOllama()
    client, as_owner = keyed(fake, scopes=("memory",), name="tg-account")
    bearer = client.headers["Authorization"]
    assert as_owner().put("/api/settings/memory-propose", json={"on": True}).is_success
    client.cookies.clear()
    client.headers["Authorization"] = bearer
    history = {"key": "h", "text": "Иван: сделай отчёт к 1 мая", "news": False}
    assert client.post("/api/v1/memory", json=history).is_success
    news = {
        "key": "n",
        "title": "Work chat, 2026-11-09",
        "text": "Анна → Иван: пришли отчёт до 13 ноября",
        "happened_at": "2026-11-09T12:00:00+00:00",
    }
    assert client.post("/api/v1/memory", json=news).is_success
    fact = "Анна попросила Ивана прислать отчёт до 13 ноября."
    fake.replies.append(say('{"facts": [{"text": "' + fact + '", "remind_on": "2026-11-13"}]}'))
    client.portal.call(client.app.state.indexer.run_pass)
    [asked] = fake.chats
    assert "who asked whom" in asked["messages"][0]["content"]
    assert "Text (Work chat, 2026-11-09, 2026-11-09):" in asked["messages"][1]["content"]
    owner = as_owner()
    [proposed] = owner.get("/api/facts?status=proposed").json()["facts"]
    assert (proposed["text"], proposed["remind_on"]) == (fact, "2026-11-13")
    assert proposed["origin"] == "Work chat, 2026-11-09"
