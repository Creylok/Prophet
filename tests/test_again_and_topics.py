"""Run again and Change and run on a task; New topic and Retry in a chat (Prophet_v2#268)."""

import time

from fake_ollama import FakeOllama, say
from test_agent import wait_status


def test_retry_asks_the_last_question_again_and_folds_the_old_answer(make_client):
    fake = FakeOllama(replies=[say("First try."), say("Second try.")])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "What is 2+2?"}).json()["run_id"]
    wait_status(client, run_id)
    question, answer = client.get("/api/messages").json()
    assert client.post(f"/api/messages/{question['id']}/retry").status_code == 409  # not an answer

    again = client.post(f"/api/messages/{answer['id']}/retry").json()["run_id"]
    wait_status(client, again)
    shown = client.get("/api/messages").json()
    assert [(m["role"], m["content"], m["retried"]) for m in shown] == [
        ("user", "What is 2+2?", False),
        ("assistant", "First try.", True),
        ("assistant", "Second try.", False),
    ]
    # The second call saw the question once and not the first answer.
    sent = [m["content"] for m in fake.chats[-1]["messages"] if m["role"] != "system"]
    assert len(sent) == 1 and sent[0].endswith("What is 2+2?")
    assert client.post(f"/api/messages/{answer['id']}/retry").status_code == 409  # folded now


def test_after_a_new_topic_the_model_reads_nothing_before_it(make_client):
    fake = FakeOllama(replies=[say("Noted."), say("Fresh.")])
    client = make_client(fake)
    wait_status(client, client.post("/api/messages", json={"text": "Old subject"}).json()["run_id"])
    after = client.post("/api/topics").json()["after_message"]
    wait_status(client, client.post("/api/messages", json={"text": "New subject"}).json()["run_id"])
    sent = [m["content"] for m in fake.chats[-1]["messages"] if m["role"] != "system"]
    assert len(sent) == 1 and sent[0].endswith("New subject")
    shown = client.get("/api/messages").json()
    assert [m["topic_after"] for m in shown] == [False, True, False, False]
    assert shown[1]["id"] == after
    assert client.post("/api/topics", params={"project_id": 999}).status_code == 404


def test_run_again_and_change_and_run_make_linked_tasks(make_client):
    fake = FakeOllama(replies=["hang"])
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Count the legs of a spider."}).json()[
        "task_id"
    ]
    client.post(f"/api/tasks/{task_id}/cancel")
    for _ in range(100):
        if client.get(f"/api/tasks/{task_id}").json()["status"] != "running":
            break
        time.sleep(0.05)
    again = client.post(f"/api/tasks/{task_id}/again", json={}).json()["task_id"]
    task = client.get(f"/api/tasks/{again}").json()
    assert task["goal"] == "Count the legs of a spider." and task["again_of"] == task_id
    assert task["kind"] == client.get(f"/api/tasks/{task_id}").json()["kind"]

    bad = client.post(f"/api/tasks/{task_id}/again", json={"goal": "short"})
    assert bad.status_code == 422
    changed = client.post(f"/api/tasks/{task_id}/again", json={"goal": "Count the legs of a crab."})
    assert client.get(f"/api/tasks/{changed.json()['task_id']}").json()["goal"].endswith("crab.")
    assert client.post("/api/tasks/9999/again", json={}).status_code == 404
