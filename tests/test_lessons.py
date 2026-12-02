"""👍/👎 on answers and reports, and a skill fix from a report marked wrong (Prophet_v2#281)."""

import json

from fake_ollama import FakeOllama, say
from test_agent import wait_status
from test_tasks import PLAN, wait_task
from test_wait_stages import until

from prophet import lessons


def test_the_owner_rates_a_chat_answer_and_the_trace_shows_it(make_client):
    client = make_client(FakeOllama(replies=[say("Paris is in Spain.")]))
    run_id = client.post("/api/messages", json={"text": "where is Paris?"}).json()["run_id"]
    assert wait_status(client, run_id)["status"] == "done"
    question, answer = client.get("/api/messages").json()
    assert answer["rating"] is None
    url = f"/api/messages/{answer['id']}/rating"
    r = client.put(url, json={"good": False, "note": "Paris is in France"})
    assert r.is_success and r.json()["good"] is False
    assert client.get("/api/messages").json()[-1]["rating"] == {
        "good": False,
        "note": "Paris is in France",
    }
    assert client.get(f"/api/runs/{run_id}").json()["rating"]["note"] == "Paris is in France"
    assert client.put(url, json={"good": True}).json()["note"] == ""  # changed, still one
    assert client.delete(url).is_success
    assert client.get("/api/messages").json()[-1]["rating"] is None
    mine = client.put(f"/api/messages/{question['id']}/rating", json={"good": True})
    assert mine.status_code == 404  # only answers are rated


def test_a_report_marked_wrong_gets_a_skill_fix_the_owner_accepts(make_client):
    fake = FakeOllama(
        combine=None,
        replies=[
            say("Here is the plan:\n" + PLAN),
            say("Result: 603 grows (query #1)."),
            say("Result: carriers have no effect (query #2)."),
            say("Result: combined."),
            say("Result: no errors."),
            say("Report: carriers do not matter."),
        ],
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done" and task["rating"] is None and task["skill_fixes"] == []
    asked = client.post(f"/api/tasks/{task_id}/skill-fixes")
    assert asked.status_code == 409 and asked.json()["detail"] == "not_marked_wrong"

    rated = client.put(
        f"/api/tasks/{task_id}/rating", json={"good": False, "note": "no control group"}
    )
    assert rated.is_success
    checker = next(s for s in client.get("/api/skills").json() if s["name"] == "checker-analyst")
    body = checker["body"] + "\n- Compare with a control group before saying a factor matters."
    fake.replies.append(
        say(json.dumps({"skill": "checker-analyst", "body": body, "why": "adds a control group"}))
    )
    fix_id = client.post(f"/api/tasks/{task_id}/skill-fixes").json()["id"]
    fix = until(
        lambda: next(
            (f for f in client.get(f"/api/tasks/{task_id}").json()["skill_fixes"]
             if f["id"] == fix_id and f["status"] != "working"),
            None,
        )
    )  # fmt: skip
    assert fix["status"] == "waiting", fix
    assert fix["skill"] == "checker-analyst" and fix["base_version"] == checker["version"]
    assert fix["why"] == "adds a control group" and fix["old_body"] == checker["body"]
    prompt = fake.chats[-1]["messages"][1]["content"]
    assert "no control group" in prompt and "=== skill checker-analyst" in prompt
    assert "Report: carriers do not matter." in prompt and fake.chats[-1]["tools"] == []

    assert client.post(f"/api/skill-fixes/{fix_id}/accept").json()["version"] == 2
    after = next(s for s in client.get("/api/skills").json() if s["name"] == "checker-analyst")
    assert after["version"] == 2 and after["body"] == body
    again = client.post(f"/api/skill-fixes/{fix_id}/accept")
    assert again.status_code == 409 and again.json()["detail"] == "fix_not_waiting"

    # A fix written for an older version is not applied over a newer one.
    fake.replies.append(say(json.dumps({"skill": "checker-analyst", "body": body + " Again."})))
    second = client.post(f"/api/tasks/{task_id}/skill-fixes").json()["id"]
    until(
        lambda: all(
            f["status"] != "working"
            for f in client.get(f"/api/tasks/{task_id}").json()["skill_fixes"]
        )
    )
    skill_id = after["id"]
    went_back = client.put(f"/api/skills/{skill_id}/version", json={"version": 1})
    assert went_back.is_success  # the owner went back
    stale = client.post(f"/api/skill-fixes/{second}/accept")
    assert stale.status_code == 409 and stale.json()["detail"] == "skill_changed"
    assert client.post(f"/api/skill-fixes/{second}/reject").is_success


def test_the_answer_is_checked_in_code():
    used = {"a": {"id": 1, "version": 3, "summary": "S", "body": "B"}}
    assert lessons.check({"none": "the data was wrong"}, used)[:2] == ("none", "the data was wrong")
    assert lessons.check({"skill": "b", "body": "x"}, used)[0] == "failed"
    assert lessons.check({"skill": "a", "body": "B"}, used)[1] == "the fix changes nothing"
    assert lessons.check({"skill": "a", "body": "x" * 5000}, used)[0] == "failed"
    status, _, fields = lessons.check({"skill": "a", "body": "B2"}, used)
    assert status == "waiting" and fields == {
        "skill_id": 1,
        "base_version": 3,
        "summary": "S",
        "body": "B2",
    }
    assert lessons.check("not json", used)[0] == "failed"
