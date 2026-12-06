"""Limits the owner sets in Omniscient: validated, stored, used by the next run."""

import json

from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_tasks import wait_task


def test_limits_have_defaults_and_refuse_wrong_values(make_client):
    client = make_client(FakeOllama())
    got = client.get("/api/settings/limits").json()
    assert got["values"]["check_generations"] == 3 and got["values"]["chat_steps"] == 16
    names = {item["name"] for item in got["limits"]}
    assert {"check_generations", "parallel_checks", "helpers_per_check"} <= names

    for bad in (
        {"check_generations": 0},
        {"check_generations": "2"},
        {"chat_steps": True},
        {"no_such": 1},
    ):
        assert client.put("/api/settings/limits", json=bad).status_code == 422
    saved = client.put("/api/settings/limits", json={"check_generations": 5}).json()["values"]
    assert saved["check_generations"] == 5 and saved["chat_steps"] == 16
    client.put("/api/settings/limits", json={"chat_steps": 4})
    values = client.get("/api/settings/limits").json()["values"]
    assert values["check_generations"] == 5 and values["chat_steps"] == 4


def test_the_next_run_uses_the_new_limits(make_client):
    fake = FakeOllama(replies=[call("current_time"), call("current_time"), say("Sum-up.")])
    client = make_client(fake)
    assert client.put(
        "/api/settings/limits", json={"chat_steps": 2, "check_generations": 1}
    ).is_success
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "failed" and "limit of 2 steps" in run["error"]


def test_no_helpers_means_no_delegate_tool(make_client):
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    fake = FakeOllama(
        replies=[say(one), say("Result: done."), say("Result: no errors."), say("Report.")]
    )
    client = make_client(fake)
    assert client.put("/api/settings/limits", json={"helpers_per_check": 0}).is_success
    task_id = client.post("/api/tasks", json={"goal": "Why do calls fail?"}).json()["task_id"]
    assert wait_task(client, task_id)["status"] == "done"
    check_tools = {t["function"]["name"] for t in fake.chats[1]["tools"]}
    assert "delegate" not in check_tools and "current_time" in check_tools


def test_a_general_task_may_have_up_to_500_steps(make_client):
    client = make_client(FakeOllama())
    saved = client.put("/api/settings/limits", json={"general_steps": 500}).json()["values"]
    assert saved["general_steps"] == 500
    assert client.put("/api/settings/limits", json={"general_steps": 501}).status_code == 422


def test_the_longest_command_is_the_owners_limit(make_client):
    run = lambda **kw: call("run_command", node="mac", path="/w", command="ls", **kw)  # noqa: E731
    fake = FakeOllama(replies=[run(timeout=700), say("Too long."), run(timeout=700), say("No.")])
    client = make_client(fake)

    def error():
        run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
        spans = wait_status(client, run_id)["spans"]
        return next(s for s in spans if s["kind"] == "tool")["error"]

    assert "timeout: 1 to 600 seconds" in error()
    assert client.put("/api/settings/limits", json={"command_seconds": 7201}).status_code == 422
    assert client.put("/api/settings/limits", json={"command_seconds": 900}).is_success
    assert "timeout" not in error()  # past the check: the node is what is missing
