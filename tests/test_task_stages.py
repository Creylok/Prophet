"""Task stages (Prophet_v2#273): a stage starts a whole task, waits for it, and passes its
report on; a failed task fails the case, and cancelling the case cancels the task."""

import json

import pytest
from fake_ollama import FakeOllama, say
from test_cases import agent, wait_case
from test_projects import project
from test_tasks import wait_task
from test_wait_stages import until

import prophet.cases

ONE_CHECK = json.dumps({"checks": [{"title": "Codes", "instructions": "share of 603"}]})
TASK = {
    "name": "Analyse",
    "kind": "task",
    "instructions": "Find why refusals grew for {case_note}.",
}


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)
    monkeypatch.setattr(prophet.cases, "WAIT_TICK", 0.02)


def setup(make_client, replies, stages):
    fake = FakeOllama(replies=replies)
    client = make_client(fake)
    agent_id = agent(client, project(client))
    saved = client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages})
    assert saved.is_success, saved.text
    return fake, client, agent_id


def start(client, agent_id, note=""):
    r = client.post(f"/api/agents/{agent_id}/cases", json={"note": note})
    assert r.is_success, r.text
    return r.json()["id"]


def test_a_task_stage_starts_a_task_waits_and_passes_its_report_on(make_client):
    fake, client, agent_id = setup(
        make_client,
        [
            say("Result: carrier X lost 3 routes."),  # stage 1, a work stage
            say(ONE_CHECK),  # the task: plan, check, review, report
            say("Result: 603 grew on carrier X (query #1)."),
            say("Result: no errors."),
            say("Report: carrier X's routes broke."),
            say("Result: told the team."),  # stage 3 sees the report
        ],
        [
            {"name": "Look", "instructions": "Look at the carriers."},
            TASK,
            {"name": "Tell", "instructions": "Say what to do."},
        ],
    )
    stages = client.get(f"/api/agents/{agent_id}").json()["stages"]
    assert [s["kind"] for s in stages] == ["work", "task", "work"]
    assert stages[1]["model"] is None and stages[1]["tools"] == []

    case_id = start(client, agent_id, "av9 in November")
    case = wait_case(client, case_id, timeout=15)
    assert case["status"] == "done", case
    task_id = case["stages"][1]["task_id"]
    assert task_id and case["stages"][1]["run_id"] is None
    assert case["stages"][1]["result"].startswith(f"Result: task #{task_id}'s report:")
    assert "carrier X's routes broke" in case["stages"][1]["result"]

    task = wait_task(client, task_id)
    assert task["status"] == "done" and task["case_id"] == case_id
    assert task["agent"] == "Atlas" and task["agent_id"] == agent_id
    # The goal: the instructions with the case's note, then the earlier result.
    assert task["goal"].startswith("Find why refusals grew for av9 in November.")
    assert 'The result of the earlier stage "Look"' in task["goal"]
    assert "carrier X lost 3 routes" in task["goal"]
    # The task's card in the project's chat says who started it.
    project_id = client.get(f"/api/agents/{agent_id}").json()["project_id"]
    chat = client.get("/api/messages", params={"project_id": project_id}).json()
    card = next(m for m in chat if m.get("task_id") == task_id and m["channel"] == "task")
    assert f"started by Atlas, case #{case_id}" in card["content"]
    # The stage after it worked on the report.
    assert "carrier X's routes broke" in fake.chats[-1]["messages"][1]["content"]


def test_a_failed_task_fails_its_stage_and_the_case(make_client):
    _, client, agent_id = setup(
        make_client, [say("I will check everything."), say("Still no JSON.")], [TASK]
    )
    case_id = start(client, agent_id)
    case = wait_case(client, case_id, timeout=15)
    assert case["status"] == "failed"
    task_id = case["stages"][0]["task_id"]
    assert case["stages"][0]["status"] == "failed"
    assert f"task #{task_id} failed" in case["error"] and "JSON" in case["error"]


def test_cancelling_the_case_cancels_its_task(make_client):
    fake, client, agent_id = setup(make_client, ["hang"], [TASK])
    case_id = start(client, agent_id)
    row = until(lambda: (client.get(f"/api/cases/{case_id}").json()["stages"] or [{}])[0])
    assert row["status"] == "waiting" and row["task_id"]
    task_id = row["task_id"]
    until(lambda: fake.chats)  # the task's planner is at work
    assert client.post(f"/api/cases/{case_id}/cancel").is_success
    case = wait_case(client, case_id)
    assert case["status"] == "cancelled"
    task = wait_task(client, task_id)
    assert task["status"] == "cancelled"


def test_a_task_stage_needs_its_goal(make_client):
    _, client, agent_id = setup(make_client, [], [TASK])
    bad = client.put(
        f"/api/agents/{agent_id}/stages",
        json={"stages": [{"name": "Analyse", "kind": "task", "instructions": " "}]},
    )
    assert bad.status_code == 422 and bad.json()["detail"] == "task_without_goal"
