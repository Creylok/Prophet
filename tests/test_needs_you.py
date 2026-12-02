"""What waits for the owner in one list; Telegram on unattended failures (Prophet_v2#257)."""

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_agents import node_with_tools
from test_approvals import waiting
from test_cases import agent, fake_node_calls
from test_projects import project
from test_schedules import due_now, tick, wait_idle

import prophet.approvals
import prophet.cases
import prophet.schedules


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)
    monkeypatch.setattr(prophet.approvals, "POLL", 0.05)
    monkeypatch.setattr(prophet.schedules, "TICK", 3600)  # ticked by hand


def needs(client):
    return client.get("/api/needs-you").json()["items"]


def told_list(client):
    told = []

    async def notify(text):
        told.append(text)

    client.app.state.cases.notify = notify
    client.app.state.scheduler.notify = notify
    return told


def test_a_scheduled_case_that_fails_is_told_and_listed_until_seen(make_client, database_url):
    client = make_client(FakeOllama(models=("other:7b",)))  # no server has the model
    told = told_list(client)
    agent_id = agent(client, project(client, name="Pool"), "live")
    stages = {"stages": [{"name": "Close"}]}
    assert client.put(f"/api/agents/{agent_id}/stages", json=stages).is_success
    body = {"name": "Nightly", "every": "day", "at": "03:00", "action": "case"}
    schedule_id = client.post(f"/api/agents/{agent_id}/schedules", json=body).json()["id"]
    assert body.get("telegram") is None  # the flag is off: results are not sent

    due_now(database_url, schedule_id)
    assert tick(client) == [schedule_id]
    [case] = wait_idle(client, agent_id)
    assert case["status"] == "failed"
    assert len(told) == 1 and f"case #{case['id']} failed" in told[0]

    [item] = needs(client)
    assert (item["kind"], item["id"], item["project"]) == ("case", case["id"], "Pool")
    assert item["agent_id"] == agent_id and "failed" in item["title"]
    assert client.get("/api/unread").json()["needs"] == 1
    assert client.get("/api/live").json()["needs"] == [item]

    assert client.post(f"/api/cases/{case['id']}/seen").is_success
    assert needs(client) == [] and client.get("/api/unread").json()["needs"] == 0
    assert client.post(f"/api/cases/{case['id']}/seen").status_code == 404

    # A case the owner starts and watches fails in the chat only.
    client.post(f"/api/agents/{agent_id}/cases", json={})
    wait_idle(client, agent_id)
    assert len(told) == 1
    assert [i["kind"] for i in needs(client)] == ["case"]  # but it is on the list


def test_a_schedule_that_cannot_fire_is_told(make_client, database_url):
    client = make_client(FakeOllama())
    told = told_list(client)
    agent_id = agent(client, project(client))  # no stages
    body = {"name": "Mornings", "every": "day", "at": "09:00", "action": "case"}
    schedule_id = client.post(f"/api/agents/{agent_id}/schedules", json=body).json()["id"]
    due_now(database_url, schedule_id)
    tick(client)
    assert told == ['Schedule "Mornings": skipped: no_stages']


def test_a_schedule_of_an_agent_that_is_off_skips_quietly(make_client, database_url):
    client = make_client(FakeOllama())
    told = told_list(client)
    agent_id = agent(client, project(client), "off")
    stages = {"stages": [{"name": "Close"}]}
    assert client.put(f"/api/agents/{agent_id}/stages", json=stages).is_success
    body = {"name": "Hourly", "every": "minutes", "minutes": 60, "action": "case"}
    schedule_id = client.post(f"/api/agents/{agent_id}/schedules", json=body).json()["id"]
    due_now(database_url, schedule_id)
    assert tick(client) == [schedule_id]
    assert told == []  # the owner turned it off: no news
    [s] = client.get(f"/api/agents/{agent_id}").json()["schedules"]
    assert s["last_status"] == "skipped: agent_off"  # but noted on the schedule


def test_questions_and_cards_are_listed_and_leave_once_answered(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("ask_owner", question="Which month?"),
            say("October, then."),
            call("mac__mail_send", to="vendor"),
            say("Not sent."),
        ]
    )
    client = make_client(fake)
    node_with_tools(client, database_url)
    fake_node_calls(client, database_url)

    run_id = client.post("/api/messages", json={"text": "sum it up"}).json()["run_id"]
    wait_status(client, run_id, ("waiting",))
    [item] = needs(client)
    assert item["kind"] == "question" and "Which month?" in item["title"]
    assert item["project_id"] is None
    [question] = client.get("/api/questions").json()
    client.post(f"/api/questions/{question['id']}/answer", json={"text": "October"})
    wait_status(client, run_id)
    assert needs(client) == []

    run_id = client.post("/api/messages", json={"text": "send it"}).json()["run_id"]
    [approval] = waiting(client)
    [item] = needs(client)
    assert (item["kind"], item["id"]) == ("approval", approval["id"])
    assert item["title"] == "Prophet asks to run mac/mail_send" and item["until"]
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "deny"})
    wait_status(client, run_id)
    assert needs(client) == []


def test_an_interrupted_task_is_listed_until_it_is_resumed_or_cancelled(make_client, database_url):
    client = make_client(FakeOllama(replies=["hang"]))
    task_id = client.post("/api/tasks", json={"goal": "Count the legs."}).json()["task_id"]
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("UPDATE tasks SET status = 'interrupted' WHERE id = %s", (task_id,))
    [item] = needs(client)
    assert (item["kind"], item["id"]) == ("task", task_id) and "Count the legs." in item["title"]
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("UPDATE tasks SET status = 'cancelled' WHERE id = %s", (task_id,))
    assert needs(client) == []
