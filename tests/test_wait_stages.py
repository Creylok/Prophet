"""Waiting stages: the code checks a reading tool without the model until it
finds something; the case waits, survives a restart and tells the owner when
it is overdue."""

import psycopg
import pytest
from fake_ollama import FakeOllama, say
from test_agents import node_with_tools
from test_cases import agent, wait_case
from test_projects import project

import prophet.cases
from prophet.checks import empty

WAIT = {
    "name": "Wait for the CIDs",
    "kind": "wait",
    "wait_tool": "mac/pool_read",
    "wait_args": {"since": "{case_started}", "why": "{case_note}", "n": 1},
    "wait_minutes": 30,
    "wait_hours": 120,
}


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)
    monkeypatch.setattr(prophet.cases, "WAIT_TICK", 0.02)


def mailbox(client, answers):
    """The node answers pool_read with these, one per call (the last one repeats)."""
    calls = []

    async def node_call(node, tool, arguments, timeout=None):
        calls.append(arguments)
        return answers[min(len(calls), len(answers)) - 1]

    client.app.state.hub.call = node_call
    return calls


def setup(make_client, database_url, replies, stages=None):
    fake = FakeOllama(replies=replies)
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    agent_id = agent(client, project(client), tools=[(node_id, "pool_read", "on")])
    stages = stages or [WAIT, {"name": "Take the files", "instructions": "Use what came."}]
    saved = client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages})
    assert saved.is_success, saved.text
    return fake, client, agent_id


def stage_row(client, case_id, position=1):
    stages = client.get(f"/api/cases/{case_id}").json()["stages"]
    return stages[position - 1] if len(stages) >= position else {"checks": 0}


def until(check, timeout=5):
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = check()
        if got:
            return got
        time.sleep(0.02)
    raise AssertionError("never happened")


def test_empty_means_nothing_yet():
    assert empty(None) and empty("  ") and empty([]) and empty({})
    assert empty({"messages": []}) and empty({"result": {"items": [], "note": ""}})
    assert not empty({"messages": [{"id": 1}]}) and not empty(0) and not empty({"count": 0})


def test_a_waiting_stage_must_name_a_reading_tool_that_is_on(make_client, database_url):
    _, client, agent_id = setup(make_client, database_url, [])

    def put(**change):
        return client.put(f"/api/agents/{agent_id}/stages", json={"stages": [WAIT | change]})

    assert put(wait_tool=None).json() == {"detail": "wait_without_tool"}
    assert put(wait_tool="mac/mail_send").json() == {"detail": "wait_tool_acts"}
    assert put(wait_tool="mac/nope").json() == {"detail": "no_such_tool"}
    assert put(wait_minutes=0).json() == {"detail": "bad_wait_minutes"}
    assert put(wait_hours=None).json() == {"detail": "bad_wait_hours"}
    assert put(kind="sleep").status_code == 422
    client.put(
        f"/api/agents/{agent_id}/tools", json={"node_id": 1, "tool": "pool_read", "mode": "ask"}
    )
    assert put().json() == {"detail": "wait_tool_not_on"}


def test_it_waits_without_the_model_then_the_next_stage_gets_the_find(make_client, database_url):
    fake, client, agent_id = setup(make_client, database_url, [say("Result: took vendor.csv.")])
    found = {"messages": [{"id": 7, "attachments": ["vendor.csv"]}]}
    calls = mailbox(client, [{"messages": []}, found])
    case_id = client.post(f"/api/agents/{agent_id}/cases", json={"note": "Dec"}).json()["id"]

    first = until(lambda: (s := stage_row(client, case_id))["checks"] == 1 and s)
    assert first["status"] == "waiting" and first["last_check"] == "nothing yet"
    assert client.get(f"/api/cases/{case_id}").json()["status"] == "running"
    assert fake.chats == []  # waiting uses no model
    assert calls[0]["why"] == "Dec" and calls[0]["n"] == 1
    assert calls[0]["since"].endswith("+00:00")  # the case's start, filled in

    live = client.get("/api/live").json()["agents"][0]["case"]
    assert live["stage_status"] == "waiting" and live["next_check_at"] and live["deadline_at"]

    assert client.post(f"/api/cases/{case_id}/check-now").is_success
    case = wait_case(client, case_id)
    assert case["status"] == "done"
    assert case["stages"][0]["status"] == "done" and case["stages"][0]["checks"] == 2
    assert "vendor.csv" in case["stages"][0]["result"]
    # The model's stage sees the find as an earlier result.
    assert "vendor.csv" in fake.chats[0]["messages"][-1]["content"]
    assert client.post(f"/api/cases/{case_id}/check-now").status_code == 409

    with psycopg.connect(database_url) as conn:
        runs = conn.execute(
            "SELECT r.model, s.name FROM trace_spans s JOIN runs r ON r.id = s.run_id"
            " WHERE s.name = 'mac__pool_read'"
        ).fetchall()
    assert runs == [("(no model)", "mac__pool_read")] * 2


def test_overdue_tells_the_owner_once_and_can_wait_longer(make_client, database_url):
    _, client, agent_id = setup(make_client, database_url, [], stages=[WAIT])
    mailbox(client, [[]])
    case_id = client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]
    until(lambda: stage_row(client, case_id)["checks"] == 1)
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "UPDATE agent_case_stages SET deadline_at = now() - interval '1 hour'"
            " WHERE case_id = %s",
            (case_id,),
        )

    def said():
        with psycopg.connect(database_url) as conn:
            return conn.execute(
                "SELECT count(*) FROM messages WHERE content LIKE %s",
                (f"%case #{case_id} has waited past its deadline%",),
            ).fetchone()[0]

    until(lambda: said() == 1)
    assert client.get(f"/api/cases/{case_id}").json()["status"] == "running"  # still checking
    late = stage_row(client, case_id)["deadline_at"]
    assert client.post(f"/api/cases/{case_id}/wait-longer").is_success
    assert stage_row(client, case_id)["deadline_at"] > late  # about 120 hours from now
    assert said() == 1

    assert client.post(f"/api/cases/{case_id}/cancel").is_success
    case = wait_case(client, case_id)
    assert case["status"] == "cancelled" and case["stages"][0]["status"] == "cancelled"


def test_a_waiting_case_survives_a_restart(make_client, database_url):
    _, client, agent_id = setup(make_client, database_url, [say("Result: done after the restart.")])
    mailbox(client, [[]])
    case_id = client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]
    until(lambda: stage_row(client, case_id)["checks"] == 1)

    cases = client.app.state.cases
    client.portal.call(cases.shutdown)  # the core stops; the case stays running in the db
    mailbox(client, [{"messages": [{"id": 1}]}])
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "UPDATE agent_case_stages SET next_check_at = now() WHERE case_id = %s", (case_id,)
        )
    client.portal.call(cases.recover)
    case = wait_case(client, case_id)
    assert case["status"] == "done"
    assert [s["status"] for s in case["stages"]] == ["done", "done"]
    assert case["stages"][0]["checks"] == 2


def test_a_running_model_stage_still_fails_on_restart(make_client, database_url):
    _, client, agent_id = setup(make_client, database_url, [], stages=[{"name": "Work"}])
    with psycopg.connect(database_url, autocommit=True) as conn:
        conv = conn.execute("SELECT conversation_id FROM projects LIMIT 1").fetchone()[0]
        case_id = conn.execute(
            "INSERT INTO agent_cases (agent_id, status, shadow, started_by, conversation_id)"
            " VALUES (%s, 'running', true, 'owner', %s) RETURNING id",
            (agent_id, conv),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO agent_case_stages (case_id, position, name, status)"
            " VALUES (%s, 1, 'Work', 'running')",
            (case_id,),
        )
    client.portal.call(client.app.state.cases.recover)
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "failed" and "restart" in case["error"]


def test_a_tool_turned_off_while_waiting_fails_the_stage(make_client, database_url):
    _, client, agent_id = setup(make_client, database_url, [], stages=[WAIT])
    mailbox(client, [[]])
    case_id = client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]
    until(lambda: stage_row(client, case_id)["checks"] == 1)
    client.put(
        f"/api/agents/{agent_id}/tools", json={"node_id": 1, "tool": "pool_read", "mode": "off"}
    )
    client.post(f"/api/cases/{case_id}/check-now")
    case = wait_case(client, case_id)
    assert case["status"] == "failed" and "must be a reading tool that is On" in case["error"]
