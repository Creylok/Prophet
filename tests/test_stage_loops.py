"""A stage may send its case back to an earlier stage, when a tool succeeded in
it; the case counts rounds and the last round cannot go back."""

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_agents import node_with_tools
from test_cases import agent, fake_node_calls, offered, wait_case
from test_projects import project
from test_wait_stages import until

import prophet.cases

WAIT = {
    "name": "Wait for the CIDs",
    "kind": "wait",
    "wait_tool": "mac/pool_read",
    "wait_args": {"since": "{round_started}", "first": "{case_started}"},
    "wait_minutes": 30,
    "wait_hours": 120,
}
CHECK = {
    "name": "Check what came",
    "instructions": "Ask the vendor for the rest when something is missing.",
    "tools": ["mac/mail_send"],
    "loop_to": 1,
    "loop_when": "mac/mail_send",
    "loop_rounds": 2,
}


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)
    monkeypatch.setattr(prophet.cases, "WAIT_TICK", 0.02)


def setup(make_client, database_url, replies, stages=(WAIT, CHECK)):
    fake = FakeOllama(replies=replies)
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    calls = fake_node_calls(client, database_url)
    tools = [(node_id, "mail_send", "on"), (node_id, "pool_read", "on")]
    agent_id = agent(client, project(client), "live", tools)
    saved = client.put(f"/api/agents/{agent_id}/stages", json={"stages": list(stages)})
    assert saved.is_success, saved.text
    return fake, client, calls, agent_id


def test_a_stage_sends_the_case_back_and_the_last_round_goes_on(make_client, database_url):
    replies = [
        call("mac__mail_send", to="vendor"),
        say("Result: CAT 2 is missing, asked the vendor."),
        say("Result: everything is here now."),
    ]
    fake, client, calls, agent_id = setup(make_client, database_url, replies)
    case_id = client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]
    case = wait_case(client, case_id)

    assert case["status"] == "done" and case["round"] == 2
    assert [(s["round"], s["position"], s["status"]) for s in case["stages"]] == [
        (1, 1, "done"),
        (1, 2, "done"),
        (2, 1, "done"),
        (2, 2, "done"),
    ]
    reads = [args for _, tool, args in calls if tool == "pool_read"]
    assert [tool for _, tool, _ in calls] == ["pool_read", "mail_send", "pool_read"]
    assert reads[0]["since"] == reads[0]["first"]  # round 1 began with the case
    assert reads[1]["since"] >= reads[0]["since"] and reads[1]["first"] == reads[0]["first"]

    first, last = fake.chats[0], fake.chats[2]
    assert "goes back to stage 1" in first["messages"][1]["content"]
    assert "mac__mail_send" in offered(first)
    # The last round: the tool that sends the case back is not offered.
    assert "mac__mail_send" not in offered(last)
    prompt = last["messages"][1]["content"]
    assert "last round" in prompt and "Check what came (round 2)" in prompt
    assert "Result: CAT 2 is missing" in prompt  # the first round's result is kept
    assert "Wait for the CIDs (round 2):" in prompt


def test_without_the_tool_the_case_goes_on(make_client, database_url):
    _, client, calls, agent_id = setup(make_client, database_url, [say("Result: all here.")])
    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done" and case["round"] == 1 and len(case["stages"]) == 2
    assert [tool for _, tool, _ in calls] == ["pool_read"]


def test_a_case_waiting_in_round_2_survives_a_restart(make_client, database_url):
    replies = [call("mac__mail_send", to="vendor"), say("Result: asked."), say("Result: done.")]
    _, client, calls, agent_id = setup(make_client, database_url, replies)
    answers = iter([{"files": 1}])

    async def node_call(node, tool, arguments, timeout=None):
        calls.append((node, tool, arguments))
        return next(answers, []) if tool == "pool_read" else {"sent": True}

    client.app.state.hub.call = node_call
    case_id = client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]
    live = until(lambda: (c := client.get(f"/api/cases/{case_id}").json())["round"] == 2 and c)
    until(lambda: client.get(f"/api/cases/{case_id}").json()["stages"][-1].get("checks", 0) >= 1)
    assert client.get("/api/live").json()["agents"][0]["case"]["round"] == 2
    assert live["status"] == "running"

    cases = client.app.state.cases
    client.portal.call(cases.shutdown)
    answers = iter([{"files": 2}])
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "UPDATE agent_case_stages SET next_check_at = now() WHERE case_id = %s AND round = 2",
            (case_id,),
        )
    client.portal.call(cases.recover)
    case = wait_case(client, case_id)
    assert case["status"] == "done"
    assert [(s["round"], s["position"]) for s in case["stages"]] == [(1, 1), (1, 2), (2, 1), (2, 2)]


def test_going_back_is_checked(make_client, database_url):
    _, client, _, agent_id = setup(make_client, database_url, [])

    def put(*stages):
        return client.put(f"/api/agents/{agent_id}/stages", json={"stages": list(stages)}).json()

    assert put(WAIT, CHECK | {"loop_to": 2}) == {"detail": "bad_loop_to"}
    assert put(CHECK | {"loop_to": 1}) == {"detail": "bad_loop_to"}
    assert put(WAIT, CHECK | {"loop_when": "mac/pool_read"}) == {"detail": "loop_when_not_in_stage"}
    assert put(WAIT, CHECK | {"loop_when": None}) == {"detail": "bad_loop_when"}
    assert put(WAIT, CHECK | {"loop_rounds": 1}) == {"detail": "bad_loop_rounds"}
    saved = put(WAIT, CHECK | {"loop_rounds": 5})
    assert (saved[1]["loop_to"], saved[1]["loop_when"], saved[1]["loop_rounds"]) == (
        1,
        "mac/mail_send",
        5,
    )
    assert saved[0]["loop_to"] is None
