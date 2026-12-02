"""Cases: an agent goes through its stages in an order the code keeps."""

import json
import time

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_agents import node_with_tools
from test_projects import project

import prophet.agents
import prophet.cases
import prophet.folders


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)


def agent(client, project_id, mode=None, tools=()):
    agent_id = client.post("/api/agents", json={"name": "Atlas", "project_id": project_id}).json()[
        "id"
    ]
    if mode:
        assert client.put(f"/api/agents/{agent_id}", json={"mode": mode}).is_success
    for node_id, tool, tool_mode in tools:
        assert client.put(
            f"/api/agents/{agent_id}/tools",
            json={"node_id": node_id, "tool": tool, "mode": tool_mode},
        ).is_success
    return agent_id


def wait_case(client, case_id, statuses=("done", "failed", "cancelled"), timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        case = client.get(f"/api/cases/{case_id}").json()
        if case["status"] in statuses:
            return case
        time.sleep(0.02)
    raise AssertionError(f"case {case_id} stuck in {case['status']}")


MAIL = {"type": "object", "properties": {"to": {"type": "string"}}}


def fake_node_calls(client, database_url):
    """Node calls answered here, kept in a list; mail_send takes a `to`."""
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "UPDATE node_tools SET parameters = %s WHERE name = 'mail_send'", (json.dumps(MAIL),)
        )
    calls = []

    async def node_call(node, tool, arguments, timeout=None):
        calls.append((node, tool, arguments))
        return {"clusters": 3}

    client.app.state.hub.call = node_call
    return calls


def offered(chat):
    return {t["function"]["name"] for t in chat.get("tools") or []}


def test_a_case_runs_its_stages_in_order_and_shadow_mode_acts_on_nothing(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("mac__pool_read"),
            say("Result: 3 clusters need CIDs."),
            call("mac__mail_send", to="vendor"),
            say("Result: the order would go to the vendor."),
        ]
    )
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    calls = fake_node_calls(client, database_url)
    project_id = project(client, name="CID procurement")
    agent_id = agent(client, project_id, tools=[(node_id, "mail_send", "on")])
    stages = [
        {"name": "Count demand", "instructions": "Read the pool.", "tools": ["mac/pool_read"]},
        {"name": "Order", "instructions": "Mail the vendor.", "done_tool": "mac/mail_send"},
    ]
    saved = client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).json()
    assert [s["position"] for s in saved] == [1, 2]

    case_id = client.post(f"/api/agents/{agent_id}/cases", json={"note": "month end"}).json()["id"]
    case = wait_case(client, case_id)
    assert case["status"] == "done" and case["shadow"]
    assert [s["status"] for s in case["stages"]] == ["done", "done"]
    assert all(s["run_id"] for s in case["stages"])

    # Stage 1 had only its own tool; stage 2 saw stage 1's result.
    assert "mac__pool_read" in offered(fake.chats[0])
    assert "mac__mail_send" not in offered(fake.chats[0])
    assert "mac__mail_send" in offered(fake.chats[2])
    prompt = fake.chats[2]["messages"][1]["content"]
    assert "Result: 3 clusters need CIDs." in prompt and "Shadow mode" in prompt
    assert "month end" in prompt

    # Shadow mode: the reading tool ran, the acting one only said what it would do.
    assert calls == [("mac", "pool_read", {})]
    with psycopg.connect(database_url) as conn:
        output = conn.execute(
            "SELECT output FROM trace_spans WHERE name = 'mac__mail_send'"
        ).fetchone()[0]
        lines = conn.execute(
            "SELECT content FROM messages WHERE channel = 'agent' ORDER BY id"
        ).fetchall()
    assert output["shadow"] is True and output["arguments"] == {"to": "vendor"}
    assert "started in shadow mode" in lines[0][0]
    assert "done" in lines[1][0] and "would go to the vendor" in lines[1][0]
    assert "3 clusters" not in lines[1][0]  # the chat gets the last stage's result only

    listed = client.get(f"/api/agents/{agent_id}").json()
    assert listed["cases"][0]["id"] == case_id and len(listed["stages"]) == 2

    # Traces name a stage's run by its agent and the case's reason (Prophet_v2#132).
    runs = {r["id"]: r for r in client.get("/api/runs").json()}
    first = runs[case["stages"][0]["run_id"]]
    assert first["agent"] == "Atlas" and first["agent_note"] == "month end"
    assert first["stage_name"] == "Count demand"


def test_the_chat_shows_a_case_result_once_unless_stages_are_shown(make_client, database_url):
    fake = FakeOllama(replies=[say("Result: 8 days of CDR."), say("Result: 9 days of CDR.")])
    client = make_client(fake)
    project_id = project(client)
    agent_id = agent(client, project_id, "live")
    assert client.get(f"/api/agents/{agent_id}").json()["show_stages"] is False
    client.put(f"/api/agents/{agent_id}/stages", json={"stages": [{"name": "Pulse"}]})

    def chat():
        return client.get("/api/messages", params={"project_id": project_id}).json()

    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    run_id = case["stages"][0]["run_id"]
    shown = chat()
    assert [m["channel"] for m in shown] == ["agent", "agent"]
    assert sum("8 days of CDR" in m["content"] for m in shown) == 1
    assert shown[1]["content"].startswith("Atlas: case #") and shown[1]["run_id"] == run_id
    assert client.get("/api/unread").json()["chats"].get(str(project_id)) == 2
    # The stage's answer is kept for the case, and the next chat run does not see it twice.
    with psycopg.connect(database_url) as conn:
        kept = conn.execute(
            "SELECT content FROM messages WHERE run_id = %s AND channel = 'stage'", (run_id,)
        ).fetchone()
    assert kept[0] == "Result: 8 days of CDR."

    switched = client.put(f"/api/agents/{agent_id}", json={"show_stages": True}).json()
    assert switched["show_stages"] is True
    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    new = chat()[len(shown) :]
    assert [m["channel"] for m in new] == ["agent", "prophet", "agent"]
    assert new[1]["content"] == "Result: 9 days of CDR."
    assert new[2]["content"].endswith("done. Its result is above.")
    assert new[2]["run_id"] == case["stages"][0]["run_id"]


def test_a_stage_is_done_only_when_its_done_tool_succeeded(make_client, database_url):
    fake = FakeOllama(
        replies=[
            say("Result: sent."),  # it did not send: reminded once
            call("mac__mail_send", to="vendor"),
            say("Result: sent now."),
            say("Result: sent."),  # the next case: never sends
            say("Result: really sent."),
        ]
    )
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    calls = fake_node_calls(client, database_url)
    agent_id = agent(client, project(client), "live", [(node_id, "mail_send", "on")])
    stages = [{"name": "Order", "done_tool": "mac/mail_send"}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success

    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done" and not case["shadow"]
    assert calls == [("mac", "mail_send", {"to": "vendor"})]  # live: it really ran
    assert "has not succeeded" in fake.chats[1]["messages"][-1]["content"]
    assert case["stages"][0]["result"] == "Result: sent now."

    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "failed"
    assert "mac/mail_send did not succeed" in case["error"]
    assert case["stages"][0]["status"] == "failed"


def test_a_case_is_refused_when_it_cannot_run(make_client, database_url):
    client = make_client(FakeOllama(replies=["hang"]))
    agent_id = agent(client, project(client))

    def start():
        return client.post(f"/api/agents/{agent_id}/cases", json={})

    assert start().json() == {"detail": "no_stages"}
    assert client.post("/api/agents/999/cases", json={}).status_code == 404
    bad = {"stages": [{"name": "x", "tools": ["mac/a"], "done_tool": "mac/b"}]}
    assert client.put(f"/api/agents/{agent_id}/stages", json=bad).status_code == 422
    bad = {"stages": [{"name": "x", "tools": ["no-slash"]}]}
    assert client.put(f"/api/agents/{agent_id}/stages", json=bad).status_code == 422
    stages = {"stages": [{"name": "Wait"}]}
    assert client.put(f"/api/agents/{agent_id}/stages", json=stages).is_success
    client.put(f"/api/agents/{agent_id}", json={"mode": "off"})
    assert start().json() == {"detail": "agent_off"}

    client.put(f"/api/agents/{agent_id}", json={"mode": "shadow"})
    case_id = start().json()["id"]
    assert start().json() == {"detail": "case_running"}

    # Cancelling the case cancels its stage's run.
    wait_case(client, case_id, statuses=("running",))
    deadline = time.monotonic() + 5
    while not client.get(f"/api/cases/{case_id}").json()["stages"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    run_id = client.get(f"/api/cases/{case_id}").json()["stages"][0]["run_id"]
    while run_id is None:
        assert time.monotonic() < deadline
        time.sleep(0.02)
        run_id = client.get(f"/api/cases/{case_id}").json()["stages"][0]["run_id"]
    assert client.post(f"/api/cases/{case_id}/cancel").is_success
    assert client.post(f"/api/cases/{case_id}/cancel").status_code == 409
    client.portal.call(client.app.state.cases.wait, case_id)
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "cancelled" and case["stages"][0]["status"] == "cancelled"
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "cancelled"
    assert client.get("/api/cases/999").status_code == 404


def test_cancelling_a_stage_run_ends_its_case(make_client):
    # Issue Prophet_v2#194: Cancel on the stage's run (not the case) left the case running
    # with nobody driving it, shown on Live as "stage 1/2" for good.
    client = make_client(FakeOllama(replies=["hang"]))
    project_id = project(client)
    agent_id = agent(client, project_id, mode="shadow")
    stages = {"stages": [{"name": "One"}, {"name": "Two"}]}
    assert client.put(f"/api/agents/{agent_id}/stages", json=stages).is_success
    case_id = client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]
    deadline = time.monotonic() + 5
    run_id = None
    while run_id is None:
        assert time.monotonic() < deadline
        time.sleep(0.02)
        stages_now = client.get(f"/api/cases/{case_id}").json()["stages"]
        run_id = stages_now[0]["run_id"] if stages_now else None
    assert client.post(f"/api/runs/{run_id}/cancel").is_success
    client.portal.call(client.app.state.cases.wait, case_id)
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "cancelled"
    assert [s["status"] for s in case["stages"]] == ["cancelled"]
    assert case["error"] == 'stage 1 "One": its run was cancelled'
    live = next(a for a in client.get("/api/live").json()["agents"] if a["id"] == agent_id)
    assert live["case"] is None  # Live shows it asleep, with its Run button
    said = [
        m["content"] for m in client.get("/api/messages", params={"project_id": project_id}).json()
    ]
    assert any(f"case #{case_id} cancelled (shadow mode" in m for m in said)


def test_a_restart_ends_running_cases(make_client, database_url):
    fake = FakeOllama(replies=[say("Result: nothing to do.")])
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    agent_id = agent(client, project(client), "live", [(node_id, "mail_send", "ask")])
    assert client.put(
        f"/api/agents/{agent_id}/stages", json={"stages": [{"name": "Look"}]}
    ).is_success
    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done"
    assert {"mac__pool_read", "mac__mail_send"} <= offered(fake.chats[0])

    with psycopg.connect(database_url, autocommit=True) as conn:
        conversation = conn.execute("SELECT conversation_id FROM agent_cases").fetchone()[0]
        conn.execute(
            "INSERT INTO agent_cases (agent_id, status, shadow, started_by, conversation_id)"
            " VALUES (%s, 'running', false, 'owner', %s)",
            (agent_id, conversation),
        )
    client.portal.call(client.app.state.cases.recover)
    case = client.get(f"/api/agents/{agent_id}").json()["cases"][0]
    assert case["status"] == "failed" and "restart" in case["error"]
    assert json.dumps(case)  # plain data for the page


def test_a_blocked_stage_stops_the_case(make_client, database_url):
    fake = FakeOllama(replies=[say("**Blocked**: the list of clusters is not in the memory.")])
    client = make_client(fake)
    agent_id = agent(client, project(client))
    stages = [{"name": "Count the demand"}, {"name": "Order"}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success

    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "failed"
    assert case["error"] == (
        'stage 1 "Count the demand": blocked: the list of clusters is not in the memory.'
    )
    assert [s["status"] for s in case["stages"]] == ["failed"]  # the order never started
    assert len(fake.chats) == 1


def test_an_agent_reads_files_only_when_the_owner_switched_it_on(make_client, database_url):
    fake = FakeOllama(
        replies=[
            say("Result: no files."),
            call("list_files"),
            say("Result: listed."),
        ]
    )
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status, why)"
            " VALUES (%s, '/Users/me/notes', 'granted', 'notes')",
            (node_id,),
        )
    agent_id = agent(client, project(client))
    stages = [{"name": "Read", "instructions": "Read the registry.", "tools": ["mac/pool_read"]}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success
    files = {"request_folder", "list_files", "search_files", "read_file"}

    assert client.get(f"/api/agents/{agent_id}").json()["read_files"] is False
    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done"
    assert not files & offered(fake.chats[0])

    switched = client.put(f"/api/agents/{agent_id}", json={"read_files": True}).json()
    assert switched["read_files"] is True and switched["mode"] == "shadow"
    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done"
    assert files <= offered(fake.chats[1])
    assert "mac__pool_read" in offered(fake.chats[1])  # the stage's own tools stay
    with psycopg.connect(database_url) as conn:
        output = conn.execute(
            "SELECT output FROM trace_spans WHERE name = 'list_files'"
        ).fetchone()[0]
    assert output["granted"] == ["mac:/Users/me/notes"]


def test_an_agent_writes_files_only_when_switched_on_and_never_in_shadow_mode(
    make_client, database_url
):
    fake = FakeOllama(
        replies=[
            call("write_file", node="mac", path="/Users/me/notes/out/plan.md", text="# Plan\n"),
            say("Result: written."),
        ]
    )
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status, why, write)"
            " VALUES (%s, '/Users/me/notes', 'granted', 'notes', true)",
            (node_id,),
        )
    agent_id = agent(client, project(client))
    stages = [{"name": "Write", "instructions": "Write the plan.", "tools": ["mac/pool_read"]}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success
    writes = {"make_folder", "write_file", "edit_file"}
    assert client.get(f"/api/agents/{agent_id}").json()["write_files"] is False

    switched = client.put(f"/api/agents/{agent_id}", json={"read_files": True}).json()
    assert switched["write_files"] is False
    switched = client.put(f"/api/agents/{agent_id}", json={"write_files": True}).json()
    assert switched["write_files"] is True and switched["mode"] == "shadow"
    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done"
    assert writes | {"read_file", "request_folder"} <= offered(fake.chats[0])
    with psycopg.connect(database_url) as conn:
        output = conn.execute(
            "SELECT output FROM trace_spans WHERE name = 'write_file'"
        ).fetchone()[0]
    assert output == {
        "shadow": True,
        "note": "shadow mode: nothing was written",
        "would_create": "/Users/me/notes/out/plan.md",
        "chars": 7,
    }


def test_a_stage_works_on_its_own_model_else_the_agents_else_settings(make_client):
    fake = FakeOllama(
        models=("qwen:27b", "gemma:31b", "qwen:14b"),
        replies=[say(f"Result: {n}.") for n in range(5)],
    )
    client = make_client(fake)
    project_id = project(client)
    agent_id = agent(client, project_id, "live")
    stages = [{"name": "Count"}, {"name": "Write", "model": "qwen:14b"}, {"name": "Check"}]
    saved = client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).json()
    assert [s["model"] for s in saved] == [None, "qwen:14b", None]

    def models_used():
        before = len(fake.chats)
        case = client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]
        assert wait_case(client, case)["status"] == "done"
        return [c["model"] for c in fake.chats[before:]]

    assert models_used() == ["qwen:27b", "qwen:14b", "qwen:27b"]  # the agent has none: Settings
    changed = client.put(f"/api/agents/{agent_id}", json={"model": " gemma:31b "}).json()
    assert changed["model"] == "gemma:31b"
    fake.replies += [say(f"Result: {n}.") for n in range(3)]
    assert models_used() == ["gemma:31b", "qwen:14b", "gemma:31b"]
    # "" puts the agent back on Settings; other fields leave its model alone.
    assert client.put(f"/api/agents/{agent_id}", json={"description": "x"}).json()["model"]
    assert client.put(f"/api/agents/{agent_id}", json={"model": ""}).json()["model"] is None
    # A waiting stage has no model, whatever it is given.
    wait = {"name": "Wait", "kind": "wait", "wait_tool": "mac/mail_read", "model": "qwen:14b"}
    checked = prophet.agents._check_stage(wait | {"wait_minutes": 5, "wait_hours": 2})
    assert checked["model"] is None
    too_long = client.put(f"/api/agents/{agent_id}", json={"model": "m" * 201})
    assert too_long.status_code == 422


def test_an_agent_with_commands_off_gets_no_run_command(make_client, database_url):
    fake = FakeOllama(replies=[say("Result: read."), say("Result: read again.")])
    client = make_client(fake)
    node_with_tools(client, database_url)
    agent_id = agent(client, project(client))
    stages = [{"name": "Read", "instructions": "Read the registry.", "tools": ["mac/pool_read"]}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success
    switched = client.put(f"/api/agents/{agent_id}", json={"read_files": True}).json()
    assert switched["commands"] == "ask"
    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done" and "run_command" in offered(fake.chats[0])

    switched = client.put(f"/api/agents/{agent_id}", json={"commands": "off"}).json()
    assert switched["commands"] == "off" and switched["read_files"] is True
    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done"
    assert "run_command" not in offered(fake.chats[1]) and "read_file" in offered(fake.chats[1])


def test_a_stage_without_a_result_is_reminded_once_then_fails(make_client, database_url):
    fake = FakeOllama(
        replies=[
            say("I need the folder first."),  # no Result: reminded once
            say("Result: the PDF is made."),
            say("I need the folder first."),  # the next case: never gives a Result
            say("Still need it."),
        ]
    )
    client = make_client(fake)
    agent_id = agent(client, project(client), "live")
    stages = [{"name": "Make"}, {"name": "Send"}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success
    fake.replies.insert(2, say("Result: sent."))  # the first case's second stage

    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "done"
    assert 'does not start with the word "Result"' in fake.chats[1]["messages"][-1]["content"]
    assert case["stages"][0]["result"] == "Result: the PDF is made."

    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "failed"
    assert "without a Result" in case["error"]
    assert [s["status"] for s in case["stages"]] == ["failed"]  # stage 2 never ran


def test_a_stage_whose_folder_card_waits_does_not_hand_on(make_client, database_url, monkeypatch):
    fake = FakeOllama(
        replies=[
            call("request_folder", node="mac", path="/Users/me/Inv", why="the PDF", write=True),
            say("Result: approve the folder and I will go on."),
        ]
    )
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)

    async def ask(self, node, path, why, run_id, project_id, write):
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "INSERT INTO node_folders (node_id, path, status, why, run_id, write)"
                    " VALUES (%s, %s, 'asked', %s, %s, %s) RETURNING id",
                    (node_id, path, why, run_id, write),
                )
            ).fetchone()
        return {"status": "asked", "request": row["id"], "folder": path}

    async def wait(self, folder_id, minutes):
        return "asked"  # no answer in time: the card stays open

    monkeypatch.setattr(prophet.folders.Folders, "ask", ask)
    monkeypatch.setattr(prophet.folders.Folders, "wait", wait)
    agent_id = agent(client, project(client), "live")
    assert client.put(
        f"/api/agents/{agent_id}", json={"read_files": True, "write_files": True}
    ).is_success
    stages = [{"name": "Make"}, {"name": "Send"}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success

    case = wait_case(client, client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"])
    assert case["status"] == "failed"
    assert "folder card" in case["error"] and "/Users/me/Inv" in case["error"]
    assert [s["status"] for s in case["stages"]] == ["failed"]
    assert len(fake.chats) == 2  # the second stage never started
