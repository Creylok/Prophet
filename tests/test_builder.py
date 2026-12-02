"""Agents Prophet proposes from a chat; only the owner makes them."""

import asyncio
import json

import psycopg
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_agents import node_with_tools
from test_projects import project

TOOLS = (("mail_search", False), ("mail_send", True), ("pool_read", False))


def draft(**changes):
    agent = {
        "name": "Weekly mail",
        "description": "Sends the weekly pool summary.",
        "stages": [
            {"name": "Read the pool", "kind": "work", "instructions": "Read the pool.",
             "tools": ["mac/pool_read"]},
            {"name": "Send it", "kind": "work", "instructions": "Mail the summary.",
             "tools": ["mac/mail_send"], "done_tool": "mac/mail_send"},
            {"name": "Wait for the reply", "kind": "wait", "wait_tool": "mac/mail_search",
             "wait_args": {"since": "{case_started}"}, "wait_minutes": 30, "wait_hours": 48},
        ],
        "schedules": [{"name": "Mondays", "every": "week", "at": "09:00", "weekday": 0,
                       "tz": "Asia/Almaty", "action": "case"}],
        "tools": {"mac/mail_send": "on", "mac/pool_read": "on"},
        "notes": "Check the address first.",
    }  # fmt: skip
    return json.dumps({"agent": agent | changes})


def ask_for_agent(client, project_id=None, text="make an agent of this"):
    run = client.post("/api/messages", json={"text": text, "project_id": project_id}).json()
    return wait_status(client, run["run_id"])


def test_a_drafted_agent_exists_only_once_the_owner_creates_it(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("mac__pool_read"),
            say("The pool has 12 numbers."),
            call("draft_agent", request="Every Monday send the pool summary by mail."),
            say(draft()),  # the Agent builder
            say("Drafted Weekly mail: it is on the card."),
        ]
    )
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    client.app.state.hub.call = lambda node, tool, args: asyncio.sleep(0, {"numbers": 12})
    project_id = project(client, name="Pool")
    client.put("/api/settings/models", json={"models": {"builder": "qwen:27b"}})
    ask_for_agent(client, project_id, "read the pool")
    assert ask_for_agent(client, project_id)["status"] == "done"

    # The builder saw the tools there are and what the chat did before.
    seen = fake.chats[3]["messages"][1]["content"]
    assert "mac/mail_send (ACTS)" in seen and "- mac/pool_read {}" in seen
    assert client.get("/api/agents").json() == []  # nothing made yet

    (proposal,) = client.get("/api/agent-proposals").json()
    assert proposal["chat_project_id"] == project_id and proposal["project"] == "Pool"
    tools = {t["key"]: t for t in proposal["draft"]["tools"]}
    assert tools["mac/mail_send"]["mode"] == "ask"  # an acting tool is never "on"
    assert tools["mac/mail_search"]["mode"] == "on"  # a wait stage's tool reads freely
    assert proposal["draft"]["schedules"][0]["at"] == "09:00"

    made = client.post(f"/api/agent-proposals/{proposal['id']}/create")
    agent = client.get(f"/api/agents/{made.json()['id']}").json()
    assert (agent["name"], agent["mode"]) == ("Weekly mail", "shadow")
    assert agent["project_id"] == project_id
    assert [s["name"] for s in agent["stages"]] == [
        "Read the pool",
        "Send it",
        "Wait for the reply",
    ]
    assert {t["name"]: t["mode"] for t in agent["tools"]}["mail_send"] == "ask"
    assert agent["schedules"][0]["weekday"] == 0
    assert client.get("/api/agent-proposals").json() == []
    assert client.post(f"/api/agent-proposals/{proposal['id']}/create").status_code == 409

    # The builder's call is in the chat's trace.
    with psycopg.connect(database_url) as conn:
        roles = conn.execute("SELECT name FROM trace_spans WHERE kind = 'llm'").fetchall()
    assert ("builder",) in roles


def test_the_builder_may_ask_first(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("draft_agent", request="Watch the pool for me.", project="Pool"),
            say('{"questions": ["How often?", "Whom to tell?"]}'),
            say("How often, and whom to tell?"),
        ]
    )
    client = make_client(fake)
    project(client, name="Pool")
    ask_for_agent(client)  # the main chat: the project is named
    tool_result = json.loads(fake.chats[2]["messages"][-1]["content"])
    assert tool_result["questions"] == ["How often?", "Whom to tell?"]
    assert client.get("/api/agent-proposals").json() == []


def test_the_main_chat_must_name_the_project(make_client):
    fake = FakeOllama(replies=[call("draft_agent", request="Watch the pool for me."), say("ok")])
    client = make_client(fake)
    project(client, name="Pool")
    ask_for_agent(client)
    error = json.loads(fake.chats[1]["messages"][-1]["content"])["error"]
    assert "give `project`" in error and "Pool" in error


def test_a_broken_draft_goes_back_once_and_a_missing_tool_blocks_create(make_client, database_url):
    broken = draft(stages=[{"name": "x", "kind": "wait", "wait_tool": "mac/pool_read"}])
    missing = draft(
        stages=[{"name": "Upload", "instructions": "Upload.", "tools": ["mac/portal_upload"]}],
        schedules=[],
        tools={},
    )
    fake = FakeOllama(
        replies=[
            call("draft_agent", request="Upload the files weekly."),
            say(broken),
            say(missing),
            say("Drafted, one tool is missing."),
        ]  # fmt: skip
    )
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    project_id = project(client, name="Pool")
    ask_for_agent(client, project_id)
    assert "bad_wait_minutes" in fake.chats[2]["messages"][-1]["content"]

    (proposal,) = client.get("/api/agent-proposals").json()
    assert proposal["draft"]["tools"] == [
        {"key": "mac/portal_upload", "missing": True, "mode": None, "acts": None}
    ]
    response = client.post(f"/api/agent-proposals/{proposal['id']}/create")
    assert response.status_code == 409 and response.json()["detail"] == "missing_tools"
    assert client.post(f"/api/agent-proposals/{proposal['id']}/reject").is_success
    assert client.get("/api/agent-proposals").json() == []
    assert client.get("/api/agents").json() == []


def test_only_chats_get_draft_agent(make_client):
    fake = FakeOllama(replies=[say("hi")])
    client = make_client(fake)
    ask_for_agent(client, text="hello")
    assert "draft_agent" in {t["function"]["name"] for t in fake.chats[0]["tools"]}
    assert "draft_agent" in client.app.state.runner.opt_in


def test_a_drafted_change_applies_only_as_shown_and_undoes(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    project_id = project(client, name="Pool")
    other = client.post("/api/agents", json={"name": "Reporter", "project_id": project_id})
    agent_id = client.post("/api/agents", json={"name": "Weekly mail", "project_id": project_id})
    agent_id, other_id = agent_id.json()["id"], other.json()["id"]
    stages = [{"name": "Read the pool", "instructions": "Read.", "tools": ["mac/pool_read"]},
              {"name": "Send it", "instructions": "Mail.", "tools": ["mac/mail_send"]}]  # fmt: skip
    client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages})
    node_id = client.get(f"/api/agents/{agent_id}").json()["tools"][0]["node_id"]
    mail_on = {"node_id": node_id, "tool": "mail_send", "mode": "on"}
    client.put(f"/api/agents/{agent_id}/tools", json=mail_on)
    client.put(f"/api/agents/{agent_id}", json={"mode": "live"})

    changed = draft(
        stages=[
            *stages,
            {"name": "Tell the team", "instructions": "Summarise it.", "tools": []},
        ],
        schedules=[],
        tools={"mac/mail_send": "ask", "mac/pool_read": "on"},
        wakes=[{"agent": "Reporter", "rounds": 3}],
    )
    fake.replies += [
        call("draft_agent", request="Add a stage that tells the team.", agent="weekly MAIL"),
        say(changed),
        say("Drafted the change."),
    ]
    ask_for_agent(client, project_id)
    # The builder saw the agent as it is.
    assert '"name": "Read the pool"' in fake.chats[1]["messages"][1]["content"]
    (proposal,) = client.get("/api/agent-proposals").json()
    assert (
        proposal["agent_id"] == agent_id
        and proposal["base"]["stages"][0]["name"] == "Read the pool"
    )
    modes = {t["key"]: t["mode"] for t in proposal["draft"]["tools"]}
    assert modes["mac/mail_send"] == "on"  # the owner's On stays On
    assert client.post(f"/api/agent-proposals/{proposal['id']}/create").status_code == 409

    assert client.post(f"/api/agent-proposals/{proposal['id']}/apply").is_success
    agent = client.get(f"/api/agents/{agent_id}").json()
    assert [s["name"] for s in agent["stages"]][-1] == "Tell the team"
    assert agent["mode"] == "live" and agent["versions"] == 1
    assert agent["links"]["wakes"][0]["to_agent_id"] == other_id
    assert agent["links"]["wakes"][0]["rounds"] == 3

    assert client.post(f"/api/agents/{agent_id}/undo").is_success
    agent = client.get(f"/api/agents/{agent_id}").json()
    assert [s["name"] for s in agent["stages"]] == ["Read the pool", "Send it"]
    assert agent["links"]["wakes"] == [] and agent["versions"] == 0
    assert {t["name"]: t["mode"] for t in agent["tools"]}["mail_send"] == "on"
    assert client.post(f"/api/agents/{agent_id}/undo").status_code == 409


def test_a_change_is_refused_when_the_agent_changed_since(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    project_id = project(client, name="Pool")
    agent_id = client.post("/api/agents", json={"name": "Weekly mail", "project_id": project_id})
    agent_id = agent_id.json()["id"]
    stages = [{"name": "Read", "instructions": "Read.", "tools": ["mac/pool_read"]}]
    client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages})
    fake.replies += [
        call("draft_agent", request="Rename the stage.", agent="Weekly mail"),
        say(draft(stages=[{**stages[0], "name": "Read all"}], schedules=[], tools={})),
        say("ok"),
    ]
    ask_for_agent(client, project_id)
    (proposal,) = client.get("/api/agent-proposals").json()
    client.put(f"/api/agents/{agent_id}", json={"description": "Changed by hand."})
    response = client.post(f"/api/agent-proposals/{proposal['id']}/apply")
    assert response.status_code == 409 and response.json()["detail"] == "agent_changed"


def test_a_draft_wakes_only_agents_there_are(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("draft_agent", request="Weekly mail, then wake the reporter."),
            say(draft(wakes=[{"agent": "Nobody"}])),
            say(draft(wakes=[{"agent": "Weekly mail", "rounds": 0}])),  # itself
            say("ok"),
        ]
    )
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    project_id = project(client, name="Pool")
    ask_for_agent(client, project_id)
    assert 'no agent "Nobody"' in fake.chats[2]["messages"][-1]["content"]
    (proposal,) = client.get("/api/agent-proposals").json()
    made = client.post(f"/api/agent-proposals/{proposal['id']}/create").json()["id"]
    wakes = client.get(f"/api/agents/{made}").json()["links"]["wakes"]
    assert wakes[0]["to_agent_id"] == made and wakes[0]["rounds"] == 0


def test_prophets_own_tools_are_never_node_tools_in_a_draft(make_client, database_url):
    own = draft(
        stages=[
            {"name": "Count", "instructions": "Run mac/compute on the pool.",
             "tools": ["mac/compute", "mac/pool_read"], "done_tool": "mac/compute"},
        ],
        schedules=[],
        tools={"mac/compute": "on", "mac/pool_read": "on"},
    )  # fmt: skip
    fake = FakeOllama(replies=[call("draft_agent", request="Count the pool."), say(own), say("ok")])
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    project_id = project(client, name="Pool")
    ask_for_agent(client, project_id)
    # The builder was told which tools are Prophet's own.
    seen = fake.chats[1]["messages"][1]["content"]
    assert "Prophet's own tools" in seen and "- compute:" in seen
    assert "draft_agent" not in seen.split("Tools the nodes offer")[0]

    (proposal,) = client.get("/api/agent-proposals").json()
    assert [t["key"] for t in proposal["draft"]["tools"]] == ["mac/pool_read"]
    (stage,) = proposal["draft"]["stages"]
    assert stage["tools"] == ["mac/pool_read"] and stage["done_tool"] is None
    assert stage["instructions"] == "Run compute on the pool."
    assert client.post(f"/api/agent-proposals/{proposal['id']}/create").is_success


def test_a_wrong_tool_name_gets_the_right_one(make_client):
    fake = FakeOllama(replies=[call("propose_draft_agent", request="Watch the pool."), say("ok")])
    client = make_client(fake)
    ask_for_agent(client)
    error = json.loads(fake.chats[1]["messages"][-1]["content"])["error"]
    assert "no tool 'propose_draft_agent'" in error and "did you mean draft_agent" in error


def test_file_tools_are_prophets_own_and_turn_the_switches_on(make_client, database_url):
    files = draft(
        stages=[
            {"name": "Save", "instructions": "mac/read_file the list, then mac/edit_file it.",
             "tools": ["mac/read_file", "mac/edit_file", "mac/pool_read"]},
        ],
        schedules=[],
        tools={"mac/edit_file": "ask", "mac/pool_read": "on"},
    )  # fmt: skip
    fake = FakeOllama(
        replies=[call("draft_agent", request="Keep the list."), say(files), say("ok")]
    )
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    project_id = project(client, name="Pool")
    ask_for_agent(client, project_id)
    seen = fake.chats[1]["messages"][1]["content"]
    assert "- edit_file: (only with write_files)" in seen
    assert "- read_file: (only with read_files)" in seen

    (proposal,) = client.get("/api/agent-proposals").json()
    made = proposal["draft"]
    assert [t["key"] for t in made["tools"]] == ["mac/pool_read"]  # nothing missing
    assert made["read_files"] and made["write_files"]
    assert made["stages"][0]["instructions"] == "read_file the list, then edit_file it."


def test_a_draft_picks_models_only_from_the_servers_and_undo_puts_them_back(
    make_client, database_url
):
    fake = FakeOllama(models=("qwen:27b", "gemma:31b"))
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    project_id = project(client, name="Pool")
    stages = json.loads(draft())["agent"]["stages"]
    fake.replies += [
        call("draft_agent", request="An agent on gemma; mail on qwen."),
        say(draft(model="gpt-9")),  # no server offers it: back to the builder once
        say(draft(model="gemma:31b", stages=[stages[0], {**stages[1], "model": "qwen:27b"}])),
        say("Drafted."),
    ]
    ask_for_agent(client, project_id)
    assert "gemma:31b, qwen:27b" in fake.chats[1]["messages"][0]["content"]
    assert (
        'no model "gpt-9"; there are: gemma:31b, qwen:27b'
        in (fake.chats[2]["messages"][-1]["content"])
    )
    (proposal,) = client.get("/api/agent-proposals").json()
    assert proposal["draft"]["model"] == "gemma:31b"
    assert [s["model"] for s in proposal["draft"]["stages"]] == [None, "qwen:27b"]
    agent_id = client.post(f"/api/agent-proposals/{proposal['id']}/create").json()["id"]
    agent = client.get(f"/api/agents/{agent_id}").json()
    assert agent["model"] == "gemma:31b"
    assert [s["model"] for s in agent["stages"]] == [None, "qwen:27b"]

    # A change back to Settings is shown, applied, and undone.
    fake.replies += [
        call("draft_agent", request="Use the Settings models.", agent="Weekly mail"),
        say(draft(model="", stages=[stages[0], stages[1]])),
        say("Drafted."),
    ]
    ask_for_agent(client, project_id)
    (change,) = client.get("/api/agent-proposals").json()
    assert change["base"]["model"] == "gemma:31b" and change["draft"]["model"] == ""
    assert client.post(f"/api/agent-proposals/{change['id']}/apply").is_success
    agent = client.get(f"/api/agents/{agent_id}").json()
    assert agent["model"] is None and agent["stages"][1]["model"] is None
    assert client.post(f"/api/agents/{agent_id}/undo").is_success
    agent = client.get(f"/api/agents/{agent_id}").json()
    assert agent["model"] == "gemma:31b" and agent["stages"][1]["model"] == "qwen:27b"
