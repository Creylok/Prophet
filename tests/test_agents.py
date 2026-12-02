"""Autonomous agents: a name over a project and the node tools it may use."""

import asyncio

import psycopg
from fake_ollama import FakeOllama, say
from test_agent import wait_status
from test_projects import project


def node_with_tools(client, database_url, tools=(("mail_send", True), ("pool_read", False))):
    """A node `mac` that offers these tools (name, acts), all enabled, shown as online."""
    with psycopg.connect(database_url, autocommit=True) as conn:
        node_id = conn.execute(
            "INSERT INTO nodes (name, token_hash) VALUES ('mac', 'x') RETURNING id"
        ).fetchone()[0]
        for name, acts in tools:
            conn.execute(
                "INSERT INTO node_tools (node_id, name, description, parameters, enabled, acts)"
                ' VALUES (%s, %s, \'\', \'{"type": "object", "properties": {}}\', true, %s)',
                (node_id, name, acts),
            )
    client.app.state.hub._conns["mac"] = None  # online, for the tool lists
    return node_id


def test_agents_are_created_named_once_edited_and_deleted(make_client):
    client = make_client(FakeOllama())
    project_id = project(client, name="CID procurement")
    made = client.post(
        "/api/agents", json={"name": "Atlas", "project_id": project_id, "description": "Buys CIDs"}
    )
    agent_id = made.json()["id"]
    assert (
        client.post("/api/agents", json={"name": "atlas ", "project_id": project_id}).status_code
        == 409
    )
    assert client.post("/api/agents", json={"name": "Other", "project_id": 999}).status_code == 422

    agent = client.get(f"/api/agents/{agent_id}").json()
    assert (agent["name"], agent["project"], agent["mode"]) == (
        "Atlas",
        "CID procurement",
        "shadow",
    )

    assert client.put(f"/api/agents/{agent_id}", json={"mode": "live"}).json()["mode"] == "live"
    assert client.put(f"/api/agents/{agent_id}", json={"mode": "loud"}).status_code == 422
    assert client.put(f"/api/agents/{agent_id}", json={"name": " "}).status_code == 422
    assert client.get("/api/agents").json()[0]["name"] == "Atlas"

    assert client.delete(f"/api/agents/{agent_id}").is_success
    assert client.get(f"/api/agents/{agent_id}").status_code == 404
    assert client.delete(f"/api/agents/{agent_id}").status_code == 404


def test_an_acting_tool_is_off_for_an_agent_until_the_owner_allows_it(make_client, database_url):
    client = make_client(FakeOllama())
    node_id = node_with_tools(client, database_url)
    project_id = project(client)
    agent_id = client.post("/api/agents", json={"name": "Atlas", "project_id": project_id}).json()[
        "id"
    ]

    tools = {t["name"]: t for t in client.get(f"/api/agents/{agent_id}").json()["tools"]}
    assert tools["mail_send"]["mode"] == "off" and not tools["mail_send"]["usable"]
    assert tools["pool_read"]["mode"] == "on" and tools["pool_read"]["usable"]

    def set_mode(tool, mode):
        return client.put(
            f"/api/agents/{agent_id}/tools", json={"node_id": node_id, "tool": tool, "mode": mode}
        )

    assert set_mode("mail_send", "ask").is_success
    assert set_mode("pool_read", "off").is_success
    assert set_mode("nothing", "on").status_code == 404
    assert set_mode("mail_send", "maybe").status_code == 422
    tools = {t["name"]: t for t in client.get(f"/api/agents/{agent_id}").json()["tools"]}
    assert tools["mail_send"]["mode"] == "ask" and tools["mail_send"]["usable"]
    assert tools["pool_read"]["mode"] == "off" and not tools["pool_read"]["usable"]

    # Back to the default keeps no row; the node disabling a tool makes it unusable.
    assert set_mode("pool_read", "on").is_success
    with psycopg.connect(database_url, autocommit=True) as conn:
        assert conn.execute("SELECT count(*) FROM agent_tools").fetchone()[0] == 1
        conn.execute("UPDATE node_tools SET enabled = false WHERE name = 'mail_send'")
    tools = {t["name"]: t for t in client.get(f"/api/agents/{agent_id}").json()["tools"]}
    assert tools["mail_send"]["mode"] == "ask" and not tools["mail_send"]["usable"]


def test_a_chat_gets_an_acting_tool_only_behind_the_card_and_a_task_never(
    make_client, database_url
):
    fake = FakeOllama(replies=[say("ok"), say("ok")])
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    hub = client.app.state.hub
    hub.call = lambda *a, **k: asyncio.sleep(0)  # never reached

    wait_status(client, client.post("/api/messages", json={"text": "hi"}).json()["run_id"])
    offered = {t["function"]["name"] for t in fake.chats[0]["tools"]}
    assert {"mac__pool_read", "mac__mail_send"} <= offered
    runner = client.app.state.runner
    chat = client.portal.call(runner._tools, None, None, True)
    assert chat["mac__mail_send"].ask["name"] == "mail_send" and chat["mac__pool_read"].ask is None
    # A task's run (no chat, no agent) gets the reading tools only.
    task = client.portal.call(runner._tools, None, None, False)
    assert "mac__pool_read" in task and "mac__mail_send" not in task

    # The owner marks it as reading: then a chat may use it.
    assert client.put(f"/api/nodes/{node_id}/tools/mail_send", json={"acts": False}).is_success
    wait_status(client, client.post("/api/messages", json={"text": "hi"}).json()["run_id"])
    assert "mac__mail_send" in {t["function"]["name"] for t in fake.chats[1]["tools"]}
    listed = {t["name"]: t for t in client.get("/api/nodes").json()[0]["tools"]}
    assert listed["mail_send"]["acts"] is False and listed["mail_send"]["enabled"] is True


def test_a_tool_the_node_stops_offering_loses_its_agent_modes(make_client, database_url):
    client = make_client(FakeOllama())
    node_id = node_with_tools(client, database_url)
    project_id = project(client)
    agent_id = client.post("/api/agents", json={"name": "Atlas", "project_id": project_id}).json()[
        "id"
    ]
    client.put(
        f"/api/agents/{agent_id}/tools",
        json={"node_id": node_id, "tool": "mail_send", "mode": "on"},
    )

    hub = client.app.state.hub
    hello = {"tools": [{"name": "pool_read", "parameters": {"type": "object", "properties": {}}}]}
    client.portal.call(hub._register, node_id, hello)
    with psycopg.connect(database_url) as conn:
        assert conn.execute("SELECT count(*) FROM agent_tools").fetchone()[0] == 0
    # The tool comes back: acting again, and off for the agent.
    hello["tools"].append({"name": "mail_send", "parameters": {"type": "object", "properties": {}}})
    hello["tools"].append({"name": "info", "parameters": {"type": "object"}, "reads": True})
    client.portal.call(hub._register, node_id, hello)
    tools = {t["name"]: t for t in client.get(f"/api/agents/{agent_id}").json()["tools"]}
    assert tools["mail_send"]["mode"] == "off" and tools["mail_send"]["acts"]
    assert not tools["info"]["acts"]  # a tool that says it reads, new: reads
    assert not tools["pool_read"]["acts"]  # known before: the owner's choice stays


def test_the_agents_page_gets_its_data_with_each_change(make_client, database_url, monkeypatch):
    import json

    from prophet import app as core

    monkeypatch.setattr(core, "NODES_POLL", 0.05)
    client = make_client(FakeOllama())
    node_with_tools(client, database_url)
    agent_id = client.post(
        "/api/agents", json={"name": "Atlas", "project_id": project(client)}
    ).json()["id"]
    with client.stream("GET", "/api/agents/events") as events:
        lines = events.iter_lines()
        data = lambda: json.loads(next(line for line in lines if line.startswith("data:"))[5:])  # noqa: E731
        [agent] = data()
        assert agent["name"] == "Atlas" and agent["mode"] == "shadow"
        assert {t["name"] for t in agent["tools"]} == {"mail_send", "pool_read"}
        client.put(f"/api/agents/{agent_id}", json={"mode": "off"})
        assert data()[0]["mode"] == "off"


def test_a_group_of_tools_is_switched_for_an_agent_at_once(make_client, database_url):
    client = make_client(FakeOllama())
    node_id = node_with_tools(
        client,
        database_url,
        tools=(("mail_send", True), ("mail_read", False), ("pool_read", False)),
    )
    agent_id = client.post("/api/agents", json={"name": "Atlas", "project_id": project(client)})
    agent_id = agent_id.json()["id"]

    def modes():
        tools = client.get(f"/api/agents/{agent_id}").json()["tools"]
        return {t["name"]: t["mode"] for t in tools}

    assert modes() == {"mail_send": "off", "mail_read": "on", "pool_read": "on"}
    many = f"/api/agents/{agent_id}/tools/many"
    # Ask me asks only for acting tools; a reading one is simply on.
    got = client.put(
        many, json={"node_id": node_id, "tools": ["mail_send", "mail_read"], "mode": "ask"}
    )
    assert got.json() == {"changed": 2}
    assert modes() == {"mail_send": "ask", "mail_read": "on", "pool_read": "on"}
    client.put(many, json={"node_id": node_id, "tools": ["mail_send", "mail_read"], "mode": "off"})
    assert modes() == {"mail_send": "off", "mail_read": "off", "pool_read": "on"}
    assert (
        client.put(
            "/api/agents/999/tools/many", json={"node_id": node_id, "tools": [], "mode": "on"}
        ).status_code
        == 404
    )


def test_live_tells_how_many_stages_an_agent_has_for_its_run_button(make_client):
    client = make_client(FakeOllama())
    project_id = project(client)
    agent_id = client.post("/api/agents", json={"name": "Atlas", "project_id": project_id}).json()[
        "id"
    ]
    assert client.get("/api/live").json()["agents"][0]["stages"] == 0
    stages = [{"name": "Look"}, {"name": "Tell"}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success
    assert client.get("/api/live").json()["agents"][0]["stages"] == 2


def test_a_project_chat_lists_only_that_projects_agents(make_client):
    client = make_client(FakeOllama())
    first = project(client)
    second = client.post("/api/projects", json={"name": "Other"}).json()["project_id"]
    client.post("/api/agents", json={"name": "Atlas", "project_id": first})
    client.post("/api/agents", json={"name": "Scout", "project_id": second})
    client.post("/api/agents", json={"name": "Archive", "project_id": first})
    mine = client.get(f"/api/projects/{first}/agents").json()
    assert [a["name"] for a in mine] == ["Archive", "Atlas"]
    assert all(a["stages"] == 0 and a["case"] is None for a in mine)
    assert client.get(f"/api/projects/{second}/agents").json()[0]["name"] == "Scout"
