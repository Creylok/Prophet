"""Client keys (Settings → Clients) and Prophet as an MCP server at /mcp."""

import asyncio
import json
import socket
import threading
import time

import httpx2
import pytest
import uvicorn
from fake_ollama import FakeOllama, call, say
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from test_agent import wait_status


def new_key(client, name="voice", scopes=("chat",)):
    response = client.post("/api/clients", json={"name": name, "scopes": list(scopes)})
    assert response.status_code == 200, response.text
    return response.json()


def test_owner_makes_lists_changes_and_revokes_keys(make_client):
    client = make_client(FakeOllama())
    made = new_key(client, "voice", ["tasks", "chat"])
    assert made["key"].startswith("pk_") and made["hint"] == made["key"][-4:]
    assert made["scopes"] == ["chat", "tasks"]  # in the fixed order

    listed = client.get("/api/clients").json()
    assert set(listed["scopes"]) == {"chat", "tasks", "goals", "memory"}
    [row] = listed["keys"]
    assert row["name"] == "voice" and "key" not in row and row["last_used_at"] is None

    assert (
        client.post("/api/clients", json={"name": "voice", "scopes": ["chat"]}).status_code == 422
    )
    assert (
        client.post("/api/clients", json={"name": "Bad Name", "scopes": ["chat"]}).status_code
        == 422
    )
    assert client.post("/api/clients", json={"name": "x", "scopes": []}).status_code == 422
    assert (
        client.post("/api/clients", json={"name": "x", "scopes": ["settings"]}).status_code == 422
    )

    assert client.put(f"/api/clients/{made['id']}", json={"scopes": ["goals"]}).status_code == 200
    assert client.get("/api/clients").json()["keys"][0]["scopes"] == ["goals"]

    assert client.delete(f"/api/clients/{made['id']}").status_code == 200
    assert client.get("/api/clients").json()["keys"] == []
    assert client.delete(f"/api/clients/{made['id']}").status_code == 404


def test_a_key_opens_only_the_client_side(make_client):
    client = make_client(FakeOllama())
    key = new_key(client)["key"]
    cookies = dict(client.cookies)
    client.cookies.clear()  # from here on the client has only the key
    outsider = client
    bearer = {"Authorization": f"Bearer {key}"}

    me = outsider.get("/api/v1/me", headers=bearer)
    assert me.json() == {"name": "voice", "scopes": ["chat"]}

    assert outsider.get("/api/v1/me").status_code == 401
    assert (
        outsider.get("/api/v1/me", headers={"Authorization": "Bearer pk_wrong"}).status_code == 401
    )
    # The owner's API takes only the signed-in cookie, never a key.
    for path in ("/api/settings", "/api/clients", "/api/sources", "/api/messages"):
        assert outsider.get(path, headers=bearer).status_code == 401, path
    assert outsider.post("/mcp", json={}).status_code == 401

    client.cookies.update(cookies)
    assert client.get("/api/clients").json()["keys"][0]["last_used_at"] is not None


# ---- MCP over a real HTTP server ------------------------------------------------


@pytest.fixture
def core(database_url, make_client):
    """A core served by uvicorn on a free port, as MCP clients reach it."""
    from prophet.app import create_app
    from prophet.config import Settings

    servers = []

    def start(fake):
        owner = make_client(fake)  # migrate, password, model server, model
        app = create_app(Settings(database_url=database_url), llm_transport=fake.transport())
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        servers.append((server, thread))
        return owner, f"http://127.0.0.1:{port}"

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(10)


def mcp(base, key, coro):
    """Run `coro(client)` with an MCP client that sends the key."""

    async def main():
        headers = {"Authorization": f"Bearer {key}"}
        async with httpx2.AsyncClient(headers=headers, timeout=30) as http:
            transport = streamable_http_client(f"{base}/mcp", http_client=http)
            async with Client(transport) as client:
                return await coro(client)

    return asyncio.run(main())


def data(result):
    assert not result.is_error, result.content
    if result.structured_content is not None:
        return result.structured_content.get("result", result.structured_content)
    return json.loads(result.content[0].text)


def test_a_model_chats_with_prophet_over_mcp(core):
    fake = FakeOllama(replies=[call("current_time"), say("It is morning.")])
    owner, base = core(fake)
    key = new_key(owner, "claude", ["chat"])["key"]

    async def talk(client):
        tools = {t.name for t in (await client.list_tools()).tools}
        answer = await client.call_tool("prophet_chat", {"text": "What time is it?", "wait": 20})
        return tools, data(answer)

    tools, answer = mcp(base, key, talk)
    assert {"prophet_chat", "prophet_run", "prophet_answer", "prophet_start_task"} <= tools
    assert answer["status"] == "done" and answer["answer"] == "It is morning."
    assert answer["project"] is None and answer["questions"] == []

    # In Omniscient the message shows who sent it, and the run is traced as usual.
    question = owner.get("/api/messages").json()[0]
    assert (question["content"], question["channel"]) == ("What time is it?", "client:claude")
    run = wait_status(owner, answer["run_id"])
    assert [s["kind"] for s in run["spans"]] == ["llm", "tool", "llm"]


def test_mcp_tools_check_the_keys_scopes(core):
    owner, base = core(FakeOllama())
    key = new_key(owner, "voice", ["chat"])["key"]

    async def try_task(client):
        return await client.call_tool("prophet_start_task", {"goal": "Count the calls of October"})

    result = mcp(base, key, try_task)
    assert result.is_error and 'no "tasks" scope' in result.content[0].text
    assert owner.get("/api/tasks").json() == []


def test_mcp_names_projects_and_refuses_unknown_ones(core):
    owner, base = core(FakeOllama(replies=[say("Fine.")]))
    owner.post("/api/projects", json={"name": "acme"})
    owner.post("/api/projects", json={"name": "Nwind"})
    key = new_key(owner, "voice", ["chat"])["key"]

    async def go(client):
        projects = data(await client.call_tool("prophet_projects", {}))["projects"]
        wrong = await client.call_tool("prophet_chat", {"text": "hi", "project": "nope"})
        right = data(await client.call_tool("prophet_chat", {"text": "hi", "project": "ACME"}))
        return projects, wrong, right

    projects, wrong, right = mcp(base, key, go)
    assert [p["name"] for p in projects] == ["acme", "Nwind"]
    assert wrong.is_error and 'no project "nope"; there are: acme, Nwind' in wrong.content[0].text
    assert right["project"] == "acme" and right["answer"] == "Fine."


def test_a_revoked_key_is_shut_out_of_mcp(core):
    owner, base = core(FakeOllama())
    made = new_key(owner)
    owner.delete(f"/api/clients/{made['id']}")
    with pytest.raises(Exception):  # noqa: B017 - the transport's own error on 401
        mcp(base, made["key"], lambda client: client.list_tools())


def test_a_client_answers_prophets_question_over_mcp(core):
    fake = FakeOllama(replies=[call("ask_owner", question="Which month?"), say("October, then.")])
    owner, base = core(fake)
    key = new_key(owner, "voice", ["chat"])["key"]

    async def go(client):
        asked = data(await client.call_tool("prophet_chat", {"text": "Count calls", "wait": 20}))
        [question] = asked["questions"]
        open_ = data(await client.call_tool("prophet_questions", {}))["questions"]
        data(
            await client.call_tool("prophet_answer", {"question_id": question["id"], "text": "Oct"})
        )
        done = data(await client.call_tool("prophet_run", {"run_id": asked["run_id"], "wait": 20}))
        return asked, question, open_, done

    asked, question, open_, done = mcp(base, key, go)
    assert asked["status"] == "waiting" and question["question"] == "Which month?"
    assert [q["id"] for q in open_] == [question["id"]]
    assert done["status"] == "done" and done["answer"] == "October, then."
    channels = {m["content"]: m["channel"] for m in owner.get("/api/messages").json()}
    assert channels[f"Answer to question #{question['id']}: Oct"] == "client:voice"


def test_the_open_event_stream_tells_of_new_messages(core):
    """Without a run the stream stays open and starts now: earlier messages are not sent."""
    import httpx

    fake = FakeOllama(replies=[say("First."), say("Second.")])
    owner, base = core(fake)
    key = new_key(owner, "voice", ["chat"])["key"]
    headers = {"Authorization": f"Bearer {key}"}
    first = httpx.post(f"{base}/api/v1/chat", json={"text": "one"}, headers=headers).json()
    wait_status(owner, first["run_id"])

    seen = []
    with httpx.Client(base_url=base, headers=headers, timeout=20) as http:
        with http.stream("GET", "/api/v1/events") as stream:
            http.post("/api/v1/chat", json={"text": "two"})
            for line in stream.iter_lines():
                if line.startswith("data: "):
                    seen.append(json.loads(line[6:]))
                    if seen[-1].get("role") == "assistant":
                        break
    assert [(m["role"], m["content"]) for m in seen] == [("user", "two"), ("assistant", "Second.")]
