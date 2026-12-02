"""prophet-node end to end: a real server, a real WebSocket, a real MCP server."""

import asyncio
import socket
import threading
import time

import httpx
import pytest
import uvicorn
import websockets
from fake_ollama import FakeOllama, call, say
from mcp.server import MCPServer

from prophet.app import create_app
from prophet.auth import set_password
from prophet.config import Settings
from prophet.migrate import migrate
from prophet_node.daemon import Node, join, run_forever, ws_url


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition not reached")


class Live:
    """The core on a real port, and nodes running in their own threads."""

    def __init__(self, database_url, fake):
        migrate(database_url)
        set_password(database_url, "correct horse")
        self.fake = fake
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        app = create_app(Settings(database_url=database_url), llm_transport=fake.transport())
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        wait_until(lambda: self.server.started)
        self.http = httpx.Client(base_url=self.url, timeout=10)
        assert self.http.post("/api/login", json={"password": "correct horse"}).is_success
        self.http.post("/api/llm-nodes", json={"name": "gpu", "base_url": "http://gpu:11434"})
        self.http.put("/api/settings/model", json={"model": "qwen:27b"})
        self.nodes = []

    def start_node(self, config, config_file=None):
        loop = asyncio.new_event_loop()
        task = loop.create_task(run_forever(config, config_file=config_file))

        def run():
            try:
                loop.run_until_complete(task)
            except (asyncio.CancelledError, SystemExit):
                pass

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.nodes.append((loop, task, thread))

    def close(self):
        for loop, task, thread in self.nodes:
            loop.call_soon_threadsafe(task.cancel)
            thread.join(5)
        self.http.close()
        self.server.should_exit = True
        self.thread.join(10)


@pytest.fixture
def live(database_url):
    made = []

    def build(fake):
        made.append(Live(database_url, fake))
        return made[-1]

    yield build
    for item in made:
        item.close()


def demo_mcp():
    server = MCPServer("demo")

    @server.tool()
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    return server


def enroll(live, tmp_path, name="mac"):
    code = live.http.post("/api/nodes/join-codes", json={"name": name}).json()["code"]
    path = tmp_path / f"{name}.json"
    assert join(live.url, code, path=path) == name
    assert oct(path.stat().st_mode)[-3:] == "600"
    import json

    return json.loads(path.read_text()), code


def machine(live, name="mac"):
    for node in live.http.get("/api/nodes").json():
        if node["name"] == name:
            return node
    return None


def connected(live, name="mac"):
    """The node once its hello is in: online, with its info and tools.

    /api/nodes reads nodes and tools in two statements, so a poll can land
    between the hello's commit and see tools but not yet the info.
    """
    node = machine(live, name)
    return node if node and node["online"] and node["info"] and node["tools"] else None


def test_a_node_tool_runs_only_after_the_owner_enables_it(live, tmp_path):
    fake = FakeOllama(
        replies=[say("no tools"), say("still none"), call("mac__demo_add", a=2, b=3), say("5")]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    config["mcp_servers"] = {"demo": {"server": demo_mcp()}}
    core.start_node(config)

    node = wait_until(lambda: connected(core))
    tools = {t["name"]: t for t in node["tools"]}
    assert set(tools) == {"info", "demo_add"}
    assert not any(t["enabled"] for t in tools.values())
    # An MCP server's tool counts as acting; the node's own `info` reads.
    assert tools["demo_add"]["acts"] and not tools["info"]["acts"]
    assert node["info"]["cpus"] >= 1

    # Disabled tools are not offered to the model.
    run_id = core.http.post("/api/messages", json={"text": "add"}).json()["run_id"]
    wait_until(lambda: core.http.get(f"/api/runs/{run_id}").json()["status"] == "done")
    offered = [t["function"]["name"] for t in fake.chats[0]["tools"]]
    assert "mac__demo_add" not in offered
    assert "demo_add" not in fake.chats[0]["messages"][0]["content"]

    assert core.http.put(
        f"/api/nodes/{node['id']}/tools/demo_add", json={"enabled": True}
    ).is_success
    # Enabled but acting: a chat gets it, and is told each call waits for the owner's card.
    run_id = core.http.post("/api/messages", json={"text": "add"}).json()["run_id"]
    wait_until(lambda: core.http.get(f"/api/runs/{run_id}").json()["status"] == "done")
    assert "mac__demo_add" in [t["function"]["name"] for t in fake.chats[1]["tools"]]
    system = fake.chats[1]["messages"][0]["content"]
    assert "approval card" in system and "mac: demo_add" in system

    # The owner marks it as reading: now the chat may use it.
    assert core.http.put(f"/api/nodes/{node['id']}/tools/demo_add", json={"acts": False}).is_success
    run_id = core.http.post("/api/messages", json={"text": "add 2 and 3"}).json()["run_id"]
    run = wait_until(
        lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
    )
    tool_span = [s for s in run["spans"] if s["kind"] == "tool"][0]
    assert tool_span["name"] == "mac__demo_add"
    assert tool_span["node"] == "mac"
    assert tool_span["error"] is None
    assert tool_span["output"] in (5, {"result": 5})
    assert "mac__demo_add" in [t["function"]["name"] for t in fake.chats[2]["tools"]]
    assert "marked as acting" not in fake.chats[2]["messages"][0]["content"]


def test_join_codes_work_once(live, tmp_path):
    core = live(FakeOllama())
    _, code = enroll(core, tmp_path)
    assert core.http.post("/node/join", json={"code": code}).status_code == 401
    assert core.http.post("/node/join", json={"code": "WRONGCODE"}).status_code == 401


def test_a_bad_token_is_refused(live, tmp_path):
    core = live(FakeOllama())

    async def connect_with(token):
        async with websockets.connect(
            ws_url(core.url), additional_headers={"Authorization": f"Bearer {token}"}
        ) as ws:
            await ws.recv()

    with pytest.raises(websockets.InvalidStatus):
        asyncio.run(connect_with("not-a-token"))


def test_removing_a_node_revokes_it(live, tmp_path):
    core = live(FakeOllama())
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    assert core.http.delete(f"/api/nodes/{node['id']}").is_success
    assert machine(core) is None
    # The node is told its token is gone and stops.
    loop, task, thread = core.nodes[-1]
    thread.join(10)
    assert task.done() and isinstance(task.exception(), SystemExit)


def test_changed_schema_needs_approval_again(live, tmp_path):
    core = live(FakeOllama())
    config, _ = enroll(core, tmp_path)
    config["mcp_servers"] = {"demo": {"server": demo_mcp()}}
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    core.http.put(f"/api/nodes/{node['id']}/tools/demo_add", json={"enabled": True})
    core.http.put(f"/api/nodes/{node['id']}/tools/info", json={"enabled": True})

    # The machine restarts with a different `add` (new argument).
    loop, task, thread = core.nodes.pop()
    loop.call_soon_threadsafe(task.cancel)
    thread.join(5)
    changed = MCPServer("demo")

    @changed.tool()
    def add(a: int, b: int, c: int = 0) -> int:
        """Add numbers."""
        return a + b + c

    config["mcp_servers"] = {"demo": {"server": changed}}
    core.start_node(config)

    def has_c():
        tools = {t["name"]: t for t in machine(core)["tools"]}
        return "c" in tools["demo_add"]["parameters"].get("properties", {})

    wait_until(has_c)
    tools = {t["name"]: t for t in machine(core)["tools"]}
    assert not tools["demo_add"]["enabled"]  # changed: back to the owner
    assert tools["info"]["enabled"]  # unchanged: stays enabled


def test_node_call_and_cancel_messages():
    """The node side alone: calls run concurrently and cancel stops one."""

    async def scenario():
        sent = []
        started = asyncio.Event()

        async def slow(args):
            started.set()
            await asyncio.sleep(60)

        async def send(raw):
            sent.append(raw)

        node = Node({})
        async with node:
            node.tools["slow"] = {"description": "", "parameters": {}, "run": slow}
            await node.handle({"type": "call", "id": 1, "tool": "slow", "arguments": {}}, send)
            await node.handle({"type": "call", "id": 2, "tool": "info", "arguments": {}}, send)
            await node.handle({"type": "call", "id": 3, "tool": "nope", "arguments": {}}, send)
            await started.wait()
            await node.handle({"type": "cancel", "id": 1}, send)
            await asyncio.sleep(0.05)
        return sent

    import json

    replies = {r["id"]: r for r in map(json.loads, asyncio.run(scenario()))}
    assert set(replies) == {2, 3}
    assert "hostname" in replies[2]["output"]
    assert "no tool" in replies[3]["error"]


def test_the_node_always_answers_even_when_the_result_cannot_be_sent(monkeypatch):
    """A reply the core would refuse becomes an error, so the call never waits 600 s."""
    import json

    from prophet_node import daemon

    monkeypatch.setattr(daemon, "MAX_REPLY", 1000)

    async def scenario():
        sent = []

        async def huge(args):
            return "x" * 5000

        async def send(raw):
            sent.append(raw)

        async def closed(raw):
            raise websockets.ConnectionClosed(None, None)

        node = Node({})
        async with node:
            node.tools["huge"] = {"description": "", "parameters": {}, "run": huge}
            await node.handle({"type": "call", "id": 1, "tool": "huge", "arguments": {}}, send)
            await node.handle({"type": "call", "id": 2, "tool": "info", "arguments": {}}, closed)
            await asyncio.sleep(0.05)
        return sent

    replies = {r["id"]: r for r in map(json.loads, asyncio.run(scenario()))}
    assert set(replies) == {1}  # the closed connection is logged, not raised
    assert replies[1]["error"].startswith("the result is over") and "output" not in replies[1]


def test_live_shows_a_node_tool_in_use_and_offline_nodes(live, tmp_path):
    release = threading.Event()
    server = MCPServer("demo")

    @server.tool()
    def wait() -> str:
        """Wait until the test lets go."""
        release.wait(10)
        return "ok"

    fake = FakeOllama(replies=[call("mac__demo_wait"), say("waited")])
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    config["mcp_servers"] = {"demo": {"server": server}}
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    core.http.put(f"/api/nodes/{node['id']}/tools/demo_wait", json={"enabled": True, "acts": False})
    enroll(core, tmp_path, name="laptop")  # joined once, not connected now

    run_id = core.http.post("/api/messages", json={"text": "wait"}).json()["run_id"]

    def busy():
        data = core.http.get("/api/live").json()
        run = next((r for r in data["runs"] if r["id"] == run_id), None)
        return run and run["activity"] and run["activity"]["kind"] == "tool" and data

    data = wait_until(busy)
    activity = next(r for r in data["runs"] if r["id"] == run_id)["activity"]
    assert (activity["node"], activity["tool"]) == ("mac", "demo_wait")
    nodes = {n["name"]: n for n in data["nodes"]}
    assert nodes["mac"]["online"]
    assert {"name": "demo_wait", "enabled": True} in nodes["mac"]["tools"]
    assert not nodes["laptop"]["online"] and nodes["laptop"]["tools"] == []

    release.set()
    wait_until(lambda: core.http.get(f"/api/runs/{run_id}").json()["status"] == "done")
    run = next(r for r in core.http.get("/api/live").json()["runs"] if r["id"] == run_id)
    assert run["activity"] is None


def test_a_node_reports_its_load_and_its_model_server(live, tmp_path, monkeypatch):
    from prophet_node import daemon, metrics

    load = {
        "cpu": 23.0,
        "ram_used": 9 * 2**30,
        "ram_total": 16 * 2**30,
        "gpus": [{"name": "RTX 4090", "util": 87, "temp": 71, "mem_used": 1, "mem_total": 2}],
    }

    async def collect():
        return load

    monkeypatch.setattr(metrics, "collect", collect)
    monkeypatch.setattr(metrics, "addresses", lambda: ["10.0.0.100"])
    monkeypatch.setattr(daemon, "METRICS_EVERY", 0.1)
    core = live(FakeOllama())
    core.http.post("/api/llm-nodes", json={"name": "big", "base_url": "http://10.0.0.100:11434"})
    config, _ = enroll(core, tmp_path, name="gpu-pc")
    core.start_node(config)

    node = wait_until(lambda: (n := machine(core, "gpu-pc")) and n["metrics"] and n)
    assert node["info"]["addresses"] == ["10.0.0.100"]
    assert node["metrics"]["cpu"] == 23.0 and node["metrics"]["gpus"][0]["temp"] == 71
    data = core.http.get("/api/live").json()
    gpu_pc = next(n for n in data["nodes"] if n["name"] == "gpu-pc")
    assert gpu_pc["metrics"]["ram_total"] == 16 * 2**30
    machines = {m["name"]: m["machine"] for m in data["models"]}
    assert machines == {"gpu": None, "big": "gpu-pc"}


def test_the_nodes_page_groups_tools_by_server_switches_many_and_hears_changes(live, tmp_path):
    import json

    core = live(FakeOllama(replies=[]))
    config, _ = enroll(core, tmp_path)
    config["mcp_servers"] = {"demo": {"server": demo_mcp()}, "calc": {"server": demo_mcp()}}
    core.start_node(config)
    node = wait_until(lambda: (n := connected(core)) and len(n["tools"]) == 3 and n)
    # A tool says which MCP server it comes from; the node's own tool says none.
    assert {t["name"]: t["server"] for t in node["tools"]} == {
        "info": "",
        "demo_add": "demo",
        "calc_add": "calc",
    }

    with core.http.stream("GET", "/api/nodes/events") as events:
        lines = events.iter_lines()
        first = json.loads(next(line for line in lines if line.startswith("data:"))[5:])
        assert [n["name"] for n in first["nodes"]] == ["mac"] and first["folders"] == []
        # One call switches several tools; others of the node stay as they were.
        got = core.http.put(
            f"/api/nodes/{node['id']}/tools",
            json={"tools": ["demo_add", "calc_add", "nope"], "enabled": True, "acts": False},
        )
        assert got.json() == {"changed": 2}
        # The page hears of it with the new data, without asking again.
        while True:
            data = json.loads(next(line for line in lines if line.startswith("data:"))[5:])
            tools = {t["name"]: t for t in data["nodes"][0]["tools"]}
            if tools["demo_add"]["enabled"]:
                break
    assert tools["calc_add"]["enabled"] and not tools["calc_add"]["acts"]
    assert not tools["info"]["enabled"]
