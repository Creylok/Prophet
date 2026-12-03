"""Plugin servers that a node runs while it is connected to the core."""

import asyncio
import json
import os
import re
import sys

import psycopg
import pytest
from fake_ollama import FakeOllama
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet_node import plugins as node_plugins
from prophet_node.plugins import Plugins


def sleeper(marker):
    """A plugin server that says where it is, then waits to be stopped."""
    code = (
        "import os, pathlib, sys, time;"
        f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()));"
        "print('up', os.environ['PROPHET_URL'], flush=True); time.sleep(600)"
    )
    return {"command": sys.executable, "args": ["-c", code]}


def hosts(core, name="hello"):
    for plugin in core.http.get("/api/plugins").json()["plugins"]:
        if plugin["name"] == name:
            return plugin["hosts"]
    return None


def test_a_node_runs_a_plugin_while_the_owner_has_it_on(live, tmp_path, database_url):  # noqa: F811
    core = live(FakeOllama())
    man = {"id": "hello", "name": "Hello", "version": "0.1.0", "api_version": 1, "scopes": []}
    with psycopg.connect(database_url) as conn:  # added in Omniscient
        added = conn.execute(
            "INSERT INTO plugins (name, manifest) VALUES ('hello', %s) RETURNING id",
            (json.dumps(man),),
        ).fetchone()
    added = {"id": added[0]}
    config, _ = enroll(core, tmp_path)
    config["plugins"] = {
        "hello": sleeper(tmp_path / "hello.pid"),
        # Not added in Omniscient yet: it runs, so the owner can add it.
        "other": sleeper(tmp_path / "other.pid"),
    }
    core.start_node(config)
    wait_until(lambda: connected(core))

    assert wait_until(lambda: hosts(core) == [{"node": "mac", "running": True}])
    wait_until(lambda: (tmp_path / "other.pid").exists())

    # Switched off in Omniscient: the node stops its server; on again: it starts.
    assert core.http.put(f"/api/plugins/{added['id']}", json={"enabled": False}).is_success
    wait_until(lambda: (h := hosts(core)) and not h[0]["running"])
    assert core.http.put(f"/api/plugins/{added['id']}", json={"enabled": True}).is_success
    wait_until(lambda: (h := hosts(core)) and h[0]["running"])


def test_plugins_stop_when_the_core_is_gone_and_restart_after_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(node_plugins, "GRACE", 0.2)
    monkeypatch.setattr(node_plugins, "BACKOFF_MAX", 0.2)

    async def scenario():
        crash = {"command": sys.executable, "args": ["-c", "import sys; sys.exit(3)"]}
        runner = Plugins(
            {"hello": sleeper(tmp_path / "hello.pid"), "crash": crash},
            lambda spec: {"PROPHET_URL": "http://core"},
        )
        reports = []

        async def report():
            reports.append(runner.state())

        async def until(check, timeout=10):
            for _ in range(int(timeout / 0.05)):
                if check():
                    return
                await asyncio.sleep(0.05)
            raise AssertionError(runner.state())

        # Nothing runs before the core is there and has said which are on.
        await runner.apply({})
        assert not any(s["running"] for s in runner.state().values())
        await runner.connected(report)
        await runner.apply({})
        await until(lambda: runner.state()["hello"]["running"])
        # A server that exits is started again, and says why it stopped.
        await until(lambda: runner.state()["crash"].get("error") == "exited with code 3")
        assert reports

        # A short break (a core restart) keeps it; a longer one stops it.
        runner.disconnected()
        await runner.connected(report)
        await asyncio.sleep(0.4)
        assert runner.state()["hello"]["running"]
        runner.disconnected()
        await until(lambda: not runner.state()["hello"]["running"])
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", [{}, {"args": ["x"]}, "python3"])
def test_a_plugin_without_a_command_is_ignored(spec):
    assert Plugins({"bad": spec}, lambda s: {}).state() == {}


def git(*args, cwd):
    import subprocess

    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(cwd), "PATH": os.environ["PATH"]}  # fmt: skip
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repository standing in for one on GitHub, and ~/plugins in tmp."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git("init", "-q", "-b", "main", cwd=origin)
    git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=origin)
    monkeypatch.setenv("PROPHET_NODE_PLUGINS", str(tmp_path / "plugins"))
    monkeypatch.setattr(node_plugins, "REPO", re.compile(r"file://.+"))

    def commit(text):
        (origin / "server.py").write_text(text)
        git("add", ".", cwd=origin)
        git("commit", "-q", "-m", text, cwd=origin)
        return git("rev-parse", "HEAD", cwd=origin)

    return f"file://{origin}", commit, tmp_path / "plugins"


def test_the_node_installs_a_plugin_at_the_approved_commit_and_removes_only_its_own(repo):
    url, commit, home = repo
    first = commit("print('one')")
    second = commit("print('two')")

    async def go():
        made = []

        def env(spec):
            made.append(spec)
            return {}

        plugins = Plugins({"voice": {"env": {"KEY": "secret"}}}, env)
        run = {"command": sys.executable, "args": ["-c", "import time; time.sleep(60)"]}
        await plugins.connected(lambda: asyncio.sleep(0))
        await plugins.apply({}, {"voice": {"repo": url, "commit": first, "run": run}})
        dest = home / "voice"
        assert (dest / "server.py").read_text() == "print('one')"
        assert plugins.state()["voice"]["installed"] == first
        spec = plugins.plugins["voice"].spec
        assert spec["cwd"] == str(dest) and spec["env"] == {"KEY": "secret"}
        assert spec["command"] == sys.executable
        for _ in range(100):
            if plugins.plugins["voice"].running:
                break
            await asyncio.sleep(0.05)
        assert plugins.plugins["voice"].running

        # Approved: the clone moves to the new commit and the server starts again.
        await plugins.apply({}, {"voice": {"repo": url, "commit": second, "run": run}})
        assert (dest / "server.py").read_text() == "print('two')"
        assert plugins.state()["voice"]["installed"] == second

        # Removed in Omniscient: stopped and deleted.
        await plugins.apply({}, {})
        assert not dest.exists() and "voice" not in plugins.plugins

        # A folder the node did not make is left alone.
        (home / "mine").mkdir(parents=True)
        (home / "mine" / "notes.txt").write_text("keep")
        await plugins.apply({}, {"mine": {"repo": url, "commit": first, "run": None}})
        assert "did not make it" in plugins.state()["mine"]["error"]
        await plugins.apply({}, {})
        assert (home / "mine" / "notes.txt").read_text() == "keep"

        # A bad commit or repository from the core is never used.
        await plugins.apply({}, {"x": {"repo": url, "commit": "main", "run": None}})
        await plugins.apply({}, {"y": {"repo": "https://evil.example/x", "commit": first}})
        assert not (home / "x").exists() and not (home / "y").exists()
        await plugins.close()

    asyncio.run(go())


def test_stopping_a_plugin_ends_its_children_too(tmp_path):
    """`uv run` starts the plugin's python as a child: both must go, or the
    child keeps the plugin's port and the next start fails."""
    child = tmp_path / "child.pid"
    script = tmp_path / "uvlike.py"
    script.write_text(
        "import os, pathlib, signal, subprocess, sys, time\n"
        "if sys.argv[1:] == ['child']:\n"
        f"    pathlib.Path({str(child)!r}).write_text(str(os.getpid()))\n"
        "else:\n"
        "    subprocess.Popen([sys.executable, __file__, 'child'])\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
        "time.sleep(600)\n"
    )
    code = str(script)

    async def scenario():
        runner = Plugins({"uvlike": {"command": sys.executable, "args": [code]}}, lambda s: {})
        await runner.connected(lambda: asyncio.sleep(0))
        await runner.apply({})
        for _ in range(200):
            if child.exists() and child.read_text():
                break
            await asyncio.sleep(0.05)
        pid = int(child.read_text())
        await runner.close()
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the plugin's child is still running")

    asyncio.run(scenario())


def test_the_node_stops_its_plugins_on_sigterm(tmp_path, monkeypatch):
    """The service manager stops the node with SIGTERM: it closes as on Ctrl+C."""
    from prophet_node import daemon

    closed = []

    async def forever(config, config_file=None):
        try:
            await asyncio.sleep(600)
        finally:
            closed.append(True)

    monkeypatch.setattr(daemon, "run_forever", forever)

    async def scenario():
        task = asyncio.create_task(daemon.run_until_stopped({}))
        await asyncio.sleep(0.1)
        os.kill(os.getpid(), 15)
        await asyncio.wait_for(task, 5)

    asyncio.run(scenario())
    assert closed == [True]


def echo_server(port):
    """A plugin server on 127.0.0.1 that answers with what it got."""
    code = f"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def answer(self):
        size = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(size).decode()
        out = json.dumps({{"method": self.command, "path": self.path, "body": body,
            "origin": self.headers.get("origin"), "type": self.headers.get("content-type")}})
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out.encode())
    do_GET = do_POST = do_PUT = answer
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", {port}), H).serve_forever()
"""
    return {"command": sys.executable, "args": ["-c", code]}


def free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_omniscient_reaches_a_plugin_server_through_the_core_and_its_node(
    live,  # noqa: F811
    tmp_path,
    database_url,
):
    core = live(FakeOllama())
    port = free_port()
    man = {"id": "hello", "name": "Hello", "version": "0.1.0", "api_version": 1, "scopes": []}
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO plugins (name, manifest, base_url) VALUES ('hello', %s, %s)",
            (json.dumps(man), f"http://127.0.0.1:{port}"),
        )
    # Nothing runs it yet: the core says so instead of waiting.
    r = core.http.get("/api/plugins/hello/http/status")
    assert r.status_code == 409 and "no node" in r.json()["detail"]

    config, _ = enroll(core, tmp_path)
    config["plugins"] = {"hello": echo_server(port)}
    core.start_node(config)
    assert wait_until(lambda: hosts(core) == [{"node": "mac", "running": True}])

    def ask():
        try:
            return core.http.post(
                "/api/plugins/hello/http/login/code?step=2", json={"code": "12345"}
            )
        except Exception:  # noqa: BLE001
            return None

    assert wait_until(lambda: (r := ask()) is not None and r.status_code == 201)
    got = ask().json()
    assert got["method"] == "POST"
    assert got["path"] == "/login/code?step=2"
    assert json.loads(got["body"]) == {"code": "12345"}
    assert got["origin"] == config["core"].rstrip("/")  # what the plugin allows by CORS
    assert got["type"] == "application/json"

    # Only plugins the owner has on, and only at the node's own address.
    assert core.http.get("/api/plugins/nope/http/x").status_code == 409
    with psycopg.connect(database_url) as conn:
        conn.execute("UPDATE plugins SET base_url = 'https://example.com' WHERE name = 'hello'")
    r = core.http.get("/api/plugins/hello/http/x")
    assert r.status_code == 409 and "directly" in r.json()["detail"]


def test_a_node_passes_on_only_to_its_own_loopback_address():
    from prophet_node.daemon import loopback_url

    assert (
        loopback_url("http://127.0.0.1:8792", "/status?x=1") == "http://127.0.0.1:8792/status?x=1"
    )
    assert loopback_url("http://localhost:8792/", "/a") == "http://localhost:8792/a"
    for address, path in [
        ("http://192.168.0.5:8792", "/a"),
        ("https://example.com", "/a"),
        ("http://127.0.0.1:8792/sub", "/a"),
        ("http://user@127.0.0.1:8792", "/a"),
        ("http://127.0.0.1:8792", "a"),
        ("http://127.0.0.1:8792", "//example.com/a"),
        ("http://127.0.0.1:8792", "/a\r\nHost: x"),
        (None, "/a"),
    ]:
        with pytest.raises(RuntimeError):
            loopback_url(address, path)
