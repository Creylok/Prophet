"""The owner's GitHub read tokens by owner: kept encrypted, never shown, handed to nodes."""

import asyncio
import json
import shutil
import subprocess

import psycopg
from fake_ollama import FakeOllama
from mcp.server import MCPServer
from test_nodes import live, wait_until  # noqa: F401  (live is a fixture)

from prophet_node.daemon import Node, github_env, join

TOKEN = "github_pat_" + "A1b2C3d4E5" * 8


OTHER = "github_pat_" + "Z9y8X7w6V5" * 8


def test_tokens_are_stored_encrypted_by_owner_and_never_shown(make_client, database_url):
    client = make_client(FakeOllama())
    assert client.get("/api/settings/github").json() == {"tokens": []}
    assert client.put("/api/settings/github", json={"token": "not a token"}).status_code == 422
    bad_owner = {"token": TOKEN, "owner": "no/slashes"}
    assert client.put("/api/settings/github", json=bad_owner).status_code == 422

    saved = client.put("/api/settings/github", json={"token": f" {TOKEN}\n"}).json()
    assert [(t["owner"], t["hint"]) for t in saved["tokens"]] == [("", f"github_pat_…{TOKEN[-4:]}")]
    org = {"token": OTHER, "owner": "Initech"}
    saved = client.put("/api/settings/github", json=org).json()
    assert [t["owner"] for t in saved["tokens"]] == ["initech", ""]  # any owner last
    shown = json.dumps(client.get("/api/settings/github").json())
    assert TOKEN not in shown and OTHER not in shown
    assert not [k for k in client.get("/api/settings").json() if k.startswith("github_token")]
    with psycopg.connect(database_url) as conn:
        stored = conn.execute("SELECT value::text FROM settings").fetchall()
    assert not [v for (v,) in stored if TOKEN in v or OTHER in v]

    left = client.delete("/api/settings/github", params={"owner": "initech"}).json()
    assert [t["owner"] for t in left["tokens"]] == [""]
    assert client.delete("/api/settings/github").json() == {"tokens": []}


def test_a_joining_node_gets_the_tokens_and_loses_them_when_removed(live, tmp_path):  # noqa: F811
    core = live(FakeOllama())
    path = tmp_path / "node.json"

    def join_now():
        code = core.http.post("/api/nodes/join-codes", json={"name": "mac"}).json()["code"]
        join(core.url, code, path=path)
        return json.loads(path.read_text())

    assert "github_tokens" not in join_now()
    core.http.put("/api/settings/github", json={"token": TOKEN}).raise_for_status()
    got = join_now()
    assert "github_tokens" not in got, json.dumps(got)  # a new token goes to no machine yet
    core.http.put("/api/settings/github", json={"nodes": ["mac"]}).raise_for_status()
    org = {"token": OTHER, "owner": "initech", "nodes": ["gpu"]}
    core.http.put("/api/settings/github", json=org).raise_for_status()
    assert join_now()["github_tokens"] == {"": TOKEN}  # not the one only gpu may have
    core.http.put("/api/settings/github", json={"owner": "initech", "nodes": ["gpu", "mac"]})
    assert join_now()["github_tokens"] == {"": TOKEN, "initech": OTHER}
    core.http.delete("/api/settings/github").raise_for_status()
    core.http.delete("/api/settings/github", params={"owner": "initech"})
    config = join_now()
    assert "github_tokens" not in config and "github_token" not in config


def git_header(env, url):
    """What git itself sends to this URL with this environment."""
    done = subprocess.run(
        [shutil.which("git"), "config", "--get-urlmatch", "http.extraheader", url],
        # Only this environment: no system, global or repository config (CI's
        # checkout keeps its own header for github.com in the repository's).
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": "/nonexistent",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            **(env or {}),
        },
        cwd="/",
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() or None


def test_each_server_gets_only_its_owners_token():
    pypi = {"command": "uvx", "args": ["mcp-clickhouse"], "env": {"A": "1"}}
    assert github_env(pypi, {"": TOKEN}) == {"A": "1"}
    ours = {"command": "uvx", "args": ["--from", "git+https://github.com/Acme/x@v1", "x"]}
    org = {"command": "uvx", "args": ["--from", "git+https://github.com/initech/y@v1", "y"]}
    assert github_env(ours, {}) is None

    tokens = {"": TOKEN, "initech": OTHER}
    env = github_env(ours, tokens)
    assert TOKEN not in json.dumps(env)  # base64 in a header, never in a URL
    assert git_header(env, "https://github.com/Acme/x").startswith("Authorization: Basic ")
    assert git_header(env, "https://github.com/initech/y") is None  # not another owner's

    org_env = github_env(org, tokens)
    assert git_header(org_env, "https://github.com/initech/y") == git_header(
        github_env(org, {"initech": OTHER}), "https://github.com/initech/y"
    )
    assert git_header(org_env, "https://github.com/initech/y") != git_header(
        env, "https://github.com/Acme/x"
    )
    assert github_env(org, {"acme": TOKEN}) is None  # no token for this owner


def test_a_config_from_before_tokens_per_owner_still_works():
    from prophet_node.daemon import github_tokens, tokens_from_core

    assert github_tokens({"github_token": TOKEN}) == {"": TOKEN}
    assert tokens_from_core({"github_token": TOKEN}) == {"": TOKEN}  # an older core
    assert tokens_from_core({"github_tokens": {"Initech": OTHER}}) == {"initech": OTHER}


def test_a_connecting_node_gets_the_current_token_without_joining_again(live, tmp_path):  # noqa: F811
    core = live(FakeOllama())
    code = core.http.post("/api/nodes/join-codes", json={"name": "mac"}).json()["code"]
    path = tmp_path / "node.json"
    join(core.url, code, path=path)
    assert "github_tokens" not in json.loads(path.read_text())

    core.http.put("/api/settings/github", json={"token": TOKEN, "nodes": ["mac"]})
    config = json.loads(path.read_text())
    core.start_node(config, config_file=path)
    wait_until(lambda: json.loads(path.read_text()).get("github_tokens") == {"": TOKEN})
    assert oct(path.stat().st_mode)[-3:] == "600"

    # Unticked: the connected node drops the token at once, without reconnecting.
    core.http.put("/api/settings/github", json={"nodes": []}).raise_for_status()
    wait_until(lambda: "github_tokens" not in json.loads(path.read_text()))
    assert core.http.get("/api/settings/github").json()["tokens"][0]["nodes"] == []


def test_a_token_from_before_machines_were_picked_goes_to_every_machine(
    live,  # noqa: F811
    tmp_path,
    database_url,
):
    core = live(FakeOllama())
    core.http.put("/api/settings/github", json={"token": TOKEN}).raise_for_status()
    with psycopg.connect(database_url, autocommit=True) as conn:  # as stored before Prophet_v2#266
        conn.execute("UPDATE settings SET value = value - 'nodes' WHERE key = 'github_token'")
    [token] = core.http.get("/api/settings/github").json()["tokens"]
    assert token["nodes"] is None
    code = core.http.post("/api/nodes/join-codes", json={"name": "any"}).json()["code"]
    join(core.url, code, path=tmp_path / "node.json")
    assert json.loads((tmp_path / "node.json").read_text())["github_tokens"] == {"": TOKEN}


def test_servers_that_failed_start_again_with_a_new_token():
    server = MCPServer("ping")

    @server.tool()
    def ping() -> str:
        """Answer pong."""
        return "pong"

    sent = []

    async def send(text):
        sent.append(json.loads(text))

    async def scenario():
        async with Node({}) as node:
            await check(node)

    async def check(node):
        node._failed["ping"] = {"server": server}  # as if GitHub refused it without a token
        await node.apply_settings({"type": "settings", "github_tokens": {}}, send)
        assert sent == [] and "ping_ping" not in node.tools

        await node.apply_settings({"type": "settings", "github_tokens": {"": TOKEN}}, send)
        assert node.config["github_tokens"] == {"": TOKEN}
        assert "ping_ping" in node.tools and not node._failed
        assert [t["name"] for t in sent[-1]["tools"]] == ["info", "ping_ping"]

        await node.apply_settings({"type": "settings", "github_tokens": {}}, send)
        assert "github_tokens" not in node.config

    asyncio.run(scenario())
