"""MCP servers the owner adds to a node from the Nodes page (Prophet_v2#272)."""

import asyncio
import base64
import json
import logging

import httpx
import psycopg
import pytest
from fake_ollama import FakeOllama, say
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet import mcp_catalog
from prophet.mcp_catalog import CatalogError, message
from prophet_node.daemon import Node

SECRET = "sk-very-secret-4242"


@pytest.fixture(autouse=True)
def not_a_service(monkeypatch):
    """A node run by a service manager restarts itself by SIGTERM after a change;
    a CI runner that is a systemd service would stop the test run."""
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    monkeypatch.delenv("XPC_SERVICE_NAME", raising=False)


def test_the_catalog_builds_a_pinned_command_and_checks_the_settings():
    args = message("web", "web", {"WEB_SEARXNG_URL": " http://127.0.0.1:8888 "})
    assert args["spec"] == {
        "command": "uvx",
        "args": ["--from", f"git+{mcp_catalog.REPO}@{mcp_catalog.TAG}", "prophet-mcp-web"],
        "catalog": "web",
    }
    assert args["env"] == {"WEB_SEARXNG_URL": "http://127.0.0.1:8888"}
    for server, name, values, have, why in [
        ("nope", "x", {}, None, "unknown_server"),
        ("web", "Web!", {"WEB_SEARXNG_URL": "u"}, None, "bad_name"),
        ("web", "web", {"PATH": "/evil"}, None, "unknown_setting:PATH"),
        ("web", "web", {}, None, "missing:WEB_SEARXNG_URL"),  # a search engine is needed
        ("mail", "mail", {"MAIL_SMTP_HOST": "smtp.x"}, None, "missing:MAIL_USERNAME"),
        ("web", "web", {"WEB_SEARXNG_URL": "a\nb"}, None, "bad_value:WEB_SEARXNG_URL"),
        # Clearing the only search engine the node has.
        ("web", "web", {"BRAVE_API_KEY": ""}, ["BRAVE_API_KEY"], "missing:WEB_SEARXNG_URL"),
    ]:
        with pytest.raises(CatalogError, match=why):
            message(server, name, values, have)
    # A secret the node already has is kept when the owner leaves it empty (None).
    keep = message(
        "telegram",
        "news_bot",
        {"TG_BOT_TOKEN": None, "TG_CHATS": "news=@x"},
        have=["TG_BOT_TOKEN", "TG_CHATS"],
    )
    assert keep["env"] == {"TG_CHATS": "news=@x"} and keep["name"] == "news_bot"
    # Every catalog entry is public data: no values, only what to ask.
    assert {c["id"] for c in mcp_catalog.catalog()} == {"web", "mail", "telegram"}


def test_the_node_adds_changes_and_removes_a_server_keeping_the_others(tmp_path):
    path = tmp_path / "config.json"
    hand = {"command": "python", "args": ["my_server.py"], "env": {"KEY": "mine"}}
    config = {"core": "http://core", "token": "t", "mcp_servers": {"own": hand}}
    path.write_text(json.dumps(config))
    node = Node(config, config_file=path)
    call = node.internal[mcp_catalog.CAPABILITY]
    saved = lambda: json.loads(path.read_text())["mcp_servers"]  # noqa: E731

    add = message("web", "web", {"WEB_SEARXNG_URL": "http://s", "BRAVE_API_KEY": SECRET})
    done = asyncio.run(call(add))
    assert done["saved"] and done["restart"] is False and "restart prophet-node" in done["note"]
    assert saved()["own"] == hand
    assert saved()["web"]["env"] == {"WEB_SEARXNG_URL": "http://s", "BRAVE_API_KEY": SECRET}
    assert saved()["web"]["args"][-1] == "prophet-mcp-web"
    assert oct(path.stat().st_mode)[-3:] == "600"
    # The hello carries names only, never a value.
    state = node.mcp_state()
    assert state["web"] == {
        "catalog": "web",
        "env": ["BRAVE_API_KEY", "WEB_SEARXNG_URL"],
        "error": None,
    }
    assert state["own"]["catalog"] is None
    assert SECRET not in json.dumps(node.hello())

    # Settings: the secret left empty stays, a cleared one goes, a new one is set.
    edit = message(
        "web",
        "web",
        {"BRAVE_API_KEY": None, "WEB_SEARXNG_URL": "", "WEB_LANGUAGE": "ru"},
        have=["BRAVE_API_KEY", "WEB_SEARXNG_URL"],
    )
    asyncio.run(call(edit))
    assert saved()["web"]["env"] == {"BRAVE_API_KEY": SECRET, "WEB_LANGUAGE": "ru"}

    asyncio.run(call({"name": "web", "remove": True}))
    assert saved() == {"own": hand}
    with pytest.raises(RuntimeError, match="no MCP server"):
        asyncio.run(call({"name": "web", "remove": True}))

    # Only a catalog-shaped command: never any program the message names.
    for spec in [
        {"command": "sh", "args": ["-c", "rm -rf ~"]},
        {"command": "uvx", "args": ["--from", "git+https://evil.example/x@1", "x"]},
        {"command": "uvx", "args": ["--from", "/tmp/x", "x"]},
        {"command": "uvx", "args": ["--from", "git+https://github.com/a/b@v1", "x; rm"]},
    ]:
        with pytest.raises(RuntimeError, match="only a catalog server"):
            asyncio.run(call({"name": "x", "spec": spec, "env": {}}))
    with pytest.raises(RuntimeError, match="bad setting name"):
        asyncio.run(call({**add, "env": {"lower": "x"}}))
    assert saved() == {"own": hand}


def test_the_owner_adds_a_server_through_the_core_and_its_secret_stays_on_the_node(
    live,  # noqa: F811
    tmp_path,
    database_url,
    caplog,
):
    fake = FakeOllama(replies=[say("no such tool")])
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    path = tmp_path / "mac.json"
    core.start_node(config, config_file=path)
    node = wait_until(lambda: connected(core))
    assert mcp_catalog.CAPABILITY in node["info"]["capabilities"]
    assert node["info"]["mcp_servers"] == {}
    assert core.http.get("/api/mcp-catalog").json()[0]["id"] == "web"

    caplog.set_level(logging.DEBUG)
    r = core.http.put(
        f"/api/nodes/{node['id']}/mcp/web",
        json={"server": "web", "settings": {"BRAVE_API_KEY": SECRET}},
    )
    assert r.is_success, r.text
    assert SECRET not in r.text and r.json()["saved"] is True
    written = json.loads(path.read_text())["mcp_servers"]["web"]
    assert written["env"] == {"BRAVE_API_KEY": SECRET} and written["catalog"] == "web"

    # Wrong settings are refused before anything reaches the node.
    bad = core.http.put(
        f"/api/nodes/{node['id']}/mcp/mail", json={"server": "mail", "settings": {}}
    )
    assert bad.status_code == 400 and bad.json()["detail"] == "missing:MAIL_SMTP_HOST"
    assert (
        core.http.put(
            "/api/nodes/99999/mcp/web", json={"server": "web", "settings": {}}
        ).status_code
        == 404
    )

    # A model never gets a tool for it: a chat offers no such tool.
    core.http.post("/api/messages", json={"text": "add an MCP server"})
    wait_until(lambda: fake.chats)
    offered = {t["function"]["name"] for t in fake.chats[-1].get("tools") or []}
    assert not any("mcp_set" in name for name in offered)

    # A client key (plugins, other models) cannot reach the endpoint.
    made = core.http.post("/api/clients", json={"name": "voice", "scopes": ["chat"]}).json()
    with httpx.Client(
        base_url=core.url, headers={"Authorization": f"Bearer {made['key']}"}
    ) as client:
        keyed = client.put(
            f"/api/nodes/{node['id']}/mcp/web", json={"server": "web", "settings": {}}
        )
    assert keyed.status_code in (401, 403)

    r = core.http.delete(f"/api/nodes/{node['id']}/mcp/web")
    assert r.is_success, r.text
    assert "web" not in json.loads(path.read_text())["mcp_servers"]

    # The secret is nowhere in the core: not in any table, not in its logs.
    with psycopg.connect(database_url, autocommit=True) as conn:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        ]
        for table in tables:
            hit = conn.execute(
                f"SELECT 1 FROM {table} t WHERE t::text LIKE %s LIMIT 1",  # noqa: S608
                (f"%{SECRET}%",),
            ).fetchone()
            assert hit is None, table
    assert SECRET not in caplog.text


def test_the_node_shows_a_file_an_mcp_tool_would_attach_from_its_shared_folder(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    invoices = tmp_path / "Invoices"
    invoices.mkdir()
    (invoices / "invoice.pdf").write_bytes(b"%PDF the invoice")
    (invoices / ".env").write_text("SECRET=1")
    (tmp_path / "Prophet" / "Files").mkdir(parents=True)
    (tmp_path / "Prophet" / "Files" / "other.pdf").write_bytes(b"other")
    config = {
        "mcp_servers": {
            "alex": {"command": "uvx", "args": [], "env": {"PROPHET_FILES": str(invoices)}},
            "mail": {"command": "uvx", "args": [], "env": {}},
        }
    }
    node = Node(config)
    node.tools["alex_mail_send"] = {"server": "alex"}
    node.tools["mail_mail_send"] = {"server": "mail"}
    call = node.internal["mcp_attachment"]

    def run(**args):
        return asyncio.run(call(args))

    got = run(tool="alex_mail_send", name="invoice.pdf", stat=True)
    assert got["exists"] and got["size"] == 16 and got["folder"] == str(invoices)
    assert run(tool="alex_mail_send", name="nope.pdf", stat=True)["exists"] is False
    piece = run(tool="alex_mail_send", name="invoice.pdf")
    assert base64.b64decode(piece["data"]) == b"%PDF the invoice"
    # The other server's folder is ~/Prophet/Files: each tool looks in its own.
    assert run(tool="mail_mail_send", name="other.pdf", stat=True)["exists"]
    assert run(tool="mail_mail_send", name="invoice.pdf", stat=True)["exists"] is False
    for bad in ("../secret", "a/b.pdf", ".."):
        with pytest.raises(RuntimeError, match="a file name in the shared folder"):
            run(tool="alex_mail_send", name=bad, stat=True)
    with pytest.raises(RuntimeError, match="never gives out"):
        run(tool="alex_mail_send", name=".env")
    with pytest.raises(RuntimeError, match="no MCP server here offers"):
        run(tool="info", name="invoice.pdf", stat=True)
