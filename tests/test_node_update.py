"""The owner's Update button: a node installs the core's node package and restarts."""

import asyncio
import json
import os

import psycopg
import pytest
from fake_ollama import FakeOllama
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet.node_install import wheel_name
from prophet_node import update


@pytest.fixture
def fake_uv(tmp_path, monkeypatch):
    """A uv that only writes down how it was called."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "uv-calls"
    uv = bin_dir / "uv"
    uv.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> {calls}\necho "Installed 1 executable"\n')
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    # Not a service here: a restart would stop the test run itself.
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    monkeypatch.delenv("XPC_SERVICE_NAME", raising=False)
    return calls


def test_only_the_cores_own_node_package_is_installed(fake_uv):
    wheel = "prophet_node-0.1.0+abc123-py3-none-any.whl"
    cmd = update.command("http://core:8770/", wheel)
    assert cmd[1:] == [
        "tool",
        "install",
        "--force",
        "--python",
        "3.12",
        f"prophet-node @ http://core:8770/node/{wheel}",
    ]
    for bad in [
        "",
        "evil.whl",
        "../x.whl",
        "http://evil/prophet_node-1-py3-none-any.whl",
        "prophet_node-1-py3-none-any.whl; rm -rf ~",
        "prophet_node-1/../../x-py3-none-any.whl",
    ]:
        with pytest.raises(update.UpdateError, match="not a node package"):
            update.command("http://core:8770", bad)


def test_a_service_restarts_itself_and_a_hand_run_node_says_so(fake_uv, monkeypatch):
    wheel = "prophet_node-0.1.0+abc123-py3-none-any.whl"
    done = asyncio.run(update.install("http://core:8770", wheel))
    assert done["restart"] is False and "restart prophet-node" in done["note"]
    monkeypatch.setenv("INVOCATION_ID", "x")  # systemd
    assert update.as_service()
    monkeypatch.delenv("INVOCATION_ID")
    monkeypatch.setenv("XPC_SERVICE_NAME", "com.prophet.node")  # launchd
    assert update.as_service()
    monkeypatch.setenv("XPC_SERVICE_NAME", "com.apple.Terminal")
    assert not update.as_service()


def test_a_failed_install_says_why(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text("#!/bin/sh\necho 'no network' >&2\nexit 2\n")
    (bin_dir / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(update.UpdateError, match="(?s)exit 2.*no network"):
        asyncio.run(update.install("http://core", "prophet_node-1-py3-none-any.whl"))


def test_the_update_button_installs_the_cores_package_on_the_node(
    live,  # noqa: F811
    tmp_path,
    fake_uv,
    database_url,
):
    core = live(FakeOllama())
    config, _ = enroll(core, tmp_path)

    core.start_node(config)
    node = wait_until(lambda: connected(core))
    assert node["updatable"] is True
    r = core.http.post(f"/api/nodes/{node['id']}/update", timeout=30)
    assert r.is_success, r.text
    assert r.json()["installed"] == wheel_name() and r.json()["restart"] is False
    args = fake_uv.read_text().splitlines()
    assert args[:3] == ["tool", "install", "--force"]
    assert args[-1] == f"prophet-node @ {core.url}/node/{wheel_name()}"
    # The URL works: it is the package this core serves.
    assert core.http.get(f"/node/{wheel_name()}").is_success

    # A node that is offline, or too old to update itself, is updated on the machine.
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO nodes (name, token_hash, info) VALUES ('older', 'x', %s)",
            (json.dumps({"build": "0123", "capabilities": ["files_list"]}),),
        )
    older = next(n for n in core.http.get("/api/nodes").json() if n["name"] == "older")
    assert older["updatable"] is False and older["outdated"] is True
    r = core.http.post(f"/api/nodes/{older['id']}/update")
    assert r.status_code == 409 and r.json()["detail"] == "node_offline"
    assert core.http.post("/api/nodes/99999/update").status_code == 404


def test_update_by_nodes_in_the_menu_updates_every_older_node_online(
    live,  # noqa: F811
    tmp_path,
    fake_uv,
    database_url,
):
    core = live(FakeOllama())
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    # Up to date: no Update by Nodes, and Update all has nothing to do.
    assert core.http.get("/api/unread").json()["nodes_outdated"] == []
    assert core.http.post("/api/nodes/update-all").json() == {"nodes": []}

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "UPDATE nodes SET info = jsonb_set(info, '{build}', '\"0123\"') WHERE id = %s",
            (node["id"],),
        )
        # Offline and too old to update itself: not counted, not asked.
        conn.execute(
            "INSERT INTO nodes (name, token_hash, info) VALUES ('older', 'x', %s)",
            (json.dumps({"build": "0123", "capabilities": ["files_list"]}),),
        )
    assert core.http.get("/api/unread").json()["nodes_outdated"] == [node["name"]]
    r = core.http.post("/api/nodes/update-all", timeout=30)
    assert r.is_success, r.text
    [done] = r.json()["nodes"]
    assert done["node"] == node["name"] and done["installed"] == wheel_name()
    assert fake_uv.read_text().splitlines()[-1] == f"prophet-node @ {core.url}/node/{wheel_name()}"
