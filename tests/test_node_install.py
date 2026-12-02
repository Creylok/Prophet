"""Installing prophet-node from the core: the script, the wheel, outdated nodes."""

import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from base64 import urlsafe_b64encode
from importlib import metadata

import psycopg
from fake_ollama import FakeOllama

import prophet_node

VERSION = metadata.version("prophet-node")


def test_the_install_script_points_at_this_core_and_its_node_package(make_client, tmp_path):
    client = make_client(FakeOllama())
    client.cookies.clear()  # a new machine has no session
    response = client.get("/node/install")
    assert response.status_code == 200
    text = response.text
    build = prophet_node.build_id()
    assert f"http://testserver/node/prophet_node-{VERSION}+{build}-py3-none-any.whl" in text
    assert 'prophet-node join "$CORE" "$1"' in text
    assert "prophet-node service install" in text and "service restart" in text
    assert "uv tool update-shell" in text
    script = tmp_path / "install.sh"
    script.write_text(text)
    subprocess.run(["sh", "-n", str(script)], check=True)  # it parses


def test_the_wheel_holds_the_node_code_and_installs(make_client, tmp_path):
    client = make_client(FakeOllama())
    client.cookies.clear()
    name = f"prophet_node-{VERSION}+{prophet_node.build_id()}-py3-none-any.whl"
    assert client.get("/node/prophet_node-0.0.1-py3-none-any.whl").status_code == 404
    response = client.get(f"/node/{name}")
    assert response.status_code == 200
    assert client.get(f"/node/{name}").content == response.content  # the same bytes

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        names = zf.namelist()
        info = f"prophet_node-{VERSION}+{prophet_node.build_id()}.dist-info"
        for path in prophet_node.HERE.glob("*.py"):
            assert zf.read(f"prophet_node/{path.name}") == path.read_bytes()
        assert not any(n.startswith("prophet/") for n in names)  # no core code
        meta = zf.read(f"{info}/METADATA").decode()
        assert "Requires-Dist: mcp" in meta and "Requires-Dist: httpx" in meta
        assert "prophet_node.daemon:main" in zf.read(f"{info}/entry_points.txt").decode()
        for line in zf.read(f"{info}/RECORD").decode().splitlines():
            path, digest, size = line.split(",")
            if path.endswith("RECORD"):
                continue
            data = zf.read(path)
            raw = urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            assert (digest, int(size)) == (f"sha256={raw}", len(data))

    wheel = tmp_path / name
    wheel.write_bytes(response.content)
    target = tmp_path / "site"
    subprocess.run(
        [shutil.which("uv"), "pip", "install", "--no-deps", "--target", str(target), str(wheel)],
        check=True,
        capture_output=True,
    )
    assert (target / "prophet_node" / "daemon.py").exists()


def test_a_node_running_older_code_is_marked(make_client, database_url):
    client = make_client(FakeOllama())
    with psycopg.connect(database_url, autocommit=True) as conn:
        for name, build in (("fresh", prophet_node.build_id()), ("old", "0123456789ab")):
            conn.execute(
                "INSERT INTO nodes (name, token_hash, info) VALUES (%s, %s, %s)",
                (name, name, json.dumps({"build": build})),
            )
        conn.execute("INSERT INTO nodes (name, token_hash) VALUES ('never', 'never')")
    nodes = {n["name"]: n["outdated"] for n in client.get("/api/nodes").json()}
    assert nodes == {"fresh": False, "old": True, "never": True}


def test_live_marks_a_node_running_older_code(make_client, database_url):
    client = make_client(FakeOllama())
    with psycopg.connect(database_url, autocommit=True) as conn:
        for name, build in (("fresh", prophet_node.build_id()), ("old", "0123456789ab")):
            conn.execute(
                "INSERT INTO nodes (name, token_hash, info) VALUES (%s, %s, %s)",
                (name, name, json.dumps({"build": build})),
            )
    nodes = {n["name"]: n["outdated"] for n in client.get("/api/live").json()["nodes"]}
    assert nodes == {"fresh": False, "old": True}
