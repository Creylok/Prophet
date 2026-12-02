"""Data sources: defined in Omniscient, password stored encrypted, queried through a node."""

import base64
import json
import stat

import httpx
import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet.vault import Vault, VaultError
from prophet_node import daemon

SOURCE = {
    "name": "cdr",
    "kind": "clickhouse",
    "description": "CDR of the switch",
    "url": "http://ch.test:8123",
    "username": "prophet_ro",
    "password": "s3cret-pass",
}


def test_the_vault_encrypts_with_a_key_file_of_its_own(tmp_path):
    key = tmp_path / "conf" / "secret.key"
    vault = Vault(key)
    token = vault.encrypt("s3cret-pass")
    assert b"s3cret" not in token and vault.decrypt(token) == "s3cret-pass"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    assert Vault(key).decrypt(token) == "s3cret-pass"  # the same key after a restart
    with pytest.raises(VaultError, match="enter it again"):
        Vault(tmp_path / "other.key").decrypt(token)


def test_a_password_goes_in_and_never_comes_back(make_client, database_url, vault_key):
    import psycopg

    client = make_client(FakeOllama())
    source_id = client.post("/api/sources", json=SOURCE).json()["id"]
    assert client.post("/api/sources", json=SOURCE).status_code == 409
    [listed] = client.get("/api/sources").json()
    assert listed["has_password"] is True and listed["tool"] == "query_cdr"
    assert (
        "s3cret" not in json.dumps(listed) and "secret" not in listed and "password" not in listed
    )
    assert "s3cret" not in client.get("/api/live").text
    with psycopg.connect(database_url) as conn:
        stored = conn.execute("SELECT secret FROM sources").fetchone()[0]
    assert b"s3cret" not in bytes(stored)
    assert Vault(vault_key).decrypt(stored) == "s3cret-pass"

    # A change without a password keeps the stored one; a new one replaces it.
    assert client.put(f"/api/sources/{source_id}", json={"description": "CDR"}).is_success
    with psycopg.connect(database_url) as conn:
        assert bytes(conn.execute("SELECT secret FROM sources").fetchone()[0]) == bytes(stored)
    client.put(f"/api/sources/{source_id}", json={"password": "new-pass", "enabled": False})
    with psycopg.connect(database_url) as conn:
        row = conn.execute("SELECT secret, enabled, description FROM sources").fetchone()
    assert Vault(vault_key).decrypt(row[0]) == "new-pass" and row[1:] == (False, "CDR")

    bad = {**SOURCE, "name": "x", "url": "file:///etc/passwd"}
    assert client.post("/api/sources", json=bad).status_code == 422
    assert (
        client.post("/api/sources", json={**SOURCE, "name": "y", "node_id": 99}).status_code == 422
    )
    assert client.put("/api/sources/999", json={"enabled": True}).status_code == 404
    assert client.post(f"/api/sources/{source_id}/test").json() == {
        "ok": False,
        "error": "source cdr has no node to run its queries",
    }
    assert client.delete(f"/api/sources/{source_id}").json() == {"ok": True}
    assert client.delete(f"/api/sources/{source_id}").status_code == 404


class FakeClickHouse:
    """Answers like ClickHouse over HTTP and remembers who asked."""

    def __init__(self, readonly=2):
        self.readonly = readonly
        self.seen = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        sql = request.content.decode()
        password = base64.b64decode(request.headers["Authorization"].split()[1]).decode()
        self.seen.append((password.split(":", 1)[1], sql))
        if "FROM system.settings WHERE name = 'readonly'" in sql:
            return httpx.Response(200, json={"meta": [], "data": [[str(self.readonly)]]})
        return httpx.Response(
            200,
            json={"meta": [{"name": "calls", "type": "UInt64"}], "data": [[2]], "statistics": {}},
        )


def use_fake_clickhouse(monkeypatch, fake):
    init = daemon.Node.__init__

    def patched(self, config, clickhouse_transport=None, **kwargs):
        init(self, config, httpx.MockTransport(fake.handler), **kwargs)

    monkeypatch.setattr(daemon.Node, "__init__", patched)


def test_the_model_queries_a_source_through_its_node(live, tmp_path, monkeypatch, database_url):  # noqa: F811
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    ch = FakeClickHouse()
    use_fake_clickhouse(monkeypatch, ch)
    sql = "SELECT count() AS calls FROM cdr.calls"
    fake = FakeOllama(replies=[call("query_cdr", sql=sql), say("2 calls (query #1).")])
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    assert "source_query" not in {t["name"] for t in node["tools"]}  # never offered as a tool
    source_id = core.http.post("/api/sources", json={**SOURCE, "node_id": node["id"]}).json()["id"]
    assert core.http.post(f"/api/sources/{source_id}/test").json() == {"ok": True, "error": None}

    run_id = core.http.post("/api/messages", json={"text": "How many calls?"}).json()["run_id"]
    run = wait_until(
        lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
    )
    offered = {t["function"]["name"]: t["function"] for t in fake.chats[0]["tools"]}
    assert "CDR of the switch" in offered["query_cdr"]["description"]
    assert set(offered["query_cdr"]["parameters"]["properties"]) == {"sql"}
    span = next(s for s in run["spans"] if s["kind"] == "tool")
    assert span["error"] is None and span["node"] == "mac"
    assert "s3cret" not in json.dumps(run)  # the trace never holds the password
    [q] = core.http.get("/api/queries", params={"run_id": run_id}).json()
    full = core.http.get(f"/api/queries/{q['id']}").json()
    assert full["sql"] == sql and full["rows"] == [[2]] and full["source"] == "cdr"
    assert ch.seen[-1] == ("s3cret-pass", sql)  # the node got the password from the core

    assert core.http.post(f"/api/queries/{q['id']}/recheck").json()["matched"] is True

    # A shown lesson from the source's own errors goes with its tool (source_lessons.py).
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO source_lessons (source_id, key, rule, status, active_since)"
            " VALUES (%s, '46:toDay', 'Use `toDayOfMonth`, not `toDay`.', 'active', now()),"
            " (%s, '47:x', 'A watched lesson is never shown.', 'watching', NULL)",
            (source_id, source_id),
        )

    # Linked to one project, the source is a tool there, never in another project.
    acme = core.http.post("/api/projects", json={"name": "acme"}).json()["project_id"]
    northwind = core.http.post("/api/projects", json={"name": "Northwind"}).json()["project_id"]
    link = {"source_ids": [source_id]}
    assert core.http.put(f"/api/projects/{acme}/sources", json=link).json() == {"ok": True}
    for project, seen in ((northwind, False), (acme, True)):
        fake.replies.append(say("ok"))
        asked = {"text": "Calls?", "project_id": project}
        run_id = core.http.post("/api/messages", json=asked).json()["run_id"]
        wait_until(lambda r=run_id: core.http.get(f"/api/runs/{r}").json()["status"] == "done")
        offered = {t["function"]["name"]: t["function"] for t in fake.chats[-1]["tools"]}
        assert ("query_cdr" in offered) is seen
        if seen:
            described = offered["query_cdr"]["description"]
            assert "Lessons from this database's own errors" in described
            assert "- Use `toDayOfMonth`, not `toDay`." in described
            assert "never shown" not in described
    core.http.put(f"/api/sources/{source_id}", json={"enabled": False})
    off = core.http.post(f"/api/queries/{q['id']}/recheck").json()
    assert off["error"] == "source cdr is disabled or removed"


def test_a_source_whose_user_can_write_is_refused(live, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    use_fake_clickhouse(monkeypatch, FakeClickHouse(readonly=0))
    core = live(FakeOllama())
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    source_id = core.http.post("/api/sources", json={**SOURCE, "node_id": node["id"]}).json()["id"]
    result = core.http.post(f"/api/sources/{source_id}/test").json()
    assert result["ok"] is False and "readonly = 2" in result["error"]


def test_a_project_lists_the_sources_it_may_query(make_client):
    from prophet.sources import usable

    client = make_client(FakeOllama())
    source_id = client.post("/api/sources", json=SOURCE).json()["id"]
    project = client.post("/api/projects", json={"name": "acme"}).json()["project_id"]
    assert client.get(f"/api/projects/{project}").json()["sources"] == []
    url = f"/api/projects/{project}/sources"
    assert client.put(url, json={"source_ids": [source_id + 1]}).status_code == 422
    assert client.put(url, json={"source_ids": [source_id, source_id]}).is_success
    assert client.get(f"/api/projects/{project}").json()["sources"] == [source_id]
    [listed] = client.get("/api/sources").json()
    assert listed["projects"] == [project]
    assert client.put("/api/projects/999/sources", json={"source_ids": []}).status_code == 404
    # Linked to a project: there and in the main chat only. Linked to none: everywhere.
    assert usable(listed, project) and usable(listed, None) and not usable(listed, project + 1)
    assert usable({**listed, "projects": []}, project + 1)
    assert client.put(url, json={"source_ids": []}).is_success
    assert client.get("/api/sources").json()[0]["projects"] == []


def test_the_core_waits_longer_than_the_source_lets_a_query_run():
    from prophet.nodes import CALL_TIMEOUT
    from prophet.sources import wait_for

    # The node allows max_execution_time + 30 s; the core waits a minute more,
    # so a slow query ends with the database's error, not "node did not answer".
    assert wait_for({"max_execution_time": 600}) == 660
    assert wait_for({"max_execution_time": 120}) == CALL_TIMEOUT == 600
    assert wait_for({}) == wait_for({"max_execution_time": True}) == CALL_TIMEOUT


def test_a_source_s_limits_can_be_changed(make_client):
    client = make_client(FakeOllama(), model=None, nodes=())
    source_id = client.post("/api/sources", json=SOURCE).json()["id"]
    limits = {"max_execution_time": 600, "max_result_rows": 20000, "max_result_bytes": 80_000_000}
    body = {"description": "CDR, longer queries", "settings": limits}
    assert client.put(f"/api/sources/{source_id}", json=body).json() == {"ok": True}
    [s] = client.get("/api/sources").json()
    assert s["settings"] == limits and s["description"] == "CDR, longer queries"
    assert s["url"] == SOURCE["url"] and s["has_password"]  # untouched
    too_long = {"settings": {**limits, "max_execution_time": 4000}}
    assert client.put(f"/api/sources/{source_id}", json=too_long).status_code == 422
