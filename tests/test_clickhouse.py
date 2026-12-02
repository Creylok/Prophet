"""The node's ClickHouse tool, against a real ClickHouse.

`PROPHET_TEST_CLICKHOUSE_URL` is an admin URL (CI: a clickhouse-server
service). Each test creates its own database, profile and read-only user
with the same SQL the README gives the owner, and drops them after.
"""

import asyncio
import gzip
import json
import os
import tempfile
import uuid
from pathlib import Path

import httpx
import pytest
from fake_ollama import FakeOllama, call, say
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet import goals_check as gc
from prophet_node.clickhouse import (
    DESCRIPTION,
    MAX_BATCH,
    ClickHouse,
    QueryError,
    check_sql,
    digest,
    split_sql,
)
from prophet_node.daemon import Node

ADMIN = os.environ.get("PROPHET_TEST_CLICKHOUSE_URL")
needs_clickhouse = pytest.mark.skipif(ADMIN is None, reason="needs PROPHET_TEST_CLICKHOUSE_URL")


# ---- the SELECT-only check (a second line of defence) --------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "  select ani, count() from telephony.v_cdr_enriched group by ani;  ",
        "WITH x AS (SELECT 1 AS a) SELECT a FROM x",
        "SELECT 'a;b', \"c;d\" -- trailing; comment",
        "SELECT formatDateTime(now(), '%F')",
        "DESCRIBE TABLE telephony.v_cdr_enriched",
        "SHOW TABLES FROM telephony",
    ],
)
def test_check_sql_accepts_one_select(sql):
    assert check_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "INSERT INTO t VALUES (1)",
        "DROP TABLE t",
        "SELECT 1; DROP TABLE t",
        "/* SELECT */ ALTER TABLE t DELETE WHERE 1",
        "SELECT 1 FORMAT CSV",
        "SELECT 1 SETTINGS readonly = 0",
        "SELECT 1 INTO OUTFILE '/tmp/x'",
        "OPTIMIZE TABLE t",
    ],
)
def test_check_sql_refuses_anything_else(sql):
    with pytest.raises(QueryError):
        check_sql(sql)


def test_several_statements_get_an_error_that_says_what_to_do():
    with pytest.raises(QueryError, match="send each query as its own call"):
        check_sql("SELECT 1; SELECT 2")


# ---- limits, without a server ---------------------------------------------------

CONFIG = {"url": "http://ch.test:8123", "user": "ro", "max_execution_time": 0}
ANSWER = {"meta": [{"name": "n", "type": "UInt64"}], "data": [[1]], "statistics": {}}


def test_split_sql_ignores_semicolons_in_strings_and_comments():
    assert split_sql("SELECT 1; SELECT 2;") == ["SELECT 1", "SELECT 2"]
    assert split_sql("SELECT ';' -- a;b\n; SELECT 'it\\'s;' /* x;y */") == [
        "SELECT ';' -- a;b",
        "SELECT 'it\\'s;' /* x;y */",
    ]
    assert split_sql("SELECT 1") == ["SELECT 1"]
    assert split_sql(";; -- only a comment") == []


def test_the_description_names_the_batch_limit():
    assert f"at most {MAX_BATCH})" in DESCRIPTION


def test_every_query_carries_the_limits(tmp_path):
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        return httpx.Response(200, json=ANSWER)

    async def go():
        ch = ClickHouse(CONFIG, tmp_path, httpx.MockTransport(handler))
        try:
            return await ch.query({"sql": "SELECT 1 AS n"})
        finally:
            await ch.close()

    assert asyncio.run(go())["rows"] == [[1]]
    params = seen[0]
    assert params["max_result_bytes"] == "50000000" and params["max_result_rows"] == "10000"
    assert params["result_overflow_mode"] == "throw"
    assert params["timeout_overflow_mode"] == "throw"


def test_a_result_that_keeps_streaming_ends_at_the_deadline(tmp_path, monkeypatch):
    from prophet_node import clickhouse

    monkeypatch.setattr(clickhouse, "GRACE", 0.3)

    async def endless():
        while True:  # each chunk arrives in time, so httpx's read timeout never fires
            yield b"x" * 10
            await asyncio.sleep(0.01)

    def handler(request):
        return httpx.Response(200, content=endless())

    async def go():
        ch = ClickHouse(CONFIG, tmp_path, httpx.MockTransport(handler))
        try:
            await ch.query({"sql": "SELECT groupArray(ani) FROM t"})
        finally:
            await ch.close()

    with pytest.raises(QueryError, match="did not answer within"):
        asyncio.run(go())


def test_a_huge_result_is_an_error_not_a_hang(tmp_path, monkeypatch):
    from prophet_node import clickhouse

    monkeypatch.setattr(clickhouse, "MAX_RESPONSE", 1000)

    def handler(request):
        return httpx.Response(200, content=b"x" * 5000)

    async def go():
        ch = ClickHouse(CONFIG, tmp_path, httpx.MockTransport(handler))
        try:
            await ch.query({"sql": "SELECT groupArray(ani) FROM t"})
        finally:
            await ch.close()

    with pytest.raises(QueryError, match="groupArray"):
        asyncio.run(go())


# ---- a real server -------------------------------------------------------------


def admin(sql: str) -> str:
    response = httpx.post(ADMIN, content=sql.encode(), timeout=30)
    assert response.status_code == 200, response.text
    return response.text


@pytest.fixture
def clickhouse():
    tag = uuid.uuid4().hex[:8]
    db, other, user = f"prophet_test_{tag}", f"prophet_secret_{tag}", f"prophet_ro_{tag}"
    url = str(httpx.URL(ADMIN).copy_with(username=None, password=None))
    admin(f"CREATE DATABASE {db}")
    admin(f"CREATE DATABASE {other}")
    admin(f"CREATE TABLE {db}.calls (ani String, ok UInt8) ENGINE = MergeTree ORDER BY ani")
    admin(f"INSERT INTO {db}.calls VALUES ('acme', 1), ('acme', 0), ('b1', 1)")
    admin(f"CREATE TABLE {other}.t (x Int32) ENGINE = Memory")
    # The same statements as in the README.
    admin(
        f"CREATE SETTINGS PROFILE {user} SETTINGS readonly = 2 CONST,"
        " max_execution_time = 120 MAX 600, max_result_rows = 10000 MAX 100000"
    )
    admin(f"CREATE USER {user} IDENTIFIED BY 'ro-pass' SETTINGS PROFILE {user}")
    admin(f"GRANT SELECT ON {db}.* TO {user}")
    admin(f"CREATE USER {user}_rw IDENTIFIED BY 'rw-pass'")
    yield {
        "db": db,
        "other": other,
        "config": {"url": url, "user": user, "password": "ro-pass", "max_result_rows": 5},
        "rw": {"url": url, "user": f"{user}_rw", "password": "rw-pass"},
    }
    for stmt in (
        f"DROP USER IF EXISTS {user}, {user}_rw",
        f"DROP SETTINGS PROFILE IF EXISTS {user}",
        f"DROP DATABASE IF EXISTS {db}",
        f"DROP DATABASE IF EXISTS {other}",
    ):
        admin(stmt)


def run(coro):
    return asyncio.run(coro)


async def describe(clickhouse):
    ch = ClickHouse(clickhouse["config"], Path(tempfile.mkdtemp()))
    try:
        return await ch.query({"sql": f"DESCRIBE TABLE {clickhouse['db']}.calls"})
    finally:
        await ch.close()


@needs_clickhouse
def test_a_select_returns_rows_and_evidence(clickhouse, tmp_path):
    async def go():
        ch = ClickHouse(clickhouse["config"], tmp_path)
        try:
            await ch.check_readonly()
            return await ch.query(
                {
                    "sql": f"SELECT ani, count() AS n FROM {clickhouse['db']}.calls GROUP BY ani"
                    " ORDER BY ani"
                }
            )
        finally:
            await ch.close()

    r = run(go())
    assert r["kind"] == "sql_result" and r["row_count"] == 2
    assert r["columns"] == [{"name": "ani", "type": "String"}, {"name": "n", "type": "UInt64"}]
    assert r["rows"] == [["acme", 2], ["b1", 1]]
    assert r["sha256"] == digest(r["columns"], r["rows"])
    schema = run(describe(clickhouse))
    assert ["ani", "String"] == schema["rows"][0][:2]
    kept = json.loads(gzip.decompress((tmp_path / f"{r['sha256']}.json.gz").read_bytes()))
    assert kept["rows"] == r["rows"]
    assert oct((tmp_path / f"{r['sha256']}.json.gz").stat().st_mode)[-3:] == "600"


@needs_clickhouse
def test_a_goal_check_sums_a_template_on_clickhouse(clickhouse, tmp_path):
    template = (
        "-- a template: a comment, a WITH, its own ORDER BY\n"
        f"WITH c AS (SELECT ani, ok FROM {clickhouse['db']}.calls)\n"
        "SELECT toDate('2026-11-02') AS day, ani AS what, sum(ok) AS ok, count() AS legs\n"
        "FROM c GROUP BY ani ORDER BY ani;"
    )
    c = {"day": "day", "where": {}, "a": {"what": ["acme"]}, "b": {"what": ["b1"]}}
    sql = gc.summed("clickhouse", template, {**c, "count": "ok", "total": "legs"})

    async def go():
        ch = ClickHouse(clickhouse["config"], tmp_path)
        try:
            return await ch.query({"sql": sql})
        finally:
            await ch.close()

    r = run(go())
    assert [x["name"] for x in r["columns"]] == ["day", "what", "ok", "legs"]
    assert sorted(r["rows"]) == [["2026-11-02", "acme", 1, 2], ["2026-11-02", "b1", 1, 1]]


@needs_clickhouse
def test_the_server_refuses_writes_even_past_the_node_check(clickhouse, tmp_path):
    """The real guard is the user's profile, not check_sql."""

    async def go():
        ch = ClickHouse(clickhouse["config"], tmp_path)
        out = []
        try:
            for sql in (
                f"INSERT INTO {clickhouse['db']}.calls VALUES ('x', 1)",
                f"DROP TABLE {clickhouse['db']}.calls",
                f"SELECT * FROM {clickhouse['other']}.t",
            ):
                with pytest.raises(QueryError) as caught:
                    await ch._post(sql, ch.settings)  # skips check_sql on purpose
                out.append(str(caught.value))
            with pytest.raises(QueryError, match="readonly"):
                await ch._post("SELECT 1", {"readonly": "0"})
        finally:
            await ch.close()
        return out

    errors = run(go())
    assert all("ClickHouse" in e for e in errors)
    count = admin(f"SELECT count() FROM {clickhouse['db']}.calls")
    assert count.strip() == "3"


@needs_clickhouse
def test_too_many_rows_is_an_error_not_a_cut(clickhouse, tmp_path):
    async def go():
        ch = ClickHouse(clickhouse["config"], tmp_path)
        try:
            await ch.query(
                {"sql": f"SELECT * FROM {clickhouse['db']}.calls, {clickhouse['db']}.calls AS b"}
            )
        finally:
            await ch.close()

    with pytest.raises(QueryError, match="(?i)limit|rows"):
        run(go())


def test_an_old_clickhouse_section_in_the_node_config_gives_no_tool(tmp_path, monkeypatch):
    """Databases are Sources in the core now; the node's own section is ignored."""
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))

    async def tools():
        spec = {"url": "http://127.0.0.1:1", "user": "u", "password": "p"}
        async with Node({"clickhouse": spec}) as node:
            return set(node.tools)

    assert run(tools()) == {"info"}


@needs_clickhouse
def test_a_source_runs_on_a_real_clickhouse(live, clickhouse, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    sql = f"SELECT count() AS calls FROM {clickhouse['db']}.calls WHERE ani = 'acme'"
    fake = FakeOllama(replies=[call("query_cdr", sql=sql), say("2 calls (query #1).")])
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)  # no ClickHouse in the node's own config
    node = wait_until(lambda: connected(core))
    c = clickhouse["config"]
    source = {"name": "cdr", "kind": "clickhouse", "node_id": node["id"], "url": c["url"]}
    source_id = core.http.post(
        "/api/sources", json={**source, "username": c["user"], "password": c["password"]}
    ).json()["id"]
    assert core.http.post(f"/api/sources/{source_id}/test").json()["ok"] is True

    run_id = core.http.post("/api/messages", json={"text": "Calls in acme?"}).json()["run_id"]
    wait_until(lambda: core.http.get(f"/api/runs/{run_id}").json()["status"] == "done")
    [q] = core.http.get("/api/queries", params={"run_id": run_id}).json()
    full = core.http.get(f"/api/queries/{q['id']}").json()
    assert full["sql"] == sql and full["rows"] == [[2]] and full["node"] == "mac"

    assert core.http.post(f"/api/queries/{q['id']}/recheck").json()["matched"] is True
    admin(f"INSERT INTO {clickhouse['db']}.calls VALUES ('acme', 1)")
    changed = core.http.post(f"/api/queries/{q['id']}/recheck").json()
    assert changed["matched"] is False and changed["error"] is None

    rw = clickhouse["rw"]
    other = {**source, "name": "rw", "username": rw["user"], "password": rw["password"]}
    rw_id = core.http.post("/api/sources", json=other).json()["id"]
    refused = core.http.post(f"/api/sources/{rw_id}/test").json()
    assert refused["ok"] is False and "readonly = 2" in refused["error"]
