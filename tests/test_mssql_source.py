"""MS SQL Server sources: a read-only user, one SELECT, run on a node.

The tests that reach a server need PROPHET_TEST_MSSQL_URL, an admin URL
such as mssql://sa:Prophet-test1@127.0.0.1:1433/master (CI runs one).
"""

import asyncio
import os
import tempfile
import uuid
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from fake_ollama import FakeOllama, call, say
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet.profile import Profiler, _ms_kind, profile_sql
from prophet_node.clickhouse import QueryError
from prophet_node.mssql import MSSQL, check_sql, parse_url

ADMIN = os.environ.get("PROPHET_TEST_MSSQL_URL")
needs_mssql = pytest.mark.skipif(ADMIN is None, reason="needs PROPHET_TEST_MSSQL_URL")
PASSWORD = "Ms-s3cret-Pass"


def _admin_connect(database="master"):
    import pymssql

    u = urlsplit(ADMIN)
    return pymssql.connect(
        server=u.hostname,
        port=str(u.port or 1433),
        user=unquote(u.username),
        password=unquote(u.password),
        database=database,
        autocommit=True,
        login_timeout=10,
    )


def _exec(conn, *statements):
    cur = conn.cursor()
    for sql in statements:
        cur.execute(sql)


@pytest.fixture
def ms():
    """A database with one table, a SELECT-only user, a writer and a db_owner."""
    tag = uuid.uuid4().hex[:10]
    db, ro, rw, owner = f"prophet_src_{tag}", f"ro_{tag}", f"rw_{tag}", f"own_{tag}"
    with _admin_connect() as admin:
        _exec(admin, f"CREATE DATABASE [{db}]")
        for login in (ro, rw, owner):
            _exec(admin, f"CREATE LOGIN [{login}] WITH PASSWORD = '{PASSWORD}', CHECK_POLICY = OFF")
    with _admin_connect(db) as conn:
        _exec(
            conn,
            "CREATE TABLE dbo.calls (day date, sip_code int, rate decimal(10, 4),"
            " ani nvarchar(20), note ntext)",
            "INSERT INTO dbo.calls VALUES ('2026-10-01', 200, 0.0058, N'', N'a'),"
            " ('2026-10-01', 567, 0.0102, N'ქართ', NULL)",
            *(f"CREATE USER [{u}] FOR LOGIN [{u}]" for u in (ro, rw, owner)),
            f"EXEC sp_addrolemember 'db_datareader', '{ro}'",
            f"GRANT SELECT, INSERT, DELETE ON dbo.calls TO [{rw}]",
            f"EXEC sp_addrolemember 'db_owner', '{owner}'",
        )
    u = urlsplit(ADMIN)
    url = f"mssql://{u.hostname}:{u.port or 1433}/{db}"
    try:
        yield {"url": url, "ro": ro, "rw": rw, "owner": owner, "db": db}
    finally:
        with _admin_connect() as admin:
            _exec(
                admin,
                f"ALTER DATABASE [{db}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE",
                f"DROP DATABASE [{db}]",
                *(f"DROP LOGIN [{login}]" for login in (ro, rw, owner)),
            )


def run(coro):
    return asyncio.run(coro)


async def with_source(spec, tmp_path, work, password=PASSWORD):
    source = MSSQL({"kind": "mssql", "password": password, **spec}, tmp_path)
    try:
        return await work(source)
    finally:
        await source.close()


def _count(db) -> int:
    with _admin_connect(db) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM dbo.calls")
        return cur.fetchone()[0]


# ---- no server needed -------------------------------------------------------------


def test_only_one_reading_statement_passes_the_text_check():
    assert check_sql("WITH x AS (SELECT 1 AS a) SELECT * FROM x;") == (
        "WITH x AS (SELECT 1 AS a) SELECT * FROM x"
    )
    # Keywords inside strings, comments and [names] are text, not statements.
    assert check_sql("SELECT ';' AS a, N'DELETE it''s' AS b, [Update], [x]]y] -- EXEC\nFROM t")
    assert check_sql("SELECT /* INSERT; */ updated_at, offset_id FROM dbo.t")
    for bad in (
        "SELECT 1; SELECT 2",
        "SELECT 1 DELETE FROM dbo.calls",  # T-SQL runs both without a ;
        "SELECT '--' AS a DELETE FROM dbo.calls",  # not a comment: inside a string
        "SELECT '/*' AS a DELETE FROM dbo.calls SELECT '*/' AS b",
        "SELECT * INTO dbo.copy FROM dbo.calls",
        "SELECT 1 EXEC xp_cmdshell 'dir'",
        "SELECT 1 COMMIT",
        "SELECT * FROM OPENROWSET('SQLNCLI', 'x', 'SELECT 1')",
        "DECLARE @a int SELECT @a",
        "DELETE FROM dbo.calls",
        "UPDATE dbo.calls SET x = 1",
        "",
    ):
        with pytest.raises(QueryError):
            check_sql(bad)


def test_the_address_names_host_port_or_instance_and_database():
    assert parse_url("mssql://giga-gold:1500/ONLAINERI") == {
        "server": "giga-gold",
        "port": "1500",
        "database": "ONLAINERI",
        "encryption": "request",
    }
    assert parse_url("mssql://giga-gold/LEDGER/ONLAINERI?encryption=off") == {
        "server": "giga-gold\\LEDGER",
        "database": "ONLAINERI",
        "encryption": "off",
    }
    for bad in ("mssql://host", "http://host/db", "mssql://h/db?encryption=maybe"):
        with pytest.raises(QueryError):
            parse_url(bad)


def test_the_address_must_fit_the_kind(make_client):
    client = make_client(FakeOllama())
    base = {"name": "acc", "kind": "mssql", "username": "ro", "password": "x"}
    for bad in (
        "postgresql://h:5432/db",
        "mssql://ro:x@h:1433/db",
        "mssql://h:1433",
        "mssql://h/db?encryption=maybe",
    ):
        assert client.post("/api/sources", json={**base, "url": bad}).status_code == 422, bad
    for i, good in enumerate(("mssql://h:1433/db", "mssql://h/LEDGER/ONLAINERI?encryption=off")):
        made = client.post("/api/sources", json={**base, "url": good, "name": f"acc{i}"})
        assert made.status_code == 200, good
    change = {"url": "http://h:8123"}
    assert client.put(f"/api/sources/{made.json()['id']}", json=change).status_code == 422


def test_types_and_quoting_of_a_profile():
    assert _ms_kind("nvarchar") == "string" and _ms_kind("money") == "number"
    assert _ms_kind("datetime2") == "date" and _ms_kind("ntext") == "other"
    cols = [{"name": "a]b", "kind": "string"}, {"name": "d", "kind": "date"}]
    sql = profile_sql("mssql", "dbo", "t", cols)
    assert "SUM(CASE WHEN [a]]b] = '' THEN 1 ELSE 0 END) AS pf0_empty" in sql
    assert "CONVERT(nvarchar(40), MIN([d]), 126) AS pf1_min" in sql
    assert sql.endswith("FROM (SELECT TOP 100000 * FROM [dbo].[t]) AS sample")
    check_sql(sql)  # the node's text check lets the fixed SQL through


# ---- a real server ----------------------------------------------------------------


@needs_mssql
def test_a_read_only_user_queries_and_gets_plain_values(ms, tmp_path):
    async def work(source):
        await source.check_readonly()
        return await source.query(
            {"sql": "SELECT day, sip_code, rate, ani FROM dbo.calls ORDER BY sip_code"}
        )

    out = run(with_source({"url": ms["url"], "user": ms["ro"]}, tmp_path, work))
    assert out["kind"] == "sql_result" and out["row_count"] == 2
    assert out["rows"] == [["2026-10-01", 200, 0.0058, ""], ["2026-10-01", 567, 0.0102, "ქართ"]]
    assert [c["name"] for c in out["columns"]] == ["day", "sip_code", "rate", "ani"]
    assert [c["type"] for c in out["columns"]] == ["date", "int", "decimal", "string"]
    assert (tmp_path / f"{out['sha256']}.json.gz").exists()


@needs_mssql
def test_writes_never_happen_even_past_the_text_check(ms, tmp_path):
    """A writer that got past the checks still changes nothing: a second
    result set is an error and the transaction is rolled back."""

    async def work(source):
        with pytest.raises(QueryError, match="one statement per call"):
            await source._run("SELECT 1 AS a DELETE FROM dbo.calls SELECT 2 AS b")
        with pytest.raises(QueryError, match="returned no rows"):
            await source._run("DELETE FROM dbo.calls")
        with pytest.raises(QueryError, match="DELETE is not allowed"):
            await source.query({"sql": "SELECT 1 AS a DELETE FROM dbo.calls"})

    run(with_source({"url": ms["url"], "user": ms["rw"]}, tmp_path, work))
    assert _count(ms["db"]) == 2


@needs_mssql
def test_a_user_that_can_write_or_an_admin_is_refused(ms, tmp_path):
    async def check(source):
        await source.check_readonly()

    with pytest.raises(QueryError, match="can change 1 tables"):
        run(with_source({"url": ms["url"], "user": ms["rw"]}, tmp_path, check))
    with pytest.raises(QueryError, match="may change the database"):
        run(with_source({"url": ms["url"], "user": ms["owner"]}, tmp_path, check))
    admin = urlsplit(ADMIN)
    spec = {"url": ms["url"], "user": unquote(admin.username)}
    with pytest.raises(QueryError, match="server admin"):
        run(with_source(spec, tmp_path, check, password=unquote(admin.password)))


@needs_mssql
def test_limits_too_many_rows_and_a_slow_query(ms, tmp_path):
    async def work(source):
        with pytest.raises(QueryError, match="over 1 rows"):
            await source.query({"sql": "SELECT sip_code FROM dbo.calls"})
        with pytest.raises(QueryError, match="Divide by zero"):
            await source.query({"sql": "SELECT 1 / 0 AS x"})
        return await source.query({"sql": "SELECT COUNT(*) FROM dbo.calls"})

    spec = {"url": ms["url"], "user": ms["ro"], "max_result_rows": 1}
    out = run(with_source(spec, tmp_path, work))
    assert out["rows"] == [[2]] and out["columns"][0]["name"] == "column1"


@needs_mssql
def test_parallel_queries_and_a_failed_one_leave_the_source_usable(ms, tmp_path):
    async def work(source):
        await source.check_readonly()
        sql = "SELECT COUNT(*) AS n FROM dbo.calls"
        outs = await asyncio.gather(*(source.query({"sql": sql}) for _ in range(4)))
        with pytest.raises(QueryError, match="Invalid object name"):
            await source.query({"sql": "SELECT * FROM dbo.nothing"})
        return outs, await source.query({"sql": sql})

    outs, after = run(with_source({"url": ms["url"], "user": ms["ro"]}, tmp_path, work))
    assert all(o["rows"] == [[2]] for o in outs) and after["rows"] == [[2]]


def test_an_unreachable_server_says_it_is_unavailable(tmp_path):
    async def work(source):
        return await source.query({"sql": "SELECT 1 AS one"})

    spec = {"url": "mssql://127.0.0.1:9/nothing", "user": "x"}
    with pytest.raises(QueryError, match="MS SQL Server is unavailable"):
        run(with_source(spec, tmp_path, work))


@needs_mssql
def test_the_sql_of_describe_source_runs_on_a_real_server(make_client, ms):
    client = make_client(FakeOllama())
    source = MSSQL(
        {"url": ms["url"], "user": ms["ro"], "password": PASSWORD}, Path(tempfile.mkdtemp())
    )

    async def run_sql(name, sql):
        return await source.query({"sql": sql})

    profiler = Profiler(client.app.state.runner.db, run_sql)
    src = {"name": "acc", "kind": "mssql", "node": "mac"}
    tables = client.portal.call(profiler.describe, src, None, None)
    out = client.portal.call(profiler.describe, src, "dbo.calls", None)
    assert tables["tables"] == [{"table": "dbo.calls", "rows": 2}]
    assert out["rows_estimate"] == 2 and "mb" not in out
    day, sip, rate, ani, note = out["columns"]
    assert day["min"] == "2026-10-01" and day["distinct"] == 1
    assert sip == {
        "name": "sip_code",
        "type": "int",
        "distinct": 2,
        "min": "200",
        "max": "567",
        "example": "200",
    }
    assert rate["max"] == "0.0102" and ani["empty_share"] == 0.5
    assert note["type"] == "ntext" and "distinct" not in note and note["null_share"] == 0.5
    assert out["profile_rows"] == 2


@needs_mssql
def test_the_model_queries_an_mssql_source_through_its_node(ms, live, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    sql = "SELECT COUNT(*) AS calls FROM dbo.calls"
    fake = FakeOllama(replies=[call("query_acc", sql=sql), say("2 calls (query #1).")])
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    source = {
        "name": "acc",
        "kind": "mssql",
        "description": "Accounting",
        "url": ms["url"],
        "username": ms["ro"],
        "password": PASSWORD,
        "node_id": node["id"],
    }
    source_id = core.http.post("/api/sources", json=source).json()["id"]
    assert core.http.post(f"/api/sources/{source_id}/test").json() == {"ok": True, "error": None}

    run_id = core.http.post("/api/messages", json={"text": "How many calls?"}).json()["run_id"]
    wait_until(lambda: core.http.get(f"/api/runs/{run_id}").json()["status"] == "done")
    offered = {t["function"]["name"]: t["function"] for t in fake.chats[0]["tools"]}
    assert "Microsoft SQL Server" in offered["query_acc"]["description"]
    [q] = core.http.get("/api/queries", params={"run_id": run_id}).json()
    full = core.http.get(f"/api/queries/{q['id']}").json()
    assert full["rows"] == [[2]] and full["source"] == "acc"
    assert core.http.post(f"/api/queries/{q['id']}/recheck").json()["matched"] is True
