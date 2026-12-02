"""PostgreSQL sources: a read-only role, one statement, run on a node."""

import asyncio
import os
import uuid

import psycopg
import pytest
from conftest import ADMIN_URL
from fake_ollama import FakeOllama, call, say
from psycopg.conninfo import conninfo_to_dict
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet_node.clickhouse import QueryError
from prophet_node.postgres import Postgres, check_sql

PASSWORD = "pg-s3cret"


@pytest.fixture
def pg():
    """A database with one table, a SELECT-only role and a role that can write."""
    tag = uuid.uuid4().hex[:10]
    db, ro, rw = f"prophet_src_{tag}", f"prophet_ro_{tag}", f"prophet_rw_{tag}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{db}"')
        admin.execute(f"CREATE ROLE {ro} LOGIN PASSWORD '{PASSWORD}'")
        admin.execute(f"CREATE ROLE {rw} LOGIN PASSWORD '{PASSWORD}'")
    params = conninfo_to_dict(ADMIN_URL)
    with psycopg.connect(ADMIN_URL.rsplit("/", 1)[0] + f"/{db}", autocommit=True) as conn:
        conn.execute("CREATE SCHEMA cdr")
        conn.execute("CREATE TABLE cdr.calls (day date, sip_code int, rate numeric(10, 4))")
        conn.execute(
            "INSERT INTO cdr.calls VALUES ('2026-10-01', 200, 0.0058), ('2026-10-01', 567, 0.0102)"
        )
        conn.execute(f"GRANT USAGE ON SCHEMA cdr TO {ro}, {rw}")
        conn.execute(f"GRANT SELECT ON cdr.calls TO {ro}")
        conn.execute(f"GRANT SELECT, INSERT ON cdr.calls TO {rw}")
    url = f"postgresql://{params.get('host', 'localhost')}:{params.get('port', 5432)}/{db}"
    try:
        yield {"url": url, "ro": ro, "rw": rw, "db": db}
    finally:
        with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE "{db}" WITH (FORCE)')
            admin.execute(f"DROP ROLE {ro}")
            admin.execute(f"DROP ROLE {rw}")


def run(coro):
    return asyncio.run(coro)


async def with_source(spec, tmp_path, work):
    source = Postgres({"kind": "postgres", "password": PASSWORD, **spec}, tmp_path)
    try:
        return await work(source)
    finally:
        await source.close()


def test_only_one_reading_statement_passes_the_text_check():
    assert (
        check_sql("WITH x AS (SELECT 1) SELECT * FROM x;") == "WITH x AS (SELECT 1) SELECT * FROM x"
    )
    assert check_sql("SELECT ';' AS a, $$;$$ AS b, 'it''s;' AS c")
    for bad in ("SELECT 1; SELECT 2", "DELETE FROM cdr.calls", "SET role postgres", ""):
        with pytest.raises(QueryError):
            check_sql(bad)


def test_a_read_only_role_queries_and_gets_plain_values(pg, tmp_path):
    async def work(source):
        await source.check_readonly()
        return await source.query(
            {"sql": "SELECT day, sip_code, rate FROM cdr.calls ORDER BY sip_code"}
        )

    out = run(with_source({"url": pg["url"], "user": pg["ro"]}, tmp_path, work))
    assert out["kind"] == "sql_result" and out["row_count"] == 2
    assert out["rows"] == [["2026-10-01", 200, 0.0058], ["2026-10-01", 567, 0.0102]]
    assert [c["name"] for c in out["columns"]] == ["day", "sip_code", "rate"]
    assert out["columns"][0]["type"] == "date"
    assert (tmp_path / f"{out['sha256']}.json.gz").exists()


def test_writes_never_happen_even_past_the_text_check(pg, tmp_path):
    async def work(source):
        errors = []
        for sql in (
            "SELECT 1; DELETE FROM cdr.calls",  # two statements: refused by PostgreSQL
            "WITH d AS (DELETE FROM cdr.calls RETURNING 1) SELECT * FROM d",
        ):
            with pytest.raises(QueryError) as caught:
                await source._run(sql)
            errors.append(str(caught.value))
        return errors

    errors = run(with_source({"url": pg["url"], "user": pg["rw"]}, tmp_path, work))
    assert "multiple commands" in errors[0] and "read-only" in errors[1]
    # The error's English name and SQLSTATE come first, whatever the server's language.
    assert errors[1].startswith("PostgreSQL ReadOnlySqlTransaction 25006: ")
    with psycopg.connect(ADMIN_URL.rsplit("/", 1)[0] + f"/{pg['db']}") as conn:
        assert conn.execute("SELECT count(*) FROM cdr.calls").fetchone()[0] == 2


def test_a_role_that_can_write_or_a_superuser_is_refused(pg, tmp_path):
    async def check(source):
        await source.check_readonly()

    with pytest.raises(QueryError, match="can change 1 tables"):
        run(with_source({"url": pg["url"], "user": pg["rw"]}, tmp_path, check))
    admin = conninfo_to_dict(ADMIN_URL)
    spec = {"url": pg["url"], "user": admin["user"], "password": admin["password"]}
    with pytest.raises(QueryError, match="superuser"):
        run(with_source(spec, tmp_path, check))


def test_too_many_rows_is_an_error_not_a_cut_result(pg, tmp_path):
    async def work(source):
        return await source.query({"sql": "SELECT * FROM generate_series(1, 5)"})

    with pytest.raises(QueryError, match="over 3 rows"):
        run(with_source({"url": pg["url"], "user": pg["ro"], "max_result_rows": 3}, tmp_path, work))


def test_an_unreachable_server_says_it_is_unavailable(tmp_path):
    async def work(source):
        return await source.query({"sql": "SELECT 1"})

    spec = {"url": "postgresql://127.0.0.1:9/nothing", "user": "x"}
    with pytest.raises(QueryError, match="PostgreSQL is unavailable"):
        run(with_source(spec, tmp_path, work))


def test_the_address_must_fit_the_kind(make_client):
    client = make_client(FakeOllama())
    base = {"name": "pg", "kind": "postgres", "username": "ro", "password": "x"}
    assert client.post("/api/sources", json={**base, "url": "http://h:8123"}).status_code == 422
    with_password = {**base, "url": "postgresql://ro:x@h:5432/db"}
    assert client.post("/api/sources", json=with_password).status_code == 422
    made = client.post("/api/sources", json={**base, "url": "postgresql://h:5432/db"})
    assert made.status_code == 200
    change = {"url": "http://h:8123"}
    assert client.put(f"/api/sources/{made.json()['id']}", json=change).status_code == 422


def test_the_model_queries_a_postgres_source_through_its_node(pg, live, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    sql = "SELECT count(*) AS calls FROM cdr.calls"
    fake = FakeOllama(replies=[call("query_pg", sql=sql), say("2 calls (query #1).")])
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    source = {
        "name": "pg",
        "kind": "postgres",
        "description": "Calls by day",
        "url": pg["url"],
        "username": pg["ro"],
        "password": PASSWORD,
        "node_id": node["id"],
    }
    source_id = core.http.post("/api/sources", json=source).json()["id"]
    assert core.http.post(f"/api/sources/{source_id}/test").json() == {"ok": True, "error": None}

    run_id = core.http.post("/api/messages", json={"text": "How many calls?"}).json()["run_id"]
    wait_until(lambda: core.http.get(f"/api/runs/{run_id}").json()["status"] == "done")
    offered = {t["function"]["name"]: t["function"] for t in fake.chats[0]["tools"]}
    assert "PostgreSQL" in offered["query_pg"]["description"]
    [q] = core.http.get("/api/queries", params={"run_id": run_id}).json()
    full = core.http.get(f"/api/queries/{q['id']}").json()
    assert full["rows"] == [[2]] and full["source"] == "pg"
    assert core.http.post(f"/api/queries/{q['id']}/recheck").json()["matched"] is True


PGBOUNCER = os.environ.get("PROPHET_TEST_PGBOUNCER_URL")


@pytest.mark.skipif(not PGBOUNCER, reason="PROPHET_TEST_PGBOUNCER_URL is not set")
def test_a_source_behind_pgbouncer_in_transaction_pooling_works(pg, tmp_path):
    """No startup options and no named statements: both break transaction pooling."""
    url = PGBOUNCER.rstrip("/") + f"/{pg['db']}"

    async def work(source):
        await source.check_readonly()
        outs = [
            await source.query({"sql": "SELECT count(*) AS n FROM cdr.calls"}) for _ in range(8)
        ]
        empty = await source.query({"sql": "SELECT day FROM cdr.calls WHERE false"})
        with pytest.raises(QueryError, match="over 1 rows"):
            await source.query({"sql": "SELECT * FROM generate_series(1, 5)"})
        with pytest.raises(QueryError, match="multiple commands"):
            await source._run("SELECT 1; COMMIT; SELECT 2")
        timeout = await source._run("SHOW statement_timeout")
        return outs, empty, timeout

    spec = {"url": url, "user": pg["ro"], "max_result_rows": 1, "max_execution_time": 7}
    outs, empty, timeout = run(with_source(spec, tmp_path, work))
    assert all(o["rows"] == [[2]] for o in outs)
    assert empty["row_count"] == 0 and [c["name"] for c in empty["columns"]] == ["day"]
    assert timeout[1] == [("7s",)]


def test_parallel_queries_and_a_failed_one_leave_the_source_usable(pg, tmp_path):
    """Calls from parallel steps share one source; one call's error stays its own."""

    async def work(source):
        await source.check_readonly()  # as the node does before the first query
        sql = "SELECT count(*) AS n, pg_sleep(0.2)::text AS s FROM cdr.calls"
        outs = await asyncio.gather(*(source.query({"sql": sql}) for _ in range(4)))
        with pytest.raises(QueryError, match="division_by_zero|DivisionByZero"):
            await source.query({"sql": "SELECT 1 / 0"})
        after = await source.query({"sql": "SELECT 1 AS one"})
        return outs, after

    outs, after = run(with_source({"url": pg["url"], "user": pg["ro"]}, tmp_path, work))
    assert all(o["rows"][0][0] == 2 for o in outs)
    assert after["rows"] == [[1]]
