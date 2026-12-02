"""describe_source: tables, columns and a profile of their values, from fixed SQL."""

import asyncio
import tempfile
from pathlib import Path

import pytest
from fake_ollama import FakeOllama, call, say
from test_clickhouse import (
    ADMIN,
    clickhouse,  # noqa: F401  (a fixture)
    needs_clickhouse,
)
from test_clickhouse import admin as ch_admin
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)
from test_postgres_source import PASSWORD, pg  # noqa: F401  (pg is a fixture)

from prophet.profile import Profiler, _ch_kind, profile_sql, split_table
from prophet.tools import ToolError
from prophet_node.clickhouse import ClickHouse, QueryError, digest


def test_only_a_plain_database_and_table_name_reaches_the_sql():
    assert split_table(" cdr.calls ") == ("cdr", "calls")
    for bad in ("calls", "a.b.c", "cdr.calls; DROP TABLE x", "cdr.`x`", "cdr.ca'lls", "1db.t"):
        with pytest.raises(ToolError, match="database.table"):
            split_table(bad)


def test_types_decide_what_is_profiled():
    assert _ch_kind("Nullable(LowCardinality(String))") == "string"
    assert _ch_kind("DateTime64(3, 'America/New_York')") == "date"
    assert _ch_kind("Nullable(Decimal(18, 4))") == "number"
    assert _ch_kind("UInt8") == "number"
    assert _ch_kind("Array(String)") == "other"
    cols = [
        {"name": "ani", "kind": "string"},
        {"name": "we`ird", "kind": "number"},
        {"name": "tags", "kind": "other"},
    ]
    sql = profile_sql("clickhouse", "db", "calls", cols)
    assert "countIf(`ani` = '') AS pf0_empty" in sql
    assert "toString(min(`we\\`ird`)) AS pf1_min" in sql
    assert "pf2_null" in sql and "pf2_distinct" not in sql  # an array is listed, not profiled
    assert sql.endswith("FROM (SELECT * FROM `db`.`calls` LIMIT 100000)")


def sql_result(columns, rows, sql="SELECT"):
    return {
        "kind": "sql_result",
        "sql": sql,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "sha256": digest(columns, rows),
    }


def fake_clickhouse(sql):
    """Answers the four kinds of query describe_source sends to ClickHouse."""
    if "FROM system.columns" in sql:
        return sql_result(
            [{"name": n, "type": "String"} for n in ("name", "type", "comment")]
            + [{"name": "is_in_partition_key", "type": "UInt8"}]
            + [{"name": "is_in_sorting_key", "type": "UInt8"}],
            [
                ["day", "Date", "", 1, 0],
                ["ani", "LowCardinality(String)", "caller", 0, 1],
                ["calls", "UInt64", "", 0, 0],
            ],
            sql,
        )
    if "FROM system.tables" in sql and "WHERE database = 'cdr'" in sql:
        cols = ["engine", "total_rows", "total_bytes", "partition_key", "sorting_key"]
        row = ["MergeTree", "4000000000", str(300 * 2**30), "toYYYYMM(day)", "ani"]
        if "total_rows" not in sql:  # an old server's last resort: no sizes
            cols, row = [cols[0], *cols[3:]], [row[0], *row[3:]]
        return sql_result([{"name": c, "type": "String"} for c in cols], [row], sql)
    if sql.startswith("SELECT count() AS pf_n"):
        names = ["pf_n", "pf0_null", "pf0_distinct", "pf0_min", "pf0_max", "pf0_example"]
        names += ["pf1_null", "pf1_empty", "pf1_distinct", "pf1_example"]
        names += ["pf2_null", "pf2_distinct", "pf2_min", "pf2_max", "pf2_example"]
        row = ["100000", "0", "3", "2026-09-30", "2026-10-02", "2026-09-30"]
        row += ["0", "2500", "7000", "18005551234"]
        row += ["0", "40", "0", "9", "1"]
        return sql_result([{"name": n, "type": "String"} for n in names], [row], sql)
    if "AS pf_r0_min" in sql:
        return sql_result(
            [{"name": "pf_r0_min", "type": "String"}, {"name": "pf_r0_max", "type": "String"}],
            [["2026-09-30", "2026-10-23"]],
            sql,
        )
    raise AssertionError(sql)


def test_an_old_clickhouse_falls_back_for_sizes(make_client):
    """ClickHouse 19.17 has no total_rows in system.tables: sizes come from
    system.parts, and without those the profile simply has no sizes."""
    client = make_client(FakeOllama())
    db = client.app.state.runner.db
    src = {"name": "cdr", "kind": "clickhouse", "node": "mac"}

    def old_server(parts_readable):
        async def run_sql(source, sql):
            if "total_rows" in sql and ("system.parts" not in sql or not parts_readable):
                raise QueryError("ClickHouse: Code: 47. Missing columns: 'total_rows'")
            return fake_clickhouse(sql)

        return Profiler(db, run_sql)

    out = client.portal.call(old_server(True).describe, src, "cdr.calls", None)
    assert out["rows"] == 4_000_000_000 and out["partition_key"] == "toYYYYMM(day)"
    bare = client.portal.call(old_server(False).describe, src, "cdr.calls", None, True)
    assert "rows" not in bare and "mb" not in bare and bare["partition_key"] == "toYYYYMM(day)"


def test_a_clickhouse_table_profile(make_client):
    client = make_client(FakeOllama())
    db = client.app.state.runner.db
    sent = []

    async def run_sql(source, sql):
        sent.append(sql)
        return fake_clickhouse(sql)

    profiler = Profiler(db, run_sql)
    src = {"name": "cdr", "kind": "clickhouse", "node": "mac"}
    out = client.portal.call(profiler.describe, src, "cdr.calls", None)
    assert out["rows"] == 4_000_000_000 and out["mb"] == 300 * 1024
    assert out["partition_key"] == "toYYYYMM(day)"
    day, ani, calls = out["columns"]
    assert day == {
        "name": "day",
        "type": "Date",
        "distinct": 3,
        "min": "2026-09-30",
        "max": "2026-10-02",
        "example": "2026-09-30",
    }
    assert ani["empty_share"] == 0.025 and ani["comment"] == "caller" and "min" not in ani
    assert calls["max"] == "9"
    assert out["date_range"] == {"day": ["2026-09-30", "2026-10-23"]}
    assert "not a random sample" in out["note"] and "whole table" in out["note"]
    assert len(out["queries"]) == 4 and len(sent) == 4

    # Kept for a day: the same question sends no SQL; refresh asks again.
    again = client.portal.call(profiler.describe, src, "cdr.calls", None)
    assert again["queries"] == out["queries"] and len(sent) == 4
    client.portal.call(profiler.describe, src, "cdr.calls", None, True)
    assert len(sent) == 8
    q = client.get(f"/api/queries/{out['queries'][0]}").json()
    assert q["source"] == "cdr" and q["node"] == "mac" and "system.columns" in q["sql"]


def test_an_unknown_table_says_how_to_find_one(make_client):
    client = make_client(FakeOllama())

    async def run_sql(source, sql):
        return sql_result([{"name": "name", "type": "String"}], [], sql)

    profiler = Profiler(client.app.state.runner.db, run_sql)
    src = {"name": "cdr", "kind": "clickhouse", "node": "mac"}
    with pytest.raises(ToolError, match="without a table to list them"):
        client.portal.call(profiler.describe, src, "cdr.nothing", None)


def test_the_model_describes_a_postgres_source_through_its_node(pg, live, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    fake = FakeOllama(
        replies=[
            call("describe_source", source="pg"),
            call("describe_source", source="pg", table="cdr.calls"),
            call("describe_source", source="pg", table="cdr.calls; DROP TABLE x"),
            say("Two columns of note."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    source = {
        "name": "pg",
        "kind": "postgres",
        "url": pg["url"],
        "username": pg["ro"],
        "password": PASSWORD,
        "node_id": node["id"],
    }
    assert core.http.post("/api/sources", json=source).is_success
    run_id = core.http.post("/api/messages", json={"text": "What is there?"}).json()["run_id"]
    run = wait_until(
        lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
    )
    offered = {t["function"]["name"]: t["function"] for t in fake.chats[0]["tools"]}
    assert offered["describe_source"]["parameters"]["properties"]["source"]["enum"] == ["pg"]
    tables, table, bad = [s for s in run["spans"] if s["kind"] == "tool"]
    assert tables["error"] is None
    assert [t["table"] for t in tables["output"]["tables"]] == ["cdr.calls"]
    out = table["output"]
    assert [c["name"] for c in out["columns"]] == ["day", "sip_code", "rate"]
    day, sip, rate = out["columns"]
    assert day["min"] == "2026-10-01" and day["distinct"] == 1
    assert sip == {
        "name": "sip_code",
        "type": "integer",
        "distinct": 2,
        "min": "200",
        "max": "567",
        "example": "200",
    }
    assert rate["max"] == "0.0102" and out["profile_rows"] == 2
    assert "database.table" in bad["error"]
    queries = core.http.get("/api/queries", params={"run_id": run_id}).json()
    assert len(queries) == 1 + 3  # the list of tables, then columns, size and profile
    first = min(q["id"] for q in queries)
    assert core.http.post(f"/api/queries/{first}/recheck").json()["error"] is None


@needs_clickhouse
def test_the_sql_runs_on_a_real_clickhouse(make_client, clickhouse):  # noqa: F811
    db_name = clickhouse["db"]
    ch_admin(
        f"CREATE TABLE {db_name}.cdr (day Date, ani LowCardinality(String),"
        " dur Nullable(Float64), tags Array(String)) ENGINE = MergeTree"
        " PARTITION BY toYYYYMM(day) ORDER BY (day, ani)"
    )
    ch_admin(
        f"INSERT INTO {db_name}.cdr VALUES ('2026-09-30', '', 1.5, []),"
        " ('2026-10-01', 'acme', NULL, ['a']), ('2026-10-23', 'b1', 3, [])"
    )
    client = make_client(FakeOllama())
    ch = ClickHouse({**clickhouse["config"], "max_result_rows": 10000}, Path(tempfile.mkdtemp()))

    async def run_sql(source, sql):
        return await ch.query({"sql": sql})

    profiler = Profiler(client.app.state.runner.db, run_sql)
    src = {"name": "cdr", "kind": "clickhouse", "node": "mac"}
    try:
        tables = client.portal.call(profiler.describe, src, None, None)
        out = client.portal.call(profiler.describe, src, f"{db_name}.cdr", None)
    finally:
        asyncio.run(ch.close())
    assert f"{db_name}.cdr" in [t["table"] for t in tables["tables"]]
    assert out["rows"] == 3 and out["sorting_key"] == "day, ani"
    day, ani, dur, tags = out["columns"]
    assert out["date_range"] == {"day": ["2026-09-30", "2026-10-23"]}
    assert ani["empty_share"] == round(1 / 3, 4) and ani["distinct"] == 3
    assert dur["null_share"] == round(1 / 3, 4) and dur["max"] == "3"
    assert tags["type"] == "Array(String)" and "distinct" not in tags
    assert ADMIN
