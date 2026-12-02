"""SQL results from node tools are kept as evidence and can be re-checked."""

import dataclasses
import json

from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet.evidence import MODEL_ROWS, recheck, record
from prophet.tools import Tool, ToolError
from prophet_node.clickhouse import digest

COLUMNS = [{"name": "day", "type": "Date"}, {"name": "calls", "type": "UInt64"}]


def sql_result(rows, sql="SELECT day, count() FROM t GROUP BY day"):
    return {
        "kind": "sql_result",
        "sql": sql,
        "columns": COLUMNS,
        "rows": rows,
        "row_count": len(rows),
        "sha256": digest(COLUMNS, rows),
        "elapsed_ms": 3.5,
        "rows_read": 1000,
        "bytes_read": 9000,
    }


ROWS = [[f"2026-10-{d:02d}", d * 10] for d in range(1, 31)]


def fake_node_tool(output):
    async def run(args, ctx):
        return output

    return Tool(
        name="mac__clickhouse_query",
        description="[node mac] SQL",
        parameters={
            "type": "object",
            "properties": {"sql": {"type": "string"}},
            "required": ["sql"],
        },
        run=run,
        node="mac",
        remote="clickhouse_query",
    )


def test_a_sql_result_is_kept_and_the_model_sees_a_short_view(make_client):
    fake = FakeOllama(
        replies=[call("mac__clickhouse_query", sql="SELECT 1"), say("30 days (query #1).")]
    )
    client = make_client(fake)
    tool = fake_node_tool(sql_result(ROWS))

    async def source(project_id=None):
        return [tool]

    client.app.state.runner.tool_source = source
    run_id = client.post("/api/messages", json={"text": "How many calls?"}).json()["run_id"]
    run = wait_status(client, run_id)
    assert run["status"] == "done"

    queries = client.get("/api/queries").json()
    assert len(queries) == 1
    q = client.get(f"/api/queries/{queries[0]['id']}").json()
    assert q["run_id"] == run_id and q["node"] == "mac" and q["tool"] == "clickhouse_query"
    assert q["arguments"] == {"sql": "SELECT 1"} and q["row_count"] == 30
    assert q["rows"] == ROWS and q["result_sha256"] == digest(COLUMNS, ROWS)

    # The model got the query number and the first 25 rows, not all of them.
    seen = fake.chats[1]["messages"][-1]
    assert seen["role"] == "tool"
    assert f'"query_id": {q["id"]}' in seen["content"]
    assert '"2026-10-25"' in seen["content"] and '"2026-10-26"' not in seen["content"]
    # The trace keeps the same short view, so the database does not hold every row twice.
    span = [s for s in run["spans"] if s["kind"] == "tool"][0]
    assert span["output"]["query_id"] == q["id"] and len(span["output"]["rows"]) == MODEL_ROWS
    assert span["node"] == "mac"


def test_several_statements_in_one_call_run_one_by_one(make_client):
    fake = FakeOllama(
        replies=[
            call("mac__clickhouse_query", sql="SELECT 1; SELECT 'a;b'; SELECT bad"),
            say("Done."),
        ]
    )
    client = make_client(fake)
    seen = []

    async def run(args, ctx):
        seen.append(args["sql"])
        if args["sql"] == "SELECT bad":
            raise ToolError("Code: 47. Unknown identifier")
        return sql_result(ROWS, sql=args["sql"])

    tool = dataclasses.replace(fake_node_tool(None), run=run)

    async def source(project_id=None):
        return [tool]

    client.app.state.runner.tool_source = source
    run_id = client.post("/api/messages", json={"text": "?"}).json()["run_id"]
    assert wait_status(client, run_id)["status"] == "done"
    assert seen == ["SELECT 1", "SELECT 'a;b'", "SELECT bad"]
    # Each statement that ran is its own saved query; the failed one is not.
    queries = client.get("/api/queries").json()
    assert sorted(q["sql"] for q in queries) == ["SELECT 'a;b'", "SELECT 1"]
    content = fake.chats[1]["messages"][-1]["content"]
    assert content.count('"query_id"') == 2 and "Unknown identifier" in content


def test_too_many_statements_in_one_call_are_refused(make_client):
    sql = "; ".join(f"SELECT {i}" for i in range(6))
    fake = FakeOllama(replies=[call("mac__clickhouse_query", sql=sql), say("Failed.")])
    client = make_client(fake)

    async def source(project_id=None):
        return [fake_node_tool(sql_result(ROWS))]

    client.app.state.runner.tool_source = source
    run = wait_status(client, client.post("/api/messages", json={"text": "?"}).json()["run_id"])
    span = [s for s in run["spans"] if s["kind"] == "tool"][0]
    assert "6 statements" in span["error"]
    assert client.get("/api/queries").json() == []


def test_describe_is_given_whole_and_only_names_and_types():
    from prophet.evidence import model_view

    cols = [{"name": n, "type": "String"} for n in ("name", "type", "default_type", "comment")]
    rows = [[f"col{i}", "String", "", ""] for i in range(59)]
    view = model_view(7, cols, rows, 59, "DESCRIBE TABLE telephony.v_cdr_enriched")
    assert view["columns"] == ["name", "type"] and len(view["rows"]) == 59
    assert view["rows"][58] == ["col58", "String"] and "note" not in view
    data = model_view(8, cols, rows, 59, "SELECT * FROM t")
    assert len(data["rows"]) == MODEL_ROWS and "note" in data


def test_a_result_with_bad_fields_is_an_error_not_evidence(make_client):
    bad = sql_result(ROWS)
    bad["sha256"] = "not-a-hash"
    fake = FakeOllama(replies=[call("mac__clickhouse_query", sql="SELECT 1"), say("Failed.")])
    client = make_client(fake)

    async def source(project_id=None):
        return [fake_node_tool(bad)]

    client.app.state.runner.tool_source = source
    run_id = client.post("/api/messages", json={"text": "?"}).json()["run_id"]
    run = wait_status(client, run_id)
    span = [s for s in run["spans"] if s["kind"] == "tool"][0]
    assert "incomplete query result" in span["error"]
    assert client.get("/api/queries").json() == []


def test_recheck_compares_the_new_result(make_client, monkeypatch):
    from prophet import app as core

    monkeypatch.setattr(core, "QUERIES_POLL", 0.05)
    client = make_client(FakeOllama())
    db = client.app.state.runner.db
    loop = client.portal.call  # run coroutines on the app's event loop

    async def setup():
        async with db.connection() as conn:
            node = await (
                await conn.execute(
                    "INSERT INTO nodes (name, token_hash) VALUES ('mac', 'x') RETURNING id"
                )
            ).fetchone()
            await conn.execute(
                "INSERT INTO node_tools (node_id, name, parameters, enabled)"
                " VALUES (%s, 'clickhouse_query', '{}', true)",
                (node["id"],),
            )
        return await record(
            db, None, None, "mac", "clickhouse_query", {"sql": "S"}, sql_result(ROWS)
        )

    view = loop(setup)
    qid = view["query_id"]
    answers = [sql_result(ROWS), sql_result(ROWS + [["2026-10-31", 1]])]
    calls = []

    async def node_call(node, tool, arguments):
        calls.append((node, tool, arguments))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    with client.stream("GET", "/api/queries/events") as events:
        same = loop(recheck, db, node_call, qid)
        lines = events.iter_lines()
        assert next(line for line in lines if line.startswith("event:")) == "event: change"
    changed = loop(recheck, db, node_call, qid)
    answers.append(ToolError("node mac is offline"))
    offline = loop(recheck, db, node_call, qid)
    assert calls[0] == ("mac", "clickhouse_query", {"sql": "S"})
    assert same["matched"] is True and same["error"] is None
    assert changed["matched"] is False and changed["row_count"] == 31
    assert offline["matched"] is None and "offline" in offline["error"]

    checks = client.get(f"/api/queries/{qid}").json()["checks"]
    assert [c["matched"] for c in checks] == [None, False, True]
    listed = client.get("/api/queries").json()[0]
    assert listed["last_check"]["error"] and listed["row_count"] == 30

    # A tool the owner switched off is never called by a re-check.
    async def switch_off():
        async with db.connection() as conn:
            await conn.execute("UPDATE node_tools SET enabled = false")

    loop(switch_off)
    off = loop(recheck, db, node_call, qid)
    assert "disabled" in off["error"] and len(calls) == 3
    assert client.post("/api/queries/999/recheck").status_code == 404


def test_queries_need_a_sign_in(make_client):
    client = make_client(FakeOllama())
    client.post("/api/logout")
    assert client.get("/api/queries").status_code == 401
    assert client.post("/api/queries/1/recheck").status_code == 401


def test_digest_is_stable():
    assert digest(COLUMNS, ROWS) == digest(list(COLUMNS), [list(r) for r in ROWS])
    assert digest(COLUMNS, ROWS) != digest(COLUMNS, ROWS[:-1])


def flaky_node_tool(errors, output):
    """Fails with each of `errors` in turn, then returns `output`."""
    calls = []

    async def run(args, ctx):
        calls.append(args)
        if len(calls) <= len(errors):
            raise ToolError(errors[len(calls) - 1])
        return output

    return dataclasses.replace(fake_node_tool(output), run=run), calls


def run_with_tool(make_client, tool):
    fake = FakeOllama(replies=[call("mac__clickhouse_query", sql="SELECT 1"), say("ok")])
    client = make_client(fake)

    async def source(project_id=None):
        return [tool]

    client.app.state.runner.tool_source = source
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    return run, fake


def test_a_briefly_unavailable_database_is_tried_again(make_client):
    tool, calls = flaky_node_tool(
        ["ClickHouse is unavailable: connection refused", "node mac is offline"],
        sql_result(ROWS),
    )
    run, fake = run_with_tool(make_client, tool)
    assert run["status"] == "done" and len(calls) == 3
    assert '"query_id"' in fake.chats[1]["messages"][-1]["content"]


def test_a_query_error_is_not_tried_again(make_client):
    tool, calls = flaky_node_tool(["ClickHouse: Code: 47. Unknown identifier d"], sql_result(ROWS))
    run, fake = run_with_tool(make_client, tool)
    assert len(calls) == 1
    assert "Code: 47" in fake.chats[1]["messages"][-1]["content"]


def test_queries_to_a_source_in_one_answer_run_at_the_same_time(make_client):
    import asyncio

    from prophet.agent import SQL_AT_ONCE

    state = {"now": 0, "peak": 0}

    async def run(args, ctx):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.1)
        state["now"] -= 1
        return sql_result(ROWS, sql=args["sql"])

    tool = dataclasses.replace(fake_node_tool(None), run=run, source="cdr")
    four = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": tool.name, "arguments": {"sql": f"SELECT {n}"}}}
            for n in range(1, 5)
        ],
    }
    fake = FakeOllama(replies=[four, say("Done.")])
    client = make_client(fake)

    async def source(project_id=None):
        return [tool]

    client.app.state.runner.tool_source = source
    run_id = client.post("/api/messages", json={"text": "Four counts"}).json()["run_id"]
    assert wait_status(client, run_id)["status"] == "done"
    # They overlapped, but no more than the limit for one source.
    assert state["peak"] == SQL_AT_ONCE == 3
    # The answers go back in the order of the calls.
    answers = [m for m in fake.chats[1]["messages"] if m["role"] == "tool"]
    ids = [json.loads(a["content"])["query_id"] for a in answers]
    sqls = [client.get(f"/api/queries/{i}").json()["arguments"]["sql"] for i in ids]
    assert sqls == ["SELECT 1", "SELECT 2", "SELECT 3", "SELECT 4"]
