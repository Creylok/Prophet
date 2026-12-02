"""SQL evidence: every query an agent runs on a node or a source is kept with its result.

A node tool that runs SQL answers with `{"kind": "sql_result", ...}`
(see `node/src/prophet_node/clickhouse.py`). The agent loop hands such a result to
`record()`, which stores the SQL, the columns, up to 500 rows and the
result's SHA-256 in `queries`, and gives the model a short view: the
query number and the first 25 rows. An answer cites the number, and the
owner can open the query in Omniscient and re-run it (`recheck()`).
"""

import re
from collections.abc import Awaitable, Callable

from psycopg.types.json import Jsonb

from prophet.tools import ToolError

MODEL_ROWS = 25
SCHEMA_ROWS = 300  # DESCRIBE and SHOW are given whole: the model needs every column
_SCHEMA_SQL = re.compile(r"^\s*(DESCRIBE|DESC|SHOW)\b", re.I)
STORED_ROWS = 500
_SHA = re.compile(r"^[0-9a-f]{64}$")
CORE = "core"  # the node of a query code ran over a task's own rows


def is_sql_result(output: object) -> bool:
    return isinstance(output, dict) and output.get("kind") == "sql_result"


def _checked(output: dict) -> dict:
    """The fields we store, with their types checked: the node is not trusted blindly."""
    sql, columns, rows = output.get("sql"), output.get("columns"), output.get("rows")
    count, sha = output.get("row_count"), output.get("sha256")
    if not isinstance(sql, str) or not isinstance(columns, list) or not isinstance(rows, list):
        raise ToolError("the node returned an incomplete query result")
    if type(count) is not int or count < 0 or not isinstance(sha, str) or not _SHA.match(sha):
        raise ToolError("the node returned an incomplete query result")
    stats = {k: output.get(k) for k in ("elapsed_ms", "rows_read", "bytes_read")}
    return {
        "sql": sql,
        "columns": columns,
        "rows": rows,
        "row_count": count,
        "sha": sha,
        "stats": stats,
    }


def model_view(query_id: int, columns: list, rows: list, row_count: int, sql: str = "") -> dict:
    names = [c.get("name") if isinstance(c, dict) else c for c in columns]
    limit = MODEL_ROWS
    if _SCHEMA_SQL.match(sql):
        limit = SCHEMA_ROWS
        if names[:2] == ["name", "type"]:  # DESCRIBE: the other columns are mostly empty
            names, rows = names[:2], [r[:2] for r in rows]
    view = {"query_id": query_id, "columns": names, "rows": rows[:limit], "row_count": row_count}
    if row_count > limit:
        view["note"] = (
            f"showing the first {limit} of {row_count} rows; "
            f"to see a total, compute it in SQL. The result is saved as query #{query_id}"
        )
    return view


async def record(
    db,
    run_id: int,
    step: int,
    node: str,
    tool: str,
    arguments: dict,
    output: dict,
    source: str | None = None,
) -> dict:
    """Store a SQL result and return what the model should see."""
    r = _checked(output)
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "INSERT INTO queries (run_id, step, node, tool, arguments, sql, columns, rows,"
                " row_count, result_sha256, stats, source)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (
                    run_id,
                    step,
                    node,
                    tool,
                    Jsonb(arguments),
                    r["sql"],
                    Jsonb(r["columns"]),
                    Jsonb(r["rows"][:STORED_ROWS]),
                    r["row_count"],
                    r["sha"],
                    Jsonb(r["stats"]),
                    source,
                ),
            )
        ).fetchone()
    return model_view(row["id"], r["columns"], r["rows"], r["row_count"], r["sql"])


Call = Callable[[str, str, dict], Awaitable[object]]
SourceCall = Callable[[str, str], Awaitable[object]]


async def recheck(
    db, call: Call, query_id: int, source_call: SourceCall | None = None
) -> dict | None:
    """Run the same query again on the same node or source and compare the results."""
    async with db.connection() as conn:
        q = await (
            await conn.execute(
                "SELECT q.run_id, q.node, q.tool, q.source, q.sql, q.arguments, q.result_sha256,"
                " coalesce(t.enabled, s.enabled, false) AS enabled"
                " FROM queries q"
                " LEFT JOIN nodes n ON n.name = q.node"
                " LEFT JOIN node_tools t ON t.node_id = n.id AND t.name = q.tool"
                " LEFT JOIN sources s ON s.name = q.source"
                " WHERE q.id = %s",
                (query_id,),
            )
        ).fetchone()
    if q is None:
        return None
    sha, count, matched, error = None, None, None, None
    try:
        if (
            q["node"] == CORE and q["tool"] == "count_rows"
        ):  # counted by code over a task's rows (`prophet/rows.py`)
            from prophet import rows

            output = await rows.recount(db, q["run_id"], q["arguments"])
        elif q["source"]:
            if not q["enabled"] or source_call is None:
                raise ToolError(f"source {q['source']} is disabled or removed")
            output = await source_call(q["source"], q["sql"])
        else:
            if not q["enabled"]:
                raise ToolError(f"tool {q['tool']} on node {q['node']} is disabled or removed")
            output = await call(q["node"], q["tool"], q["arguments"])
        if not is_sql_result(output):
            raise ToolError("the node did not return a query result")
        r = _checked(output)
        sha, count = r["sha"], r["row_count"]
        matched = sha == q["result_sha256"]
    except ToolError as exc:
        error = str(exc)
    async with db.connection() as conn:
        check = await (
            await conn.execute(
                "INSERT INTO query_checks (query_id, result_sha256, row_count, matched, error)"
                " VALUES (%s, %s, %s, %s, %s) RETURNING id, checked_at",
                (query_id, sha, count, matched, error),
            )
        ).fetchone()
    return {
        "id": check["id"],
        "matched": matched,
        "result_sha256": sha,
        "row_count": count,
        "error": error,
        "checked_at": check["checked_at"],
    }
