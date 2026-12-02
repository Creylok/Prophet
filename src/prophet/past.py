"""search_past: find how an earlier task answered a similar question.

A full-text search over the goals and reports of finished tasks (Postgres,
Russian stemming, index in migration 0022), so a step can reuse a
definition or a SQL query that already worked instead of writing it anew.
Any of the words may match; tasks with more of them come first.

A run sees the tasks of its own project (the main chat sees all), never
its own task. A goal's passport or search does not see judge tasks, which
looked at the held-out days. The result names the task's key queries
(the ones its report cites, else its last ones) with the start of their
SQL; get_query opens a whole query.
"""

from prophet import audit
from prophet.tools import Tool, ToolError

MAX_TASKS = 5
MAX_QUERIES = 4  # queries shown per task
SQL_CHARS = 300
TEXT_CHARS = 300  # of the search text
GOAL_CHARS = 300

# to_tsvector(...) must match the index of migration 0022 exactly.
_SEARCH = """
WITH q AS (
    SELECT nullif(replace(plainto_tsquery('russian', %(text)s)::text, ' & ', ' | '), '')::tsquery
        AS q
), found AS (
    SELECT t.id, t.goal, t.status, t.report, t.created_at, t.conversation_id,
        ts_rank_cd(to_tsvector('russian', t.goal || ' ' || coalesce(t.report, '')), q.q) AS rank
    FROM tasks t, q
    WHERE q.q IS NOT NULL AND to_tsvector('russian', t.goal || ' ' || coalesce(t.report, '')) @@ q.q
      AND t.status IN ('done', 'failed') AND t.report IS NOT NULL
      AND t.conversation_id <> %(own)s
      AND (%(project)s::bigint IS NULL OR t.project_id = %(project)s)
      AND NOT (%(no_judge)s AND t.goal_role IS NOT DISTINCT FROM 'judge')
    ORDER BY rank DESC, t.id DESC
    LIMIT %(limit)s
)
SELECT f.id, f.goal, f.status, f.report, f.created_at, f.conversation_id,
    ts_headline('russian', f.report, q.q,
        'MaxFragments=2, MinWords=8, MaxWords=30, FragmentDelimiter=" … "') AS excerpt
FROM found f, q
ORDER BY f.rank DESC, f.id DESC
"""


async def _queries(conn, task: dict) -> list[dict]:
    """The task's key queries: those its report cites, else its last ones."""
    cited = list(dict.fromkeys(audit.cited(task["report"] or "")))
    rows = await (
        await conn.execute(
            "SELECT q.id, q.sql, q.row_count, q.source FROM queries q"
            " JOIN runs r ON r.id = q.run_id"
            " WHERE r.conversation_id = %s AND (cardinality(%s::bigint[]) = 0 OR q.id = ANY(%s))"
            " ORDER BY q.id DESC LIMIT %s",
            (task["conversation_id"], cited, cited, MAX_QUERIES),
        )
    ).fetchall()
    if not rows and cited:  # the report cites numbers of other tasks only
        rows = await (
            await conn.execute(
                "SELECT q.id, q.sql, q.row_count, q.source FROM queries q"
                " JOIN runs r ON r.id = q.run_id WHERE r.conversation_id = %s"
                " ORDER BY q.id DESC LIMIT %s",
                (task["conversation_id"], MAX_QUERIES),
            )
        ).fetchall()
    out = []
    for r in sorted(rows, key=lambda r: r["id"]):
        sql = " ".join(r["sql"].split())
        item = {"query_id": r["id"], "rows": r["row_count"], "sql": sql[:SQL_CHARS]}
        if len(sql) > SQL_CHARS:
            item["sql"] += " …"
        if r["source"]:
            item["source"] = r["source"]
        out.append(item)
    return out


async def search(db, run_id: int, text: str) -> dict:
    text = text.strip()[:TEXT_CHARS]
    if not text:
        raise ToolError("text: the words to look for, e.g. 'returns by supplier per week'")
    async with db.connection() as conn:
        run = await (
            await conn.execute(
                "SELECT r.conversation_id, r.project_id,"
                " EXISTS (SELECT 1 FROM tasks t WHERE t.conversation_id = r.conversation_id"
                "  AND t.goal_role IN ('passport', 'search')) AS no_judge"
                " FROM runs r WHERE r.id = %s",
                (run_id,),
            )
        ).fetchone()
        if run is None:
            raise ToolError("search_past works only inside a run")
        tasks = await (
            await conn.execute(
                _SEARCH,
                {
                    "text": text,
                    "own": run["conversation_id"],
                    "project": run["project_id"],
                    "no_judge": run["no_judge"],
                    "limit": MAX_TASKS,
                },
            )
        ).fetchall()
        found = []
        for t in tasks:
            goal = t["goal"] if len(t["goal"]) <= GOAL_CHARS else t["goal"][:GOAL_CHARS] + " …"
            found.append(
                {
                    "task_id": t["id"],
                    "date": t["created_at"].date().isoformat(),
                    "status": t["status"],
                    "goal": goal,
                    "excerpt": " ".join(t["excerpt"].split()),
                    "queries": await _queries(conn, t),
                }
            )
    if not found:
        return {"tasks": [], "note": "no earlier task matches these words"}
    return {
        "tasks": found,
        "note": "Earlier work, not proof for this task: open a query with get_query, and run "
        "it again (with this task's period) before you cite its numbers.",
    }


async def _search_past(args: dict, ctx) -> dict:
    return await search(ctx.db, ctx.run_id, args["text"])


SEARCH_PAST = Tool(
    "search_past",
    "Find earlier tasks of this project on a similar question: their goal, a piece of their "
    "report and their key SQL queries (open one with get_query). Use it before writing a "
    "hard query, to reuse a definition or SQL that already worked. text: a few key words, "
    "e.g. 'first order per customer by month'.",
    {
        "type": "object",
        "properties": {"text": {"type": "string", "description": "key words to look for"}},
        "required": ["text"],
    },
    _search_past,
)
