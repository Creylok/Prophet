"""A node tool called by the code, without the model: schedule checks and
waiting stages.

The call gets a run of its own (model "(no model)") with one traced tool span,
so it shows in the trace like any other call. Nothing here knows what the tool
is for: an empty answer means "nothing yet", anything else means "found".
"""

import time as clock
from datetime import UTC, datetime

from psycopg.types.json import Jsonb

from prophet.nodes import tool_name

NO_MODEL = "(no model)"


def empty(output) -> bool:
    """Nothing in it: None, blank text, an empty list or object, or an object
    whose every field is empty (an MCP result such as {"messages": []})."""
    if output is None:
        return True
    if isinstance(output, str):
        return not output.strip()
    if isinstance(output, list | tuple):
        return not output
    if isinstance(output, dict):
        return all(empty(v) for v in output.values())
    return False


async def call(
    db, runner, hub, *, node: str, tool: str, args: dict, project_id: int, state: dict
) -> tuple[int, object, str | None]:
    """Call a node tool now; (run id, output, error)."""
    async with db.connection() as conn:
        project = await (
            await conn.execute("SELECT conversation_id FROM projects WHERE id = %s", (project_id,))
        ).fetchone()
        run = await (
            await conn.execute(
                "INSERT INTO runs (conversation_id, status, model, state, project_id)"
                " VALUES (%s, 'running', %s, %s, %s) RETURNING id",
                (
                    project["conversation_id"],
                    NO_MODEL,
                    Jsonb({"messages": [], **state}),
                    project_id,
                ),
            )
        ).fetchone()
    started, t0 = datetime.now(UTC), clock.monotonic()
    output, error = None, None
    try:
        output = await hub.call(node, tool, args)
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    await runner._span(
        run["id"],
        0,
        "tool",
        tool_name(node, tool),
        {"arguments": args},
        output,
        started,
        t0,
        error=error,
        node=node,
    )
    async with db.connection() as conn:
        await conn.execute(
            "UPDATE runs SET status = %s, finished_at = now(), error = %s WHERE id = %s",
            ("failed" if error else "done", error, run["id"]),
        )
    return run["id"], output, error
