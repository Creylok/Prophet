"""What tasks and model servers use: tokens, model time, load and speed.

Everything here is read from the trace (`trace_spans`), so it needs no state
of its own and covers every run, helpers included.
"""

from datetime import UTC, datetime

WINDOW_MIN = 10  # minutes of model calls behind a server's load and speed


async def tasks(conn, ids: list[int]) -> dict[int, dict]:
    """Tokens and time per task: model calls, tool calls, how many model calls ran at once."""
    if not ids:
        return {}
    rows = await (
        await conn.execute(
            # The runs of a task: its steps' runs and the helpers they started.
            "WITH tr AS (SELECT s.task_id, s.run_id FROM task_steps s"
            "  WHERE s.task_id = ANY(%(ids)s) AND s.run_id IS NOT NULL"
            " UNION ALL SELECT s.task_id, h.id FROM task_steps s"
            "  JOIN runs h ON (h.state->>'parent_run')::bigint = s.run_id"
            "  WHERE s.task_id = ANY(%(ids)s))"
            " SELECT tr.task_id,"
            " coalesce(sum(sp.tokens_in), 0) AS tokens_in,"
            " coalesce(sum(sp.tokens_out), 0) AS tokens_out,"
            " count(*) FILTER (WHERE sp.kind = 'llm') AS model_calls,"
            " coalesce(sum(sp.duration_ms) FILTER (WHERE sp.kind = 'llm'), 0) AS model_ms,"
            " coalesce(sum(sp.duration_ms) FILTER (WHERE sp.kind = 'tool'), 0) AS tool_ms"
            " FROM tr JOIN trace_spans sp ON sp.run_id = tr.run_id"
            " GROUP BY tr.task_id",
            {"ids": ids},
        )
    ).fetchall()
    return {r.pop("task_id"): r for r in rows}


def task_load(task: dict, usage: dict | None, slots: int) -> dict:
    """A task's usage with its load: model calls at once on average, against the slots."""
    usage = dict(usage or {"tokens_in": 0, "tokens_out": 0, "model_calls": 0})
    usage.setdefault("model_ms", 0)
    usage.setdefault("tool_ms", 0)
    end = task.get("finished_at") or datetime.now(UTC)
    wall_ms = max(1, int((end - task["created_at"]).total_seconds() * 1000))
    at_once = usage["model_ms"] / wall_ms
    usage["wall_ms"] = wall_ms
    usage["model_at_once"] = round(at_once, 2)
    usage["slots"] = slots
    usage["load"] = round(min(1.0, at_once / slots), 3) if slots else None
    return usage


async def servers(conn) -> dict[str, dict]:
    """Per model server over the last minutes: calls, load time and tokens per second.

    Tokens per second come from the time the server says it spent writing
    (`gen_ms`); a server that does not say is measured by the whole call, which
    also counts reading the prompt, and is marked as such.
    """
    rows = await (
        await conn.execute(
            "SELECT node, count(*) AS calls,"
            " coalesce(sum(duration_ms), 0) AS busy_ms,"
            " coalesce(sum(tokens_out), 0) AS tokens_out,"
            " sum(tokens_out) FILTER (WHERE gen_ms IS NOT NULL) AS gen_tokens,"
            " sum(gen_ms) AS gen_ms,"
            " sum(duration_ms) FILTER (WHERE tokens_out IS NOT NULL) AS call_ms"
            " FROM trace_spans"
            " WHERE kind = 'llm' AND node IS NOT NULL AND error IS NULL"
            "  AND started_at > now() - make_interval(mins => %s)"
            " GROUP BY node",
            (WINDOW_MIN,),
        )
    ).fetchall()
    out = {}
    for r in rows:
        if r["gen_ms"]:
            speed, exact = r["gen_tokens"] * 1000 / r["gen_ms"], True
        elif r["call_ms"]:
            speed, exact = r["tokens_out"] * 1000 / r["call_ms"], False
        else:
            speed, exact = None, False
        out[r["node"]] = {
            "calls": r["calls"],
            "busy_ms": r["busy_ms"],
            "tokens_out": r["tokens_out"],
            "tokens_per_s": None if speed is None else round(speed, 1),
            "speed_exact": exact,
        }
    return out


def server_load(status: dict, stats: dict | None) -> dict:
    """A server's share of slot time busy over the window, with its speed."""
    stats = dict(stats or {"calls": 0, "busy_ms": 0, "tokens_out": 0, "tokens_per_s": None})
    stats.setdefault("speed_exact", False)
    slots = max(1, status.get("max_parallel") or 1)
    stats["window_min"] = WINDOW_MIN
    stats["load"] = round(min(1.0, stats["busy_ms"] / (WINDOW_MIN * 60_000 * slots)), 3)
    return stats
