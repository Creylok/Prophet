"""Projects: a subject of work with its own memory, tasks and questions.

A task runs in a project, and every run of the task gets the project's
memory in its system prompt. The chat is one for all projects: it sees
the list of projects and opens a project's memory with `project_notes`
when a question is about it.
"""

from psycopg.types.json import Jsonb

from prophet.tools import Tool, ToolError

NOTES_LIMIT = 4000
LISTED = 30  # projects named in the chat's system prompt


async def find(conn, name: str) -> dict | None:
    """A project by its name, ignoring case and surrounding spaces."""
    return await (
        await conn.execute(
            "SELECT id, name, description, notes FROM projects WHERE lower(name) = lower(%s)",
            (name.strip(),),
        )
    ).fetchone()


async def by_name(conn, name: str) -> dict:
    """A project by name, or a ToolError that lists the projects there are."""
    project = await find(conn, name)
    if project is None:
        rows = await (await conn.execute("SELECT name FROM projects ORDER BY name")).fetchall()
        known = ", ".join(r["name"] for r in rows) or "there are no projects yet"
        raise ToolError(f'no project "{name.strip()}"; there are: {known}')
    return project


async def prompt_part(conn, project_id: int | None) -> str:
    """What a run's system prompt says about projects."""
    if project_id is not None:
        p = await (
            await conn.execute(
                "SELECT name, description, notes FROM projects WHERE id = %s", (project_id,)
            )
        ).fetchone()
        text = f'\n\nYou are working in the project "{p["name"]}"'
        text += f": {p['description'].strip()}" if p["description"].strip() else "."
        if p["notes"].strip():
            text += "\nProject memory (facts the owner confirmed):\n" + p["notes"].strip()
        text += (
            "\nThe project's data is only in the sources your query tools reach;"
            " never take tables or facts of another project for this one's."
        )
        return text
    rows = await (
        await conn.execute(
            "SELECT name, description FROM projects ORDER BY updated_at DESC LIMIT %s", (LISTED,)
        )
    ).fetchall()
    if not rows:
        return ""
    lines = [f"- {r['name']}" + (f" — {r['description']}" * bool(r["description"])) for r in rows]
    return (
        "\n\nThe owner's projects. If a question is about a project, first open its memory "
        "with project_notes. Start a task in a project only when the owner names the "
        "project; otherwise the task stays in this chat:\n" + "\n".join(lines)
    )


class ProjectError(Exception):
    """A project that cannot be deleted now; `code` says why, `status` is the HTTP status."""

    def __init__(self, code: str, status: int = 409):
        super().__init__(code)
        self.code, self.status = code, status


async def delete(conn, project_id: int, keep_memory: bool = False) -> None:
    """Delete a project: its memory, notes, facts, links, own skills and settings.

    Its history stays: tasks, runs, their traces and the project's chat are
    kept without a project (rule 5). Folders it had in memory are taken out
    of memory rather than becoming everyone's. With `keep_memory` the
    project's memory moves to Everywhere instead (see `_memory_to_everywhere`).
    Refused while the project has agents or goals, or while a run or task of
    it is running or can go on (a run waiting or paused, a task interrupted).
    """
    found = await (
        await conn.execute(
            "SELECT id, name, notes FROM projects WHERE id = %s FOR UPDATE", (project_id,)
        )
    ).fetchone()
    if found is None:
        raise ProjectError("no_such_project", 404)
    blockers = (
        ("project_has_agents", "SELECT 1 FROM agents WHERE project_id = %s"),
        ("project_has_goals", "SELECT 1 FROM goals WHERE project_id = %s"),
        (
            "project_is_working",
            # A run waiting for the owner's answer or paused, or a task a restart
            # interrupted, goes on later: without its project it would go on in
            # Prophet's main chat.
            "SELECT 1 FROM runs WHERE project_id = %s"
            " AND status IN ('running', 'paused', 'waiting')"
            " UNION ALL SELECT 1 FROM tasks WHERE project_id = %s"
            " AND status IN ('running', 'interrupted')",
        ),
        (
            "project_skill_in_use",
            "SELECT 1 FROM skills c JOIN skills s ON s.id = c.parent_id"
            " WHERE s.project_id = %s AND c.project_id IS DISTINCT FROM s.project_id",
        ),
    )
    for code, sql in blockers:
        args = (project_id,) * sql.count("%s")
        if await (await conn.execute(sql + " LIMIT 1", args)).fetchone():
            raise ProjectError(code)
    if keep_memory:
        await _memory_to_everywhere(conn, found)
    for table in ("tasks", "runs", "note_proposals"):
        await conn.execute(
            f"UPDATE {table} SET project_id = NULL WHERE project_id = %s",  # noqa: S608
            (project_id,),
        )
    # A folder in this project's memory leaves memory (its files are forgotten
    # by the indexer); NULL would put it in every chat's memory.
    await conn.execute(
        "UPDATE node_folders SET memory = false, memory_project = NULL, memory_scanned_at = NULL,"
        " memory_error = NULL WHERE memory_project = %s",
        (project_id,),
    )
    await conn.execute("DELETE FROM projects WHERE id = %s", (project_id,))


# Things of the project named like an Everywhere thing: the pairs to join.
_SAME_THINGS = """
SELECT e.id AS old, g.id AS new FROM memory_entities e
JOIN memory_entities g ON g.project_id IS NULL AND lower(g.name) = lower(e.name)
WHERE e.project_id = %s
"""
# One pair joined: links and mentions go to the Everywhere thing, its other
# names gain the project thing's; the project thing is then deleted.
_JOIN_THING = (
    "UPDATE memory_links SET subject_id = %(new)s WHERE subject_id = %(old)s",
    "UPDATE memory_links SET object_id = %(new)s WHERE object_id = %(old)s",
    "INSERT INTO memory_mentions (fact_id, entity_id) SELECT fact_id, %(new)s"
    " FROM memory_mentions WHERE entity_id = %(old)s ON CONFLICT DO NOTHING",
    "UPDATE memory_entities g SET aliases = ARRAY(SELECT DISTINCT a"
    " FROM unnest(g.aliases || e.aliases) a WHERE lower(a) <> lower(g.name) ORDER BY a)"
    " FROM memory_entities e WHERE g.id = %(new)s AND e.id = %(old)s",
    "DELETE FROM memory_entities WHERE id = %(old)s",
)


async def _memory_to_everywhere(conn, project: dict) -> None:
    """Move a project's memory to Everywhere before the project is deleted.

    Facts (with their reminders), things and links, search check questions
    and the texts already indexed (with their vectors, so nothing is embedded
    again) become everyone's; a thing named like one already there becomes
    that one. Folders in the project's memory stay in memory, everywhere. The
    project's notes are added at the end of the general notes, under the
    project's name; refused when they would not fit there.
    """
    from prophet.agent import NOTES_LIMIT as GENERAL_LIMIT  # agent imports this module

    project_id, notes = project["id"], (project["notes"] or "").strip()
    if notes:
        row = await (
            await conn.execute(
                "SELECT value FROM settings WHERE key = 'notes' AND jsonb_typeof(value) = 'string'"
                " FOR UPDATE"
            )
        ).fetchone()
        general = (row["value"] if row else "").rstrip()
        added = f"From the project {project['name']}:\n{notes}"
        merged = f"{general}\n\n{added}" if general else added
        if len(merged) > GENERAL_LIMIT:
            raise ProjectError("notes_do_not_fit")
        await conn.execute(
            "INSERT INTO settings (key, value) VALUES ('notes', %s)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
            (Jsonb(merged),),
        )
    for pair in await (await conn.execute(_SAME_THINGS, (project_id,))).fetchall():
        for sql in _JOIN_THING:
            await conn.execute(sql, pair)
    await conn.execute(
        "UPDATE memory_entities SET project_id = NULL WHERE project_id = %s", (project_id,)
    )
    for table in ("memory_facts", "memory_checks", "memory_thing_merges"):
        await conn.execute(
            f"UPDATE {table} SET project_id = NULL WHERE project_id = %s",  # noqa: S608
            (project_id,),
        )
    # The project's notes are forgotten as notes of a gone project; the
    # general notes are indexed again with them.
    await conn.execute(
        "UPDATE memory_items SET project_id = NULL WHERE project_id = %s"
        " AND source <> 'project_notes'",
        (project_id,),
    )
    await conn.execute(
        "UPDATE node_folders SET memory_project = NULL WHERE memory_project = %s",
        (project_id,),
    )


async def _project_notes(args: dict, ctx) -> dict:
    async with ctx.db.connection() as conn:
        p = await by_name(conn, args["project"])
    return {"project": p["name"], "description": p["description"], "notes": p["notes"]}


PROJECT_NOTES = Tool(
    "project_notes",
    "Open a project's memory: what the owner has said about its data and terms.",
    {
        "type": "object",
        "properties": {"project": {"type": "string", "description": "the project's name"}},
        "required": ["project"],
    },
    _project_notes,
)
