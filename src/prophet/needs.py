"""What waits for the owner, in one list: the "Needs you" list on Live (Prophet_v2#257).

Built from the tables that already keep each kind of work; nothing new is
kept here except when the owner has seen a failed case (`agent_cases.seen_at`).
Each item says what it is, where it belongs (its project) and since when; an
item with `until` is not done after that time (an approval, say). The list
empties as the owner deals with each item where it lives: answers the
question, decides the card, resumes or cancels the task, settles the
contradiction, approves the plugin, marks the failed case seen, or marks a
goal's proposal Applied or Not needed.
"""

from prophet import facts, plugins, spend, tidy

TITLE_CHARS = 160


def _short(text) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= TITLE_CHARS else text[: TITLE_CHARS - 1] + "…"


async def items(conn) -> list[dict]:
    """Everything waiting for the owner, oldest first."""
    out: list[dict] = []
    for q in await (
        await conn.execute(
            "SELECT q.id, q.question, q.created_at, r.project_id, p.name AS project"
            " FROM questions q JOIN runs r ON r.id = q.run_id"
            " LEFT JOIN projects p ON p.id = r.project_id"
            " WHERE q.status = 'open' AND r.status = 'waiting'"
        )
    ).fetchall():
        out.append(_item("question", q, f"Prophet asks: {_short(q['question'])}"))
    for a in await (
        await conn.execute(
            "SELECT ap.id, ap.tool, ap.created_at, ap.expires_at, n.name AS node,"
            " coalesce(a.name, 'Prophet') AS agent,"
            " coalesce(a.project_id, r.project_id) AS project_id, p.name AS project"
            " FROM approvals ap JOIN runs r ON r.id = ap.run_id"
            " LEFT JOIN agents a ON a.id = ap.agent_id LEFT JOIN nodes n ON n.id = ap.node_id"
            " LEFT JOIN projects p ON p.id = coalesce(a.project_id, r.project_id)"
            " WHERE ap.status = 'waiting' AND ap.expires_at > now()"
        )
    ).fetchall():
        title = f"{a['agent']} asks to run {a['node']}/{a['tool']}"
        out.append(_item("approval", a, title, until=a["expires_at"]))
    for c in await (
        await conn.execute(
            "SELECT c.id, c.command, c.created_at, c.project_id, p.name AS project,"
            " n.name AS node FROM node_commands c JOIN nodes n ON n.id = c.node_id"
            " LEFT JOIN projects p ON p.id = c.project_id WHERE c.status = 'asked'"
        )
    ).fetchall():
        out.append(_item("command", c, f"Run on {c['node']}: {_short(c['command'])}"))
    for f in await (
        await conn.execute(
            "SELECT f.id, f.path, f.write, f.created_at, f.project_id, p.name AS project,"
            " n.name AS node FROM node_folders f JOIN nodes n ON n.id = f.node_id"
            " LEFT JOIN projects p ON p.id = f.project_id WHERE f.status = 'asked'"
        )
    ).fetchall():
        what = "Read and write" if f["write"] else "Read"
        out.append(_item("folder", f, f"{what} {f['node']}:{f['path']}"))
    for c in await (
        await conn.execute(
            "SELECT c.id, c.status, c.error, coalesce(c.finished_at, c.created_at) AS created_at,"
            " a.id AS agent_id, a.name AS agent, a.project_id, p.name AS project,"
            " EXISTS (SELECT 1 FROM agent_case_stages s WHERE s.case_id = c.id"
            "  AND s.overdue_told AND s.status IN ('running', 'waiting')) AS overdue"
            " FROM agent_cases c JOIN agents a ON a.id = c.agent_id"
            " LEFT JOIN projects p ON p.id = a.project_id"
            " WHERE (c.status = 'failed' AND c.seen_at IS NULL)"
            " OR (c.status = 'running' AND EXISTS (SELECT 1 FROM agent_case_stages s"
            "  WHERE s.case_id = c.id AND s.overdue_told AND s.status IN ('running', 'waiting')))"
        )
    ).fetchall():
        if c["status"] == "failed":
            title = f"{c['agent']}: case #{c['id']} failed: {_short(c['error'])}"
        else:
            title = f"{c['agent']}: case #{c['id']} waits past its deadline"
        out.append(_item("case", c, title, agent_id=c["agent_id"], overdue=c["overdue"]))
    for h in await (
        await conn.execute(
            "SELECT h.id, h.statement, h.decided_at AS created_at, g.id AS goal_id,"
            " g.project_id, p.name AS project FROM hypotheses h JOIN goals g ON g.id = h.goal_id"
            " LEFT JOIN projects p ON p.id = g.project_id"
            " WHERE h.proposal = 'open' AND h.status = 'confirmed' AND g.status <> 'closed'"
        )
    ).fetchall():
        title = f"Goal #{h['goal_id']} proposes: {_short(h['statement'])}"
        out.append(_item("proposal", h, title, goal_id=h["goal_id"]))
    for t in await (
        await conn.execute(
            "SELECT t.id, t.goal, t.created_at, t.project_id, p.name AS project FROM tasks t"
            " LEFT JOIN projects p ON p.id = t.project_id WHERE t.status = 'interrupted'"
        )
    ).fetchall():
        out.append(_item("task", t, f"Task #{t['id']} was interrupted: {_short(t['goal'])}"))
    for c in await tidy.conflicts(conn):
        row = {"id": c["id"], "created_at": c.get("created_at"), "project_id": None}
        out.append(_item("contradiction", row, "Memory: facts that cannot both be true"))
    if waiting := await plugins.waiting(conn):
        for p in await (
            await conn.execute(
                "SELECT id, name, checked_at AS created_at FROM plugins WHERE id = ANY(%s)",
                (waiting,),
            )
        ).fetchall():
            row = {**p, "project_id": None}
            out.append(_item("plugin", row, f"Plugin {p['name']}: a new version to approve"))
    for r in await facts.due_reminders(conn):
        out.append(_item("reminder", r, f"Reminder: {_short(r['text'])}"))
    if n := await spend.notice(conn):
        row = {"id": 0, "created_at": n["since"], "project_id": None}
        out.append(_item("spend", row, n["text"]))
    out.sort(key=lambda i: (i["since"] is None, i["since"] or ""))
    return out


def _item(kind: str, row: dict, title: str, until=None, **more) -> dict:
    since = row.get("created_at")
    return {
        "kind": kind,
        "id": row["id"],
        "title": title,
        "project_id": row.get("project_id"),
        "project": row.get("project"),
        "since": since.isoformat() if since is not None else None,
        "until": until.isoformat() if until is not None else None,
        **more,
    }


async def see_case(conn, case_id: int) -> bool:
    """The owner has seen this failed case: it leaves the list."""
    cur = await conn.execute(
        "UPDATE agent_cases SET seen_at = now() WHERE id = %s AND status = 'failed'"
        " AND seen_at IS NULL",
        (case_id,),
    )
    return cur.rowcount == 1
