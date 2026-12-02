"""Autonomous agents: a name over a project and the node tools it may use.

An agent is configuration, not code. Its knowledge is its project (memory,
skills, sources); its abilities are tools that nodes offer. Nothing here
knows what any agent is for.

Each node tool has a mode per agent: `on` (use it freely), `ask` (every call
waits for the owner's approval) or `off`. A reading tool is on unless the
owner switched it off; an acting tool (`node_tools.acts`) is off unless the
owner allowed it. A tool the node has not enabled is never usable, whatever
the agent's mode.

The agent's own mode: `off` does nothing, `shadow` works but its acting
tools only record what they would do, `live` acts. A new agent starts in
shadow mode.

Reading files on nodes (`prophet/folders.py`) is not a node tool: it is the
agent's `read_files` switch, off until the owner turns it on. With it, the
agent's work stages may list, search and read the folders the owner granted,
and ask for another folder with a card in the project's chat. Its
`write_files` switch (off until the owner turns it on, and with reading)
adds make_folder, write_file and edit_file in folders granted for writing;
in a shadow-mode case they write nothing. With reading comes run_command,
as its `commands` say: `off` (not given), `ask` (a command that writes waits
for the owner's card, unless a rule covers it) or `on` (it runs in the
sandbox without a card; one with the network still asks).
"""

from dataclasses import replace

from psycopg.types.json import Jsonb

from prophet import models
from prophet.llm.pool import chain

MODES = ("off", "shadow", "live")
TOOL_MODES = ("off", "on", "ask")
# Shell commands on nodes for its stages (prophet/commands.py), with reading files:
# off, ask (a command that writes waits for the owner's card) or on (it does not).
COMMANDS = ("off", "ask", "on")


class AgentError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


def default_mode(acts: bool) -> str:
    return "off" if acts else "on"


async def all_agents(conn) -> list[dict]:
    return await (
        await conn.execute(
            "SELECT a.id, a.name, a.project_id, p.name AS project, a.description, a.mode,"
            " a.read_files, a.write_files, a.commands, a.show_stages, a.model, a.created_at,"
            " a.updated_at"
            " FROM agents a JOIN projects p ON p.id = a.project_id ORDER BY a.name"
        )
    ).fetchall()


async def get(conn, agent_id: int) -> dict:
    row = await (
        await conn.execute(
            "SELECT a.id, a.name, a.project_id, p.name AS project, a.description, a.mode,"
            " a.read_files, a.write_files, a.commands, a.show_stages, a.model, a.created_at,"
            " a.updated_at"
            " FROM agents a JOIN projects p ON p.id = a.project_id WHERE a.id = %s",
            (agent_id,),
        )
    ).fetchone()
    if row is None:
        raise AgentError(404, "no_such_agent")
    return row


async def _taken(conn, name: str, agent_id: int | None = None) -> bool:
    row = await (
        await conn.execute(
            "SELECT 1 FROM agents WHERE lower(name) = lower(%s) AND id IS DISTINCT FROM %s",
            (name, agent_id),
        )
    ).fetchone()
    return row is not None


async def _check_project(conn, project_id: int) -> None:
    row = await (
        await conn.execute("SELECT 1 FROM projects WHERE id = %s", (project_id,))
    ).fetchone()
    if row is None:
        raise AgentError(422, "no_such_project")


async def create(conn, body: dict) -> int:
    name = body["name"].strip()
    if not name:
        raise AgentError(422, "empty_name")
    if await _taken(conn, name):
        raise AgentError(409, "agent_exists")
    await _check_project(conn, body["project_id"])
    row = await (
        await conn.execute(
            "INSERT INTO agents (name, project_id, description) VALUES (%s, %s, %s) RETURNING id",
            (name, body["project_id"], body.get("description", "").strip()),
        )
    ).fetchone()
    return row["id"]


async def update(conn, agent_id: int, body: dict) -> dict:
    await get(conn, agent_id)
    if "name" in body:
        body["name"] = body["name"].strip()
        if not body["name"]:
            raise AgentError(422, "empty_name")
        if await _taken(conn, body["name"], agent_id):
            raise AgentError(409, "agent_exists")
    if "project_id" in body:
        await _check_project(conn, body["project_id"])
    if "description" in body:
        body["description"] = body["description"].strip()
    if body.get("mode") not in (None, *MODES):
        raise AgentError(422, "bad_mode")
    if body.get("commands") not in (None, *COMMANDS):
        raise AgentError(422, "bad_commands")
    if "model" in body:  # "" or None: the models chosen in Settings
        await conn.execute(
            "UPDATE agents SET model = %s WHERE id = %s", (_model(body["model"]), agent_id)
        )
    await conn.execute(
        "UPDATE agents SET name = coalesce(%s, name), project_id = coalesce(%s, project_id),"
        " description = coalesce(%s, description), mode = coalesce(%s, mode),"
        " read_files = coalesce(%s, read_files), write_files = coalesce(%s, write_files),"
        " commands = coalesce(%s, commands),"
        " show_stages = coalesce(%s, show_stages), updated_at = now() WHERE id = %s",
        (
            body.get("name"),
            body.get("project_id"),
            body.get("description"),
            body.get("mode"),
            body.get("read_files"),
            body.get("write_files"),
            body.get("commands"),
            body.get("show_stages"),
            agent_id,
        ),
    )
    return await get(conn, agent_id)


async def delete(conn, agent_id: int) -> None:
    cur = await conn.execute("DELETE FROM agents WHERE id = %s", (agent_id,))
    if cur.rowcount != 1:
        raise AgentError(404, "no_such_agent")


async def tools(conn, agent_id: int, online: set[str] = frozenset()) -> list[dict]:
    """Every node tool with this agent's mode for it, and whether it can run now."""
    rows = await (
        await conn.execute(
            "SELECT t.node_id, n.name AS node, t.name, t.description, t.parameters, t.enabled,"
            " t.acts, t.server,"
            " at.mode AS chosen"
            " FROM node_tools t JOIN nodes n ON n.id = t.node_id"
            " LEFT JOIN agent_tools at ON at.agent_id = %s AND at.node_id = t.node_id"
            "  AND at.tool = t.name"
            " ORDER BY n.name, t.name",
            (agent_id,),
        )
    ).fetchall()
    for row in rows:
        row["mode"] = row.pop("chosen") or default_mode(row["acts"])
        row["online"] = row["node"] in online
        row["usable"] = row["mode"] != "off" and row["enabled"] and row["online"]
    return rows


async def set_tool(conn, agent_id: int, node_id: int, tool: str, mode: str) -> None:
    """Set the agent's mode for one node tool; the default mode keeps no row."""
    if mode not in TOOL_MODES:
        raise AgentError(422, "bad_mode")
    await get(conn, agent_id)
    row = await (
        await conn.execute(
            "SELECT acts FROM node_tools WHERE node_id = %s AND name = %s", (node_id, tool)
        )
    ).fetchone()
    if row is None:
        raise AgentError(404, "no_such_tool")
    if mode == default_mode(row["acts"]):
        await conn.execute(
            "DELETE FROM agent_tools WHERE agent_id = %s AND node_id = %s AND tool = %s",
            (agent_id, node_id, tool),
        )
        return
    await conn.execute(
        "INSERT INTO agent_tools (agent_id, node_id, tool, mode) VALUES (%s, %s, %s, %s)"
        " ON CONFLICT (agent_id, node_id, tool) DO UPDATE SET mode = excluded.mode",
        (agent_id, node_id, tool, mode),
    )


async def set_tools(conn, agent_id: int, node_id: int, tools: list[str], mode: str) -> int:
    """Set the agent's mode for several tools of a node at once. "ask" only applies
    to acting tools: a reading tool gets "on" instead. Gives how many were set."""
    await get(conn, agent_id)
    rows = await (
        await conn.execute(
            "SELECT name, acts FROM node_tools WHERE node_id = %s AND name = ANY(%s)",
            (node_id, tools),
        )
    ).fetchall()
    for row in rows:
        own = "on" if mode == "ask" and not row["acts"] else mode
        await set_tool(conn, agent_id, node_id, row["name"], own)
    return len(rows)


def _model(name) -> str | None:
    """A model's name as an agent or a stage keeps it; empty means none of its own."""
    if name is None:
        return None
    if not isinstance(name, str) or len(name.strip()) > models.MAX_NAME:
        raise AgentError(422, "bad_model")
    return ", ".join(chain(name)) if name.strip() else None


# ---- the workflow: stages ------------------------------------------------------

MAX_STAGES = 20


def tool_key(node: str, tool: str) -> str:
    """How a stage names a node tool."""
    return f"{node}/{tool}"


async def stages(conn, agent_id: int) -> list[dict]:
    return await (
        await conn.execute(
            "SELECT position, name, kind, instructions, tools, done_tool, wait_tool, wait_args,"
            " wait_minutes, wait_hours, loop_to, loop_when, loop_rounds, model"
            " FROM agent_stages WHERE agent_id = %s ORDER BY position",
            (agent_id,),
        )
    ).fetchall()


STAGE_KINDS = ("work", "wait", "task")
WAIT_MINUTES = (1, 1440)  # how often a waiting stage checks
WAIT_HOURS = (1, 2160)  # its deadline: up to 90 days
LOOP_ROUNDS = (2, 20)  # rounds of a case whose stage sends it back
NO_LOOP = {"loop_to": None, "loop_when": None, "loop_rounds": None}


def _check_stage(stage: dict) -> dict:
    name = (stage.get("name") or "").strip()
    if not name:
        raise AgentError(422, "stage_without_name")
    kind = stage.get("kind") or "work"
    if kind not in STAGE_KINDS:
        raise AgentError(422, "bad_stage_kind")
    if kind == "wait":
        return _check_wait(name, stage)
    if kind == "task":
        return _check_task(name, stage)
    keys = [t for t in stage.get("tools") or [] if isinstance(t, str)]
    done = stage.get("done_tool") or None
    for key in [*keys, *([done] if done else [])]:
        if key.count("/") != 1:
            raise AgentError(422, "bad_tool")
    if done and keys and done not in keys:
        raise AgentError(422, "done_tool_not_in_stage")
    return _check_loop(stage, keys) | {
        "name": name,
        "kind": "work",
        "instructions": (stage.get("instructions") or "").strip(),
        "tools": sorted(set(keys)),
        "done_tool": done,
        "model": _model(stage.get("model")),
        "wait_tool": None,
        "wait_args": {},
        "wait_minutes": None,
        "wait_hours": None,
    }


def _check_loop(stage: dict, keys: list[str]) -> dict:
    """Going back: to which earlier stage, after which tool succeeded, how many rounds."""
    back = stage.get("loop_to")
    if back is None:
        return dict(NO_LOOP)
    if not isinstance(back, int) or back < 1:
        raise AgentError(422, "bad_loop_to")
    when = stage.get("loop_when") or ""
    if when.count("/") != 1:
        raise AgentError(422, "bad_loop_when")
    if keys and when not in keys:
        raise AgentError(422, "loop_when_not_in_stage")
    rounds = stage.get("loop_rounds")
    if not isinstance(rounds, int) or not LOOP_ROUNDS[0] <= rounds <= LOOP_ROUNDS[1]:
        raise AgentError(422, "bad_loop_rounds")
    return {"loop_to": back, "loop_when": when, "loop_rounds": rounds}


def _check_wait(name: str, stage: dict) -> dict:
    """A waiting stage: which reading tool, with what, how often and how long."""
    key = stage.get("wait_tool") or ""
    if key.count("/") != 1:
        raise AgentError(422, "wait_without_tool")
    args = stage.get("wait_args") or {}
    if not isinstance(args, dict):
        raise AgentError(422, "bad_arguments")
    minutes, hours = stage.get("wait_minutes"), stage.get("wait_hours")
    if not isinstance(minutes, int) or not WAIT_MINUTES[0] <= minutes <= WAIT_MINUTES[1]:
        raise AgentError(422, "bad_wait_minutes")
    if not isinstance(hours, int) or not WAIT_HOURS[0] <= hours <= WAIT_HOURS[1]:
        raise AgentError(422, "bad_wait_hours")
    return {
        "name": name,
        "kind": "wait",
        "instructions": (stage.get("instructions") or "").strip(),
        "tools": [],
        "done_tool": None,
        "wait_tool": key,
        "wait_args": args,
        "wait_minutes": minutes,
        "wait_hours": hours,
        "model": None,  # a waiting stage has no model
        **NO_LOOP,
    }


def _check_task(name: str, stage: dict) -> dict:
    """A stage that starts a task: its instructions are the task's goal."""
    goal = (stage.get("instructions") or "").strip()
    if not goal:
        raise AgentError(422, "task_without_goal")
    return {
        "name": name,
        "kind": "task",
        "instructions": goal,
        "tools": [],
        "done_tool": None,
        "wait_tool": None,
        "wait_args": {},
        "wait_minutes": None,
        "wait_hours": None,
        "model": None,  # the task's roles choose its models (Settings, project)
        **NO_LOOP,
    }


async def check_wait_tool(conn, agent_id: int, key: str) -> dict:
    """A waiting stage calls only a reading tool the agent may use without asking."""
    for tool in await tools(conn, agent_id):
        if tool_key(tool["node"], tool["name"]) == key:
            if tool["acts"]:
                raise AgentError(422, "wait_tool_acts")
            if tool["mode"] != "on":  # "ask" means the owner approves each call
                raise AgentError(422, "wait_tool_not_on")
            return tool
    raise AgentError(422, "no_such_tool")


async def set_stages(conn, agent_id: int, given: list[dict]) -> list[dict]:
    """Replace the agent's stages with these, in this order."""
    await get(conn, agent_id)
    if len(given) > MAX_STAGES:
        raise AgentError(422, "too_many_stages")
    checked = [_check_stage(s) for s in given]
    for position, stage in enumerate(checked, 1):
        if stage["loop_to"] is not None and stage["loop_to"] >= position:
            raise AgentError(422, "bad_loop_to")  # only back, to an earlier stage
        if stage["kind"] == "wait":
            await check_wait_tool(conn, agent_id, stage["wait_tool"])
    await conn.execute("DELETE FROM agent_stages WHERE agent_id = %s", (agent_id,))
    for position, stage in enumerate(checked, 1):
        await conn.execute(
            "INSERT INTO agent_stages (agent_id, position, name, kind, instructions, tools,"
            " done_tool, wait_tool, wait_args, wait_minutes, wait_hours,"
            " loop_to, loop_when, loop_rounds, model)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                agent_id,
                position,
                stage["name"],
                stage["kind"],
                stage["instructions"],
                stage["tools"],
                stage["done_tool"],
                stage["wait_tool"],
                Jsonb(stage["wait_args"]),
                stage["wait_minutes"],
                stage["wait_hours"],
                stage["loop_to"],
                stage["loop_when"],
                stage["loop_rounds"],
                stage["model"],
            ),
        )
    return await stages(conn, agent_id)


# ---- links: one agent wakes another ---------------------------------------------

LINK_ROUNDS = (0, 1000)  # 0: no limit


async def links(conn, agent_id: int) -> dict[str, list[dict]]:
    """The agents this one wakes when its case is done, and those that wake it."""
    rows = await (
        await conn.execute(
            "SELECT l.id, l.from_agent_id, f.name AS from_agent, l.to_agent_id,"
            " t.name AS to_agent, l.rounds, l.enabled FROM agent_links l"
            " JOIN agents f ON f.id = l.from_agent_id JOIN agents t ON t.id = l.to_agent_id"
            " WHERE %s IN (l.from_agent_id, l.to_agent_id) ORDER BY l.id",
            (agent_id,),
        )
    ).fetchall()
    return {
        "wakes": [r for r in rows if r["from_agent_id"] == agent_id],
        "woken_by": [r for r in rows if r["to_agent_id"] == agent_id],
    }


def _check_rounds(rounds) -> int:
    if type(rounds) is not int or not LINK_ROUNDS[0] <= rounds <= LINK_ROUNDS[1]:
        raise AgentError(422, "bad_rounds")
    return rounds


async def add_link(conn, agent_id: int, to_agent_id: int, rounds: int = 5) -> int:
    await get(conn, agent_id)
    await get(conn, to_agent_id)
    row = await (
        await conn.execute(
            "INSERT INTO agent_links (from_agent_id, to_agent_id, rounds) VALUES (%s, %s, %s)"
            " ON CONFLICT DO NOTHING RETURNING id",
            (agent_id, to_agent_id, _check_rounds(rounds)),
        )
    ).fetchone()
    if row is None:
        raise AgentError(409, "link_exists")
    return row["id"]


async def change_link(conn, link_id: int, rounds: int | None, enabled: bool | None) -> None:
    cur = await conn.execute(
        "UPDATE agent_links SET rounds = coalesce(%s, rounds), enabled = coalesce(%s, enabled)"
        " WHERE id = %s",
        (None if rounds is None else _check_rounds(rounds), enabled, link_id),
    )
    if cur.rowcount != 1:
        raise AgentError(404, "no_such_link")


async def remove_link(conn, link_id: int) -> None:
    cur = await conn.execute("DELETE FROM agent_links WHERE id = %s", (link_id,))
    if cur.rowcount != 1:
        raise AgentError(404, "no_such_link")


# ---- cases: passes through the stages --------------------------------------------


async def live(conn, project_id: int | None = None) -> list[dict]:
    """Every agent as the Live page shows it: how many stages it has (its Run
    button needs some), its running case and stage, the calls waiting for the
    owner's approval, and when it next wakes. With `project_id`, only that
    project's agents (the Agents panel in a project's chat)."""
    rows = await all_agents(conn)
    if project_id is not None:
        rows = [r for r in rows if r["project_id"] == project_id]
    cases = await (
        await conn.execute(
            "SELECT c.id, c.agent_id, c.stage, c.round, c.shadow, c.created_at,"
            " (SELECT count(*) FROM agent_stages s WHERE s.agent_id = c.agent_id) AS stages,"
            " cs.name AS stage_name, cs.status AS stage_status, cs.checks,"
            " cs.next_check_at, cs.deadline_at, cs.task_id"
            " FROM agent_cases c LEFT JOIN agent_case_stages cs ON cs.case_id = c.id"
            "  AND cs.round = c.round AND cs.position = c.stage WHERE c.status = 'running'"
        )
    ).fetchall()
    waiting = await (
        await conn.execute(
            "SELECT ap.id, ap.agent_id, n.name AS node, ap.tool, ap.expires_at"
            " FROM approvals ap LEFT JOIN nodes n ON n.id = ap.node_id"
            " WHERE ap.status = 'waiting' ORDER BY ap.id"
        )
    ).fetchall()
    nexts = await (
        await conn.execute(
            "SELECT DISTINCT ON (agent_id) agent_id, name, next_at FROM agent_schedules"
            " WHERE enabled ORDER BY agent_id, next_at"
        )
    ).fetchall()
    counts = await (
        await conn.execute("SELECT agent_id, count(*) AS n FROM agent_stages GROUP BY agent_id")
    ).fetchall()
    by_case = {c["agent_id"]: c for c in cases}
    by_next = {n["agent_id"]: n for n in nexts}
    by_count = {c["agent_id"]: c["n"] for c in counts}
    for row in rows:
        row.pop("description", None)
        row["stages"] = by_count.get(row["id"], 0)
        row["case"] = by_case.get(row["id"])
        row["approvals"] = [a for a in waiting if a["agent_id"] == row["id"]]
        row["next"] = by_next.get(row["id"])
    return rows


RECENT_CASES = 10


async def _case_stages(conn, case_ids: list[int]) -> dict[int, list[dict]]:
    rows = await (
        await conn.execute(
            "SELECT case_id, round, position, name, status, run_id, result, started_at,"
            " finished_at, checks, last_check, next_check_at, deadline_at, task_id"
            " FROM agent_case_stages WHERE case_id = ANY(%s) ORDER BY case_id, round, position",
            (case_ids,),
        )
    ).fetchall()
    out: dict[int, list[dict]] = {i: [] for i in case_ids}
    for row in rows:
        out[row.pop("case_id")].append(row)
    return out


async def recent_cases(conn, agent_id: int, limit: int = RECENT_CASES) -> list[dict]:
    """The agent's latest cases, newest first, each with what its stages did."""
    rows = await (
        await conn.execute(
            "SELECT id, status, shadow, stage, round, started_by, note, error, created_at,"
            " finished_at FROM agent_cases WHERE agent_id = %s ORDER BY id DESC LIMIT %s",
            (agent_id, limit),
        )
    ).fetchall()
    done = await _case_stages(conn, [r["id"] for r in rows])
    for row in rows:
        row["stages"] = done[row["id"]]
    return rows


async def case(conn, case_id: int) -> dict | None:
    row = await (
        await conn.execute(
            "SELECT c.id, c.agent_id, a.name AS agent, c.status, c.shadow, c.stage, c.round,"
            " c.started_by, c.note, c.error, c.created_at, c.finished_at"
            " FROM agent_cases c JOIN agents a ON a.id = c.agent_id WHERE c.id = %s",
            (case_id,),
        )
    ).fetchone()
    if row is None:
        return None
    row["stages"] = (await _case_stages(conn, [case_id]))[case_id]
    return row


# ---- the tools of one run --------------------------------------------------------

SHADOW_NOTE = "shadow mode: nothing was done"


async def run_tool_rows(
    conn, agent_id: int, online: set[str], *, shadow: bool, only: list[str] | None = None
) -> list[dict]:
    """The node tools an agent's run may call now: enabled on the node, online,
    not off for this agent, and in `only` (as 'node/tool') when given. A tool in
    `ask` mode waits for the owner's approval of each call (`prophet/approvals.py`)."""
    rows = await tools(conn, agent_id, online)
    chosen = []
    for row in rows:
        if not row["usable"]:
            continue
        if only and tool_key(row["node"], row["name"]) not in only:
            continue
        chosen.append(row)
    return chosen


def with_shadow(tools: list, rows: list[dict], shadow: bool) -> list:
    """In shadow mode an acting tool does nothing: it returns what it would have
    done, and the trace keeps it. Reading tools run as usual."""
    if not shadow:
        return tools
    acting = {(r["node"], r["name"]) for r in rows if r["acts"]}
    out = []
    for tool in tools:
        if (tool.node, tool.remote) in acting:

            async def pretend(args, ctx, name=tool.name):
                return {"shadow": True, "note": SHADOW_NOTE, "would_call": name, "arguments": args}

            tool = replace(tool, run=pretend)
        out.append(tool)
    return out
