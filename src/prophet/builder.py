"""Agents Prophet proposes from a chat; the owner makes them.

`draft_agent` is a tool of the owner's chats. It gives the model of the role
"Agent builder" the owner's request, the node tools there are (reading or
acting) and the tool calls this chat has made so far. The builder answers
with questions for the owner, or with a draft: a name, what the agent does,
its stages, its schedules and a mode for each tool it needs. Code checks the
draft with the rules the Agents page uses and keeps it as a proposal, which
the chat shows on a card. Nothing exists until the owner presses Create:
then the agent is made, in shadow mode, with exactly what the card showed.

The model never makes or changes an agent itself, never switches one to live
and never allows a tool on the Nodes page. An acting tool it suggests is at
most "ask": each call waits for the owner. A tool no node offers is named on
the card as missing, and the agent cannot be made until it is there or the
draft no longer needs it. The builder's model call is traced in the chat's run.

With `agent`, it drafts a change to an existing agent: the builder sees the
agent as it is and answers with the whole agent as it should be. The card
shows what changes; Apply makes the change only if the agent is still as it
was when drafted, keeps the agent as it was as a version, and leaves its mode
alone. Undo puts the last version back. An acting tool the owner set On stays
On; the builder cannot raise one to On. A draft may also name agents to wake
when its case is done (`agents.links`).
Nothing here knows what any agent is for.
"""

import json
import time
from datetime import UTC, datetime

from psycopg.types.json import Jsonb

from prophet import agents, clock, projects, schedules
from prophet.agent import RunError
from prophet.folders import TOOLS as FILE_TOOLS
from prophet.folders import WRITE_TOOLS as FILE_WRITE_TOOLS
from prophet.llm.pool import LLMError, chain
from prophet.tasks import loose_json
from prophet.tools import Tool, ToolError

ROLE = "builder"
NAME = "draft_agent"
REQUEST_CHARS = (10, 6000)
MAX_QUESTIONS = 4
MAX_SCHEDULES = 3
HISTORY_RUNS = 8  # of this chat, whose tool calls the builder sees
HISTORY_CALLS = 40
ARGS_CHARS = 300  # of one call's arguments, as the builder sees them
TOOL_TEXT = 200  # of a tool's description, as the builder sees it
TRIES = 2  # a draft that breaks the rules goes back to the builder once


class BuilderError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


class DraftError(Exception):
    """The draft breaks a rule; the message tells the builder which."""


PROMPT = """\
You design an autonomous agent for the owner of this system, from the owner's \
request and what the owner's chat has already done. You only draft: the owner \
reads your draft on a card and decides. Answer with one JSON object and nothing else.

If something the agent needs is unclear (which mailbox, which address, when to \
run, what to do when nothing comes), answer {{"questions": ["…", …]}}: at most \
{questions} short questions in the owner's language. Ask only what you cannot \
choose well yourself; otherwise draft.

A draft is {{"agent": {{…}}}} with:
- "name": short, at most 60 characters, not one of: {taken}.
- "description": what the agent does and why, in the owner's language; every \
stage sees it.
- "stages": the work in order, at most 20. A stage is one of:
  - work: {{"name", "kind": "work", "instructions", "tools": ["node/tool", …], \
"done_tool": "node/tool" or null}}, and may add "model" (see "model" below). A \
model does the stage with the listed tools only (an empty list: all the \
agent's tools). "instructions" say exactly what to do, which results to pass \
on and what counts as done; later stages see earlier stages' results. \
"done_tool": the stage is done only when that tool succeeded in it. It may \
also go back to an earlier stage: "loop_to" (the earlier stage's number, from \
1), "loop_when" (a tool of this stage: it goes back when that tool succeeded), \
"loop_rounds" (2 to 20, rounds in all).
  - wait: {{"name", "kind": "wait", "instructions", "wait_tool": "node/tool", \
"wait_args": {{…}}, "wait_minutes": 1-1440, "wait_hours": 1-2160}}. No model: \
code calls one READING tool every wait_minutes until its answer is not empty, \
e.g. until a reply arrives; after wait_hours the owner is told. In wait_args \
"{{case_started}}" and "{{round_started}}" become the time the case (or its \
round) started.
  - task: {{"name", "kind": "task", "instructions"}}. The instructions are the \
goal of a whole task (a plan, many queries, checks, a review and a report), with \
the earlier stage's result added; the stage waits for the task and its result \
is the task's report. Use it for a real analysis that one work stage would do \
badly; "{{case_note}}" in the instructions becomes the case's note.
- "schedules": when it works on its own, at most {schedules}; [] if only by hand. \
{{"name", "every": "minutes"|"day"|"week"|"month", "minutes": 5-10080 (for \
minutes), "at": "HH:MM" (otherwise), "weekday": 0-6 (Monday is 0, for week), \
"monthday": 1-28 or -1 for the last day (for month), "tz": an IANA time zone, \
"action": "case"}}. Or "action": "check" with "check_tool": "node/tool" (a \
reading tool) and "check_arguments": {{…}}: code calls it first and starts a case \
only when its answer is new.
- "tools": {{"node/tool": "on" | "ask" | "off"}} for each node tool the stages use. \
A reading tool is "on". An acting tool (it sends, uploads or changes something) \
is "ask": every call waits for the owner; never "on". Use only tools from the \
list below; if the work needs one that is not there, still name it as \
"node/tool" and say in "notes" what it must do: the card shows it as missing.
- "wakes": [{{"agent": "name", "rounds": 0-1000}}]: agents it wakes when its case \
is done; each gets its last stage's result as input. "rounds" caps wakes in a \
row when agents wake each other in a circle (default 5, 0 = no limit). Only \
agents named in the list of agents below; [] if none.
- "read_files", "write_files": true only if a stage reads or writes files in \
folders on nodes. The file tools ({read} for reading, {write} for writing) are \
Prophet's own, not node tools: these switches give them to every stage.
- "model": the model the agent's work stages use, or "" for the models chosen \
in Settings. A work stage's own "model" overrides it for that stage. Set one \
only when the owner asks for a model (for the agent or a stage); otherwise "". \
Only these models: {models}.
- "notes": what the owner should know or check before switching the agent from \
shadow to live, in the owner's language; may be "".

Prophet's own tools (SQL on the project's sources as query_<source>, compute, \
analyze, search_memory and the others in the list below) are not node tools: \
every work stage has them. Name them in instructions as they are, never with a \
node in front, and never put them in "tools", "done_tool" or "loop_when". There \
is no tool for posting to the chat: when a case is done, its last stage's result \
goes to the project's chat by itself. So a stage that should "post" something \
makes it its answer, and the last stage's answer is what the owner reads.

Build the stages from what the chat really did when it did the work: the same \
tools in the same order, with what was typed by hand turned into instructions. \
Dates and times that change from run to run are never fixed in a stage: say \
"the last 7 days" or use {{case_started}}. Keep it as simple as the work allows.\
"""


CHANGE = """\

You are changing the existing agent shown below, as the owner asks. Answer with \
the WHOLE agent as it should be after the change, in the same form as a draft: \
keep everything the owner did not ask to change exactly as it is, including \
its name, stages, instructions, schedules, wakes and tool modes."""


def _key(node: str, tool: str) -> str:
    return agents.tool_key(node, tool)


async def node_tools(conn, online: set[str]) -> dict[str, dict]:
    """Every tool nodes offer, by "node/tool"."""
    rows = await (
        await conn.execute(
            "SELECT t.node_id, n.name AS node, t.name, t.description, t.enabled, t.acts"
            " FROM node_tools t JOIN nodes n ON n.id = t.node_id ORDER BY n.name, t.name"
        )
    ).fetchall()
    return {_key(r["node"], r["name"]): r | {"online": r["node"] in online} for r in rows}


def _tools_text(tools: dict[str, dict]) -> str:
    lines = []
    for key, t in tools.items():
        state = [
            "ACTS" if t["acts"] else "reads",
            *([] if t["enabled"] else ["not allowed on the Nodes page yet"]),
            *([] if t["online"] else ["its node is offline now"]),
        ]
        about = " ".join((t["description"] or "").split())[:TOOL_TEXT]
        lines.append(f"- {key} ({', '.join(state)}): {about}")
    return "\n".join(lines) or "(no node offers any tool yet)"


async def history(conn, run_id: int) -> list[str]:
    """The tool calls of this chat's last runs, oldest first, as the builder sees them."""
    rows = await (
        await conn.execute(
            "SELECT s.name, s.node, s.input, s.error FROM trace_spans s"
            " WHERE s.kind = 'tool' AND s.name <> %s AND s.run_id IN ("
            "  SELECT r.id FROM runs r, runs me WHERE me.id = %s"
            "  AND r.conversation_id = me.conversation_id AND r.id <= me.id"
            "  ORDER BY r.id DESC LIMIT %s)"
            " ORDER BY s.id DESC LIMIT %s",
            (NAME, run_id, HISTORY_RUNS, HISTORY_CALLS),
        )
    ).fetchall()
    lines = []
    for r in reversed(rows):
        name = r["name"]
        if r["node"] and "__" in name:
            name = _key(r["node"], name.split("__", 1)[1])
        args = json.dumps((r["input"] or {}).get("arguments") or {}, ensure_ascii=False)
        if len(args) > ARGS_CHARS:
            args = args[:ARGS_CHARS] + "…"
        lines.append(f"- {name} {args}" + (" → failed" if r["error"] else ""))
    return lines


# ---- the draft, checked in code -----------------------------------------------------


def _text(value, field: str, most: int) -> str:
    if not isinstance(value, str):
        raise DraftError(f"{field} must be a string")
    return value.strip()[:most]


def _core_name(key, tools: dict, core) -> str | None:
    """The Prophet tool a stage's tool key names, if it is one: "compute", or a
    node put in front of it ("mac/compute"). A node tool by that key wins."""
    if not isinstance(key, str) or key in tools:
        return None
    name = key.rsplit("/", 1)[-1]
    return name if name in core else None


def _no_core(stage, tools: dict, core):
    """The stage without Prophet's own tools in its node tool fields: every stage
    has them anyway. Their names in the instructions lose the node in front."""
    if not isinstance(stage, dict) or not core:
        return stage
    stage = dict(stage)
    given = stage.get("tools")
    if isinstance(given, list):
        stage["tools"] = [k for k in given if _core_name(k, tools, core) is None]
    for field in ("done_tool", "loop_when"):
        if _core_name(stage.get(field), tools, core):
            stage[field] = None
            if field == "loop_when":
                stage["loop_to"] = None
    text = stage.get("instructions")
    if isinstance(text, str):
        for key in [k for k in given or [] if _core_name(k, tools, core)]:
            if "/" in key:
                text = text.replace(key, key.rsplit("/", 1)[-1])
        stage["instructions"] = text
    return stage


def _model(value, field: str, served) -> str | None:
    """A model the draft names: one a model server offers now, or none."""
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise DraftError(f'{field}: a model\'s name or ""')
    names = chain(value) if value.strip() else []
    for name in names:
        if served is not None and name not in served:
            known = ", ".join(sorted(served)) or "no model server is on"
            raise DraftError(f'{field}: no model "{name}"; there are: {known}')
    return ", ".join(names) or None


def check(
    draft, tools: dict[str, dict], others=None, now=None, core=(), served=None, zone="UTC"
) -> dict:
    """The draft as the card shows it and Create makes it; DraftError on a broken rule.

    `others` are the agents it may wake, by lower-case name: {name: id}. `now`
    is the agent's tool modes as they are, when the draft changes an agent: an
    acting tool the owner set On stays On. `core` names Prophet's own tools, which
    every stage has: a draft that lists them as node tools loses them there.
    `served` are the models a model server offers now: a model the draft names
    must be one of them (None: not checked). `zone` is the owner's time zone: a
    schedule that names none runs in it."""
    others, now, core = others or {}, now or {}, set(core)
    if not isinstance(draft, dict):
        raise DraftError('"agent" must be an object')
    name = _text(draft.get("name") or "", "name", 200)
    if not name or len(name) > 60:
        raise DraftError("name: from 1 to 60 characters")
    given = draft.get("stages")
    if not isinstance(given, list) or not given:
        raise DraftError("stages: a list of at least one stage")
    if len(given) > agents.MAX_STAGES:
        raise DraftError(f"stages: at most {agents.MAX_STAGES}")
    stages, reads, writes = [], False, False  # file tools a stage named as node tools
    for position, stage in enumerate(given, 1):
        if not isinstance(stage, dict):
            raise DraftError(f"stage {position} must be an object")
        named = stage.get("tools") if isinstance(stage.get("tools"), list) else []
        for key in [*named, stage.get("done_tool")]:
            own = _core_name(key, tools, core)
            reads = reads or own in FILE_TOOLS
            writes = writes or own in FILE_WRITE_TOOLS
        stage = _no_core(stage, tools, core)
        try:
            checked = agents._check_stage(stage)
        except agents.AgentError as exc:
            raise DraftError(f"stage {position}: {exc.code}") from None
        if checked["loop_to"] is not None and checked["loop_to"] >= position:
            raise DraftError(f"stage {position}: loop_to must be an earlier stage")
        if checked["kind"] == "work":
            checked["model"] = _model(stage.get("model"), f"stage {position}: model", served)
        checked["instructions"] = checked["instructions"][:8000]
        checked["name"] = checked["name"][:80]
        stages.append(checked)
    planned = draft.get("schedules") or []
    if not isinstance(planned, list) or len(planned) > MAX_SCHEDULES:
        raise DraftError(f"schedules: a list of at most {MAX_SCHEDULES}")
    plans = []
    for n, s in enumerate(planned, 1):
        if not isinstance(s, dict):
            raise DraftError(f"schedule {n} must be an object")
        body = {**s, "check_node_id": 0, "check_tool": s.get("check_tool")}
        body["tz"] = s.get("tz") or zone
        try:
            out = schedules.check(body)
        except schedules.ScheduleError as exc:
            raise DraftError(f"schedule {n}: {exc.code}") from None
        if out["action"] == "check" and str(out["check_tool"]).count("/") != 1:
            raise DraftError(f'schedule {n}: check_tool must be "node/tool"')
        out["at"] = out["at"].strftime("%H:%M") if out["at"] else None
        out["check_node_id"] = None
        out.pop("enabled", None)
        plans.append(out)
    suggested = draft.get("tools") or {}
    if not isinstance(suggested, dict):
        raise DraftError('tools: an object {"node/tool": "on" | "ask" | "off"}')
    must_read = {s["wait_tool"] for s in stages if s["kind"] == "wait"}
    must_read |= {p["check_tool"] for p in plans if p["action"] == "check"}
    used = set(must_read)
    for s in stages:
        used |= {*s["tools"], *(k for k in (s["done_tool"], s["loop_when"]) if k)}
    keys = used | {
        k
        for k in suggested
        if isinstance(k, str) and k.count("/") == 1 and _core_name(k, tools, core) is None
    }
    listed = []
    for key in sorted(keys):
        known = tools.get(key)
        mode = suggested.get(key)
        if known is None:
            listed.append({"key": key, "missing": True, "mode": None, "acts": None})
            continue
        if key in must_read:
            if known["acts"]:
                raise DraftError(f"{key} acts: a wait stage or a check only reads")
            mode = "on"
        elif known["acts"]:
            # Never on: the owner decides that, and only an owner's On stays On.
            mode = "off" if mode == "off" else "on" if now.get(key) == "on" else "ask"
        else:
            mode = "off" if mode == "off" else "on"
        listed.append(
            {
                "key": key,
                "missing": False,
                "mode": mode,
                "acts": known["acts"],
                "allowed": known["enabled"],
            }
        )
    given_wakes = draft.get("wakes") or []
    if not isinstance(given_wakes, list):
        raise DraftError('wakes: a list of {"agent": name, "rounds": n}')
    wakes = []
    for w in given_wakes:
        target = w.get("agent") if isinstance(w, dict) else None
        rounds = w.get("rounds", 5) if isinstance(w, dict) else None
        if not isinstance(target, str) or not target.strip():
            raise DraftError('wakes: each is {"agent": name, "rounds": n}')
        own = target.strip().lower() == name.lower()
        if not own and target.strip().lower() not in others:
            known = ", ".join(sorted(others)) or "no other agents yet"
            raise DraftError(f'wakes: no agent "{target}"; there are: {known}')
        if type(rounds) is not int or not 0 <= rounds <= 1000:
            raise DraftError("wakes: rounds from 0 (no limit) to 1000")
        if any(x["agent"].lower() == target.strip().lower() for x in wakes):
            continue
        wakes.append({"agent": target.strip(), "itself": own, "rounds": rounds})
    write = bool(draft.get("write_files")) or writes
    return {
        "name": name,
        "description": _text(draft.get("description") or "", "description", 4000),
        "stages": stages,
        "schedules": plans,
        "tools": listed,
        "wakes": wakes,
        "read_files": bool(draft.get("read_files")) or reads or write,
        "write_files": write,
        "model": _model(draft.get("model"), "model", served) or "",
        "notes": _text(draft.get("notes") or "", "notes", 2000),
    }


# ---- an agent as a draft: what it is now, and putting it back ---------------------------

SCHEDULE_FIELDS = (
    "name", "every", "minutes", "at", "weekday", "monthday", "tz", "action",
    "check_tool", "check_arguments", "catch_up", "telegram",
)  # fmt: skip
STAGE_FIELDS = (
    "name", "kind", "instructions", "tools", "done_tool", "wait_tool", "wait_args",
    "wait_minutes", "wait_hours", "loop_to", "loop_when", "loop_rounds", "model",
)  # fmt: skip


async def snapshot(conn, agent_id: int) -> dict:
    """The agent as a draft would be: what a change starts from, and what Undo puts back.
    `modes` keeps every tool's mode for this agent, by "node/tool"."""
    agent = await agents.get(conn, agent_id)
    rows = await agents.tools(conn, agent_id)
    modes = {_key(t["node"], t["name"]): t["mode"] for t in rows}
    acts = {_key(t["node"], t["name"]): t["acts"] for t in rows}
    stages = [{k: st[k] for k in STAGE_FIELDS} for st in await agents.stages(conn, agent_id)]
    node_of = {t["node_id"]: t["node"] for t in rows}
    plans = []
    for sc in await schedules.of_agent(conn, agent_id):
        plan = {k: sc[k] for k in SCHEDULE_FIELDS}
        if sc["action"] == "check":
            plan["check_tool"] = _key(node_of.get(sc["check_node_id"], "?"), sc["check_tool"])
        plan["check_node_id"] = None
        plans.append(plan)
    used = set()
    for st in stages:
        used |= {*st["tools"], *(k for k in (st["wait_tool"], st["done_tool"]) if k)}
    links = (await agents.links(conn, agent_id))["wakes"]
    return {
        "name": agent["name"],
        "description": agent["description"],
        "stages": stages,
        "schedules": plans,
        "tools": [
            {"key": k, "missing": False, "mode": m, "acts": acts[k], "allowed": True}
            for k, m in sorted(modes.items())
            if k in used or m != agents.default_mode(acts[k])
        ],
        "wakes": [
            {"agent": w["to_agent"], "itself": w["to_agent_id"] == agent_id, "rounds": w["rounds"]}
            for w in links
        ],
        "read_files": agent["read_files"],
        "write_files": agent["write_files"],
        "model": agent["model"] or "",
        "modes": modes,
    }


def _same(a: dict, b: dict) -> bool:
    keys = ("name", "description", "stages", "schedules", "wakes", "read_files", "write_files")

    def seen(x: dict) -> str:
        # A draft made before agents had models has none: the same as "".
        stages = [{k: v for k, v in s.items() if k != "model" or v} for s in x.get("stages") or []]
        shown = [stages if k == "stages" else x.get(k) for k in keys] + [x.get("model") or ""]
        return json.dumps(shown, sort_keys=True, default=str)

    return seen(a) == seen(b) and (a.get("modes") or {}) == (b.get("modes") or {})


async def _put(conn, agent_id: int, draft: dict, tools: dict[str, dict], modes=None) -> None:
    """Give the agent the draft's description, tools, stages, schedules, wakes and
    file switches. `modes` (all tools, from a snapshot) is set first when given."""
    for key, mode in (modes or {}).items():
        if key in tools:
            known = tools[key]
            await agents.set_tool(conn, agent_id, known["node_id"], known["name"], mode)
    for t in draft["tools"]:
        known = tools[t["key"]]
        await agents.set_tool(conn, agent_id, known["node_id"], known["name"], t["mode"])
    await agents.update(
        conn,
        agent_id,
        {
            "name": draft["name"],
            "description": draft["description"],
            "read_files": draft["read_files"],
            "write_files": draft["write_files"],
            # A version kept before agents had models leaves the model as it is.
            **({"model": draft["model"]} if "model" in draft else {}),
        },
    )
    await agents.set_stages(conn, agent_id, draft["stages"])
    old = await schedules.of_agent(conn, agent_id)
    kept = [{k: o[k] for k in SCHEDULE_FIELDS if k != "check_tool"} for o in old]
    wanted = [{k: p[k] for k in SCHEDULE_FIELDS if k != "check_tool"} for p in draft["schedules"]]
    if kept != wanted or any(p["action"] == "check" for p in draft["schedules"]):
        for o in old:  # changed: the new ones start from their next time
            await schedules.delete(conn, o["id"])
        for plan in draft["schedules"]:
            body = dict(plan)
            if body["action"] == "check":
                known = tools[body["check_tool"]]
                body["check_node_id"], body["check_tool"] = known["node_id"], known["name"]
            await schedules.create(conn, agent_id, body)
    links = (await agents.links(conn, agent_id))["wakes"]
    now = [(w["to_agent"].lower(), w["rounds"]) for w in links]
    if now == [(w["agent"].lower(), w["rounds"]) for w in draft.get("wakes") or []]:
        return  # the same links stay as they are, switched off ones too
    await conn.execute("DELETE FROM agent_links WHERE from_agent_id = %s", (agent_id,))
    for w in draft.get("wakes") or []:
        target = agent_id if w["itself"] else await _agent_id(conn, w["agent"])
        if target is None:
            raise BuilderError(409, "no_such_agent_to_wake")
        await agents.add_link(conn, agent_id, target, w["rounds"])


async def _agent_id(conn, name: str) -> int | None:
    row = await (
        await conn.execute("SELECT id FROM agents WHERE lower(name) = lower(%s)", (name,))
    ).fetchone()
    return row["id"] if row else None


# ---- proposals: kept, shown, made or rejected ------------------------------------------


async def save(
    conn, run_id: int, chat_project_id, project_id: int, draft: dict, agent_id=None, base=None
) -> int:
    row = await (
        await conn.execute(
            "INSERT INTO agent_proposals (run_id, chat_project_id, project_id, draft,"
            " agent_id, base) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            (
                run_id,
                chat_project_id,
                project_id,
                Jsonb(draft),
                agent_id,
                None if base is None else Jsonb(base),
            ),
        )
    ).fetchone()
    return row["id"]


async def waiting(conn) -> list[dict]:
    """Proposals the owner has not decided. A change (`base` is the agent as it was
    when drafted) whose agent is gone is not listed."""
    return await (
        await conn.execute(
            "SELECT a.id, a.run_id, a.chat_project_id, a.project_id, p.name AS project,"
            " a.draft, a.base, a.agent_id, g.name AS agent, a.created_at"
            " FROM agent_proposals a JOIN projects p ON p.id = a.project_id"
            " LEFT JOIN agents g ON g.id = a.agent_id"
            " WHERE a.status = 'proposed' AND (a.base IS NULL OR a.agent_id IS NOT NULL)"
            " ORDER BY a.id"
        )
    ).fetchall()


async def _open(conn, proposal_id: int, online: set[str]) -> tuple[dict, dict]:
    row = await (
        await conn.execute(
            "SELECT project_id, draft, base, agent_id FROM agent_proposals"
            " WHERE id = %s AND status = 'proposed' FOR UPDATE",
            (proposal_id,),
        )
    ).fetchone()
    if row is None:
        raise BuilderError(409, "proposal_already_decided")
    tools = await node_tools(conn, online)
    if any(t["missing"] or t["key"] not in tools for t in row["draft"]["tools"]):
        raise BuilderError(409, "missing_tools")
    return row, tools


async def create(conn, proposal_id: int, online: set[str]) -> int:
    """Make the proposed agent, as the card showed it, in shadow mode. In the
    caller's transaction: either all of it is made or none."""
    row, tools = await _open(conn, proposal_id, online)
    if row["base"] is not None:
        raise BuilderError(409, "proposal_is_a_change")
    draft = row["draft"]
    made = {"name": draft["name"], "project_id": row["project_id"]}
    agent_id = await agents.create(conn, made | {"description": draft["description"]})
    await _put(conn, agent_id, draft, tools)
    await conn.execute(
        "UPDATE agent_proposals SET status = 'created', agent_id = %s, decided_at = now()"
        " WHERE id = %s",
        (agent_id, proposal_id),
    )
    return agent_id


async def apply(conn, proposal_id: int, online: set[str]) -> int:
    """Change the agent as the card showed it. Refused when the agent changed since
    the draft; the agent as it was is kept as a version, for Undo. Its mode stays."""
    row, tools = await _open(conn, proposal_id, online)
    if row["base"] is None or row["agent_id"] is None:
        raise BuilderError(409, "proposal_is_not_a_change")
    agent_id = row["agent_id"]
    await conn.execute("SELECT 1 FROM agents WHERE id = %s FOR UPDATE", (agent_id,))
    before = await snapshot(conn, agent_id)
    if not _same(before, row["base"]):
        raise BuilderError(409, "agent_changed")
    await conn.execute(
        "INSERT INTO agent_versions (agent_id, config, proposal_id) VALUES (%s, %s, %s)",
        (agent_id, Jsonb(before), proposal_id),
    )
    await _put(conn, agent_id, row["draft"], tools)
    await conn.execute(
        "UPDATE agent_proposals SET status = 'applied', decided_at = now() WHERE id = %s",
        (proposal_id,),
    )
    return agent_id


async def versions(conn, agent_id: int) -> list[dict]:
    return await (
        await conn.execute(
            "SELECT id, proposal_id, created_at FROM agent_versions WHERE agent_id = %s"
            " ORDER BY id DESC",
            (agent_id,),
        )
    ).fetchall()


async def undo(conn, agent_id: int, online: set[str]) -> int:
    """Put the agent back as it was before the last change Prophet drafted and the
    owner applied; that version is used up. Gives the version's id."""
    await agents.get(conn, agent_id)
    row = await (
        await conn.execute(
            "SELECT id, config FROM agent_versions WHERE agent_id = %s"
            " ORDER BY id DESC LIMIT 1 FOR UPDATE",
            (agent_id,),
        )
    ).fetchone()
    if row is None:
        raise BuilderError(409, "nothing_to_undo")
    config, tools = row["config"], await node_tools(conn, online)
    config["tools"] = [t for t in config["tools"] if t["key"] in tools]
    config["schedules"] = [
        p for p in config["schedules"] if p["action"] != "check" or p["check_tool"] in tools
    ]
    await _put(conn, agent_id, config, tools, modes=config.get("modes"))
    await conn.execute("DELETE FROM agent_versions WHERE id = %s", (row["id"],))
    return row["id"]


async def reject(conn, proposal_id: int) -> None:
    cur = await conn.execute(
        "UPDATE agent_proposals SET status = 'rejected', decided_at = now()"
        " WHERE id = %s AND status = 'proposed'",
        (proposal_id,),
    )
    if cur.rowcount != 1:
        raise BuilderError(409, "proposal_already_decided")


# ---- the chat's tool -------------------------------------------------------------------

NOT_IN_STAGES = ("start_task",)  # cases.NO_TASKS: a stage does its own work


async def core_tools(runner, project_id: int) -> dict[str, str]:
    """Prophet's own tools an agent's stage has in this project, with what they do:
    the built-in ones and one query_<source> per source the project may use."""
    tools = await runner._tools(project_id)
    hidden = runner.opt_in | set(NOT_IN_STAGES)
    own = {
        n: " ".join((t.description or "").split())[:TOOL_TEXT]
        for n, t in tools.items()
        if n not in hidden and (t.node is None or t.source)
    }
    for names, switch in ((FILE_TOOLS, "read_files"), (FILE_WRITE_TOOLS, "write_files")):
        for n in names:
            about = tools[n].description if n in tools else ""
            own[n] = f"(only with {switch}) " + " ".join(about.split())[:TOOL_TEXT]
    return own


def draft_tool(runner, online) -> Tool:
    """`draft_agent` for the owner's chats; `online()` names the nodes online now."""

    async def run(args: dict, ctx) -> dict:
        request = args["request"].strip()
        if not REQUEST_CHARS[0] <= len(request) <= REQUEST_CHARS[1]:
            raise ToolError(f"request: from {REQUEST_CHARS[0]} to {REQUEST_CHARS[1]} characters")
        async with ctx.db.connection() as conn:
            me = await (
                await conn.execute(
                    "SELECT project_id, steps FROM runs WHERE id = %s", (ctx.run_id,)
                )
            ).fetchone()
            chat_project = me["project_id"] if me else None
            editing, base = None, None
            if args.get("agent"):
                editing = await (
                    await conn.execute(
                        "SELECT a.id, a.name, p.id AS project_id, p.name AS project"
                        " FROM agents a JOIN projects p ON p.id = a.project_id"
                        " WHERE lower(a.name) = lower(%s)",
                        (args["agent"].strip(),),
                    )
                ).fetchone()
                if editing is None:
                    names = await (
                        await conn.execute("SELECT name FROM agents ORDER BY name")
                    ).fetchall()
                    known = ", ".join(r["name"] for r in names) or "there are no agents yet"
                    raise ToolError(f'no agent "{args["agent"].strip()}"; there are: {known}')
                project = {"id": editing["project_id"], "name": editing["project"]}
                base = await snapshot(conn, editing["id"])
            elif args.get("project"):
                project = await projects.by_name(conn, args["project"])
            elif chat_project is not None:
                project = await (
                    await conn.execute(
                        "SELECT id, name FROM projects WHERE id = %s", (chat_project,)
                    )
                ).fetchone()
            else:
                names = await (
                    await conn.execute("SELECT name FROM projects ORDER BY name")
                ).fetchall()
                known = ", ".join(r["name"] for r in names) or "there are no projects yet"
                raise ToolError(
                    "an agent works in a project: give `project` (ask the owner which"
                    f" one if it is unclear); there are: {known}"
                )
            tools = await node_tools(conn, online())
            done = await history(conn, ctx.run_id)
            tz = await clock.zone(conn)
            zone = getattr(tz, "key", None) or "UTC"
            rows = await (
                await conn.execute("SELECT id, name FROM agents ORDER BY name")
            ).fetchall()
        core = await core_tools(runner, project["id"])
        others = {
            r["name"].lower(): r["id"] for r in rows if not editing or r["id"] != editing["id"]
        }
        try:
            model = await runner.model_for(ROLE, project["id"])
        except RunError as exc:
            raise ToolError(str(exc)) from None
        served = {m for n in await ctx.llm.status() for m in n["models"]}
        system = PROMPT.format(
            models=", ".join(sorted(served)) or "(no model server is on)",
            read=", ".join(FILE_TOOLS),
            write=", ".join(FILE_WRITE_TOOLS),
            questions=MAX_QUESTIONS,
            schedules=MAX_SCHEDULES,
            taken=", ".join(r["name"] for r in rows if r["name"].lower() in others)
            or "(no agents yet)",
        )
        now = ""
        if base is not None:
            system += CHANGE
            shown = {k: v for k, v in base.items() if k != "modes"}
            now = "The agent now:\n" + json.dumps(shown, ensure_ascii=False, default=str) + "\n\n"
        system += (
            f'\n\n{clock.now_line(tz)} A schedule\'s "tz" is {zone} unless the owner '
            "names another zone."
        )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"The agent's project: {project['name']}\n\n"
                + now
                + f"The owner's request:\n{request}\n\n"
                f"Other agents (it may wake them): {', '.join(sorted(others)) or '(none)'}\n\n"
                "Prophet's own tools (every work stage has them; not node tools):\n"
                + "\n".join(f"- {n}: {about}" for n, about in sorted(core.items()))
                + f"\n\nTools the nodes offer:\n{_tools_text(tools)}\n\n"
                "What this chat has done, oldest first:\n"
                + ("\n".join(done) or "(no tool calls yet)"),
            },
        ]
        step = me["steps"] if me else 0
        for attempt in range(1, TRIES + 1):
            started, t0 = datetime.now(UTC), time.monotonic()
            try:
                result = await ctx.llm.chat(model, messages, [])
            except LLMError as exc:
                await runner._span(
                    ctx.run_id, step, "llm", ROLE, {"messages": messages}, None,
                    started, t0, error=str(exc), model=model,
                )  # fmt: skip
                raise ToolError(f"the Agent builder's model failed: {exc}") from None
            answer = result.message.get("content") or ""
            await runner._span(
                ctx.run_id, step, "llm", ROLE, {"messages": messages},
                {"role": "assistant", "content": answer}, started, t0,
                node=result.node, model=model, tokens_in=result.tokens_in,
                tokens_out=result.tokens_out, gen_ms=result.gen_ms, cost=result.cost,
            )  # fmt: skip
            parsed = loose_json(answer)
            try:
                if not isinstance(parsed, dict):
                    raise DraftError("answer with one JSON object")
                asked = parsed.get("questions")
                if asked and "agent" not in parsed:
                    if not isinstance(asked, list):
                        raise DraftError("questions: a list of strings")
                    asked = [str(q).strip()[:500] for q in asked if str(q).strip()]
                    return {
                        "questions": asked[:MAX_QUESTIONS],
                        "note": "ask the owner these, then call draft_agent again with the "
                        "request and the owner's answers",
                    }
                draft = check(
                    parsed.get("agent"), tools, others, base["modes"] if base else None, core,
                    served, zone,
                )  # fmt: skip
            except DraftError as exc:
                if attempt == TRIES:
                    raise ToolError(f"the Agent builder's draft breaks a rule: {exc}") from None
                messages += [
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": f"That breaks a rule: {exc}. Answer again."},
                ]
                continue
            async with ctx.db.connection() as conn:
                proposal_id = await save(
                    conn, ctx.run_id, chat_project, project["id"], draft,
                    editing["id"] if editing else None, base,
                )  # fmt: skip
            missing = [t["key"] for t in draft["tools"] if t["missing"]]
            if editing:
                return {
                    "proposal_id": proposal_id,
                    "agent": editing["name"],
                    "missing_tools": missing,
                    "note": "the change is on a card in this chat with what it changes; only "
                    "the owner applies it, and can undo it. Tell the owner in a few words "
                    "what changes",
                }
            return {
                "proposal_id": proposal_id,
                "agent": draft["name"],
                "stages": [s["name"] for s in draft["stages"]],
                "missing_tools": missing,
                "note": "the draft is on a card in this chat; only the owner creates the "
                "agent (it starts in shadow mode). Tell the owner in a few words what it "
                "does" + ("; name the missing tools: no node offers them yet" if missing else ""),
            }
        raise ToolError("no draft")  # never reached: the last try returns or raises

    return Tool(
        NAME,
        "Draft an autonomous agent for the owner: one that does a piece of work again on "
        "its own, on a schedule or by hand. Use it when the owner asks for an agent or "
        "for work to be done regularly by itself, also from what this chat has just done. "
        "The draft is shown to the owner on a card; only the owner creates the agent. It may "
        "answer with questions instead: ask the owner, then call it again with the answers. "
        "With `agent`, it drafts a change to that existing agent instead.",
        {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "what the agent should do, when, and what the owner "
                    "answered to earlier questions, in the owner's words",
                },
                "project": {
                    "type": "string",
                    "description": "the agent's project; may be left out in a project's chat",
                },
                "agent": {
                    "type": "string",
                    "description": "the name of an existing agent to change, when the owner "
                    "asks to change one; leave it out for a new agent",
                },
            },
            "required": ["request"],
        },
        run,
    )
