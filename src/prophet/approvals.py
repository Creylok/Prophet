"""The owner's approval of a call to an acting node tool: an agent's tool in
"ask" mode, or any acting tool the owner's chat calls (Prophet_v2#256; such an
approval has no agent, and "always" is refused: a chat asks every time).

A live agent's run that calls such a tool does not hold on to it: the call is
kept in `approvals`, the run waits (status 'waiting', like a run with a
question for the owner) and its saved history keeps the call. Nothing waits in
memory, so an approval outlives a restart of the core, and its time can be
hours or days (Settings → Limits "Wait for an approval, hours").

The owner approves the call, denies it, or allows the tool for that agent for
good ("always", which also approves this call). Approving may change the
arguments (the post's text, say); they are checked against the tool's schema
again. Denying may carry a note, which the agent reads and can act on. Then
the code itself makes the call with the approved arguments (no model in
between) and the run goes on with the result. A call nobody decides on before
its time is not made: it fails closed and the agent is told so.

The decision is the owner's and checked here in code; the model only sees
the outcome, as the tool's result or error, which the trace keeps.

A node may offer a preview for an acting tool: a reading tool named
`<tool>_preview` that takes the same arguments and says what the call would
do (which demand, which file, how many numbers). When the owner enabled it on
the node, the code calls it before asking, traces it in the agent's run, and
shows its answer on the card. The words come from the node's code, not from
the model.

A call with `attachments` (mail_send's file names) shows each file on the
card: the code asks the node whether it is in that MCP server's shared folder,
its size and time (`attachment_lines`), so a missing file is seen before the
owner approves. The owner opens a file from the card (`attachment`): the core
passes it on from the node and keeps nothing; Telegram gets it with the card.
"""

import asyncio
import base64
import json
import logging
import time as clock
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from psycopg.types.json import Jsonb

from prophet import agents, limits
from prophet import clock as owner_clock
from prophet.nodes import tool_name
from prophet.tools import ToolError, validate

log = logging.getLogger("prophet.approvals")

POLL = 15.0  # seconds between looks for approvals whose time ran out
DECISIONS = ("approve", "deny", "always")
PREVIEW = "_preview"
PREVIEW_SECONDS = 30
PREVIEW_CHARS = 2000
NOTE_CHARS = 2000
ATTACH = "mcp_attachment"  # the node's own op: a file in an MCP server's shared folder
ATTACH_SECONDS = 15
ATTACH_MAX = 10  # files looked at on one card
ATTACH_BYTES = 50 * 2**20  # a file passed on to the owner (Telegram's cap for bots)


def attachment_names(args) -> list[str]:
    """The file names a call would attach (its `attachments`), as given."""
    names = args.get("attachments") if isinstance(args, dict) else None
    if not isinstance(names, list):
        return []
    return [n for n in names if isinstance(n, str) and n.strip()][:ATTACH_MAX]


def _size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 2**20:
        return f"{n / 1024:.0f} KB"
    return f"{n / 2**20:.1f} MB"


class ApprovalError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


def waits(minutes: int) -> str:
    """How long a call waits, in words."""
    if minutes % 1440 == 0:
        days = minutes // 1440
        return f"{days} day{'s' if days > 1 else ''}"
    if minutes % 60 == 0:
        hours = minutes // 60
        return f"{hours} h"
    return f"{minutes} min"


class Approvals:
    def __init__(self, db, hub=None):
        self.db = db
        self.hub = hub  # calls the node's preview tools
        self.runner = None  # the AgentRunner, set once it exists
        self.listeners: list = []  # async (approval_id): a call waits for the owner (Telegram)
        self._ticker: asyncio.Task | None = None

    @property
    def trace(self):
        return self.runner._span if self.runner is not None else None

    # ---- the gate in front of a tool --------------------------------------------

    def gate(self, tools: list, rows: list[dict], agent: dict) -> list:
        """Mark each tool this agent may use only when asked; the runner parks a
        run that calls one (`park`). In shadow mode nothing acts, so nothing is
        asked."""
        if agent.get("shadow"):
            return tools
        asking = {(r["node"], r["name"]): r for r in rows if r["mode"] == "ask"}
        out = []
        for tool in tools:
            row = asking.get((tool.node, tool.remote))
            if row is not None:
                ask = {"node_id": row["node_id"], "node": row["node"], "name": row["name"]}
                tool = replace(tool, ask=ask)
            out.append(tool)
        return out

    async def park(self, run_id: int, step: int, agent_id: int, tool, args: dict) -> None:
        """The run calls an "ask" tool: keep the call, put the run to wait and show
        the owner a card. The runner has saved the run's history first."""
        minutes = (await limits.read(self.db))["approval_hours"] * 60
        preview = await self._preview(run_id, tool.ask, args)
        files = await self.attachment_lines(tool.ask["node"], tool.ask["name"], args)
        if files:
            preview = f"{preview}\n{files}" if preview else files
        async with self.db.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "UPDATE runs SET status = 'waiting', stop_requested = false"
                    " WHERE id = %s AND status = 'running'",
                    (run_id,),
                )
                if cur.rowcount != 1:  # cancelled meanwhile
                    return
                agent = await agents.get(conn, agent_id) if agent_id is not None else None
                approval = await (
                    await conn.execute(
                        "INSERT INTO approvals (run_id, agent_id, node_id, tool, arguments,"
                        " preview, status, expires_at, call, step)"
                        " VALUES (%s, %s, %s, %s, %s, %s, 'waiting', now() + %s, %s, %s)"
                        " RETURNING id",
                        (
                            run_id,
                            agent_id,
                            tool.ask["node_id"],
                            tool.ask["name"],
                            Jsonb(args),
                            preview,
                            timedelta(minutes=minutes),
                            tool.name,
                            step,
                        ),
                    )
                ).fetchone()
                said = (
                    f"{agent['name'] if agent else 'Prophet'} asks to run"
                    f" {agents.tool_key(tool.ask['node'], tool.ask['name'])}"
                    f" (approval #{approval['id']}, waits {waits(minutes)})."
                    + (f"\n{preview}" if preview else "")
                )
                if agent is not None:
                    await conn.execute(
                        "INSERT INTO messages (conversation_id, role, content, channel, run_id)"
                        " SELECT conversation_id, 'assistant', %s, 'agent', %s"
                        " FROM projects WHERE id = %s",
                        (said, run_id, agent["project_id"]),
                    )
        for listener in self.listeners:
            try:
                await listener(approval["id"])
            except Exception:  # a broken listener (Telegram down) must not lose the card
                log.exception("approval listener failed")

    async def _preview(self, run_id: int, ask: dict, args: dict) -> str | None:
        """What the node's preview tool says this call would do; None without one."""
        if self.hub is None:
            return None
        name = ask["name"] + PREVIEW
        async with self.db.connection() as conn:
            found = await (
                await conn.execute(
                    "SELECT 1 FROM node_tools WHERE node_id = %s AND name = %s"
                    " AND enabled AND NOT acts",
                    (ask["node_id"], name),
                )
            ).fetchone()
        if found is None:
            return None
        started, t0 = datetime.now(UTC), clock.monotonic()
        output, error = None, None
        try:
            output = await self.hub.call(ask["node"], name, args, timeout=PREVIEW_SECONDS)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        if self.trace is not None:
            await self.trace(
                run_id,
                0,
                "tool",
                tool_name(ask["node"], name),
                {"arguments": args},
                output,
                started,
                t0,
                error=error,
                node=ask["node"],
            )
        if error:
            return f"Preview failed: {error}"[:PREVIEW_CHARS]
        if isinstance(output, dict) and isinstance(output.get("summary"), str):
            text = output["summary"]
        elif isinstance(output, str):
            text = output
        else:
            text = json.dumps(output, ensure_ascii=False, default=str)
        return text.strip()[:PREVIEW_CHARS] or None

    async def attachment_lines(self, node: str, tool: str, args: dict) -> str | None:
        """What the card says about the files the call would attach: each one is
        there (size, time) or not, as the node finds it in the server's shared
        folder; None for a call without attachments."""
        names = attachment_names(args)
        if not names or self.hub is None:
            return None
        async with self.db.connection() as conn:
            tz = await owner_clock.zone(conn)
        lines, folder = [], None
        for name in names:
            try:
                got = await self.hub.call(
                    node, ATTACH, {"tool": tool, "name": name, "stat": True}, ATTACH_SECONDS
                )
            except Exception as exc:
                why = str(exc) or type(exc).__name__
                if "unknown" in why.lower() and ATTACH in why:
                    why = "this node cannot show it: update prophet-node there"
                lines.append(f"- {name}: cannot check ({why[:200]})")
                continue
            folder = got.get("folder") or folder
            if got.get("exists"):
                when = datetime.fromtimestamp(got.get("modified") or 0, UTC)
                size = _size(got.get("size") or 0)
                lines.append(f"- {name}: {size}, {owner_clock.stamp(when, tz)}")
            else:
                lines.append(f"- {name}: NOT FOUND, the call would fail")
        where = f" (in {node}:{folder})" if folder else ""
        return f"Attachments{where}:\n" + "\n".join(lines)

    async def attachment(self, approval_id: int, index: int) -> tuple[str, bytes]:
        """The owner opens a file the waiting call would attach: (name, bytes),
        passed on from the node, kept nowhere."""
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT ap.tool, ap.arguments, ap.edited, n.name AS node"
                    " FROM approvals ap JOIN nodes n ON n.id = ap.node_id WHERE ap.id = %s",
                    (approval_id,),
                )
            ).fetchone()
        if row is None:
            raise ApprovalError(404, "no_approval")
        names = attachment_names(row["edited"] if row["edited"] is not None else row["arguments"])
        if not 0 <= index < len(names):
            raise ApprovalError(404, "no_attachment")
        if self.hub is None:
            raise ApprovalError(503, "no_nodes")
        name, data, offset = names[index], bytearray(), 0
        while True:
            try:
                piece = await self.hub.call(
                    row["node"], ATTACH, {"tool": row["tool"], "name": name, "offset": offset}
                )
            except Exception as exc:
                raise ApprovalError(502, f"node: {str(exc)[:200]}") from None
            chunk = base64.b64decode(piece.get("data") or "")
            data += chunk
            offset += len(chunk)
            if not chunk or offset >= int(piece.get("size") or 0):
                break
            if offset > ATTACH_BYTES:
                raise ApprovalError(413, "too_big")
        return name, bytes(data)

    # ---- the owner -------------------------------------------------------------

    async def decide(
        self,
        approval_id: int,
        decision: str,
        arguments: dict | None = None,
        note: str | None = None,
    ) -> str:
        """The owner's decision: approve, deny, or always (allow the tool for the
        agent from now on, and approve this call). `arguments` replaces what the
        agent asked for (not with deny); `note` goes to the agent. Returns the new
        status; the run goes on in the background."""
        if decision not in DECISIONS:
            raise ApprovalError(422, "bad_decision")
        if arguments is not None and decision == "deny":
            raise ApprovalError(422, "deny_takes_no_arguments")
        note = (note or "").strip()[:NOTE_CHARS] or None
        status = "denied" if decision == "deny" else "approved"
        by = "always" if decision == "always" else "owner"
        async with self.db.connection() as conn:
            async with conn.transaction():
                row = await (
                    await conn.execute(
                        "SELECT ap.*, r.project_id, r.state FROM approvals ap"
                        " JOIN runs r ON r.id = ap.run_id"
                        " WHERE ap.id = %s AND ap.status = 'waiting' AND ap.expires_at > now()"
                        " AND r.status = 'waiting' FOR UPDATE OF ap, r",
                        (approval_id,),
                    )
                ).fetchone()
                if row is None:
                    raise ApprovalError(409, "not_waiting")
                if decision == "always" and row["agent_id"] is None:
                    # A chat's call is asked every time: there is no agent to allow it for.
                    raise ApprovalError(422, "always_needs_an_agent")
                tools = await self._run_tools(row)
                if arguments is not None:
                    tool = tools.get(row["call"])
                    if tool is None:
                        raise ApprovalError(409, "tool_gone")
                    try:
                        arguments = validate(tool.parameters, arguments)
                    except ToolError:
                        raise ApprovalError(422, "bad_arguments") from None
                    if arguments == row["arguments"]:
                        arguments = None  # nothing changed
                await conn.execute(
                    "UPDATE approvals SET status = %s, decided_by = %s, decided_at = now(),"
                    " edited = %s, note = %s WHERE id = %s",
                    (
                        status,
                        by,
                        Jsonb(arguments) if arguments is not None else None,
                        note,
                        approval_id,
                    ),
                )
                if decision == "always":
                    await agents.set_tool(conn, row["agent_id"], row["node_id"], row["tool"], "on")
                await conn.execute(
                    "UPDATE runs SET status = 'running' WHERE id = %s", (row["run_id"],)
                )
        row = {**row, "status": status, "edited": arguments, "note": note}
        self.runner.go_on(row["run_id"], lambda: self._outcome(row, tools))
        return status

    async def _run_tools(self, row: dict) -> dict:
        """The tools of the approval's run, as the run would get them now."""
        state = row["state"]
        return await self.runner._tools(
            row["project_id"], state.get("agent"), state.get("chat", False)
        )

    async def _outcome(self, row: dict, tools: dict | None = None) -> dict:
        """The answer the run gets for its call: the call's result once approved,
        or why it was not made."""
        call = row["call"]
        if row["status"] == "approved":
            args = row["edited"] if row["edited"] is not None else row["arguments"]
            if tools is None:
                tools = await self._run_tools(row)
            message = await self.runner._call_tool(
                row["run_id"],
                row["step"],
                {"function": {"name": call, "arguments": args}},
                tools,
            )
            said = []
            if row["edited"] is not None:
                said.append(
                    "The owner changed the arguments before approving; the call was made with: "
                    + json.dumps(args, ensure_ascii=False)
                )
            if row["note"]:
                said.append(f"The owner's note: {row['note']}")
            if said:
                message["content"] = "\n".join(said) + "\nResult: " + message["content"]
            return message
        if row["status"] == "denied":
            error = "the owner denied this call: it was not made"
            if row["note"]:
                error += f". The owner's note: {row['note']}"
        else:
            minutes = (row.get("waited") or 0) or None
            error = "no approval in time: the call was not made" + (
                f" (waited {waits(minutes)})" if minutes else ""
            )
        if self.trace is not None:
            now = datetime.now(UTC)
            await self.trace(
                row["run_id"],
                row["step"],
                "tool",
                call,
                {"arguments": row["arguments"], "approval": row["id"]},
                None,
                now,
                clock.monotonic(),
                error=error,
            )
        return {
            "role": "tool",
            "tool_name": call,
            "content": json.dumps({"error": error}, ensure_ascii=False),
        }

    async def waiting(self, conn) -> list[dict]:
        return await (
            await conn.execute(
                "SELECT ap.id, ap.run_id, ap.agent_id, coalesce(a.name, 'Prophet') AS agent,"
                " coalesce(a.project_id, r.project_id) AS project_id,"
                " coalesce(p.name, 'Main chat') AS project, n.name AS node, ap.tool,"
                " ap.arguments, ap.preview, ap.created_at, ap.expires_at"
                " FROM approvals ap JOIN runs r ON r.id = ap.run_id"
                " LEFT JOIN agents a ON a.id = ap.agent_id"
                " LEFT JOIN projects p ON p.id = coalesce(a.project_id, r.project_id)"
                " LEFT JOIN nodes n ON n.id = ap.node_id"
                " WHERE ap.status = 'waiting' ORDER BY ap.id"
            )
        ).fetchall()

    # ---- time ------------------------------------------------------------------

    async def expire(self) -> int:
        """End the calls whose time ran out: their runs go on without them."""
        async with self.db.connection() as conn:
            async with conn.transaction():
                rows = await (
                    await conn.execute(
                        "UPDATE approvals ap SET status = 'expired', decided_by = 'timeout',"
                        " decided_at = now() FROM runs r"
                        " WHERE r.id = ap.run_id AND ap.status = 'waiting'"
                        " AND ap.expires_at <= now() AND r.status = 'waiting'"
                        " RETURNING ap.*, r.project_id, r.state,"
                        " round(extract(epoch FROM ap.expires_at - ap.created_at) / 60)::int"
                        " AS waited"
                    )
                ).fetchall()
                for row in rows:
                    await conn.execute(
                        "UPDATE runs SET status = 'running' WHERE id = %s", (row["run_id"],)
                    )
        for row in rows:
            self.runner.go_on(row["run_id"], lambda row=row: self._outcome(row))
        return len(rows)

    async def recover(self) -> None:
        """After a restart: calls whose run no longer waits for them (a run of an
        older release, or one cancelled meanwhile) are closed; the others keep
        waiting."""
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE approvals ap SET status = 'cancelled', decided_by = 'core',"
                " decided_at = now() WHERE ap.status = 'waiting' AND NOT EXISTS"
                " (SELECT 1 FROM runs r WHERE r.id = ap.run_id AND r.status = 'waiting')"
            )

    async def start(self) -> None:
        self._ticker = asyncio.create_task(self._tick())

    async def shutdown(self) -> None:
        if self._ticker is not None:
            self._ticker.cancel()
            await asyncio.gather(self._ticker, return_exceptions=True)

    async def _tick(self) -> None:
        while True:
            try:
                await self.expire()
            except Exception:  # the next look tries again
                log.exception("expiring approvals failed")
            await asyncio.sleep(POLL)
