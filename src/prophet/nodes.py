"""Machines that join Prophet with prophet-node and offer tools.

Joining: the owner makes a one-time code in Omniscient (15 minutes). The
machine trades it for a long-lived token at `POST /node/join`. Only
hashes of codes and tokens are stored.

Connection: the node keeps an outbound WebSocket to `/node/ws` with its
token. It says hello with the tools it offers; the core sends calls and
the node answers them. New tools, and tools whose schema changed, are
disabled until the owner enables them.

A tool either reads or acts (sends, uploads, changes something). A new tool
counts as acting unless prophet-node marks it as one of its own read-only
tools; the owner can change that. Chats and tasks get only reading tools;
an acting tool goes only to an agent the owner allowed it to
(`prophet/agents.py`).
"""

import asyncio
import hashlib
import json
import logging
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from fastapi import WebSocket, WebSocketDisconnect
from psycopg.types.json import Jsonb

from prophet import github_token
from prophet.tools import Tool, ToolError

log = logging.getLogger("prophet.nodes")

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I
CODE_MINUTES = 15
TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ACTING_NOTE_MAX = 60  # acting tools named in a chat's prompt
# Folders a node moved into ~/Prophet (prophet_node/places.py): old name -> new name.
MOVES = {"prophet-files": "Files", "plugins": "Plugins"}
UPDATE_CAPABILITY = "node_update"  # the node tool behind the owner's Update button
CALL_TIMEOUT = 600.0  # a heavy SQL query on the Mac may take minutes


def _num(value) -> float | None:
    """A finite non-negative number from a node's report, or None."""
    if type(value) not in (int, float) or not 0 <= value < 1e15:
        return None
    return value


def _metrics(message: dict) -> dict:
    """The parts of a node's load report the core keeps; anything else is dropped."""
    gpus = message.get("gpus") if isinstance(message.get("gpus"), list) else []
    disks = message.get("disks") if isinstance(message.get("disks"), list) else []
    load = message.get("load") if isinstance(message.get("load"), list) else []
    return {
        "at": datetime.now(UTC).isoformat(),
        **{
            k: _num(message.get(k))
            for k in (
                "cpu",
                "ram_used",
                "ram_total",
                "swap_used",
                "swap_total",
                "uptime",
                "net_recv",
                "net_sent",
            )
        },
        "load": [_num(x) for x in load[:3]] if len(load) == 3 else None,
        "disks": [
            {
                "mount": str(d.get("mount", ""))[:200],
                "used": _num(d.get("used")),
                "total": _num(d.get("total")),
            }
            for d in disks[:8]
            if isinstance(d, dict) and d.get("mount")
        ],
        "gpus": [
            {
                "name": str(g.get("name", ""))[:80],
                **{k: _num(g.get(k)) for k in ("util", "temp", "mem_used", "mem_total", "power")},
            }
            for g in gpus[:8]
            if isinstance(g, dict)
        ],
    }


COMMIT = re.compile(r"[0-9a-f]{40}")


def _plugin_state(value) -> dict:
    """What a node says about its plugin servers, kept to known fields."""
    if not isinstance(value, dict):
        return {}
    state = {}
    for name, item in list(value.items())[:50]:
        if isinstance(name, str) and isinstance(item, dict):
            error, installed = item.get("error"), item.get("installed")
            state[name[:40]] = {
                "running": item.get("running") is True,
                **({"error": str(error)[:300]} if error else {}),
                # The commit of a plugin the node installed from GitHub into ~/Prophet/Plugins.
                **({"installed": installed} if isinstance(installed, str) and
                   COMMIT.fullmatch(installed) else {}),
            }  # fmt: skip
    return state


def _moves(value) -> list[tuple[str, str]]:
    """The node's moves that check out: ~/prophet-files -> .../Files and
    ~/plugins -> .../Plugins, absolute paths, nothing else."""
    out = []
    for pair in value if isinstance(value, list) else []:
        if not (isinstance(pair, list) and len(pair) == 2):
            continue
        old, new = pair
        if not (isinstance(old, str) and isinstance(new, str)):
            continue
        if not (old.startswith("/") and new.startswith("/") and max(len(old), len(new)) < 1000):
            continue
        if MOVES.get(old.rsplit("/", 1)[-1]) != new.rsplit("/", 1)[-1] or old == new:
            continue
        out.append((old.rstrip("/"), new.rstrip("/")))
    return out


async def _moved(c, node_id: int, value) -> None:
    """The node moved a folder into ~/Prophet: the owner's grants on it (and in
    it) and the command rules there follow it. Nothing to do once they did."""
    for old, new in _moves(value):
        args = {"node": node_id, "old": old, "new": new}
        try:
            async with c.transaction():  # a savepoint: a clash must not drop the node
                for table, column in (("node_folders", "path"), ("command_rules", "root")):
                    cur = await c.execute(
                        f"UPDATE {table} SET {column} = %(new)s"  # noqa: S608
                        f" || substr({column}, length(%(old)s) + 1)"
                        f" WHERE node_id = %(node)s AND ({column} = %(old)s"
                        f" OR left({column}, length(%(old)s) + 1) = %(old)s || '/')",
                        args,
                    )
                    if cur.rowcount:
                        log.info("node %s: %s %s moved to %s", node_id, table, old, new)
        except Exception:
            log.exception("node %s: grants on %s could not follow it to %s", node_id, old, new)


def tool_name(node: str, tool: str) -> str:
    """The name a model sees for a node's tool."""
    return f"{node.replace('-', '_')}__{tool}"


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


async def new_join_code(db, name: str) -> dict:
    code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(8))
    expires = datetime.now(UTC) + timedelta(minutes=CODE_MINUTES)
    async with db.connection() as conn:
        await conn.execute("DELETE FROM node_join_codes WHERE expires_at < now()")
        await conn.execute(
            "INSERT INTO node_join_codes (code_hash, name, expires_at) VALUES (%s, %s, %s)",
            (_hash(code), name, expires),
        )
    return {"code": code, "name": name, "expires_at": expires}


async def join(db, code: str) -> dict | None:
    """Trade a join code for a node token. None if the code is no good."""
    code = code.strip().upper().replace("-", "")
    token = secrets.token_urlsafe(32)
    async with db.connection() as conn:
        async with conn.transaction():
            row = await (
                await conn.execute(
                    "UPDATE node_join_codes SET used_at = now()"
                    " WHERE code_hash = %s AND used_at IS NULL AND expires_at > now()"
                    " RETURNING name",
                    (_hash(code),),
                )
            ).fetchone()
            if row is None:
                return None
            # Joining again under the same name replaces the old token.
            await conn.execute(
                "INSERT INTO nodes (name, token_hash) VALUES (%s, %s)"
                " ON CONFLICT (name) DO UPDATE SET token_hash = excluded.token_hash",
                (row["name"], _hash(token)),
            )
    return {"name": row["name"], "token": token}


@dataclass
class _Connection:
    ws: WebSocket
    node_id: int
    name: str
    pending: dict[int, asyncio.Future] = field(default_factory=dict)
    next_id: int = 0
    metrics: dict | None = None  # the node's latest load report
    plugins: dict = field(default_factory=dict)  # plugin name -> {running, error?} it runs


class NodeHub:
    def __init__(self, db, vault=None):
        self.db = db
        self.vault = vault  # to hand the owner's GitHub token to each node that connects
        self._conns: dict[str, _Connection] = {}
        # Called with (node_id, name) each time a node connects, e.g. to retry
        # work that failed while it was away.
        self.on_connect: list[Callable[[int, str], Awaitable[None]]] = []

    def online(self) -> set[str]:
        return set(self._conns)

    def metrics(self, name: str) -> dict | None:
        """The latest load report of a node that is online."""
        conn = self._conns.get(name)
        return conn.metrics if conn is not None else None

    async def disconnect(self, name: str) -> None:
        conn = self._conns.get(name)
        if conn is not None:
            await conn.ws.close(code=4401)

    # ---- the WebSocket --------------------------------------------------------

    async def serve(self, ws: WebSocket) -> None:
        token = ws.headers.get("authorization", "").removeprefix("Bearer ").strip()
        async with self.db.connection() as c:
            node = await (
                await c.execute("SELECT id, name FROM nodes WHERE token_hash = %s", (_hash(token),))
            ).fetchone()
        if not token or node is None:
            await ws.close(code=4401)
            return
        await ws.accept()
        try:
            hello = json.loads(await ws.receive_text())
            if hello.get("type") != "hello":
                await ws.close(code=4400)
                return
            await self._register(node["id"], hello)
        except (WebSocketDisconnect, ValueError, KeyError, TypeError):
            return

        old = self._conns.get(node["name"])
        if old is not None:  # the same machine reconnected: drop the old socket
            await old.ws.close(code=4409)
        conn = _Connection(ws, node["id"], node["name"])
        conn.plugins = _plugin_state(hello.get("plugins"))
        self._conns[node["name"]] = conn
        log.info("node %s connected", node["name"])
        await self._send_settings(ws, node["name"])
        await self._send_plugins(ws, node["name"])
        for hook in self.on_connect:
            try:
                await hook(node["id"], node["name"])
            except Exception:  # a failed hook must not drop the node
                log.exception("node %s: on_connect hook failed", node["name"])
        try:
            while True:
                try:
                    message = json.loads(await ws.receive_text())
                except ValueError:
                    continue
                if message.get("type") == "metrics":
                    conn.metrics = _metrics(message)
                elif message.get("type") == "hello":  # its tools changed, e.g. a server started
                    await self._register(node["id"], message)
                    conn.plugins = _plugin_state(message.get("plugins"))
                elif message.get("type") == "plugin_state":  # a plugin server started or stopped
                    conn.plugins = _plugin_state(message.get("plugins"))
                elif message.get("type") == "result":
                    future = conn.pending.pop(message.get("id"), None)
                    if future is not None and not future.done():
                        future.set_result(message)
        except WebSocketDisconnect:
            pass
        finally:
            if self._conns.get(node["name"]) is conn:
                del self._conns[node["name"]]
            for future in conn.pending.values():
                if not future.done():
                    future.set_exception(ToolError(f"node {node['name']} disconnected"))
            async with self.db.connection() as c:
                await c.execute(
                    "UPDATE nodes SET last_seen_at = now() WHERE id = %s", (node["id"],)
                )
            log.info("node %s disconnected", node["name"])

    async def _send_settings(self, ws: WebSocket, name: str) -> None:
        """What the node keeps from the core: the GitHub tokens it may have, by
        owner (a token left out is dropped). Sent on every connect, and again
        when the owner changes the tokens (`send_settings`)."""
        if self.vault is None:
            return
        tokens = await github_token.read_all(self.db, self.vault, node=name)
        await ws.send_text(json.dumps({"type": "settings", **github_token.for_nodes(tokens)}))

    async def send_settings(self) -> None:
        """Every connected node gets its tokens now (after the owner changed them)."""
        for name, conn in list(self._conns.items()):
            try:
                await self._send_settings(conn.ws, name)
            except Exception:  # noqa: BLE001 (a node that just left gets them on connect)
                log.warning("node %s did not take the new settings", name)

    # ---- plugin servers ------------------------------------------------------------
    # A node runs the plugin servers in its config while it is connected; the core
    # tells it which plugins the owner has on, and hears back which ones run. A
    # plugin the owner installs on a node from GitHub goes to that node too: its
    # repository, the approved commit and the manifest's `run` command; the node
    # clones it into ~/Prophet/Plugins/<id> and runs it there (prophet/plugin_sources.py).

    async def _plugin_rows(self) -> list[dict]:
        async with self.db.connection() as c:
            return await (
                await c.execute(
                    "SELECT name, enabled, source, source_commit, install_node,"
                    " manifest->'run' AS run FROM plugins"
                )
            ).fetchall()

    @staticmethod
    def _plugins_message(rows: list[dict], node: str) -> str:
        installs = {}
        for r in rows:
            if r["install_node"] != node or not r["source_commit"]:
                continue
            where = re.match(r"https://github\.com/[^/]+/[^/]+", r["source"] or "")
            if where:
                installs[r["name"]] = {
                    "repo": where.group(0),
                    "commit": r["source_commit"],
                    "run": r["run"],
                }
        enabled = {r["name"]: r["enabled"] for r in rows}
        return json.dumps({"type": "plugins", "enabled": enabled, "installs": installs})

    async def _send_plugins(self, ws: WebSocket, node: str) -> None:
        await ws.send_text(self._plugins_message(await self._plugin_rows(), node))

    async def push_plugins(self) -> None:
        """After the owner adds, approves, switches or removes a plugin."""
        if not self._conns:
            return
        rows = await self._plugin_rows()
        for conn in list(self._conns.values()):
            try:
                await conn.ws.send_text(self._plugins_message(rows, conn.name))
            except Exception as exc:  # a node that is just going away
                log.info("node %s missed the plugins: %s", conn.name, exc)

    def plugin_hosts(self) -> dict[str, list[dict]]:
        """Plugin name -> the nodes online that run it, or tried to."""
        hosts: dict[str, list[dict]] = {}
        for name, conn in sorted(self._conns.items()):
            for plugin, state in conn.plugins.items():
                hosts.setdefault(plugin, []).append({"node": name, **state})
        return hosts

    async def _register(self, node_id: int, hello: dict) -> None:
        offered = []
        for tool in hello.get("tools", []):
            if not TOOL_NAME.match(str(tool.get("name", ""))):
                continue
            params = tool.get("parameters") or {"type": "object", "properties": {}}
            if not isinstance(params, dict):
                continue
            reads = tool.get("reads") is True
            server = str(tool.get("server") or "")[:64]  # the MCP server it comes from
            offered.append(
                (tool["name"], str(tool.get("description", ""))[:2000], params, reads, server)
            )
        async with self.db.connection() as c:
            async with c.transaction():
                await c.execute(
                    "UPDATE nodes SET info = %s, last_seen_at = now() WHERE id = %s",
                    (Jsonb(hello.get("info") or {}), node_id),
                )
                names = [t[0] for t in offered]
                await c.execute(
                    "DELETE FROM node_tools WHERE node_id = %s AND NOT (name = ANY(%s))",
                    (node_id, names),
                )
                for name, description, params, reads, server in offered:
                    # A tool whose schema changed must be approved again. Whether it
                    # reads or acts is set once, when it first appears; then only
                    # the owner changes it.
                    await c.execute(
                        "INSERT INTO node_tools"
                        " (node_id, name, description, parameters, acts, server)"
                        " VALUES (%s, %s, %s, %s, %s, %s)"
                        " ON CONFLICT (node_id, name) DO UPDATE SET"
                        " description = excluded.description, server = excluded.server,"
                        " enabled = node_tools.enabled"
                        "   AND node_tools.parameters = excluded.parameters,"
                        " parameters = excluded.parameters, seen_at = now()",
                        (node_id, name, description, Jsonb(params), not reads, server),
                    )
                await _moved(c, node_id, (hello.get("info") or {}).get("moved"))

    # ---- calls ------------------------------------------------------------------

    async def call(
        self, node: str, tool: str, arguments: dict, timeout: float = CALL_TIMEOUT
    ) -> object:
        conn = self._conns.get(node)
        if conn is None:
            raise ToolError(f"node {node} is offline")
        conn.next_id += 1
        call_id = conn.next_id
        future = asyncio.get_running_loop().create_future()
        conn.pending[call_id] = future
        try:
            await conn.ws.send_text(
                json.dumps({"type": "call", "id": call_id, "tool": tool, "arguments": arguments})
            )
            reply = await asyncio.wait_for(future, timeout)
        except asyncio.CancelledError:
            # The run was cancelled: tell the node to stop the work too.
            conn.pending.pop(call_id, None)
            try:
                await conn.ws.send_text(json.dumps({"type": "cancel", "id": call_id}))
            except Exception:  # the socket may already be gone
                log.debug("could not send cancel to %s", node)
            raise
        except TimeoutError:
            conn.pending.pop(call_id, None)
            raise ToolError(f"node {node} did not answer within {int(timeout)} s") from None
        if "error" in reply:
            raise ToolError(str(reply["error"]))
        return reply.get("output")

    async def agent_tools(self) -> list[Tool]:
        """Enabled reading tools of nodes that are online, named `<node>__<tool>`.

        Acting tools are not here: an agent gets them when allowed, a chat
        behind the owner's card (`acting_tools`).
        """
        online = self.online()
        if not online:
            return []
        async with self.db.connection() as c:
            rows = await (
                await c.execute(
                    "SELECT n.name AS node, t.name, t.description, t.parameters, t.server"
                    " FROM node_tools t JOIN nodes n ON n.id = t.node_id"
                    " WHERE t.enabled AND NOT t.acts AND n.name = ANY(%s)"
                    " ORDER BY n.name, t.name",
                    (list(online),),
                )
            ).fetchall()
        return self.as_tools(rows)

    async def acting_tools(self) -> list[Tool]:
        """Enabled acting tools of nodes that are online, for a chat: each call
        waits for the owner's card (`Approvals.ask_each`). Tasks never get them."""
        online = self.online()
        if not online:
            return []
        async with self.db.connection() as c:
            rows = await (
                await c.execute(
                    "SELECT n.id AS node_id, n.name AS node, t.name, t.description, t.parameters,"
                    " t.server"
                    " FROM node_tools t JOIN nodes n ON n.id = t.node_id"
                    " WHERE t.enabled AND t.acts AND n.name = ANY(%s)"
                    " ORDER BY n.name, t.name",
                    (list(online),),
                )
            ).fetchall()
        return [
            replace(tool, ask={"node_id": row["node_id"], "node": row["node"], "name": row["name"]})
            for tool, row in zip(self.as_tools(rows), rows, strict=True)
        ]

    async def acting_note(self) -> str:
        """For a chat's prompt: the acting tools it may call, and that each call
        waits for the owner's approval card (Prophet_v2#256).

        Without it the model would call one as if it ran at once, or tell the
        owner it cannot act.
        """
        online = self.online()
        if not online:
            return ""
        async with self.db.connection() as c:
            rows = await (
                await c.execute(
                    "SELECT n.name AS node, t.name FROM node_tools t"
                    " JOIN nodes n ON n.id = t.node_id"
                    " WHERE t.enabled AND t.acts AND n.name = ANY(%s)"
                    " ORDER BY n.name, t.name LIMIT %s",
                    (list(online), ACTING_NOTE_MAX + 1),
                )
            ).fetchall()
        if not rows:
            return ""
        names = [f"{r['node']}: {r['name']}" for r in rows[:ACTING_NOTE_MAX]]
        if len(rows) > ACTING_NOTE_MAX:
            names.append("and more")
        return (
            "\n\nNode tools that act (they send, upload or change something): "
            + ", ".join(names)
            + ". Call one only when the owner asked for that action in this chat. Each call"
            " is not made at once: the owner sees it on an approval card and approves it"
            " (maybe with changed arguments), or denies it with a note; you get the"
            " outcome as the tool's result. Make one such call at a time."
        )

    def as_tools(self, rows: list[dict]) -> list[Tool]:
        """Agent tools for rows of node tools (node, name, description, parameters)."""
        tools = []
        for row in rows:

            async def run(args, ctx, node=row["node"], tool=row["name"]):
                return await self.call(node, tool, args)

            tools.append(
                Tool(
                    name=tool_name(row["node"], row["name"]),
                    description=f"[node {row['node']}] {row['description']}",
                    parameters=row["parameters"],
                    run=run,
                    node=row["node"],
                    remote=row["name"],
                    server=row.get("server"),
                )
            )
        return tools
