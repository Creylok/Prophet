"""Prophet as an MCP server, for clients that are models (Claude, other agents).

Mounted at /mcp (Streamable HTTP, stateless, JSON answers). Every request
needs `Authorization: Bearer <key>` with a key from Settings → Clients;
each tool checks the key's scopes again in code (`client_ops.need`).

The tools are thin: all they do is in `client_ops.ClientOps`, the same
as the HTTP API's routes.
"""

import asyncio
import json
from typing import Annotated, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.responses import JSONResponse

from prophet import clients
from prophet.client_ops import WAIT_MAX, ClientOps, OpError

INSTRUCTIONS = """\
Prophet is the owner's analyst: it answers in chats, runs longer tasks
(a plan of steps over the owner's data sources, ending in a report) and
goals (hypotheses checked on held-out data). Work goes on in the general
chat or in a project's chat; prophet_projects lists the projects.

prophet_chat sends a message and waits a while for the answer. When the
answer is not ready, call prophet_run with the run id to wait more. When
Prophet asks something (questions in the result), answer with
prophet_answer. A chat answer may say a task was started: follow it with
prophet_task.
"""

Project = Annotated[
    str | None,
    Field(description="A project's name or number; empty for the general chat"),
]
Wait = Annotated[
    int,
    Field(ge=0, le=WAIT_MAX, description=f"Seconds to wait for the answer, 0–{WAIT_MAX}"),
]


def _plain(value):
    """Rows with dates and the like, as plain JSON values."""
    return json.loads(json.dumps(value, default=str))


def build(ops: ClientOps, db) -> MCPServer:
    server = MCPServer(name="prophet", instructions=INSTRUCTIONS)

    async def client_of(ctx: Context) -> dict:
        client = await clients.check(db, clients.bearer((ctx.headers or {}).get("authorization")))
        if client is None:  # the key was revoked between the request and the call
            raise ToolError("this key is not valid any more")
        return client

    async def do(ctx: Context, op, *args):
        client = await client_of(ctx)
        try:
            return _plain(await op(client, *args))
        except OpError as exc:
            raise ToolError(str(exc)) from None

    @server.tool()
    async def prophet_projects(ctx: Context) -> dict:
        """The owner's projects. Each has its own chat, memory, tasks and goals."""
        return {"projects": await do(ctx, ops.projects)}

    @server.tool()
    async def prophet_chat(
        ctx: Context,
        text: Annotated[str, Field(min_length=1, max_length=20000)],
        project: Project = None,
        wait: Wait = 60,
    ) -> dict:
        """Send a message to Prophet, as the owner would in Omniscient, and wait
        for its answer. Returns the run: status, answer, open questions."""
        run_id = await do(ctx, ops.chat, text, project)
        return await do(ctx, ops.run, run_id, wait)

    @server.tool()
    async def prophet_run(ctx: Context, run_id: int, wait: Wait = 60) -> dict:
        """A chat run: wait for its answer or see where it stands."""
        return await do(ctx, ops.run, run_id, wait)

    @server.tool()
    async def prophet_messages(
        ctx: Context,
        project: Project = None,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> dict:
        """The latest messages of a chat, oldest first."""
        return {"messages": await do(ctx, ops.messages, project, limit)}

    @server.tool()
    async def prophet_questions(ctx: Context) -> dict:
        """What Prophet is waiting for the owner to answer, in any chat or task."""
        return {"questions": await do(ctx, ops.open_questions)}

    @server.tool()
    async def prophet_answer(
        ctx: Context, question_id: int, text: Annotated[str, Field(min_length=1, max_length=4000)]
    ) -> dict:
        """Answer one of Prophet's questions; the run that asked goes on."""
        await do(ctx, ops.answer, question_id, text)
        return {"ok": True}

    @server.tool()
    async def prophet_cancel_run(ctx: Context, run_id: int) -> dict:
        """Cancel a chat run that is working, paused or waiting for an answer."""
        await do(ctx, ops.cancel_run, run_id)
        return {"ok": True}

    @server.tool()
    async def prophet_start_task(
        ctx: Context,
        goal: Annotated[str, Field(min_length=10, max_length=200_000)],
        project: Project = None,
        kind: Annotated[
            Literal["auto", "analysis", "general", "swarm"] | None,
            Field(
                description="analysis: numbers from data sources; general: work over texts, "
                "notes and files given in the goal; swarm: many agents on one goal from "
                "different angles, checking each other's claims; auto: Prophet chooses; "
                "left out: the project's default kind"
            ),
        ] = None,
    ) -> dict:
        """Start a task: Prophet plans steps, runs them and writes a report.
        Takes minutes to hours; follow it with prophet_task."""
        return {"task_id": await do(ctx, ops.start_task, goal, project, kind)}

    @server.tool()
    async def prophet_task(ctx: Context, task_id: int) -> dict:
        """A task: its status, steps, open questions and, when done, its report."""
        return await do(ctx, ops.task, task_id)

    @server.tool()
    async def prophet_cancel_task(ctx: Context, task_id: int) -> dict:
        """Cancel a running or interrupted task with all its runs."""
        await do(ctx, ops.cancel_task, task_id)
        return {"ok": True}

    @server.tool()
    async def prophet_start_goal(
        ctx: Context,
        project: Annotated[str, Field(description="The project's name or number")],
        goal: Annotated[str, Field(min_length=10, max_length=4000)],
        search: Annotated[
            str, Field(description="The period to look for answers in, such as 30.09–11.10.2026")
        ],
        holdout: Annotated[
            str, Field(description="The held-out period to check them on, not overlapping search")
        ],
        criterion: Annotated[
            str, Field(max_length=2000, description="When the goal counts as answered")
        ] = "",
    ) -> dict:
        """Start a goal: Prophet studies the data, proposes hypotheses and checks
        them on the held-out period. Only the owner closes a goal."""
        return {"goal_id": await do(ctx, ops.start_goal, project, goal, criterion, search, holdout)}

    @server.tool()
    async def prophet_goal(ctx: Context, goal_id: int) -> dict:
        """A goal: its status and hypotheses with their verdicts."""
        return await do(ctx, ops.goal, goal_id)

    return server


class Endpoint:
    """The /mcp endpoint: the key is checked before MCP sees the request."""

    def __init__(self, server: MCPServer, db):
        server.streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=True,
            json_response=True,
            # Clients reach the core by its LAN or ZeroTier address. No cookie
            # works here, only the key, so a rebinding page gains nothing.
            transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        )
        self.manager = server.session_manager
        self.db = db

    def run(self):
        """Open while the core runs (in its lifespan)."""
        return self.manager.run()

    async def __call__(self, scope, receive, send):
        headers = dict(scope.get("headers") or [])
        key = clients.bearer(headers.get(b"authorization", b"").decode("latin-1"))
        if await clients.check(self.db, key) is None:
            await asyncio.sleep(1)  # slow down guessing
            response = JSONResponse(
                {"detail": "a client key is needed: Omniscient → Settings → Clients"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return
        await self.manager.handle_request(scope, receive, send)
