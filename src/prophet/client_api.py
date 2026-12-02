"""The HTTP API for clients: /api/v1, with a key from Settings → Clients.

Every request carries `Authorization: Bearer <key>`. The routes are thin:
what they do is in `client_ops.ClientOps`, the same as the MCP server's
tools. A refusal answers {"detail": "<why>"} with its status (403 a scope
is missing, 404 no such thing, 409 not in that state, 422 a bad request).

`GET /api/v1/events` is a Server-Sent Events stream: the client keeps one
connection open and the core writes each event as it happens.
"""

import asyncio
import contextlib
import json
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from prophet import clients
from prophet.client_ops import WAIT_MAX, ClientOps, OpError

KEEPALIVE = 15  # seconds of quiet before a comment line keeps the connection open


class ChatBody(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    project: str | None = Field(default=None, max_length=80)


class AnswerBody(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class TaskBody(BaseModel):
    goal: str = Field(min_length=10, max_length=200_000)
    project: str | None = Field(default=None, max_length=80)
    # Left out: the project's default kind (Analysis without a project).
    kind: str | None = Field(default=None, pattern=r"^(auto|analysis|general|swarm)$")


class GoalBody(BaseModel):
    project: str = Field(min_length=1, max_length=80)
    goal: str = Field(min_length=10, max_length=4000)
    search: str = Field(min_length=5, max_length=100)
    holdout: str = Field(min_length=5, max_length=100)
    criterion: str = Field(default="", max_length=2000)


class MemoryBody(BaseModel):
    key: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=100_000)
    title: str = Field(default="", max_length=200)
    happened_at: datetime | None = None
    project: str | None = Field(default=None, max_length=80)
    news: bool = True


def _sse(event_id: str, name: str, data) -> str:
    body = json.dumps(data, default=str, ensure_ascii=False)
    return f"id: {event_id}\nevent: {name}\ndata: {body}\n\n"


def router(ops: ClientOps, db) -> APIRouter:
    async def client_of(authorization: Annotated[str | None, Header()] = None) -> dict:
        client = await clients.check(db, clients.bearer(authorization))
        if client is None:
            await asyncio.sleep(1)  # slow down guessing
            raise HTTPException(401, "client_key_required", headers={"WWW-Authenticate": "Bearer"})
        return client

    Client = Annotated[dict, Depends(client_of)]
    api = APIRouter(prefix="/api/v1")

    async def do(op, *args, **kwargs):
        try:
            return await op(*args, **kwargs)
        except OpError as exc:
            raise HTTPException(exc.status, str(exc)) from None

    @api.get("/me")
    async def me(client: Client):
        """Who this key is and what it may do: for a client to check its key."""
        return {"name": client["name"], "scopes": client["scopes"]}

    @api.get("/plugin/settings")
    async def plugin_settings(client: Client):
        """For a plugin's own server: its settings as the owner set them."""
        return await do(ops.plugin_settings, client)

    @api.get("/projects")
    async def projects(client: Client):
        return await do(ops.projects, client)

    # ---- chat ---------------------------------------------------------------

    @api.post("/chat")
    async def chat(client: Client, body: ChatBody):
        """Send a message; the answer comes in the run (GET /runs/{id}) and as events."""
        return {"run_id": await do(ops.chat, client, body.text, body.project)}

    @api.get("/runs/{run_id}")
    async def run(client: Client, run_id: int, wait: Annotated[int, Query(ge=0)] = 0):
        """A chat run; `wait` seconds (up to 120) to wait for it to end or ask."""
        return await do(ops.run, client, run_id, min(wait, WAIT_MAX))

    @api.post("/runs/{run_id}/cancel")
    async def cancel_run(client: Client, run_id: int):
        await do(ops.cancel_run, client, run_id)
        return {"ok": True}

    @api.get("/messages")
    async def messages(client: Client, project: str | None = None, limit: int = 20):
        return await do(ops.messages, client, project, limit)

    @api.get("/questions")
    async def questions(client: Client):
        return await do(ops.open_questions, client)

    @api.post("/questions/{question_id}/answer")
    async def answer(client: Client, question_id: int, body: AnswerBody):
        await do(ops.answer, client, question_id, body.text)
        return {"ok": True}

    @api.get("/events")
    async def events(
        client: Client,
        request: Request,
        run: int | None = None,
        last_event_id: Annotated[str | None, Header()] = None,
    ):
        """Server-Sent Events: message, question; with ?run= also step and run."""
        cursor = await do(ops.events_from, client, run, last_event_id or "")
        stream = ops.events(run, cursor)

        async def body():
            pending = asyncio.ensure_future(anext(stream))
            try:
                while True:
                    done, _ = await asyncio.wait({pending}, timeout=KEEPALIVE)
                    if not done:
                        if await request.is_disconnected():
                            return
                        yield ": keepalive\n\n"
                        continue
                    try:
                        item = pending.result()
                    except StopAsyncIteration:
                        return
                    yield _sse(*item)
                    pending = asyncio.ensure_future(anext(stream))
            finally:  # the client went away: stop looking at the database
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending
                await stream.aclose()

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ---- tasks and goals ------------------------------------------------------

    @api.post("/tasks")
    async def start_task(client: Client, body: TaskBody):
        return {"task_id": await do(ops.start_task, client, body.goal, body.project, body.kind)}

    @api.get("/tasks/{task_id}")
    async def task(client: Client, task_id: int):
        return await do(ops.task, client, task_id)

    @api.post("/tasks/{task_id}/cancel")
    async def cancel_task(client: Client, task_id: int):
        await do(ops.cancel_task, client, task_id)
        return {"ok": True}

    @api.post("/goals")
    async def start_goal(client: Client, body: GoalBody):
        goal_id = await do(
            ops.start_goal,
            client,
            body.project,
            body.goal,
            body.criterion,
            body.search,
            body.holdout,
        )
        return {"goal_id": goal_id}

    @api.get("/goals/{goal_id}")
    async def goal(client: Client, goal_id: int):
        return await do(ops.goal, client, goal_id)

    # ---- memory ---------------------------------------------------------------

    @api.post("/memory")
    async def remember(client: Client, body: MemoryBody):
        return await do(
            ops.remember,
            client,
            body.key,
            body.text,
            title=body.title,
            happened_at=body.happened_at,
            project=body.project,
            news=body.news,
        )

    @api.delete("/memory")
    async def forget(
        client: Client,
        key: Annotated[str | None, Query(max_length=200)] = None,
        prefix: Annotated[str | None, Query(max_length=200)] = None,
    ):
        return {"forgotten": await do(ops.forget, client, key, prefix)}

    return api
