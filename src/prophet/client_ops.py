"""What a client may do, in one place for every way clients reach the core.

The MCP server (`mcp_server.py`) and the HTTP API (`client_api.py`) both
call these functions. Each function takes the client the key belongs
to and checks its scope first. They use the same runners as Omniscient, so
everything a client starts is traced and shows in Omniscient like the
owner's own work, with the client's name as the channel.

A client is not the owner: it cannot approve calls, switch tools on or
touch settings. There is simply no function here that would.
"""

import asyncio
import re
import time
from datetime import UTC, datetime, timedelta

from prophet import clients, plugins
from prophet.agent import MAIN_CONVERSATION, RunError
from prophet.goals import GoalError
from prophet.tasks import TaskError

WAIT_MAX = 120  # seconds a call may wait for a run; MCP clients time out after a while
FINAL = ("done", "failed", "cancelled", "paused")
REPORT_LIMIT = 20000  # characters of a task's report in one answer
MEMORY_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,199}")
MEMORY_TEXT = 100_000  # characters of one text a client puts into memory
MEMORY_FUTURE = timedelta(days=1)  # a text may not be dated later than this


class OpError(ValueError):
    """A refusal the client should see as is. `status` is its HTTP status:
    403 a scope is missing, 404 no such thing, 409 not in that state,
    422 a bad request."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


def need(client: dict, scope: str) -> None:
    if scope not in client["scopes"]:
        raise OpError(
            f'this key has no "{scope}" scope; the owner can add it in Settings', status=403
        )


async def _project(conn, project: str | None) -> int | None:
    """A project by name or number; None (or "") is the general chat."""
    if project is None or not str(project).strip():
        return None
    text = str(project).strip().removeprefix("#")
    if text.isdigit():
        row = await (
            await conn.execute("SELECT id FROM projects WHERE id = %s", (int(text),))
        ).fetchone()
    else:
        row = await (
            await conn.execute("SELECT id FROM projects WHERE lower(name) = lower(%s)", (text,))
        ).fetchone()
    if row is None:
        names = await (
            await conn.execute("SELECT name FROM projects ORDER BY lower(name)")
        ).fetchall()
        known = ", ".join(r["name"] for r in names) or "there are no projects yet"
        raise OpError(f'no project "{text}"; there are: {known}', status=404)
    return row["id"]


class ClientOps:
    def __init__(self, db, runner, tasks, goals):
        self.db = db
        self.runner = runner
        self.tasks = tasks
        self.goals = goals

    # ---- what there is ------------------------------------------------------

    async def plugin_settings(self, client: dict) -> dict:
        """The owner's settings for the plugin whose key this is."""
        found = await plugins.settings_of_key(self.db, client["id"])
        if found is None:
            raise OpError("this key is not a plugin's", status=404)
        return found

    async def projects(self, client: dict) -> list[dict]:
        async with self.db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT id, name, description FROM projects ORDER BY lower(name)"
                )
            ).fetchall()

    # ---- chat ---------------------------------------------------------------

    async def chat(self, client: dict, text: str, project: str | None) -> int:
        """Send a message to Prophet; returns the run that answers it.

        Unlike Omniscient, words like "stop" are not commands here and a
        message is never taken as the answer to an open question: a client
        says what it means with `cancel_run` and `answer`.
        """
        need(client, "chat")
        text = text.strip()
        if not text:
            raise OpError("the message is empty", status=422)
        async with self.db.connection() as conn:
            project_id = await _project(conn, project)
        try:
            return await self.runner.ask(
                text, channel=clients.channel(client), project_id=project_id
            )
        except RunError as exc:
            raise OpError(str(exc)) from exc

    async def run(self, client: dict, run_id: int, wait: float = 0) -> dict:
        """A chat run as it is now, after waiting up to `wait` seconds for it to end
        or to ask the owner something."""
        need(client, "chat")
        deadline = time.monotonic() + max(0.0, min(float(wait), WAIT_MAX))
        while True:
            async with self.db.connection() as conn:
                run = await (
                    await conn.execute(
                        "SELECT id, status, error, conversation_id FROM runs WHERE id = %s",
                        (run_id,),
                    )
                ).fetchone()
                if run is None:
                    raise OpError(f"no run #{run_id}", status=404)
                if run["status"] != "running" or time.monotonic() >= deadline:
                    return await self._run_view(conn, run)
            await asyncio.sleep(0.5)

    async def _run_view(self, conn, run: dict) -> dict:
        answer = await (
            await conn.execute(
                "SELECT content FROM messages WHERE run_id = %s AND role = 'assistant'"
                " ORDER BY id DESC LIMIT 1",
                (run["id"],),
            )
        ).fetchone()
        questions = await (
            await conn.execute(
                "SELECT id, question, options FROM questions WHERE run_id = %s AND status = 'open'"
                " ORDER BY id",
                (run["id"],),
            )
        ).fetchall()
        project = await (
            await conn.execute(
                "SELECT name FROM projects WHERE conversation_id = %s", (run["conversation_id"],)
            )
        ).fetchone()
        view = {
            "run_id": run["id"],
            "status": run["status"],
            "project": project["name"] if project else None,
            "answer": answer["content"] if answer else None,
            "questions": questions,
        }
        if run["error"]:
            view["error"] = run["error"]
        if run["status"] == "running":
            view["hint"] = "still working: ask for this run again to wait more"
        return view

    async def messages(self, client: dict, project: str | None, limit: int = 20) -> list[dict]:
        """The latest messages of a chat, oldest first."""
        need(client, "chat")
        limit = max(1, min(int(limit), 100))
        async with self.db.connection() as conn:
            project_id = await _project(conn, project)
            conversation = MAIN_CONVERSATION
            if project_id is not None:
                conversation = (
                    await (
                        await conn.execute(
                            "SELECT conversation_id FROM projects WHERE id = %s", (project_id,)
                        )
                    ).fetchone()
                )["conversation_id"]
            return await (
                await conn.execute(
                    "SELECT * FROM (SELECT id, role, content, channel, run_id, task_id,"
                    " created_at FROM messages WHERE conversation_id = %s AND channel <> 'stage'"
                    " ORDER BY id DESC LIMIT %s) m ORDER BY id",
                    (conversation, limit),
                )
            ).fetchall()

    async def answer(self, client: dict, question_id: int, text: str) -> None:
        need(client, "chat")
        if not text.strip():
            raise OpError("the answer is empty", status=422)
        if not await self.runner.answer(question_id, text.strip(), channel=clients.channel(client)):
            raise OpError(f"question #{question_id} is not open")

    async def open_questions(self, client: dict) -> list[dict]:
        need(client, "chat")
        async with self.db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT q.id, q.run_id, q.question, q.options, q.created_at, ts.task_id,"
                    " p.name AS project FROM questions q JOIN runs r ON r.id = q.run_id"
                    " LEFT JOIN projects p ON p.id = r.project_id"
                    " LEFT JOIN task_steps ts ON ts.run_id = q.run_id"
                    " WHERE q.status = 'open' ORDER BY q.id"
                )
            ).fetchall()

    async def cancel_run(self, client: dict, run_id: int) -> None:
        need(client, "chat")
        if not await self.runner.cancel(run_id):
            raise OpError(f"run #{run_id} is not running, paused or waiting")

    # ---- tasks --------------------------------------------------------------

    async def start_task(
        self, client: dict, goal: str, project: str | None, kind: str | None = None
    ) -> int:
        need(client, "tasks")
        goal = goal.strip()
        if len(goal) < 10:
            raise OpError("describe the task in at least 10 characters", status=422)
        async with self.db.connection() as conn:
            project_id = await _project(conn, project)
        try:
            return await self.tasks.create(goal, project_id, kind=kind)
        except RunError as exc:
            raise OpError(str(exc)) from exc
        except TaskError as exc:
            raise OpError(str(exc), status=422) from exc

    async def task(self, client: dict, task_id: int) -> dict:
        need(client, "tasks")
        async with self.db.connection() as conn:
            task = await (
                await conn.execute(
                    "SELECT t.id, t.goal, t.status, t.report, t.error, t.created_at,"
                    " t.finished_at, p.name AS project FROM tasks t"
                    " LEFT JOIN projects p ON p.id = t.project_id WHERE t.id = %s",
                    (task_id,),
                )
            ).fetchone()
            if task is None:
                raise OpError(f"no task #{task_id}", status=404)
            task["steps"] = await (
                await conn.execute(
                    "SELECT position, title, status FROM task_steps WHERE task_id = %s"
                    " ORDER BY position",
                    (task_id,),
                )
            ).fetchall()
            task["questions"] = await (
                await conn.execute(
                    "SELECT q.id, q.question FROM questions q"
                    " JOIN task_steps s ON s.run_id = q.run_id"
                    " WHERE s.task_id = %s AND q.status = 'open' ORDER BY q.id",
                    (task_id,),
                )
            ).fetchall()
        if task["report"] and len(task["report"]) > REPORT_LIMIT:
            cut = "\n[… cut: the full report is in Omniscient]"
            task["report"] = task["report"][:REPORT_LIMIT] + cut
        if not task["error"]:
            del task["error"]
        return task

    async def cancel_task(self, client: dict, task_id: int) -> None:
        need(client, "tasks")
        if not await self.tasks.cancel(task_id):
            raise OpError(f"task #{task_id} is not running")

    # ---- goals --------------------------------------------------------------

    async def start_goal(
        self, client: dict, project: str, goal: str, criterion: str, search: str, holdout: str
    ) -> int:
        need(client, "goals")
        async with self.db.connection() as conn:
            project_id = await _project(conn, project)
        if project_id is None:
            raise OpError("a goal belongs to a project: name one", status=422)
        try:
            return await self.goals.create(
                project_id, goal.strip(), criterion.strip(), search.strip(), holdout.strip()
            )
        except (GoalError, ValueError) as exc:
            busy = str(exc).startswith("a goal is open")
            raise OpError(str(exc), status=409 if busy else 422) from exc
        except RunError as exc:
            raise OpError(str(exc)) from exc

    async def goal(self, client: dict, goal_id: int) -> dict:
        need(client, "goals")
        try:
            g = await self.goals.get(goal_id)
        except GoalError as exc:
            raise OpError(f"no goal #{goal_id}", status=404) from exc
        async with self.db.connection() as conn:
            hypotheses = await (
                await conn.execute(
                    "SELECT id, statement, status, verdict FROM hypotheses WHERE goal_id = %s"
                    " ORDER BY id",
                    (goal_id,),
                )
            ).fetchall()
            project = await (
                await conn.execute("SELECT name FROM projects WHERE id = %s", (g["project_id"],))
            ).fetchone()
        keep = ("id", "goal", "criterion", "status", "created_at", "closed_at")
        return {
            **{k: g.get(k) for k in keep},
            "project": project["name"] if project else None,
            "hypotheses": hypotheses,
        }

    # ---- memory -------------------------------------------------------------

    async def remember(
        self,
        client: dict,
        key: str,
        text: str,
        *,
        title: str = "",
        happened_at: datetime | None = None,
        project: str | None = None,
        news: bool = True,
    ) -> dict:
        """Put a text into long-term memory under the client's own key.

        The same key again replaces the text. `news`: the Memory role reads it
        for facts (when the owner has proposals on); False keeps it for search
        only, such as old history a client brings in once.
        """
        need(client, "memory")
        if not MEMORY_KEY.fullmatch(key or ""):
            raise OpError(
                "key: 1-200 characters: letters, digits and . _ : / @ -, starting with a"
                " letter or digit",
                status=422,
            )
        text = (text or "").strip()
        if not text:
            raise OpError("the text is empty", status=422)
        if len(text) > MEMORY_TEXT:
            raise OpError(f"the text is longer than {MEMORY_TEXT} characters", status=422)
        title = " ".join((title or "").split())[:200] or key
        when = happened_at  # None: now for a new text, as it was for a known one
        if when is not None and when.tzinfo is None:
            raise OpError("happened_at needs a time zone", status=422)
        if when is not None and when > datetime.now(UTC) + MEMORY_FUTURE:
            raise OpError("happened_at is in the future", status=422)
        async with self.db.connection() as conn:
            project_id = await _project(conn, project)
            async with conn.transaction():
                row = await (
                    await conn.execute(
                        "INSERT INTO client_memory (client_id, key) VALUES (%s, %s)"
                        " ON CONFLICT (client_id, key) DO UPDATE SET key = excluded.key"
                        " RETURNING id",
                        (client["id"], key),
                    )
                ).fetchone()
                cur = await conn.execute(
                    "INSERT INTO memory_items (project_id, kind, source, source_id, title, body,"
                    " trust, hash, happened_at, distilled_at)"
                    " VALUES (%(project)s, 'episode', 'client', %(id)s, %(title)s, %(body)s,"
                    " 'auto', md5(%(body)s), coalesce(%(when)s::timestamptz, now()),"
                    " CASE WHEN %(news)s THEN NULL ELSE now() END)"
                    " ON CONFLICT (source, source_id) DO UPDATE SET"
                    " project_id = excluded.project_id, title = excluded.title,"
                    " body = excluded.body, hash = excluded.hash,"
                    " happened_at = coalesce(%(when)s::timestamptz, memory_items.happened_at),"
                    " distilled_at = excluded.distilled_at, updated_at = now()"
                    " WHERE memory_items.hash <> excluded.hash"
                    " OR memory_items.title <> excluded.title"
                    " OR memory_items.project_id IS DISTINCT FROM excluded.project_id"
                    " OR memory_items.happened_at <> coalesce(%(when)s::timestamptz,"
                    " memory_items.happened_at)",
                    {
                        "project": project_id,
                        "id": row["id"],
                        "title": title,
                        "body": text,
                        "when": when,
                        "news": news,
                    },
                )
        return {"key": key, "changed": cur.rowcount > 0}

    async def forget(self, client: dict, key: str | None = None, prefix: str | None = None) -> int:
        """Take the client's own texts out of memory: one key, or every key that
        starts with `prefix`. Returns how many."""
        need(client, "memory")
        if (key is None) == (prefix is None):
            raise OpError("give either key or prefix", status=422)
        if not MEMORY_KEY.fullmatch(key if key is not None else prefix):
            raise OpError("key or prefix: letters, digits and . _ : / @ -", status=422)
        if key is not None:
            where, params = "key = %s", (client["id"], key)
        else:
            # A prefix is matched literally: _ and % are no wildcards here.
            where, params = "left(key, %s) = %s", (client["id"], len(prefix), prefix)
        async with self.db.connection() as conn:
            async with conn.transaction():
                gone = await (
                    await conn.execute(
                        f"DELETE FROM client_memory WHERE client_id = %s AND {where}"  # noqa: S608
                        " RETURNING id",
                        params,
                    )
                ).fetchall()
                ids = [r["id"] for r in gone]
                if ids:
                    await conn.execute(
                        "DELETE FROM memory_items WHERE source = 'client' AND source_id = ANY(%s)",
                        (ids,),
                    )
        return len(ids)

    # ---- what happens: the event stream -----------------------------------------

    async def events_from(self, client: dict, run_id: int | None, last_event_id: str = ""):
        """Where a stream of `events` starts. Refuses a missing scope or run here,
        before the stream opens.

        The id of each event holds where the stream stands; a client that
        reconnects with it (Last-Event-ID) misses nothing. Without one, the
        stream starts now, or, for a run, at the run's beginning, so a client
        that connects after sending its message still gets the answer.
        """
        need(client, "chat")
        async with self.db.connection() as conn:
            if run_id is not None:
                run = await (
                    await conn.execute("SELECT id FROM runs WHERE id = %s", (run_id,))
                ).fetchone()
                if run is None:
                    raise OpError(f"no run #{run_id}", status=404)
            cursor = _parse_cursor(last_event_id)
            if cursor is None:
                cursor = await _start_cursor(conn, run_id)
        return cursor

    async def events(self, run_id: int | None, cursor: tuple[int, int, int]):
        """Events as they happen, for a client to listen instead of asking again.

        Yields (id, name, data). Always: `message` (a new message in any chat,
        also task cards and reports) and `question` (Prophet asks the owner).
        With a run: also its `step`s (each model or tool call) and `run` (its
        status when it changes); the stream ends when the run does.
        """
        m, q, s = cursor
        status = None
        while True:
            async with self.db.connection() as conn:
                if run_id is not None:
                    steps = await (
                        await conn.execute(
                            "SELECT id, kind, name, error IS NOT NULL AS failed FROM trace_spans"
                            " WHERE run_id = %s AND id > %s ORDER BY id LIMIT 200",
                            (run_id, s),
                        )
                    ).fetchall()
                    for step in steps:
                        s = step["id"]
                        yield f"{m}.{q}.{s}", "step", step
                questions = await (
                    await conn.execute(
                        "SELECT q.id, q.run_id, q.question, ts.task_id, p.name AS project"
                        " FROM questions q JOIN runs r ON r.id = q.run_id"
                        " LEFT JOIN projects p ON p.id = r.project_id"
                        " LEFT JOIN task_steps ts ON ts.run_id = q.run_id"
                        " WHERE q.id > %s ORDER BY q.id LIMIT 200",
                        (q,),
                    )
                ).fetchall()
                for question in questions:
                    q = question["id"]
                    yield f"{m}.{q}.{s}", "question", question
                messages = await (
                    await conn.execute(
                        "SELECT m.id, m.role, m.content, m.channel, m.run_id, m.task_id,"
                        " m.created_at, p.name AS project FROM messages m"
                        " LEFT JOIN projects p ON p.conversation_id = m.conversation_id"
                        " WHERE m.id > %s ORDER BY m.id LIMIT 200",
                        (m,),
                    )
                ).fetchall()
                for message in messages:
                    m = message["id"]
                    if message["channel"] != "stage":  # a quiet agent stage's answer
                        yield f"{m}.{q}.{s}", "message", message
                if run_id is not None:
                    now = (
                        await (
                            await conn.execute("SELECT status FROM runs WHERE id = %s", (run_id,))
                        ).fetchone()
                    )["status"]
                    if now != status:
                        status = now
                        yield f"{m}.{q}.{s}", "run", {"run_id": run_id, "status": now}
                    if now in FINAL:
                        return
            await asyncio.sleep(EVENTS_POLL)


EVENTS_POLL = 0.5  # seconds between looks at the database


def _parse_cursor(text: str | None) -> tuple[int, int, int] | None:
    parts = (text or "").strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


async def _start_cursor(conn, run_id: int | None) -> tuple[int, int, int]:
    """Now; for a run, just before its first message and question."""
    row = await (
        await conn.execute(
            "SELECT (SELECT coalesce(max(id), 0) FROM messages) AS m,"
            " (SELECT coalesce(max(id), 0) FROM questions) AS q"
        )
    ).fetchone()
    m, q = row["m"], row["q"]
    if run_id is not None:
        first = await (
            await conn.execute(
                "SELECT (SELECT min(id) FROM messages WHERE run_id = %s) AS m,"
                " (SELECT min(id) FROM questions WHERE run_id = %s) AS q",
                (run_id, run_id),
            )
        ).fetchone()
        m = first["m"] - 1 if first["m"] else m
        q = first["q"] - 1 if first["q"] else q
    return m, q, 0
