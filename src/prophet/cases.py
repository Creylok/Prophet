"""A case: one pass of an agent through its stages.

The order is fixed here, in code; the model only does the work inside a
stage. Each stage is an ordinary run in the agent's project (so it has a
trace, its SQL is kept and the owner can stop or cancel it), with:

- the agent's node tools, cut to the stage's own list when it has one;
- with the agent's `read_files` switch on, the folder tools
  (`prophet/folders.py`): granted folders only, and a folder request waits
  for the owner's card in the project's chat; with `write_files` also
  make_folder, write_file and edit_file in folders granted for writing;
- a fresh context: the agent, the case, the results of earlier stages and
  the stage's instructions.

A stage with a `done_tool` is done only when that tool succeeded in the
stage's run; the code checks the trace, not the model's word. If the run
ends without it, the run is told so once and goes on; then the case fails.

A work stage's answer must start with "Result" (its result) or "Blocked" (the
case fails). Any other answer is sent back once, then fails the case; so does a
run that asked for a folder whose card the owner has not answered: the next
stage never starts on work that was not done.

A waiting stage has no model: every `wait_minutes` the code calls one reading
node tool (`prophet/checks.py`) until its answer is not empty; that answer is
the stage's result. Its case stays running (one case per agent) and survives a
restart of the core. After `wait_hours` the owner is told once; the checks go
on until something is found or the owner cancels the case.

A task stage starts a task in the agent's project (`prophet/tasks.py`): its
instructions, with {case_note} filled in and the earlier stage's result added,
are the task's goal, of the project's default kind. The stage waits, holding its
case, until the task ends: its result is the task's report; a failed or
cancelled task fails the stage, and cancelling the case cancels the task. A task
interrupted by a restart waits for the owner to resume or cancel it.

A work stage may send its case back to an earlier stage: when its
`loop_when` tool succeeded in the stage's run (the trace says so, not the
model), the case goes on from `loop_to` in a new round. In the last of
`loop_rounds` rounds that tool is not offered, so the case can only go on.
Each round keeps its own stage rows; later stages see every earlier result.

A case started in shadow mode stays in shadow mode to its end: its acting
tools only return what they would have done (`prophet/agents.py`).

A done case wakes the agents its agent is linked to (`agents.links`): each
gets a case whose note is this case's last stage result. A chain of wakes may
come back to an agent; each link caps how many wakes in a row may pass it
(0: no cap). A case woken by a shadow case is in shadow mode too.

The project's chat gets a line when a case starts and its result when it ends:
the "done" message carries the last stage's result and links its trace. A
stage's own answer stays out of the chat (kept for the case, channel "stage"),
so the result is shown once; with the agent's `show_stages` switch on, every
work stage's answer shows in the chat as it comes and the "done" message only
points to the last one.
A case cut off by a restart of the core fails with a note, unless it was waiting
or its stage's run waits for the owner (an approval or a question).
"""

import asyncio
import json
import logging
from datetime import UTC, datetime

from prophet import agents, checks, limits, skills
from prophet.agent import AgentRunner, RunError
from prophet.commands import NAME as RUN_COMMAND
from prophet.folders import TOOLS as FOLDER_TOOLS
from prophet.folders import WRITE_TOOLS as FOLDER_WRITE_TOOLS
from prophet.nodes import tool_name
from prophet.tasks import GOAL_MAX, TaskError
from prophet.tools import PLAN

log = logging.getLogger("prophet.cases")

POLL = 1.0
WAIT_TICK = 5.0  # seconds between looks at a waiting stage
FOUND_CHARS = 6000  # of a waiting stage's find, kept as its result
WAKE_CHARS = 6000  # of a done case's last result, given to the agent it wakes
FINAL = {"done", "failed", "cancelled"}
NO_TASKS = ("start_task",)  # an agent's stage does its own work

STAGE = """\
You are {agent}, an autonomous agent of this system's owner. {description}

This is case #{case}{why}. Its stages, in order:
{plan}

{earlier}This stage: {name}{round}
{instructions}
{shadow}{done}{loop}
Do this stage only; later stages are done separately. When the stage is \
done, answer with its result: start with the word "Result", then what was \
done, with the numbers and where they came from. If you cannot do the stage \
(data, a tool or an answer is missing), do not answer with a Result: start \
with the word "Blocked", then exactly what is missing. The case stops there."""

SHADOW = (
    "\nShadow mode: tools that act (send, upload, change something) do nothing now; "
    "they return what they would have done. Go on as if they had worked, and say in "
    "your result what would have been done.\n"
)
DONE = "\nThe stage is done only after {tool} has succeeded.\n"
NOT_DONE = (
    "The stage is not done: {tool} has not succeeded in it. Call it now with the right "
    'arguments, or, if it cannot be done, answer starting with the word "Blocked", '
    "then what is missing."
)
NO_RESULT = (
    'The stage is not done: your answer does not start with the word "Result". If '
    'the stage\'s work is done, answer with its result, starting with "Result". If it '
    "cannot be done (an answer, a folder or a tool is missing, or a card waits for the "
    'owner), answer starting with the word "Blocked", then exactly what is missing.'
)
LOOP = (
    '\nIf {tool} succeeds in this stage, the case goes back to stage {back} "{name}" '
    "(round {next} of at most {rounds}); otherwise it goes on.\n"
)
LAST = (
    "\nThis is the last round ({rounds}): {tool} is not offered, the case goes on "
    "after this stage. If more would be needed, say so in your result.\n"
)


MARKUP = " \t\n*_#>`"


def blocked(answer: str | None) -> str | None:
    """What is missing, when the stage's answer says it cannot be done (it starts
    with "Blocked"); None when it does not."""
    text = (answer or "").lstrip(MARKUP)
    if not text.lower().startswith("blocked"):
        return None
    return text[len("blocked") :].lstrip(MARKUP + ":.-—")


def is_result(answer: str | None) -> bool:
    """Whether the stage's answer gives its result (it starts with "Result")."""
    return (answer or "").lstrip(MARKUP).lower().startswith("result")


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def fill(value, case: dict):
    """A waiting stage's arguments with {case_started}, {round_started} (when the
    case's current round began) and {case_note} filled in."""
    if isinstance(value, str):
        round_started = case.get("round_started_at") or case["created_at"]
        return (
            value.replace("{case_started}", _utc(case["created_at"]))
            .replace("{round_started}", _utc(round_started))
            .replace("{case_note}", case["note"])
        )
    if isinstance(value, list):
        return [fill(v, case) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, case) for k, v in value.items()}
    return value


def _label(name: str, rnd: int) -> str:
    return f"{name} (round {rnd})" if rnd > 1 else name


class CaseError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


def _file_tools(agent: dict) -> tuple[str, ...]:
    """The folder tools an agent's switches give its stages; writing includes reading."""
    tools = FOLDER_TOOLS
    if agent.get("commands") == "off":
        tools = tuple(t for t in tools if t != RUN_COMMAND)
    if agent.get("write_files"):
        return tools + FOLDER_WRITE_TOOLS
    return tools if agent["read_files"] else ()


class CaseRunner:
    def __init__(self, db, runner: AgentRunner, notify=None, hub=None):
        self.db = db
        self.runner = runner
        # async (text) -> None: Telegram, for cases that ask for it and for every
        # failure of a case the owner did not start (a schedule's, a linked agent's).
        self.notify = notify
        self.hub = hub  # node calls of waiting stages
        self.tasks = None  # the TaskRunner, for task stages (set by the app)
        self._drivers: dict[int, asyncio.Task] = {}

    # ---- public API ------------------------------------------------------------

    async def start(
        self,
        agent_id: int,
        started_by: str = "owner",
        note: str = "",
        telegram: bool = False,
        *,
        woken_by: dict | None = None,
    ) -> int:
        """Start a case. `woken_by` is the done case of another agent that wakes this
        one (`_wake`): its id, agent's name, chain and shadow."""
        async with self.db.connection() as conn:
            async with conn.transaction():
                agent = await agents.get(conn, agent_id)
                if agent["mode"] == "off":
                    raise CaseError(409, "agent_off")
                if not await agents.stages(conn, agent_id):
                    raise CaseError(409, "no_stages")
                busy = await (
                    await conn.execute(
                        "SELECT id FROM agent_cases WHERE agent_id = %s AND status = 'running'",
                        (agent_id,),
                    )
                ).fetchone()
                if busy:
                    raise CaseError(409, "case_running")
                # A case woken by a shadow case stays in shadow mode: what it gets
                # was not really done.
                shadow = agent["mode"] == "shadow" or bool(woken_by and woken_by["shadow"])
                chat = await (
                    await conn.execute(
                        "SELECT conversation_id FROM projects WHERE id = %s",
                        (agent["project_id"],),
                    )
                ).fetchone()
                case = await (
                    await conn.execute(
                        "INSERT INTO agent_cases (agent_id, status, shadow, started_by, note,"
                        " conversation_id, telegram, woken_by, chain)"
                        " VALUES (%s, 'running', %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                        (
                            agent_id,
                            shadow,
                            started_by,
                            note.strip(),
                            chat["conversation_id"],
                            telegram,
                            woken_by["id"] if woken_by else None,
                            woken_by["chain"] + 1 if woken_by else 0,
                        ),
                    )
                ).fetchone()
                mode = " in shadow mode" if shadow else ""
                why = f": {note.strip()}" if note.strip() else ""
                if woken_by:
                    why = f": woken by {woken_by['agent']}, case #{woken_by['id']}"
                await self._say(
                    conn,
                    chat["conversation_id"],
                    f"{agent['name']}: case #{case['id']} started{mode} ({started_by}){why}",
                )
        self._launch(case["id"])
        return case["id"]

    def _launch(self, case_id: int) -> None:
        driver = asyncio.create_task(self._drive(case_id))
        self._drivers[case_id] = driver
        driver.add_done_callback(lambda _: self._drivers.pop(case_id, None))

    async def cancel(self, case_id: int) -> bool:
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE agent_cases SET status = 'cancelled', finished_at = now()"
                " WHERE id = %s AND status = 'running'",
                (case_id,),
            )
            stage = await (
                await conn.execute(
                    "SELECT run_id FROM agent_case_stages"
                    " WHERE case_id = %s AND status = 'running'",
                    (case_id,),
                )
            ).fetchone()
            task = await (
                await conn.execute(
                    "SELECT task_id FROM agent_case_stages"
                    " WHERE case_id = %s AND status = 'waiting' AND task_id IS NOT NULL",
                    (case_id,),
                )
            ).fetchone()
            if cur.rowcount == 1:  # a waiting stage has no run to stop
                await conn.execute(
                    "UPDATE agent_case_stages SET status = 'cancelled', finished_at = now()"
                    " WHERE case_id = %s AND status = 'waiting'",
                    (case_id,),
                )
        if cur.rowcount != 1:
            return False
        if stage and stage["run_id"]:
            await self.runner.cancel(stage["run_id"])
        if task and self.tasks is not None:  # a task stage's task ends with its case
            await self.tasks.cancel(task["task_id"])
        return True

    async def recover(self) -> None:
        """After a restart no case is being driven: a waiting one goes on waiting,
        and so does one whose stage's run waits for the owner (an approval or a
        question); the others end."""
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE agent_case_stages s SET status = 'failed', finished_at = now()"
                " WHERE s.status = 'running' AND NOT EXISTS"
                " (SELECT 1 FROM runs r WHERE r.id = s.run_id AND r.status = 'waiting')"
            )
            await conn.execute(
                "UPDATE agent_cases c SET status = 'failed', finished_at = now(),"
                " error = 'interrupted by a restart of the core' WHERE status = 'running'"
                " AND NOT EXISTS (SELECT 1 FROM agent_case_stages s WHERE s.case_id = c.id"
                "  AND s.round = c.round AND s.position = c.stage"
                "  AND s.status IN ('waiting', 'running'))"
            )
            waiting = await (
                await conn.execute("SELECT id FROM agent_cases WHERE status = 'running'")
            ).fetchall()
        for row in waiting:
            self._launch(row["id"])

    async def check_now(self, case_id: int) -> bool:
        """A waiting case checks at once instead of at its next time."""
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE agent_case_stages s SET next_check_at = now() FROM agent_cases c"
                " WHERE c.id = s.case_id AND s.round = c.round AND s.position = c.stage"
                " AND c.id = %s"
                " AND c.status = 'running' AND s.status = 'waiting'",
                (case_id,),
            )
        return cur.rowcount == 1

    async def wait_longer(self, case_id: int) -> bool:
        """Move a waiting case's deadline on by its stage's wait_hours, from now."""
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE agent_case_stages s SET overdue_told = false,"
                " deadline_at = now() + make_interval(hours => st.wait_hours)"
                " FROM agent_cases c JOIN agent_stages st ON st.agent_id = c.agent_id"
                " WHERE c.id = s.case_id AND s.round = c.round AND s.position = c.stage"
                " AND st.position = c.stage"
                " AND c.id = %s AND c.status = 'running' AND s.status = 'waiting'"
                " AND st.kind = 'wait'",
                (case_id,),
            )
        return cur.rowcount == 1

    async def wait(self, case_id: int) -> None:
        driver = self._drivers.get(case_id)
        if driver is not None:
            await asyncio.gather(driver, return_exceptions=True)

    async def shutdown(self) -> None:
        for driver in list(self._drivers.values()):
            driver.cancel()
        await asyncio.gather(*self._drivers.values(), return_exceptions=True)

    # ---- the fixed order -------------------------------------------------------

    async def _drive(self, case_id: int) -> None:
        try:
            await self._work(case_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the case fails, the service keeps going
            log.exception("case %s failed", case_id)
            await self._end(case_id, "failed", error=f"{type(exc).__name__}: {exc}")

    async def _work(self, case_id: int) -> None:
        async with self.db.connection() as conn:
            case = await (
                await conn.execute("SELECT * FROM agent_cases WHERE id = %s", (case_id,))
            ).fetchone()
            agent = await agents.get(conn, case["agent_id"])
            plan = await agents.stages(conn, agent["id"])
            # A case taken up again after a restart goes on from its round and stage.
            earlier = await (
                await conn.execute(
                    "SELECT round, name, result FROM agent_case_stages WHERE case_id = %s"
                    " AND status = 'done' AND (round < %s OR (round = %s AND position < %s))"
                    " ORDER BY round, position",
                    (case_id, case["round"], case["round"], case["stage"]),
                )
            ).fetchall()
        results = [(_label(r["name"], r["round"]), r["result"] or "") for r in earlier]
        last = None  # (stage, round) of the last done stage
        i = next((n for n, s in enumerate(plan) if s["position"] >= case["stage"]), len(plan))
        while i < len(plan):
            stage = plan[i]
            if await self._cancelled(case_id):
                return
            status, result, again = await self._stage(case, agent, plan, stage, results)
            if status != "done":
                where = f'stage {stage["position"]} "{stage["name"]}"'
                if case["round"] > 1:
                    where += f" (round {case['round']})"
                if status == "cancelled":
                    # The case was cancelled (then this does nothing), or only its
                    # stage's run was (Cancel on the run): the case ends with it.
                    await self._end(case_id, "cancelled", error=f"{where}: its run was cancelled")
                else:
                    await self._end(case_id, "failed", error=f"{where}: {result}")
                return
            results.append((_label(stage["name"], case["round"]), result))
            last = (stage, case["round"])
            if again:
                case = await self._next_round(case, stage["loop_to"])
                i = next(n for n, s in enumerate(plan) if s["position"] == stage["loop_to"])
                continue
            i += 1
        # The chat gets the agent's output once: its last stage's result. Every
        # stage's result stays on the Agents page.
        summary = results[-1][1] if results else ""
        run_id, shown = None, False
        if last is not None and last[0]["kind"] == "work":
            run_id = await self._stage_run(case_id, last[1], last[0]["position"])
            shown = bool(agent.get("show_stages")) and run_id is not None
        await self._end(case_id, "done", summary=summary, run_id=run_id, shown=shown)
        await self._wake(case_id, results[-1][1] if results else "")

    async def _next_round(self, case: dict, back: int) -> dict:
        async with self.db.connection() as conn:
            return await (
                await conn.execute(
                    "UPDATE agent_cases SET round = round + 1, round_started_at = now(),"
                    " stage = %s WHERE id = %s RETURNING *",
                    (back, case["id"]),
                )
            ).fetchone()

    async def _stage(self, case, agent, plan, stage, results) -> tuple[str, str, bool]:
        """Run one stage: (status, result, whether the case goes back)."""
        if stage["kind"] == "wait":
            return (*await self._wait(case, agent, stage), False)
        if stage["kind"] == "task":
            return (*await self._task(case, agent, stage, results), False)
        position, rnd = stage["position"], case["round"]
        back = stage["loop_when"] if stage["loop_to"] else None
        last = back is not None and rnd >= stage["loop_rounds"]
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE agent_cases SET stage = %s WHERE id = %s", (position, case["id"])
            )
            # Taken up again after a restart, a stage whose run waits for the owner
            # goes on with that run.
            kept = await (
                await conn.execute(
                    "SELECT run_id FROM agent_case_stages WHERE case_id = %s AND round = %s"
                    " AND position = %s AND status = 'running' AND run_id IS NOT NULL",
                    (case["id"], rnd, position),
                )
            ).fetchone()
            if kept is None:
                await conn.execute(
                    "INSERT INTO agent_case_stages (case_id, round, position, name, status)"
                    " VALUES (%s, %s, %s, %s, 'running')",
                    (case["id"], rnd, position, stage["name"]),
                )
            given = await skills.for_step(conn, "agent", agent["project_id"])
            only = list(stage["tools"]) or None
            if last:  # the last round: the tool that sends the case back is not offered
                if only is None:
                    rows = await agents.tools(conn, agent["id"])
                    only = [agents.tool_key(t["node"], t["name"]) for t in rows]
                only = [k for k in only if k != back] or ["-/-"]
        lim = await limits.read(self.db)
        system = await self.runner.system_prompt(agent["project_id"])
        system += skills.prompt_part(given)
        prompt = self._prompt(case, agent, plan, stage, results)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        spec = {"id": agent["id"], "shadow": case["shadow"], "only": only}
        if not agent.get("show_stages"):
            spec["quiet"] = True  # its answer stays out of the chat (`agent._answer`)
        done = stage["done_tool"]
        reminded = nudged = False
        run_id = kept["run_id"] if kept else None
        while True:
            if kept is None:
                run_id = await self.runner.start(
                    case["conversation_id"],
                    messages,
                    exclude=NO_TASKS,
                    project_id=agent["project_id"],
                    max_steps=lim["check_steps"],
                    handoffs=lim["check_generations"] - 1,
                    role="check",
                    agent=spec,
                    also=(*_file_tools(agent), PLAN),
                    model=stage.get("model") or agent.get("model"),
                )
                await self._set_stage(case, position, "running", run_id=run_id)
            kept = None
            status, answer = await self._await_run(run_id)
            if status == "cancelled":
                await self._set_stage(case, position, "cancelled", answer)
                return "cancelled", answer or "", False
            if status != "done":
                await self._set_stage(case, position, "failed", answer)
                return "failed", answer or f"its run {status}", False
            missing = blocked(answer)
            if missing is not None:
                await self._set_stage(case, position, "failed", answer)
                return "failed", f"blocked: {missing}", False
            card = await self._folder_waiting(run_id)
            if card is not None:
                why = (
                    f"blocked: the owner's folder card #{card['id']} ({card['path']}) has no answer"
                )
                await self._set_stage(case, position, "failed", answer)
                return "failed", why, False
            if not is_result(answer):
                if nudged:
                    why = "the stage ended without a Result"
                    await self._set_stage(case, position, "failed", answer)
                    return "failed", why, False
                nudged = True
                messages = await self._messages(run_id)
                messages.append({"role": "user", "content": NO_RESULT})
                continue
            if not done or await self._succeeded(run_id, done):
                await self._set_stage(case, position, "done", answer)
                again = back is not None and not last and await self._succeeded(run_id, back)
                return "done", answer or "", again
            if reminded:
                why = f"{done} did not succeed in the stage"
                await self._set_stage(case, position, "failed", answer)
                return "failed", why, False
            reminded = True
            messages = await self._messages(run_id)
            remind = NOT_DONE.format(tool=self._model_name(done))
            messages.append({"role": "user", "content": remind})

    # ---- a task stage: a whole task, the stage waits for its report -----------

    async def _task(self, case, agent, stage, results) -> tuple[str, str]:
        position, rnd = stage["position"], case["round"]
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE agent_cases SET stage = %s WHERE id = %s", (position, case["id"])
            )
            # Taken up again after a restart, the stage waits for the task it started.
            kept = await (
                await conn.execute(
                    "SELECT task_id FROM agent_case_stages WHERE case_id = %s AND round = %s"
                    " AND position = %s AND status = 'waiting' AND task_id IS NOT NULL",
                    (case["id"], rnd, position),
                )
            ).fetchone()
            if kept is None:
                await conn.execute(
                    "INSERT INTO agent_case_stages (case_id, round, position, name, status)"
                    " VALUES (%s, %s, %s, %s, 'waiting')"
                    " ON CONFLICT (case_id, round, position) DO UPDATE SET status = 'waiting',"
                    " task_id = NULL, result = NULL, finished_at = NULL",
                    (case["id"], rnd, position, stage["name"]),
                )
        task_id = kept["task_id"] if kept else None
        if task_id is None:
            if self.tasks is None:
                await self._set_stage(case, position, "failed", "tasks cannot start here")
                return "failed", "tasks cannot start here"
            goal = self._task_goal(case, stage, results)
            try:
                task_id = await self.tasks.create(
                    goal, agent["project_id"], kind=None, case_id=case["id"]
                )
            except (TaskError, RunError) as exc:
                why = f"the task could not start: {exc}"
                await self._set_stage(case, position, "failed", why)
                return "failed", why
            async with self.db.connection() as conn:
                await conn.execute(
                    "UPDATE agent_case_stages SET task_id = %s"
                    " WHERE case_id = %s AND round = %s AND position = %s",
                    (task_id, case["id"], rnd, position),
                )
        while True:
            async with self.db.connection() as conn:
                task = await (
                    await conn.execute(
                        "SELECT status, report, error FROM tasks WHERE id = %s", (task_id,)
                    )
                ).fetchone()
            if await self._cancelled(case["id"]):
                if task and task["status"] in ("running", "interrupted"):
                    await self.tasks.cancel(task_id)
                await self._set_stage(case, position, "cancelled")
                return "cancelled", ""
            if task is None:
                why = f"task #{task_id} is gone"
                await self._set_stage(case, position, "failed", why)
                return "failed", why
            if task["status"] == "done":
                result = f"Result: task #{task_id}'s report:\n{task['report'] or ''}"
                await self._set_stage(case, position, "done", result)
                return "done", result
            if task["status"] in ("failed", "cancelled"):
                why = f"task #{task_id} {task['status']}"
                if task["error"]:
                    why += f": {task['error']}"
                await self._set_stage(case, position, "failed", why)
                return "failed", why
            await asyncio.sleep(WAIT_TICK)

    @staticmethod
    def _task_goal(case, stage, results) -> str:
        """The task's goal: the stage's instructions, then the earlier stage's result."""
        goal = fill(stage["instructions"], case).strip()
        if results:
            name, text = results[-1]
            head = f'\n\nThe result of the earlier stage "{name}":\n'
            room = max(1000, GOAL_MAX - len(goal) - len(head))
            if len(text) > room:
                text = text[:room] + " [cut]"
            goal += head + text
        return goal

    # ---- a waiting stage: the code checks, the model sleeps ---------------------

    async def _wait(self, case, agent, stage) -> tuple[str, str]:
        position, rnd = stage["position"], case["round"]
        key = stage["wait_tool"]
        node, tool = key.split("/", 1)
        args = fill(stage["wait_args"] or {}, case)
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE agent_cases SET stage = %s WHERE id = %s", (position, case["id"])
            )
            # Taken up again after a restart, the stage keeps its times and count.
            await conn.execute(
                "INSERT INTO agent_case_stages (case_id, round, position, name, status,"
                " next_check_at, deadline_at)"
                " VALUES (%s, %s, %s, %s, 'waiting', now(), now() + make_interval(hours => %s))"
                " ON CONFLICT (case_id, round, position) DO NOTHING",
                (case["id"], rnd, position, stage["name"], stage["wait_hours"]),
            )
        while True:
            if await self._cancelled(case["id"]):
                await self._set_stage(case, position, "cancelled")
                return "cancelled", ""
            async with self.db.connection() as conn:
                row = await (
                    await conn.execute(
                        "SELECT next_check_at, deadline_at, overdue_told, checks"
                        " FROM agent_case_stages"
                        " WHERE case_id = %s AND round = %s AND position = %s",
                        (case["id"], rnd, position),
                    )
                ).fetchone()
            now = datetime.now(UTC)
            if row["deadline_at"] <= now and not row["overdue_told"]:
                await self._overdue(case, agent, stage, row["checks"])
            if row["next_check_at"] > now:
                left = (row["next_check_at"] - now).total_seconds()
                await asyncio.sleep(min(WAIT_TICK, left))
                continue
            found, note = await self._check(case, agent, stage, node, tool, args)
            async with self.db.connection() as conn:
                await conn.execute(
                    "UPDATE agent_case_stages SET checks = checks + 1, last_check = %s,"
                    " next_check_at = now() + make_interval(mins => %s)"
                    " WHERE case_id = %s AND round = %s AND position = %s",
                    (note[:500], stage["wait_minutes"], case["id"], rnd, position),
                )
            if found is not None:
                await self._set_stage(case, position, "done", found)
                return "done", found
            if note.startswith("cannot wait"):
                await self._set_stage(case, position, "failed", note)
                return "failed", note

    async def _check(self, case, agent, stage, node, tool, args) -> tuple[str | None, str]:
        """One check: (the stage's result when something was found, how it went)."""
        async with self.db.connection() as conn:
            rows = await agents.tools(conn, agent["id"], self.hub.online())
        row = next((t for t in rows if t["node"] == node and t["name"] == tool), None)
        if row is None:
            return None, f"cannot wait: {node}/{tool} is gone"
        if row["acts"] or row["mode"] != "on":
            return None, f"cannot wait: {node}/{tool} must be a reading tool that is On"
        if not row["usable"]:
            return None, f"skipped: {node}/{tool} cannot be used now (node offline or tool off)"
        run_id, output, error = await checks.call(
            self.db,
            self.runner,
            self.hub,
            node=node,
            tool=tool,
            args=args,
            project_id=agent["project_id"],
            state={"case": case["id"], "stage": stage["position"]},
        )
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE agent_case_stages SET run_id = %s"
                " WHERE case_id = %s AND round = %s AND position = %s",
                (run_id, case["id"], case["round"], stage["position"]),
            )
        if error:
            return None, f"check failed (trace run #{run_id}): {error}"
        if checks.empty(output):
            return None, "nothing yet"
        text = json.dumps(output, ensure_ascii=False, default=str)
        if len(text) > FOUND_CHARS:
            text = text[:FOUND_CHARS] + " [cut]"
        name = tool_name(node, tool)
        return f"Result: {name} found this (trace run #{run_id}):\n{text}", "found"

    async def _overdue(self, case, agent, stage, done_checks: int) -> None:
        """Tell the owner once that the deadline passed; the checks go on."""
        text = (
            f"{agent['name']}: case #{case['id']} has waited past its deadline at stage"
            f' "{stage["name"]}" ({done_checks} checks, nothing yet). It goes on checking:'
            " on the Agents page you can wait longer or cancel the case."
        )
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE agent_case_stages SET overdue_told = true"
                " WHERE case_id = %s AND round = %s AND position = %s",
                (case["id"], case["round"], stage["position"]),
            )
            await self._say(conn, case["conversation_id"], text)
        unattended = case["started_by"] != "owner"
        if (case["telegram"] or unattended) and self.notify is not None:
            try:
                await self.notify(text)
            except Exception as exc:  # the chat has it anyway
                log.warning("case %s: Telegram failed: %s", case["id"], type(exc).__name__)

    def _prompt(self, case, agent, plan, stage, results) -> str:
        done = stage["done_tool"]
        lines = [
            f"{s['position']}. {s['name']}" + (" (this stage)" if s is stage else "") for s in plan
        ]
        earlier = ""
        if results:
            earlier = "Results of the earlier stages:\n" + "\n\n".join(
                f"{name}:\n{text}" for name, text in results
            )
            earlier += "\n\n"
        loop = ""
        if stage["loop_to"]:
            tool = self._model_name(stage["loop_when"])
            if case["round"] >= stage["loop_rounds"]:
                loop = LAST.format(rounds=stage["loop_rounds"], tool=tool)
            else:
                to = next(s for s in plan if s["position"] == stage["loop_to"])
                loop = LOOP.format(
                    tool=tool,
                    back=to["position"],
                    name=to["name"],
                    next=case["round"] + 1,
                    rounds=stage["loop_rounds"],
                )
        return STAGE.format(
            agent=agent["name"],
            description=agent["description"],
            case=case["id"],
            why=f", started because: {case['note']}" if case["note"] else "",
            plan="\n".join(lines),
            earlier=earlier,
            name=stage["name"],
            round=f" (round {case['round']})" if case["round"] > 1 else "",
            instructions=stage["instructions"] or "(no instructions: use the agent's knowledge)",
            shadow=SHADOW if case["shadow"] else "",
            done=DONE.format(tool=self._model_name(done)) if done else "",
            loop=loop,
        )

    @staticmethod
    def _model_name(key: str) -> str:
        node, tool = key.split("/", 1)
        return tool_name(node, tool)

    async def _succeeded(self, run_id: int, key: str) -> bool:
        """Whether the stage's run called this tool without an error (in the trace)."""
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT 1 FROM trace_spans WHERE run_id = %s AND kind = 'tool'"
                    " AND name = %s AND error IS NULL LIMIT 1",
                    (run_id, self._model_name(key)),
                )
            ).fetchone()
        return row is not None

    async def _folder_waiting(self, run_id: int) -> dict | None:
        """A folder the stage's run asked for that the owner has not answered yet
        (its card is still open): the stage cannot have done its work."""
        async with self.db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT f.id, f.path FROM trace_spans s"
                    " JOIN node_folders f ON f.id = (s.output->>'request')::bigint"
                    " WHERE s.run_id = %s AND s.kind = 'tool' AND s.name = 'request_folder'"
                    " AND s.output->>'status' = 'asked' AND f.status = 'asked'"
                    " ORDER BY s.id DESC LIMIT 1",
                    (run_id,),
                )
            ).fetchone()

    # ---- storage ---------------------------------------------------------------

    async def _await_run(self, run_id: int) -> tuple[str, str | None]:
        """Wait for a run to end; a paused or waiting run is waited for."""
        while True:
            async with self.db.connection() as conn:
                run = await (
                    await conn.execute("SELECT status FROM runs WHERE id = %s", (run_id,))
                ).fetchone()
                if run["status"] in FINAL:
                    answer = await (
                        await conn.execute(
                            "SELECT content FROM messages WHERE run_id = %s AND role = 'assistant'"
                            " ORDER BY id DESC LIMIT 1",
                            (run_id,),
                        )
                    ).fetchone()
                    return run["status"], answer["content"] if answer else None
            await asyncio.sleep(POLL)

    async def _messages(self, run_id: int) -> list[dict]:
        async with self.db.connection() as conn:
            run = await (
                await conn.execute("SELECT state FROM runs WHERE id = %s", (run_id,))
            ).fetchone()
        return list(run["state"]["messages"])

    async def _cancelled(self, case_id: int) -> bool:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute("SELECT status FROM agent_cases WHERE id = %s", (case_id,))
            ).fetchone()
        return row is None or row["status"] == "cancelled"

    async def _set_stage(
        self, case: dict, position: int, status: str, result=None, run_id=None
    ) -> None:
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE agent_case_stages SET status = %s, result = coalesce(%s, result),"
                " run_id = coalesce(%s, run_id),"
                " finished_at = CASE WHEN %s = 'running' THEN NULL ELSE now() END"
                " WHERE case_id = %s AND round = %s AND position = %s",
                (status, result, run_id, status, case["id"], case["round"], position),
            )

    async def _stage_run(self, case_id: int, rnd: int, position: int) -> int | None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT run_id FROM agent_case_stages"
                    " WHERE case_id = %s AND round = %s AND position = %s",
                    (case_id, rnd, position),
                )
            ).fetchone()
        return row["run_id"] if row else None

    async def _end(
        self, case_id: int, status: str, *, error=None, summary=None, run_id=None, shown=False
    ) -> None:
        """End a case and tell the chat (and Telegram if asked). `run_id` is the last
        stage's run, linked from the message; `shown`: its answer is in the chat
        already (`show_stages`), so the chat's message does not repeat it."""
        async with self.db.connection() as conn:
            async with conn.transaction():
                row = await (
                    await conn.execute(
                        "UPDATE agent_cases SET status = %s, error = %s, finished_at = now()"
                        " WHERE id = %s AND status = 'running'"
                        " RETURNING conversation_id, agent_id, shadow, telegram, started_by",
                        (status, error, case_id),
                    )
                ).fetchone()
                if row is None:
                    return
                name = (await agents.get(conn, row["agent_id"]))["name"]
                shadow = " (shadow mode: nothing was really done)" if row["shadow"] else ""
                said = None
                if status == "done":
                    text = f"{name}: case #{case_id} done{shadow}.\n\n{summary}"
                    if shown:
                        said = f"{name}: case #{case_id} done{shadow}. Its result is above."
                else:
                    text = f"{name}: case #{case_id} {status}{shadow}: {error}"
                await self._say(conn, row["conversation_id"], said or text, run_id)
        # The schedule's flag is for results; a failure of work the owner did not
        # start reaches Telegram always, and stays on the "Needs you" list (Prophet_v2#257).
        unattended = status == "failed" and row["started_by"] != "owner"
        if (row["telegram"] or unattended) and self.notify is not None:
            try:
                await self.notify(text)
            except Exception as exc:  # the chat has it anyway
                log.warning("case %s: Telegram failed: %s", case_id, type(exc).__name__)

    async def _wake(self, case_id: int, output: str) -> None:
        """A done case wakes the agents its agent is linked to, with its last stage's
        result as their note. A link's `rounds` caps the wakes in a row (0: no cap)."""
        async with self.db.connection() as conn:
            case = await (
                await conn.execute(
                    "SELECT c.id, c.agent_id, a.name AS agent, c.chain, c.shadow,"
                    " c.conversation_id FROM agent_cases c JOIN agents a ON a.id = c.agent_id"
                    " WHERE c.id = %s AND c.status = 'done'",
                    (case_id,),
                )
            ).fetchone()
            if case is None:
                return
            targets = await (
                await conn.execute(
                    "SELECT l.to_agent_id, l.rounds, a.name FROM agent_links l"
                    " JOIN agents a ON a.id = l.to_agent_id"
                    " WHERE l.from_agent_id = %s AND l.enabled ORDER BY l.id",
                    (case["agent_id"],),
                )
            ).fetchall()
        if len(output) > WAKE_CHARS:
            output = output[:WAKE_CHARS] + "\n[… cut]"
        note = f"{case['agent']} finished case #{case_id}. Its result:\n{output}"
        for t in targets:
            if t["rounds"] and case["chain"] + 1 > t["rounds"]:
                said = (
                    f"{case['agent']}: did not wake {t['name']}: {case['chain']} wakes in a row,"
                    f" the link's limit is {t['rounds']}"
                )
            else:
                try:
                    await self.start(t["to_agent_id"], "agent", note, woken_by=case)
                    continue
                except (CaseError, agents.AgentError) as exc:
                    said = f"{case['agent']}: could not wake {t['name']}: {exc.code}"
            async with self.db.connection() as conn:
                await self._say(conn, case["conversation_id"], said)

    @staticmethod
    async def _say(conn, conversation_id: int, text: str, run_id: int | None = None) -> None:
        await conn.execute(
            "INSERT INTO messages (conversation_id, role, content, channel, run_id)"
            " VALUES (%s, 'assistant', %s, 'agent', %s)",
            (conversation_id, text, run_id),
        )
