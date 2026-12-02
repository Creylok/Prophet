"""When an agent works on its own: schedules.

A schedule fires every N minutes, or each day, week or month at a time of
day in its time zone. It either starts a case (the agent's stages), or checks
first: it calls one of the agent's reading node tools without the model and
starts a case only when the result is not empty and differs from the last
check, with the result in the case's note. A check is traced like any other
tool call, in a run of its own.

A time missed while the core was down fires once at start when the schedule
catches up; otherwise it is skipped. A fire that cannot start a case (the
agent is off, has no stages, or a case is still running) is noted on the
schedule and skipped; only one that is news (not an agent turned off, not a
case still running) is also told in Telegram. Nothing here knows what any agent is for.
"""

import asyncio
import calendar
import hashlib
import json
import logging
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from psycopg.types.json import Jsonb

from prophet import agents, checks
from prophet.cases import CaseError
from prophet.nodes import tool_name

log = logging.getLogger("prophet.schedules")

TICK = 20.0  # seconds between looks for due schedules
EVERY = ("minutes", "day", "week", "month")
ACTIONS = ("case", "check")
NOTE_CHARS = 2000  # of a check's result, passed to the case
NO_MODEL = checks.NO_MODEL


class ScheduleError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


# ---- the times ---------------------------------------------------------------------


def next_time(s: dict, after: datetime) -> datetime:
    """The first time after `after` at which this schedule fires."""
    if s["every"] == "minutes":
        return after + timedelta(minutes=s["minutes"])
    tz = ZoneInfo(s["tz"])
    local = after.astimezone(tz)
    at = s["at"]

    def at_day(d: date) -> datetime:
        return datetime.combine(d, at, tzinfo=tz)

    if s["every"] == "day":
        found = at_day(local.date())
        if found <= local:
            found = at_day(local.date() + timedelta(days=1))
    elif s["every"] == "week":
        ahead = (s["weekday"] - local.weekday()) % 7
        found = at_day(local.date() + timedelta(days=ahead))
        if found <= local:
            found = at_day(local.date() + timedelta(days=ahead + 7))
    else:
        year, month = local.year, local.month
        while True:
            last = calendar.monthrange(year, month)[1]
            day = last if s["monthday"] == -1 else s["monthday"]
            found = at_day(date(year, month, day))
            if found > local:
                break
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return found.astimezone(UTC)


def check(body: dict) -> dict:
    """The schedule's fields, checked; raise ScheduleError on the first wrong one."""
    name = (body.get("name") or "").strip()
    if not name:
        raise ScheduleError(422, "empty_name")
    every = body.get("every")
    if every not in EVERY:
        raise ScheduleError(422, "bad_every")
    out = {
        "name": name[:80],
        "every": every,
        "minutes": None,
        "at": None,
        "weekday": None,
        "monthday": None,
        "tz": body.get("tz") or "UTC",
        "action": body.get("action"),
        "check_node_id": None,
        "check_tool": None,
        "check_arguments": body.get("check_arguments") or {},
        "catch_up": bool(body.get("catch_up", True)),
        "telegram": bool(body.get("telegram", False)),
        "enabled": bool(body.get("enabled", True)),
    }
    try:
        ZoneInfo(out["tz"])
    except (ZoneInfoNotFoundError, ValueError):
        raise ScheduleError(422, "bad_tz") from None
    if every == "minutes":
        minutes = body.get("minutes")
        if type(minutes) is not int or not 5 <= minutes <= 10080:
            raise ScheduleError(422, "bad_minutes")
        out["minutes"] = minutes
    else:
        try:
            out["at"] = time.fromisoformat(body.get("at") or "")
        except ValueError:
            raise ScheduleError(422, "bad_at") from None
    if every == "week":
        if body.get("weekday") not in range(7):
            raise ScheduleError(422, "bad_weekday")
        out["weekday"] = body["weekday"]
    if every == "month":
        if body.get("monthday") not in [*range(1, 29), -1]:
            raise ScheduleError(422, "bad_monthday")
        out["monthday"] = body["monthday"]
    if out["action"] not in ACTIONS:
        raise ScheduleError(422, "bad_action")
    if out["action"] == "check":
        if type(body.get("check_node_id")) is not int or not body.get("check_tool"):
            raise ScheduleError(422, "check_without_tool")
        if not isinstance(out["check_arguments"], dict):
            raise ScheduleError(422, "bad_arguments")
        out["check_node_id"], out["check_tool"] = body["check_node_id"], body["check_tool"]
    return out


# ---- storage -----------------------------------------------------------------------

COLUMNS = (
    "id, agent_id, name, enabled, every, minutes, at, weekday, monthday, tz, action,"
    " check_node_id, check_tool, check_arguments, catch_up, telegram, next_at, last_at,"
    " last_status"
)


async def of_agent(conn, agent_id: int) -> list[dict]:
    rows = await (
        await conn.execute(
            f"SELECT {COLUMNS} FROM agent_schedules WHERE agent_id = %s ORDER BY id",  # noqa: S608
            (agent_id,),
        )
    ).fetchall()
    for row in rows:
        row["at"] = row["at"].strftime("%H:%M") if row["at"] else None
    return rows


async def _check_tool(conn, agent_id: int, s: dict) -> None:
    """A check calls only a reading tool the agent may use without asking."""
    if s["action"] != "check":
        return
    for tool in await agents.tools(conn, agent_id):
        if tool["node_id"] == s["check_node_id"] and tool["name"] == s["check_tool"]:
            if tool["acts"]:
                raise ScheduleError(422, "check_tool_acts")
            if tool["mode"] != "on":  # "ask" means the owner approves each call
                raise ScheduleError(422, "check_tool_not_on")
            return
    raise ScheduleError(422, "no_such_tool")


async def create(conn, agent_id: int, body: dict) -> int:
    await agents.get(conn, agent_id)
    s = check(body)
    await _check_tool(conn, agent_id, s)
    row = await (
        await conn.execute(
            "INSERT INTO agent_schedules (agent_id, name, enabled, every, minutes, at, weekday,"
            " monthday, tz, action, check_node_id, check_tool, check_arguments, catch_up,"
            " telegram, next_at)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
            " RETURNING id",
            (
                agent_id,
                s["name"],
                s["enabled"],
                s["every"],
                s["minutes"],
                s["at"],
                s["weekday"],
                s["monthday"],
                s["tz"],
                s["action"],
                s["check_node_id"],
                s["check_tool"],
                Jsonb(s["check_arguments"]),
                s["catch_up"],
                s["telegram"],
                next_time(s, datetime.now(UTC)),
            ),
        )
    ).fetchone()
    return row["id"]


async def update(conn, schedule_id: int, body: dict) -> None:
    row = await (
        await conn.execute("SELECT agent_id FROM agent_schedules WHERE id = %s", (schedule_id,))
    ).fetchone()
    if row is None:
        raise ScheduleError(404, "no_such_schedule")
    s = check(body)
    await _check_tool(conn, row["agent_id"], s)
    await conn.execute(
        "UPDATE agent_schedules SET name = %s, enabled = %s, every = %s, minutes = %s, at = %s,"
        " weekday = %s, monthday = %s, tz = %s, action = %s, check_node_id = %s,"
        " check_tool = %s, check_arguments = %s, catch_up = %s, telegram = %s, next_at = %s"
        " WHERE id = %s",
        (
            s["name"],
            s["enabled"],
            s["every"],
            s["minutes"],
            s["at"],
            s["weekday"],
            s["monthday"],
            s["tz"],
            s["action"],
            s["check_node_id"],
            s["check_tool"],
            Jsonb(s["check_arguments"]),
            s["catch_up"],
            s["telegram"],
            next_time(s, datetime.now(UTC)),
            schedule_id,
        ),
    )


async def delete(conn, schedule_id: int) -> None:
    cur = await conn.execute("DELETE FROM agent_schedules WHERE id = %s", (schedule_id,))
    if cur.rowcount != 1:
        raise ScheduleError(404, "no_such_schedule")


# ---- the clock ---------------------------------------------------------------------


# Skips that are noted on the schedule but not told in Telegram.
QUIET = ("skipped: case_running", "skipped: agent_off")


class Scheduler:
    def __init__(self, db, cases, runner, hub, notify=None):
        self.db = db
        self.cases = cases
        self.notify = notify  # async (text): Telegram, when a fire fails or is skipped
        self.runner = runner
        self.hub = hub
        self._loop: asyncio.Task | None = None

    async def start(self) -> None:
        """Times missed while the core was down: a schedule that catches up fires
        once at the first tick; the others skip to their next time."""
        now = datetime.now(UTC)
        async with self.db.connection() as conn:
            missed = await (
                await conn.execute(
                    "SELECT * FROM agent_schedules"
                    " WHERE enabled AND NOT catch_up AND next_at <= now()"
                )
            ).fetchall()
            for s in missed:
                await conn.execute(
                    "UPDATE agent_schedules SET next_at = %s, last_status = %s WHERE id = %s",
                    (next_time(s, now), "skipped: missed while the core was down", s["id"]),
                )
        self._loop = asyncio.create_task(self._run())

    async def shutdown(self) -> None:
        if self._loop is not None:
            self._loop.cancel()
            await asyncio.gather(self._loop, return_exceptions=True)

    async def _run(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # the clock keeps going
                log.exception("schedule tick failed")
            await asyncio.sleep(TICK)

    async def tick(self) -> list[int]:
        """Fire every schedule that is due; return their ids."""
        now = datetime.now(UTC)
        async with self.db.connection() as conn:
            async with conn.transaction():
                due = await (
                    await conn.execute(
                        "SELECT * FROM agent_schedules WHERE enabled AND next_at <= %s"
                        " ORDER BY next_at FOR UPDATE SKIP LOCKED",
                        (now,),
                    )
                ).fetchall()
                for s in due:
                    await conn.execute(
                        "UPDATE agent_schedules SET next_at = %s, last_at = %s WHERE id = %s",
                        (next_time(s, now), now, s["id"]),
                    )
        for s in due:
            await self.fire(s)
        return [s["id"] for s in due]

    async def fire(self, s: dict) -> str:
        """Do what the schedule says now; note how it went on the schedule."""
        try:
            if s["action"] == "check":
                status = await self._check(s)
            else:
                status = await self._start(s, f"schedule: {s['name']}")
        except Exception as exc:
            log.exception("schedule %s failed", s["id"])
            status = f"failed: {type(exc).__name__}: {exc}"
        # Nobody watches a schedule fire: one that did not happen is told (Prophet_v2#257).
        # A case still running from the last fire is no news, and neither is an
        # agent the owner turned off: that skip is only noted on the schedule.
        told = status.startswith(("failed", "skipped")) and status not in QUIET
        if told and self.notify is not None:
            try:
                await self.notify(f'Schedule "{s["name"]}": {status}'[:1000])
            except Exception as exc:  # the schedule notes it anyway
                log.warning("schedule %s: Telegram failed: %s", s["id"], type(exc).__name__)
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE agent_schedules SET last_status = %s, last_at = now() WHERE id = %s",
                (status[:500], s["id"]),
            )
        return status

    async def _start(self, s: dict, note: str) -> str:
        try:
            case_id = await self.cases.start(s["agent_id"], "schedule", note, s["telegram"])
        except CaseError as exc:
            return f"skipped: {exc.code}"
        return f"case #{case_id} started"

    async def _check(self, s: dict) -> str:
        """Call the check's tool without the model, in a traced run of its own."""
        async with self.db.connection() as conn:
            agent = await agents.get(conn, s["agent_id"])
            if agent["mode"] == "off":
                return "skipped: agent_off"
            tools = await agents.tools(conn, s["agent_id"], self.hub.online())
            row = next(
                (
                    t
                    for t in tools
                    if t["node_id"] == s["check_node_id"] and t["name"] == s["check_tool"]
                ),
                None,
            )
            if row is None or row["acts"] or row["mode"] != "on" or not row["usable"]:
                return "skipped: its tool cannot be used now"
        name = tool_name(row["node"], row["name"])
        run_id, output, error = await checks.call(
            self.db,
            self.runner,
            self.hub,
            node=row["node"],
            tool=row["name"],
            args=s["check_arguments"] or {},
            project_id=agent["project_id"],
            state={"schedule": s["id"]},
        )
        if error:
            return f"check failed: {error}"
        if checks.empty(output):
            return "checked: nothing"
        text = json.dumps(output, ensure_ascii=False, sort_keys=True, default=str)
        digest = hashlib.sha256(text.encode()).hexdigest()
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "UPDATE agent_schedules SET last_result_hash = %s WHERE id = %s"
                    " AND last_result_hash IS DISTINCT FROM %s RETURNING id",
                    (digest, s["id"], digest),
                )
            ).fetchone()
        if row is None:
            return "checked: no change"
        cut = text if len(text) <= NOTE_CHARS else text[:NOTE_CHARS] + " [cut]"
        note = f"schedule: {s['name']}; {name} found (trace run #{run_id}): {cut}"
        return await self._start(s, note)
