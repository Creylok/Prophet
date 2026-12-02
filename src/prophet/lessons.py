"""The owner's 👍/👎 on answers and reports, and skill fixes from them (Prophet_v2#281).

A rating is the owner's verdict on one chat answer or one task report: good or
not, and what is wrong. It is kept with the run that wrote it, so the trace
shows it.

From a task the owner marked wrong, the owner may ask for a skill fix. The
role "Lessons" (Settings → Models) reads the goal, the report, the owner's
note, the review and the skills the task's steps followed, and proposes one
change to one of those skills, or says that no skill change would help. Code
checks the proposal (a skill the task used, within the skill limits, really
changed) and keeps it; nothing changes until the owner presses Accept, which
makes it the skill's new version only if the skill is still at the version
the fix was written for. Undo is the skill's own version history. The model
call is an ordinary run in the task's conversation, so it is traced.
"""

import asyncio
import logging

from prophet import skills
from prophet.tasks import loose_json

log = logging.getLogger("prophet.lessons")

ROLE = "lessons"
NOTE_MAX = 2000
REPORT_CHARS = 6000
REVIEW_CHARS = 3000
FIXES_MAX = 3  # fixes asked for one task

PROMPT = """\
You improve the skills (written method) that the steps of a task followed, \
from the owner's verdict on the task. Answer with one JSON object and nothing else.

The owner marked the task's report as wrong. What the owner said is wrong:
{note}

The task's goal:
{goal}

The report:
{report}

The review of the task's results:
{review}

The skills the steps followed, as they are now:
{skills}

Propose ONE change to ONE of these skills so that a task like this one does \
not make this mistake again: a rule or a check the method was missing, or a \
wrong rule put right. Keep the rest of the skill as it is. Write a general \
rule, not a story about this task; no names or numbers from this task unless \
the skill is about them. Answer \
{{"skill": "<its name>", "summary": "<its summary, changed or as it is>", \
"body": "<its whole new body>", "why": "<one sentence for the owner: what \
changes and why>"}}, or {{"none": "<one sentence: why no skill change would \
help>"}} when the mistake is not about method (wrong data, a model's slip, a \
goal that asked something else)."""


class LessonError(Exception):
    def __init__(self, code: str, status: int = 409):
        super().__init__(code)
        self.code, self.status = code, status


async def rate(conn, *, good: bool, note: str, message_id=None, task_id=None) -> dict:
    """Save the owner's verdict on an answer (`message_id`) or a report (`task_id`)."""
    note = (note or "").strip()[:NOTE_MAX]
    if message_id is not None:
        row = await (
            await conn.execute(
                "SELECT run_id FROM messages WHERE id = %s AND role = 'assistant'",
                (message_id,),
            )
        ).fetchone()
        if row is None:
            raise LessonError("no_such_answer", 404)
        key, value = "message_id", message_id
    else:
        row = await (
            await conn.execute(
                "SELECT (SELECT s.run_id FROM task_steps s WHERE s.task_id = t.id"
                "  AND s.kind = 'report' ORDER BY s.position DESC LIMIT 1) AS run_id, t.status"
                " FROM tasks t WHERE t.id = %s",
                (task_id,),
            )
        ).fetchone()
        if row is None:
            raise LessonError("no_such_task", 404)
        if row["status"] == "running":
            raise LessonError("task_running")
        key, value = "task_id", task_id
    saved = await (
        await conn.execute(
            f"INSERT INTO ratings ({key}, run_id, good, note) VALUES (%s, %s, %s, %s)"  # noqa: S608
            f" ON CONFLICT ({key}) WHERE {key} IS NOT NULL DO UPDATE"
            " SET good = EXCLUDED.good, note = EXCLUDED.note, updated_at = now()"
            " RETURNING good, note, updated_at",
            (value, row["run_id"], good, note),
        )
    ).fetchone()
    return saved


async def unrate(conn, *, message_id=None, task_id=None) -> None:
    if message_id is not None:
        await conn.execute("DELETE FROM ratings WHERE message_id = %s", (message_id,))
    else:
        await conn.execute("DELETE FROM ratings WHERE task_id = %s", (task_id,))


async def fixes(conn, task_id: int) -> list[dict]:
    """The skill fixes asked for a task, newest first, with the skill as it is now."""
    return await (
        await conn.execute(
            "SELECT f.id, f.status, f.run_id, f.why, f.summary, f.body, f.base_version,"
            " f.version, f.created_at, f.decided_at, s.name AS skill, s.version AS skill_version,"
            " v.summary AS old_summary, v.body AS old_body"
            " FROM skill_fixes f LEFT JOIN skills s ON s.id = f.skill_id"
            " LEFT JOIN skill_versions v ON v.skill_id = f.skill_id AND v.version = f.base_version"
            " WHERE f.task_id = %s ORDER BY f.id DESC",
            (task_id,),
        )
    ).fetchall()


def _cut(text: str | None, most: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= most else text[:most] + " […]"


class Lessons:
    def __init__(self, db, runner, tasks):
        self.db, self.runner, self.tasks = db, runner, tasks
        self._jobs: set[asyncio.Task] = set()

    async def ask(self, task_id: int) -> int:
        """Start a skill fix for a task the owner marked wrong; its id."""
        async with self.db.connection() as conn:
            task = await (
                await conn.execute(
                    "SELECT t.*, r.good, r.note FROM tasks t"
                    " LEFT JOIN ratings r ON r.task_id = t.id WHERE t.id = %s",
                    (task_id,),
                )
            ).fetchone()
            if task is None:
                raise LessonError("no_such_task", 404)
            if task["good"] is not False:
                raise LessonError("not_marked_wrong")
            used = await self._skills(conn, task_id)
            if not used:
                raise LessonError("no_skills_used")
            asked = await (
                await conn.execute(
                    "SELECT count(*) AS n, count(*) FILTER (WHERE status = 'working') AS busy"
                    " FROM skill_fixes WHERE task_id = %s",
                    (task_id,),
                )
            ).fetchone()
            if asked["busy"]:
                raise LessonError("fix_in_progress")
            if asked["n"] >= FIXES_MAX:
                raise LessonError("too_many_fixes")
            review = await (
                await conn.execute(
                    "SELECT result FROM task_steps WHERE task_id = %s AND kind = 'review'"
                    " ORDER BY position DESC LIMIT 1",
                    (task_id,),
                )
            ).fetchone()
            fix_id = (
                await (
                    await conn.execute(
                        "INSERT INTO skill_fixes (task_id) VALUES (%s) RETURNING id", (task_id,)
                    )
                ).fetchone()
            )["id"]
        prompt = PROMPT.format(
            note=task["note"] or "(no words: only 👎)",
            goal=_cut(task["goal"], 3000),
            report=_cut(task["report"] or task["error"], REPORT_CHARS),
            review=_cut((review or {}).get("result"), REVIEW_CHARS) or "(no review)",
            skills="\n\n".join(
                f"=== skill {s['name']} (version {s['version']}) ===\n"
                f"summary: {s['summary']}\nbody:\n{s['body']}"
                for s in used
            ),
        )
        job = asyncio.create_task(self._work(fix_id, task, prompt, {s["name"]: s for s in used}))
        self._jobs.add(job)
        job.add_done_callback(self._jobs.discard)
        return fix_id

    async def _skills(self, conn, task_id: int) -> list[dict]:
        """The skills the task's steps followed, as they are now."""
        rows = await (
            await conn.execute(
                "SELECT DISTINCT x->>'name' AS name FROM task_steps s,"
                " jsonb_array_elements(coalesce(s.skills, '[]'::jsonb)) x WHERE s.task_id = %s",
                (task_id,),
            )
        ).fetchall()
        names = [r["name"] for r in rows if r["name"]]
        if not names:
            return []
        return await (
            await conn.execute(
                "SELECT s.id, s.name, s.version, v.summary, v.body FROM skills s"
                " JOIN skill_versions v ON v.skill_id = s.id AND v.version = s.version"
                " WHERE s.name = ANY(%s) ORDER BY s.name",
                (names,),
            )
        ).fetchall()

    async def _work(self, fix_id: int, task: dict, prompt: str, used: dict) -> None:
        status, why, fields = "failed", "", {}
        run_id = None
        try:
            system = await self.runner.system_prompt(task["project_id"])
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ]
            run_id = await self.runner.start(
                task["conversation_id"],
                messages,
                use_tools=False,
                project_id=task["project_id"],
                role=ROLE,
                label=f"Lessons: task #{task['id']}",
            )
            async with self.db.connection() as conn:
                await conn.execute(
                    "UPDATE skill_fixes SET run_id = %s WHERE id = %s", (run_id, fix_id)
                )
            ended, answer = await self.tasks._await_run(run_id)
            if ended != "done":
                why = f"the run ended {ended}"
            else:
                status, why, fields = check(loose_json(answer or ""), used)
        except Exception as exc:  # noqa: BLE001 (any failure is shown on the fix)
            log.exception("skill fix %s failed", fix_id)
            why = f"{type(exc).__name__}: {exc}"[:300]
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE skill_fixes SET status = %s, why = %s, skill_id = %s, base_version = %s,"
                " summary = %s, body = %s WHERE id = %s",
                (
                    status,
                    why,
                    fields.get("skill_id"),
                    fields.get("base_version"),
                    fields.get("summary"),
                    fields.get("body"),
                    fix_id,
                ),
            )

    async def accept(self, fix_id: int) -> int:
        """Make the fix the skill's new version; the version."""
        async with self.db.connection() as conn, conn.transaction():
            fix = await (
                await conn.execute(
                    "SELECT f.*, s.version AS now FROM skill_fixes f"
                    " JOIN skills s ON s.id = f.skill_id WHERE f.id = %s FOR UPDATE OF f",
                    (fix_id,),
                )
            ).fetchone()
            if fix is None:
                raise LessonError("no_such_fix", 404)
            if fix["status"] != "waiting":
                raise LessonError("fix_not_waiting")
            if fix["now"] != fix["base_version"]:
                raise LessonError("skill_changed")
            done = await skills.update(
                conn,
                fix["skill_id"],
                {
                    "summary": fix["summary"],
                    "body": fix["body"],
                    "note": f"Lesson from task #{fix['task_id']}: {fix['why']}",
                },
            )
            await conn.execute(
                "UPDATE skill_fixes SET status = 'accepted', version = %s, decided_at = now()"
                " WHERE id = %s",
                (done["version"], fix_id),
            )
        return done["version"]

    async def reject(self, fix_id: int) -> None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "UPDATE skill_fixes SET status = 'rejected', decided_at = now()"
                    " WHERE id = %s AND status = 'waiting' RETURNING id",
                    (fix_id,),
                )
            ).fetchone()
        if row is None:
            raise LessonError("fix_not_waiting")

    async def shutdown(self) -> None:
        for job in list(self._jobs):
            job.cancel()
        await asyncio.gather(*self._jobs, return_exceptions=True)


def check(answer, used: dict) -> tuple[str, str, dict]:
    """(status, why, fields) for the Lessons role's answer."""
    if not isinstance(answer, dict):
        return "failed", "the answer was not one JSON object", {}
    if isinstance(answer.get("none"), str) and "skill" not in answer:
        return "none", answer["none"].strip()[:500], {}
    name = answer.get("skill")
    skill = used.get(name) if isinstance(name, str) else None
    if skill is None:
        return "failed", f"no skill {name!r} among those the task used", {}
    summary, body = answer.get("summary"), answer.get("body")
    if not isinstance(body, str) or not body.strip():
        return "failed", "the fix has no body", {}
    if not isinstance(summary, str) or not summary.strip():
        summary = skill["summary"]
    summary, body = summary.strip(), body.strip()
    if len(summary) > skills.SUMMARY_LIMIT or len(body) > skills.BODY_LIMIT:
        return "failed", "the fix is longer than a skill may be", {}
    if summary == skill["summary"].strip() and body == skill["body"].strip():
        return "failed", "the fix changes nothing", {}
    why = answer.get("why") if isinstance(answer.get("why"), str) else ""
    return (
        "waiting",
        why.strip()[:500],
        {
            "skill_id": skill["id"],
            "base_version": skill["version"],
            "summary": summary,
            "body": body,
        },
    )
