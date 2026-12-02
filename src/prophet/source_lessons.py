"""Lessons from a source's own SQL errors: short rules the models get with the source.

Many queries a task writes are refused by the database for how they are
written, and the same mistakes come back in task after task (tasks #97-#100:
445 database errors, a third of them five mistakes, such as a function that
does not exist or an aggregate in WHERE). A lesson is one short rule about
writing SQL on one source, shown to the models in the source's tool.

A lesson must not lead a later task the wrong way, so it comes only from what
the database itself said, never from a model's opinion of a result:

- Only the database's own errors about the SQL count (an unknown function or
  column, an aggregate where it may not be): `classify`. Limits (time,
  memory, rows) and a node that did not answer teach nothing, since what made
  the next query pass cannot be checked in code. A query that ran but counted
  the wrong thing is never a lesson.
- A pair is a refused query and the next query of the same run on the same
  source that passed and is mostly the same SQL (`similar`): the database
  accepted the fix. A mistake gets one key, the error's code and the name the
  database gave, so the same mistake in another query is the same lesson.
- A lesson is watched, without words and never shown, until its mistake was
  fixed in PROVEN_TASKS different tasks. Then the role Lessons writes it in
  one sentence from the pairs, and code checks the sentence: it names the
  thing the database named, and every other name in it is in a query the
  database accepted or in its error. A sentence that fails stays unwritten.
- Only finished tasks teach, and not one the owner marked 👎 or whose review
  disputed findings. A task marked 👎 later takes its part back; a lesson
  that falls under PROVEN_TASKS is hidden again.
- A shown lesson that does not help goes off: if its mistake is made anyway
  in RETIRE_MISSES later tasks, more often than not, it is no longer shown.

The owner sees every lesson on the Sources page and may change its words
(then it is the owner's own and is shown as written) or delete it (it is not
learned again). Logic that is easy to get wrong but that a database accepts
belongs in the owner's notes, not here.
"""

import asyncio
import logging
import re

from psycopg.types.json import Jsonb

from prophet.tasks import disputes, loose_json

log = logging.getLogger("prophet.source_lessons")

ROLE = "lessons"
PROVEN_TASKS = 3  # different tasks that fixed the mistake before the lesson is written
SHOWN_MAX = 12  # lessons in a source's tool, most proven first
RULE_MAX = 300
RETIRE_MISSES = 3
SIMILAR = 0.4  # a fix shares at least this share of the refused query's words
SQL_CHARS = 1500
EXAMPLES = 3

# Errors of a source's limits or of the way to it, not of how the SQL is written.
_LIMITS = re.compile(
    r"timeout|timed out|time limit|memory|exceeded|too many rows|too many bytes|cancel"
    r"|did not answer|unavailable|is over \d+ rows",
    re.I,
)
_CH = re.compile(r"Code: (\d+)\. DB::Exception: (.*)", re.S)
_PG = re.compile(r"PostgreSQL(?: (\w+))?(?: ([0-9A-Z]{5}))?: (.*)", re.S)
_MS = re.compile(r"MS SQL Server: (\d+): (.*)", re.S)
_DUCK = re.compile(r"DuckDB (\w+): (.*)", re.S)
_NAME = re.compile(r"`([^`]{1,80})`|\"([^\"]{1,80})\"|'([^']{1,80})'")
_END = re.compile(r"\. \(|\.? In scope| in query| In query|\n|\. Stack|\. Maybe")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def classify(error: str | None) -> tuple[str, str] | None:
    """(key, name) of a database's own error about the SQL, or None.

    The key is the same for the same mistake in any query: the error's code and
    the name the database gave (a function, a column), or, without a name, the
    message's words with the query's own expressions taken out.
    """
    if not error or _LIMITS.search(error):
        return None
    if m := _CH.search(error):
        code, text = m[1], m[2]
    elif m := _MS.search(error):
        code, text = m[1], m[2]
    elif m := _PG.search(error):
        code, text = m[2] or m[1] or "", m[3]
    elif m := _DUCK.search(error):
        code, text = m[1], m[2]
    else:
        return None
    text = text.replace("\\n", "\n").replace('\\"', '"').replace("\\/", "/")
    text = _END.split(text, maxsplit=1)[0].strip()
    named = _NAME.search(text)
    name = next((g for g in named.groups() if g), "") if named else ""
    if name:
        return f"{code}:{name}", name
    shape = text
    for _ in range(4):
        shape = re.sub(r"\([^()]*\)", "", shape)
    shape = re.sub(r"\bAS \S+", "", shape)
    shape = " ".join(re.sub(r"\S*[_.\d]\S*", "", shape).split())
    # "Aggregate function any is found in WHERE": the function's own name goes too.
    shape = re.sub(r"\b([Ff]unction|[Cc]olumn) \S+ (is|are|was)\b", r"\1 \2", shape)
    shape = " ".join(shape.split()).lower()[:120]
    return (f"{code}:{shape}", "") if shape else None


def similar(a: str, b: str) -> bool:
    """Is `b` mostly the same SQL as `a` (a fix of it, not another query)?"""
    wa, wb = set(_WORD.findall(a.lower())), set(_WORD.findall(b.lower()))
    if not wa or not wb:
        return False
    return len(wa & wb) / len(wa | wb) >= SIMILAR


def _calls(name: str, sql: str) -> bool:
    return bool(re.search(rf"(?<![\w.]){re.escape(name)}\s*\(", sql, re.I))


def attempts(span: dict) -> list[tuple[str, str | None]]:
    """(sql, error) of each statement of a traced query call; a batch has several."""
    sql = ((span.get("input") or {}).get("arguments") or {}).get("sql")
    if isinstance(sql, str):
        return [(sql, span.get("error"))]
    if isinstance(sql, list):
        if span.get("error"):
            return [(s, span["error"]) for s in sql if isinstance(s, str)]
        results = (span.get("output") or {}).get("results") or []
        out = []
        for i, s in enumerate(sql):
            item = results[i] if i < len(results) else None
            if isinstance(s, str) and isinstance(item, dict):
                out.append((s, item.get("error")))
        return out
    return []


def pairs(spans: list[dict]) -> list[dict]:
    """Refused statements followed, in the same run and on the same source, by a
    statement the database accepted that is mostly the same SQL."""
    found = []
    by_run: dict[tuple, list] = {}
    for s in spans:
        by_run.setdefault((s["run_id"], s["name"]), []).extend(attempts(s))
    for (_, tool), tried in by_run.items():
        for i, (sql, error) in enumerate(tried):
            got = classify(error)
            if got is None:
                continue
            nxt = tried[i + 1] if i + 1 < len(tried) else None
            if nxt is None or nxt[1] is not None or not similar(sql, nxt[0]):
                continue
            key, name = got
            # The fix must not still call the function the database did not know.
            if name and _calls(name, sql) and _calls(name, nxt[0]):
                continue
            found.append(
                {
                    "tool": tool,
                    "key": key,
                    "name": name,
                    "error": _short_error(error),
                    "failed": sql[:SQL_CHARS],
                    "fixed": nxt[0][:SQL_CHARS],
                }
            )
    return found


def errors(spans: list[dict]) -> dict[str, set[str]]:
    """The keys of the database's errors per tool in these spans."""
    out: dict[str, set[str]] = {}
    for s in spans:
        for _, error in attempts(s):
            got = classify(error)
            if got:
                out.setdefault(s["name"], set()).add(got[0])
    return out


def _short_error(error: str) -> str:
    m = _CH.search(error) or _MS.search(error) or _PG.search(error) or _DUCK.search(error)
    text = (m[0] if m else error).replace("\\n", " ").replace('\\"', '"').replace("\\/", "/")
    return " ".join(text.split())[:400]


PROMPT = """\
You write one lesson about writing SQL on the data source "{source}" ({kind}). \
The database refused the queries below with the same error, and the query right \
after each one, which the database accepted, fixed it. Answer with one JSON object \
and nothing else.

{examples}

Write ONE short general rule (one sentence, at most 250 characters) that would \
have avoided this error: what not to write and what to write instead, as the \
accepted queries show. Write every function, column and table name in backticks. \
Use only names that are in the error or in the accepted queries. Nothing about \
this task, its numbers or what it was looking for. Answer {{"rule": "..."}}, or \
{{"none": "<why>"}} when the fix shows no rule that holds for other queries."""


def _examples(rows: list[dict]) -> str:
    out = []
    for n, e in enumerate(rows, 1):
        out.append(
            f"=== Example {n} ===\nError: {e['error']}\n"
            f"Refused query:\n{e['failed']}\nAccepted query:\n{e['fixed']}"
        )
    return "\n\n".join(out)


def check(answer, lesson: dict, examples: list[dict]) -> tuple[str | None, str]:
    """(rule, why): the rule if code accepts the role's sentence, else None and why."""
    if not isinstance(answer, dict):
        return None, "the answer was not one JSON object"
    rule = answer.get("rule")
    if not isinstance(rule, str) or not rule.strip():
        none = answer.get("none")
        return None, f"no rule: {none.strip()[:200]}" if isinstance(none, str) else "no rule"
    rule = " ".join(rule.split())
    if len(rule) > RULE_MAX:
        return None, "the rule is too long"
    if lesson["name"] and not re.search(
        rf"(?<![\w]){re.escape(lesson['name'])}(?![\w])", rule, re.I
    ):
        return None, f"the rule does not name {lesson['name']}"
    allowed = " ".join([e["fixed"] for e in examples] + [e["error"] for e in examples]).lower()
    words = set(_WORD.findall(allowed))
    named = {w for part in re.findall(r"`([^`]+)`", rule) for w in _WORD.findall(part)}
    named |= set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", rule))
    named |= set(re.findall(r"\b([a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*)\b", rule))
    bad = sorted(
        w
        for w in named
        if len(w) > 1 and w.lower() not in words and w.lower() != lesson["name"].lower()
    )
    if bad:
        return None, f"the rule names what no accepted query has: {', '.join(bad[:5])}"
    return rule, ""


async def shown(conn) -> dict[int, list[str]]:
    """The lessons each source's tool carries, most proven first."""
    rows = await (
        await conn.execute(
            "SELECT l.source_id, l.rule FROM source_lessons l"
            " WHERE l.status = 'active' AND l.rule IS NOT NULL"
            " ORDER BY l.source_id, l.edited DESC,"
            " (SELECT count(*) FROM source_lesson_tasks t WHERE t.lesson_id = l.id"
            "  AND t.kind IN ('pair', 'clean')) DESC, l.id"
        )
    ).fetchall()
    out: dict[int, list[str]] = {}
    for r in rows:
        kept = out.setdefault(r["source_id"], [])
        if len(kept) < SHOWN_MAX:
            kept.append(r["rule"])
    return out


def describe(rules: list[str]) -> str:
    """The lessons as the source tool's description ends with them."""
    if not rules:
        return ""
    lines = "\n".join(f"- {r}" for r in rules)
    return f"\nLessons from this database's own errors in past tasks:\n{lines}"


async def listed(conn) -> dict[int, list[dict]]:
    """Every lesson the owner sees, per source: written ones first."""
    rows = await (
        await conn.execute(
            "SELECT l.id, l.source_id, l.key, l.name, l.rule, l.status, l.why, l.edited,"
            " l.active_since, l.created_at, l.updated_at,"
            " count(t.task_id) FILTER (WHERE t.kind = 'pair') AS pairs,"
            " count(t.task_id) FILTER (WHERE t.kind = 'miss') AS misses,"
            " count(t.task_id) FILTER (WHERE t.kind = 'clean') AS clean,"
            " array_remove(array_agg(t.task_id ORDER BY t.task_id)"
            "  FILTER (WHERE t.kind = 'pair'), NULL) AS tasks,"
            " (SELECT t2.example FROM source_lesson_tasks t2 WHERE t2.lesson_id = l.id"
            "  AND t2.example IS NOT NULL ORDER BY t2.created_at DESC LIMIT 1) AS example"
            " FROM source_lessons l LEFT JOIN source_lesson_tasks t ON t.lesson_id = l.id"
            " WHERE l.status <> 'removed' GROUP BY l.id"
            " ORDER BY (l.status = 'active') DESC, (l.status = 'watching') DESC,"
            " count(t.task_id) DESC, l.id"
        )
    ).fetchall()
    out: dict[int, list[dict]] = {}
    for r in rows:
        r["proven"] = PROVEN_TASKS
        out.setdefault(r.pop("source_id"), []).append(r)
    return out


class LessonEditError(Exception):
    def __init__(self, code: str, status: int = 409):
        super().__init__(code)
        self.code, self.status = code, status


async def edit(conn, lesson_id: int, rule: str) -> None:
    """The owner's words for a lesson: shown as written from now on."""
    rule = " ".join((rule or "").split())
    if not rule:
        raise LessonEditError("rule_empty", 422)
    if len(rule) > RULE_MAX:
        raise LessonEditError("rule_too_long", 422)
    cur = await conn.execute(
        "UPDATE source_lessons SET rule = %s, edited = true, status = 'active', why = '',"
        " active_since = coalesce(active_since, now()), updated_at = now()"
        " WHERE id = %s AND status <> 'removed'",
        (rule, lesson_id),
    )
    if cur.rowcount != 1:
        raise LessonEditError("no_such_lesson", 404)


async def remove(conn, lesson_id: int) -> None:
    """The owner deletes a lesson: never shown, and its mistake is not learned again."""
    cur = await conn.execute(
        "UPDATE source_lessons SET status = 'removed', updated_at = now()"
        " WHERE id = %s AND status <> 'removed'",
        (lesson_id,),
    )
    if cur.rowcount != 1:
        raise LessonEditError("no_such_lesson", 404)


class SourceLessons:
    def __init__(self, db, runner, tasks):
        self.db, self.runner, self.tasks = db, runner, tasks
        self._jobs: set[asyncio.Task] = set()
        self._writing: set[int] = set()

    # ---- after a task -------------------------------------------------------

    async def task_ended(self, task_id: int) -> None:
        """Tasks' on_end hook: learn in the background, the task's end waits for nothing."""
        self.rated(task_id)

    def rated(self, task_id: int) -> None:
        """The owner's 👍/👎 on a task changed: a 👎 takes its part back, else learn."""
        job = asyncio.create_task(self.learn(task_id))
        self._jobs.add(job)
        job.add_done_callback(self._jobs.discard)

    async def learn(self, task_id: int) -> None:
        try:
            written = await self._learn(task_id)
        except Exception:
            log.exception("source lessons from task %s", task_id)
            return
        for lesson_id in written:
            await self._write(lesson_id, task_id)

    async def _learn(self, task_id: int) -> list[int]:
        """Count the task in the lessons; the lessons now proven enough to write."""
        async with self.db.connection() as conn:
            task = await (
                await conn.execute(
                    "SELECT t.id, t.status, t.created_at, t.conversation_id, r.good,"
                    " (SELECT s.result FROM task_steps s WHERE s.task_id = t.id"
                    "  AND s.kind = 'review' ORDER BY s.position DESC LIMIT 1) AS review"
                    " FROM tasks t LEFT JOIN ratings r ON r.task_id = t.id WHERE t.id = %s",
                    (task_id,),
                )
            ).fetchone()
            if task is None:
                return []
            if task["status"] != "done" or task["good"] is False or disputes(task["review"] or ""):
                await self._forget(conn, task_id)
                return []
            sources = await (await conn.execute("SELECT id, name FROM sources")).fetchall()
            by_tool = {f"query_{s['name']}": s["id"] for s in sources}
            spans = await (
                await conn.execute(
                    "SELECT s.run_id, s.name, s.input, s.output, s.error FROM trace_spans s"
                    " JOIN runs r ON r.id = s.run_id WHERE r.conversation_id = %s"
                    " AND s.kind = 'tool' AND s.name = ANY(%s) ORDER BY s.run_id, s.id",
                    (task["conversation_id"], list(by_tool)),
                )
            ).fetchall()
            if not spans:
                return []
            used = {by_tool[s["name"]] for s in spans}
            made = {by_tool[t]: keys for t, keys in errors(spans).items()}
            fixed: dict[tuple[int, str], dict] = {}
            for p in pairs(spans):
                fixed.setdefault((by_tool[p["tool"]], p["key"]), p)
            # A shown lesson: was its mistake made anyway in this task?
            active = await (
                await conn.execute(
                    "SELECT id, source_id, key FROM source_lessons WHERE status = 'active'"
                    " AND source_id = ANY(%s) AND active_since < %s",
                    (list(used), task["created_at"]),
                )
            ).fetchall()
            shown = set()
            for a in active:
                shown.add((a["source_id"], a["key"]))
                kind = "miss" if a["key"] in made.get(a["source_id"], set()) else "clean"
                await conn.execute(
                    "INSERT INTO source_lesson_tasks (lesson_id, task_id, kind)"
                    " VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                    (a["id"], task_id, kind),
                )
            for (source_id, key), p in fixed.items():
                if (source_id, key) in shown:
                    continue
                row = await (
                    await conn.execute(
                        "INSERT INTO source_lessons (source_id, key, name) VALUES (%s, %s, %s)"
                        " ON CONFLICT (source_id, key) DO UPDATE SET updated_at = now()"
                        " RETURNING id, status",
                        (source_id, key, p["name"]),
                    )
                ).fetchone()
                if row["status"] in ("watching", "active"):
                    example = {k: p[k] for k in ("error", "failed", "fixed")}
                    await conn.execute(
                        "INSERT INTO source_lesson_tasks (lesson_id, task_id, kind, example)"
                        " VALUES (%s, %s, 'pair', %s) ON CONFLICT DO NOTHING",
                        (row["id"], task_id, Jsonb(example)),
                    )
            await self._retire(conn)
            return await self._ready(conn)

    async def _forget(self, conn, task_id: int) -> None:
        """A task that may not teach: its part in every lesson goes."""
        await conn.execute("DELETE FROM source_lesson_tasks WHERE task_id = %s", (task_id,))
        # A lesson of the automat under PROVEN_TASKS is hidden again; the owner's stay.
        await conn.execute(
            "UPDATE source_lessons l SET status = 'watching', active_since = NULL,"
            " why = 'fewer proving tasks after a 👎', updated_at = now()"
            " WHERE l.status = 'active' AND NOT l.edited AND (SELECT count(*)"
            " FROM source_lesson_tasks t WHERE t.lesson_id = l.id AND t.kind = 'pair') < %s",
            (PROVEN_TASKS,),
        )
        await conn.execute(
            "DELETE FROM source_lessons l WHERE l.status = 'watching' AND l.rule IS NULL"
            " AND NOT EXISTS (SELECT 1 FROM source_lesson_tasks t WHERE t.lesson_id = l.id)"
        )

    async def _retire(self, conn) -> None:
        """A shown lesson whose mistake keeps being made is no longer shown."""
        await conn.execute(
            "UPDATE source_lessons l SET status = 'off', updated_at = now(),"
            " why = 'the mistake was made anyway in most tasks after it was shown'"
            " FROM (SELECT lesson_id, count(*) FILTER (WHERE kind = 'miss') AS misses,"
            "  count(*) FILTER (WHERE kind = 'clean') AS clean"
            "  FROM source_lesson_tasks GROUP BY lesson_id) c"
            " WHERE c.lesson_id = l.id AND l.status = 'active' AND NOT l.edited"
            " AND c.misses >= %s AND c.misses > c.clean",
            (RETIRE_MISSES,),
        )

    async def _ready(self, conn) -> list[int]:
        """Watched lessons proven in enough tasks: with words to show again, or to write."""
        rows = await (
            await conn.execute(
                "SELECT l.id, l.rule, l.tried_at, count(*) AS n FROM source_lessons l"
                " JOIN source_lesson_tasks t ON t.lesson_id = l.id AND t.kind = 'pair'"
                " WHERE l.status = 'watching' GROUP BY l.id HAVING count(*) >= %s",
                (PROVEN_TASKS,),
            )
        ).fetchall()
        out = []
        for r in rows:
            if r["rule"]:  # written before, hidden after a 👎, proven again
                await conn.execute(
                    "UPDATE source_lessons SET status = 'active', why = '',"
                    " active_since = now(), updated_at = now() WHERE id = %s",
                    (r["id"],),
                )
            elif r["n"] > r["tried_at"]:  # a new proving task since the last try
                out.append(r["id"])
        return out

    # ---- writing a lesson ---------------------------------------------------

    async def _write(self, lesson_id: int, task_id: int) -> None:
        """The role Lessons words a proven lesson; code checks the words."""
        if lesson_id in self._writing:
            return
        self._writing.add(lesson_id)
        try:
            await self._write_one(lesson_id, task_id)
        except Exception as exc:  # noqa: BLE001 (shown on the lesson)
            log.exception("writing source lesson %s", lesson_id)
            async with self.db.connection() as conn:
                await conn.execute(
                    "UPDATE source_lessons SET why = %s WHERE id = %s",
                    (f"{type(exc).__name__}: {exc}"[:300], lesson_id),
                )
        finally:
            self._writing.discard(lesson_id)

    async def _write_one(self, lesson_id: int, task_id: int) -> None:
        async with self.db.connection() as conn:
            lesson = await (
                await conn.execute(
                    "SELECT l.*, s.name AS source, s.kind, t.conversation_id, t.project_id,"
                    " (SELECT count(*) FROM source_lesson_tasks x WHERE x.lesson_id = l.id"
                    "  AND x.kind = 'pair') AS n"
                    " FROM source_lessons l JOIN sources s ON s.id = l.source_id,"
                    " tasks t WHERE l.id = %s AND t.id = %s",
                    (lesson_id, task_id),
                )
            ).fetchone()
            if lesson is None or lesson["status"] != "watching" or lesson["rule"]:
                return
            examples = [
                r["example"]
                for r in await (
                    await conn.execute(
                        "SELECT example FROM source_lesson_tasks WHERE lesson_id = %s"
                        " AND kind = 'pair' AND example IS NOT NULL"
                        " ORDER BY created_at DESC LIMIT %s",
                        (lesson_id, EXAMPLES),
                    )
                ).fetchall()
            ]
            await conn.execute(
                "UPDATE source_lessons SET tried_at = %s WHERE id = %s",
                (lesson["n"], lesson_id),
            )
        prompt = PROMPT.format(
            source=lesson["source"], kind=lesson["kind"], examples=_examples(examples)
        )
        system = await self.runner.system_prompt(lesson["project_id"])
        run_id = await self.runner.start(
            lesson["conversation_id"],
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            use_tools=False,
            project_id=lesson["project_id"],
            role=ROLE,
            label=f"Lessons: source {lesson['source']}",
        )
        ended, answer = await self.tasks._await_run(run_id)
        rule, why = (
            check(loose_json(answer or ""), lesson, examples)
            if ended == "done"
            else (None, f"the run ended {ended}")
        )
        async with self.db.connection() as conn:
            if rule:
                await conn.execute(
                    "UPDATE source_lessons SET rule = %s, status = 'active', why = '',"
                    " run_id = %s, active_since = now(), updated_at = now()"
                    " WHERE id = %s AND status = 'watching' AND rule IS NULL",
                    (rule, run_id, lesson_id),
                )
            else:
                await conn.execute(
                    "UPDATE source_lessons SET why = %s, run_id = %s, updated_at = now()"
                    " WHERE id = %s",
                    (why[:300], run_id, lesson_id),
                )

    async def settle(self) -> None:
        """Wait for the work in hand (tests)."""
        while self._jobs:
            await asyncio.gather(*list(self._jobs), return_exceptions=True)

    async def shutdown(self) -> None:
        for job in list(self._jobs):
            job.cancel()
        await asyncio.gather(*self._jobs, return_exceptions=True)
