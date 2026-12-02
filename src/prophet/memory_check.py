"""The search check: how well search_memory finds what it should.

The owner writes questions, each with a piece of text the right result must
contain (or the name of where it is, such as "fact #12"). A run embeds each
question once, searches with it at several distance thresholds for search
by meaning, and counts the questions whose text is among the first TOP
results. The owner then picks the threshold from the numbers (Memory page);
`memory.max_distance` is what search uses.

A run is traced in the "Memory index" chat: one embed span per question and
one span with the counts. The last run is kept in settings for the page.
"""

import time
from datetime import UTC, datetime

from psycopg.types.json import Jsonb

from prophet import memory
from prophet.llm.pool import LLMError

TOP = 5
THRESHOLDS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
MOST = 100  # questions in a set
QUESTION_CHARS = 500
EXPECT_CHARS = 200
LAST = "memory_check_last"


class CheckError(ValueError):
    pass


def _flat(text: str) -> str:
    return " ".join(text.split()).lower()


async def listing(conn) -> list[dict]:
    return await (
        await conn.execute(
            "SELECT c.id, c.project_id, p.name AS project, c.question, c.expect"
            " FROM memory_checks c LEFT JOIN projects p ON p.id = c.project_id ORDER BY c.id"
        )
    ).fetchall()


async def last(conn) -> dict | None:
    row = await (
        await conn.execute("SELECT value FROM settings WHERE key = %s", (LAST,))
    ).fetchone()
    return row["value"] if row else None


async def add(conn, question, expect, project_id) -> dict:
    if not isinstance(question, str) or not question.strip():
        raise CheckError("question: what to ask search")
    if not isinstance(expect, str) or not expect.strip():
        raise CheckError("expect: a piece of text the right result contains")
    question, expect = " ".join(question.split()), " ".join(expect.split())
    if len(question) > QUESTION_CHARS or len(expect) > EXPECT_CHARS:
        raise CheckError(f"at most {QUESTION_CHARS} characters of question, {EXPECT_CHARS} of text")
    if project_id is not None:
        if (
            type(project_id) is not int
            or not await (
                await conn.execute("SELECT 1 FROM projects WHERE id = %s", (project_id,))
            ).fetchone()
        ):
            raise CheckError("project_id: a project, or null for everywhere")
    count = (await (await conn.execute("SELECT count(*) AS n FROM memory_checks")).fetchone())["n"]
    if count >= MOST:
        raise CheckError(f"at most {MOST} questions")
    return await (
        await conn.execute(
            "INSERT INTO memory_checks (project_id, question, expect) VALUES (%s, %s, %s)"
            " RETURNING id",
            (project_id, question, expect),
        )
    ).fetchone()


async def delete(conn, check_id: int) -> bool:
    cur = await conn.execute("DELETE FROM memory_checks WHERE id = %s", (check_id,))
    return cur.rowcount == 1


def _rank(rows: list[dict], expect: str) -> int | None:
    """The place of the first result that holds the text, within TOP."""
    want = _flat(expect)
    for place, r in enumerate(rows[:TOP], 1):
        if want in _flat(r["text"]) or want in _flat(memory._from(r)):
            return place
    return None


async def run(db, llm) -> dict:
    """Search with every question at every threshold; returns and keeps the counts."""
    async with db.connection() as conn:
        checks = await listing(conn)
        if not checks:
            raise CheckError("no questions yet: add a question and the text its answer holds")
        model = await memory.embed_model(conn)
        current = await memory.max_distance(conn)
        run_id = (
            await (
                await conn.execute(
                    "INSERT INTO runs (conversation_id, status, model, state)"
                    " SELECT (value #>> '{}')::bigint, 'running', %s, %s"
                    " FROM settings WHERE key = 'memory_conversation' RETURNING id",
                    (model or "", Jsonb({"messages": [], "check": True})),
                )
            ).fetchone()
        )["id"]
    thresholds = sorted({*THRESHOLDS, current}) if model else []
    questions, step, error = [], 0, None
    for check in checks:
        async with db.connection() as conn:
            words = await memory.by_words(conn, check["question"], check["project_id"])
        vector = None
        if model and error is None:
            step += 1
            started, t0 = datetime.now(UTC), time.monotonic()
            result = None
            try:
                result = await llm.embed(model, [check["question"]])
                vector = result.vectors[0]
            except LLMError as exc:
                error = str(exc)
            async with db.connection() as conn:
                await memory._span(
                    conn, run_id, step, {"model": model, "text": check["question"]},
                    {"dims": len(vector)} if vector else None, started, t0,
                    error=None if vector else error, result=result,
                )  # fmt: skip
        ranks = {}
        async with db.connection() as conn:
            ranks["words"] = _rank(await memory.ranked(conn, words, []), check["expect"])
            for t in thresholds if vector else []:
                params = {"project": check["project_id"]}
                meaning = await memory.by_meaning(conn, params, model, vector, t)
                ranks[str(t)] = _rank(await memory.ranked(conn, words, meaning), check["expect"])
        questions.append({"id": check["id"], "question": check["question"], "ranks": ranks})
    counts = [
        {"max_distance": t, "found": sum(1 for q in questions if q["ranks"].get(str(t)))}
        for t in (thresholds if error is None else [])
    ]
    words_only = sum(1 for q in questions if q["ranks"]["words"])
    best = None
    if counts:  # the most found; of equals the strictest, which lets in the least noise
        best = max(counts, key=lambda c: (c["found"], -c["max_distance"]))["max_distance"]
    out = {
        "run_id": run_id,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": model,
        "of": len(questions),
        "top": TOP,
        "current": current,
        "words_only": words_only,
        "thresholds": counts,
        "best": best,
        "questions": questions,
    }
    if not model:
        out["note"] = "no Embeddings model is chosen (Settings → Models): words only"
    elif error:
        out["note"] = f"search by meaning failed ({error}): words only"
    async with db.connection() as conn:
        started = datetime.now(UTC)
        await memory.trace(
            conn, run_id, step + 1, "tool", "memory_check", {"questions": len(questions)},
            {k: out[k] for k in ("of", "top", "current", "words_only", "thresholds", "best")},
            started, time.monotonic(),
        )  # fmt: skip
        await conn.execute(
            "UPDATE runs SET status = %s, error = %s, steps = %s, finished_at = now()"
            " WHERE id = %s",
            ("failed" if error else "done", error, step + 1, run_id),
        )
        await conn.execute(
            "INSERT INTO settings (key, value) VALUES (%s, %s)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
            (LAST, Jsonb(out)),
        )
    return out
