"""General tasks over many similar files: read each file by one form, then count by code.

When a General task's material is many files (chats, letters, contracts) and
its goal asks about all of them in numbers (how many, what share, a funnel, a
top), reading them in a few big steps is slow and leaves the counting to a
model. Instead the plan may answer {"each": "what one row describes"}:

1. a form: the model reads a sample of the files and names a few typed fields
   (`prophet/rows.py` checks it);
2. each file is read on its own, by one short call without tools, and gives
   one row (or one row per item in it) by the form; code checks every value
   and quote against the file and keeps the rows;
3. a step answers the goal with count_rows (code counts, each result a saved
   query) and show_rows (examples with quotes);
4. a review and the report, as for any General task.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time

from prophet import general, rows
from prophet.db import json_text
from prophet.tools import ToolError

EACH_MIN = 30  # files from which the plan may read each one by a form
EACH_GOAL = 8000  # a goal up to this long is shown whole to the form's steps
CARD_MIN = 50  # files from which the owner checks the form before they are read
CARD_ROUNDS = 3  # times the owner may change the form
SPOT_FILES = 20  # rows a judge reads again against their files
SAMPLE_FILES = 12  # files the form is made from
SAMPLE_SHARE = 0.8  # of a step's material budget for the sample
PROGRESS_SECONDS = 5  # how often the step shows how many files are read
TOOLS = ("count_rows", "show_rows")

PLAN_EACH = """
The material is {files} separate files. If the goal asks about all of them in \
numbers (how many, what share, a funnel, a top, totals or trends across the \
files), and one file can be read on its own, answer only {{"each": "what one \
row describes and what to write down for it"}}: code then reads every file on \
its own, writes one row per file (or per item in it, such as each order in a \
chat) by a form, and counts over the rows exactly. Do not answer "each" to \
describe or sum up the material as a whole.{must}
"""

EACH_MUST = """ The material is too big to read whole in {max_steps} steps: answer \
with "each" or with a search; without one the task stops."""

FORM = """\
The owner's goal:
{goal}

The plan reads each of {files} files on its own and writes rows by one form: \
{about}

Here are {shown} of the files, as a sample:

{sample}

Make the form: the fields one row has, at most {most}. Each field has a name \
(lowercase latin letters, digits and _), a type and what it holds ("about"):
- "text": a short text (a name, a product, a reason);
- "number": a number, for amounts and counts;
- "date": a date YYYY-MM-DD (take the day from the file; a time alone has no day);
- "yesno": true or false;
- "choice": one of fixed "options"; "ordered": true when the options are \
stages in order, from the first to the furthest (then code can make a funnel).
Add "quote": true to a field whose value must be backed by the file's own \
words (a stage, a reason): the row then gives the words, and code checks them.
Choose the fields the goal needs counted or compared. When the files have dates \
or times, add fields for them (the first and the last message, when a step \
happened). Make "many": true when one file holds several rows (several orders \
in one chat), and say in "row" what one row is.

Answer with JSON only, for example:
{{"row": "one chat with a client", "many": false, "fields": [{{"name": "stage", \
"type": "choice", "options": ["contact", "price", "paid"], "ordered": true, \
"about": "the furthest stage the chat reached", "quote": true}}, {{"name": \
"amount", "type": "number", "about": "the price agreed"}}]}}
"""

FORM_FINISH = (
    'Answer only with the form as JSON: {"row": "...", "many": false, "fields": '
    '[{"name": "...", "type": "text", "about": "..."}]}, no explanations.'
)

EXTRACT_MARK = "Fill the form for this one file"
EXTRACT = (
    EXTRACT_MARK
    + """, for the owner's goal:
{goal}

One row is {row}. The fields:
{fields}

{many}Leave a field null when the file does not say it; never guess. For a field \
marked "quote", give the file's own words, exactly as they are in it, in \
"quotes": {{"field": "words"}}. Answer with JSON only, for example:
{example}

The file {name}{piece}:
{text}
"""
)

ONE = '{"stage": "price", "amount": 120, "quotes": {"stage": "the exact words"}}'
MANY = '{"rows": [{"stage": "paid", "amount": 450, "quotes": {"stage": "the exact words"}}]}'

PIECE = """

This is part {k} of {n} of the file. The row(s) from the parts before:
{earlier}
Give the row(s) for the whole file so far: keep what the earlier parts showed \
and add or correct what this part shows."""

REDO = """

---
Code checked your answer against the form and the file:
{problems}

Answer again with JSON only, fixing these: a value of the right type, or null; \
quotes copied exactly from the file."""

COUNT = """\
The owner's goal:
{goal}

Code read each of the task's files on its own and wrote rows by this form \
(one row is {row}):
{fields}

{summary}

Answer the goal from the rows. Every number comes from count_rows: code \
counts, and each result is saved as a query; cite it as (query #N). Never \
count or add up rows yourself. Use show_rows for examples, with the file and \
the quote. Result, starting with the word "Result": the answer to each thing \
the goal asks, with its numbers and query numbers, examples with their quotes \
and files, and what the rows cannot tell.
"""

REVIEW = """\
The task's goal:
{goal}

Code read each file on its own and wrote rows by this form (one row is {row}):
{fields}

The answer to review:
{answer}

Checks done in code (facts, not opinions):
{audit}

You are the reviewer. You re-check, you do not research: run count_rows \
again for the main numbers (at most 6 calls in all) and look at a few rows \
with show_rows. Look for numbers no query gives, shares taken of the wrong \
total, rows that do not say what a finding says, and guesses written as \
facts. Result, starting with the word "Result", in four parts:
- "Confirmed:" conclusions that hold up, with their queries;
- "Disputed:" each finding you doubt, your objection and what would settle it;
- "Not backed:" claims no query or row backs;
- "Questions:" for the owner.
"""


SPOT_MARK = "Check one row against its file"
SPOT = (
    SPOT_MARK
    + """. A worker read the file below and filled this form (one row is {row}):
{fields}

The row(s) it wrote:
{rows}

Read the file and say for each field whether the value is right. Answer with \
JSON only: {{"agree": true}} when every value is right, or {{"agree": false, \
"wrong": {{"field": "what the file says instead"}}}}.

The file {name}:
{text}
"""
)


def units(items: list[dict]) -> list[dict]:
    """The task's files, each with the parts it was cut into: E1, E2 …"""
    out: list[dict] = []
    seen: dict[tuple[str, str], dict] = {}
    for i in items:
        if "file" not in i or i.get("picture"):
            continue
        key = (i["node"], i["file"])
        if key not in seen:
            name = re.sub(r" lines \d+-\d+$", "", i["name"])
            seen[key] = {"id": f"E{len(out) + 1}", "name": name, "parts": [], "chars": 0}
            out.append(seen[key])
        seen[key]["parts"].append(i)
        seen[key]["chars"] += i["chars"]
    return out


def eligible(items: list[dict]) -> list[dict] | None:
    """The files, when the plan may read each by a form: enough of them, and no
    other material. A long goal's own parts (G1 …) do not count: a goal that
    lists the files to read is long (task #86 listed 98 chats), and the form's
    steps see the goal whole (`goal_text`)."""
    if any("file" not in i and not _goal_part(i) for i in items):
        return None
    found = units(items)
    return found if len(found) >= EACH_MIN else None


def _goal_part(item: dict) -> bool:
    return re.fullmatch(r"G\d+", str(item.get("id", ""))) is not None


def goal_text(goal: str) -> str:
    """The goal as the form's steps see it: whole up to EACH_GOAL characters
    (its list of files and the stages after it), else its head."""
    return goal if len(goal) <= EACH_GOAL else general.head(goal)


def parse_each(text: str | None) -> str | None:
    """What one row describes, when the planner chose to read each file; else None."""
    from prophet.tasks import loose_json

    data = loose_json(text or "")
    if not isinstance(data, dict) or "each" not in data or data.get("steps"):
        return None
    about = data["each"]
    if isinstance(about, dict):
        about = json.dumps(about, ensure_ascii=False)
    about = str(about or "").strip()
    return about[:1000] or "one row per file"


def sample(found: list[dict], k: int = SAMPLE_FILES) -> list[dict]:
    """Files spread over the list, the same ones every time (a resumed task asks again)."""
    if len(found) <= k:
        return list(found)
    step = len(found) / k
    return [found[int(n * step)] for n in range(k)]


async def unit_text(folders, unit: dict) -> str:
    texts = []
    for part in unit["parts"]:
        texts.append(part["text"] if "text" in part else await general.file_text(folders, part))
    return "\n".join(texts)


def pieces(text: str, budget: int) -> list[str]:
    """The text in pieces of at most `budget` characters, cut between lines."""
    if len(text) <= budget:
        return [text]
    out, buf, size = [], [], 0
    for line in text.splitlines():
        while len(line) > budget:  # one huge line: cut it
            if buf:
                out.append("\n".join(buf))
                buf, size = [], 0
            out.append(line[:budget])
            line = line[budget:]
        if buf and size + 1 + len(line) > budget:
            out.append("\n".join(buf))
            buf, size = [], 0
        size += len(line) + (1 if buf else 0)
        buf.append(line)
    if buf:
        out.append("\n".join(buf))
    return out


def _holds(text: str):
    def check(quote: str) -> bool:
        fragments = [f for f in re.split(r"\s*(?:…|\.\.\.)\s*", quote) if f.strip()]
        return bool(fragments) and general._holds(fragments, text)

    return check


def read_answer(form: dict, answer: str | None, text: str):
    """The rows of one answer, checked: ([(data, quotes, problems)], None), or
    ([], why) when the answer cannot be read as rows at all."""
    from prophet.tasks import loose_json

    raw = loose_json(answer or "")
    if raw is None and answer and answer.strip().startswith("["):
        try:
            raw = json.loads(answer.strip())
        except ValueError:
            raw = None
    if raw is None:
        return [], "the answer is not JSON"
    try:
        given = rows.answer_rows(form, raw)
        holds = _holds(text)
        return [rows.check_row(form, r, holds) for r in given], None
    except rows.FormError as exc:
        return [], str(exc)


# ---- the run ------------------------------------------------------------------------------


async def form_prompt(runner, task: dict, found: list[dict], about: str, budget: int) -> str:
    """What the model makes the form from: the goal and a sample of the files."""
    shown = sample(found)
    each = max(500, int(budget * SAMPLE_SHARE) // len(shown))
    blocks = []
    for unit in shown:
        try:
            text = await unit_text(runner.folders, unit)
        except ToolError as exc:
            text = f"(could not be read: {exc})"
        cut = text if len(text) <= each else text[:each] + "\n[… the file goes on]"
        blocks.append(f"=== {unit['name']} ===\n{cut}")
    return FORM.format(
        goal=goal_text(task["goal"]),
        files=len(found),
        about=about,
        shown=len(shown),
        sample="\n\n".join(blocks),
        most=rows.FIELDS_MAX,
    )


async def make_form(runner, task: dict, prompt: str) -> dict:
    """The form, made by the model from a sample of the files and checked by code."""
    from prophet.tasks import TaskError

    def problem(status: str, answer: str | None) -> str | None:
        from prophet.tasks import loose_json

        if general.stub(answer):
            return "no answer"
        try:
            rows.check_form(loose_json(answer or ""))
        except rows.FormError as exc:
            return str(exc)
        return None

    answer = await runner._step(
        task,
        "plan",
        "Form",
        prompt,
        position=1,
        use_tools=False,
        problem=problem,
        finish=FORM_FINISH,
    )
    from prophet.tasks import loose_json

    try:
        return rows.check_form(loose_json(answer or ""))
    except rows.FormError as exc:
        raise TaskError(f"the form for reading each file does not hold: {exc}") from exc


def card(task_id: int, files: int, form: dict, example: str) -> str:
    """The question that shows the owner the form, at most QUESTION_CHARS."""
    from prophet.questions import QUESTION_CHARS

    head = (
        f"Task #{task_id}: before reading {files} files one by one, check what I will write "
        f"down for each ({form['row']}):\n"
    )
    tail = (
        f"\nExample: {example}\n" if example else "\n"
    ) + 'Answer "ok" to go on, or say what to change.'
    lines = rows.describe(form).splitlines()
    plain = [re.sub(r" — .*?( \(quote|$)", r"\1", line) for line in lines]  # without "about"
    for body in ("\n".join(lines), "\n".join(plain)):
        text = head + body + tail
        if len(text) <= QUESTION_CHARS:
            return text
    room = QUESTION_CHARS - len(head) - len(tail) - 2
    return head + "\n".join(plain)[:room] + "…" + tail


OK_WORDS = re.compile(
    r"^\W*(ok|okay|yes|go|go on|fine|good|да|ок|окей|ага|хорошо|норм|нормально|давай|"
    r"поехали|годится|верно|ки|კი|კარგი)\W*$",
    re.IGNORECASE,
)

CARD_AFTER = """

Code made this form from your answer:
{form}

The owner is asked to check it now. After the owner's answer, write the form \
again as JSON only: changed as the owner says, or the same form when the owner \
agrees. If the answer is unclear, ask the owner (ask_owner)."""


async def confirm_form(
    runner, task: dict, form: dict, prompt: str, found: list[dict], budget: int
) -> dict:
    """The form as the owner accepted it: a card in the chat (and Telegram) with
    the form and an example row; the owner says "ok" or what to change, at most
    CARD_ROUNDS times."""
    from prophet.tasks import TaskError, _Cancelled, loose_json

    for n in range(1, CARD_ROUNDS + 1):
        fhash = rows.form_hash(form)
        await _set_form(runner, task, form)
        await extract_one(runner, task, form, fhash, found[0], budget)  # the example
        async with runner.db.connection() as conn:
            got = await rows.show(conn, task["id"], fhash, form, {"limit": 1})
        example = ""
        if got["rows"]:
            shown = {k: v for k, v in got["rows"][0].items() if k not in ("unit", "item")}
            example = json.dumps(shown, ensure_ascii=False)[:300]
        question = card(task["id"], len(found), form, example)
        key = runner._key(task, f"form-card:{n}")
        messages = [
            {"role": "system", "content": await runner.runner.system_prompt(task["project_id"])},
            {
                "role": "user",
                "content": prompt + CARD_AFTER.format(form=json.dumps(form, ensure_ascii=False)),
            },
        ]
        run_id = await runner._saved_run(task, key) or await runner.runner.ask_from_code(
            task["conversation_id"],
            messages,
            question,
            project_id=task["project_id"],
            role="plan",
            label=f"Task #{task['id']}: the form, for the owner",
            step_key=key,
            ends_on=OK_WORDS.pattern,
        )
        status, answer = await _card_answer(runner, run_id)
        if status == "cancelled" or await runner._cancelled(task["id"]):
            raise _Cancelled
        if status == "agreed":
            return form
        try:
            changed = rows.check_form(loose_json(answer or ""))
        except rows.FormError as exc:
            if n == CARD_ROUNDS:
                raise TaskError(f"the form after the owner's answer does not hold: {exc}") from exc
            continue
        if rows.form_hash(changed) == fhash:
            return form
        form = changed
    return form


async def _card_answer(runner, run_id: int) -> tuple[str, str | None]:
    """("agreed", None) as soon as the owner answers a plain "ok" (the run is
    not needed then and is cancelled), else the run's status and answer."""
    from prophet.tasks import FINAL, POLL

    while True:
        async with runner.db.connection() as conn:
            run = await (
                await conn.execute("SELECT status FROM runs WHERE id = %s", (run_id,))
            ).fetchone()
            row = await (
                await conn.execute(
                    "SELECT answer FROM questions WHERE run_id = %s AND status = 'answered'"
                    " ORDER BY id DESC LIMIT 1",
                    (run_id,),
                )
            ).fetchone()
        if row and OK_WORDS.match(row["answer"] or ""):
            return "agreed", None  # the run ended on it: no model call
        if run["status"] in FINAL:
            return await runner._await_run(run_id)
        await asyncio.sleep(POLL)


async def _set_form(runner, task: dict, form: dict, about: str = "") -> str:
    fhash = rows.form_hash(form)
    async with runner.db.connection() as conn:
        await conn.execute(
            "UPDATE tasks SET form = %s WHERE id = %s",
            (
                json_text({"form": form, "hash": fhash, "about": about}, ensure_ascii=False),
                task["id"],
            ),
        )
    return fhash


async def _ask(
    runner, task: dict, prompt: str, key: str, label: str, role: str = "check"
) -> str | None:
    """One call without tools, as its own traced run; a resumed task finds it."""
    from prophet.tasks import NO_TASKS

    run_id = await runner._saved_run(task, key) or await runner.runner.start(
        task["conversation_id"],
        [
            {"role": "system", "content": await runner.runner.system_prompt(task["project_id"])},
            {"role": "user", "content": prompt},
        ],
        use_tools=False,
        exclude=NO_TASKS,
        project_id=task["project_id"],
        role=role,
        label=label,
        step_key=key,
    )
    status, answer = await runner._await_run(run_id)
    return answer if status == "done" else None


async def extract_one(runner, task: dict, form: dict, fhash: str, unit: dict, budget: int) -> None:
    """Read one file, fill the form, check and keep its rows."""
    from prophet.tasks import _cut

    try:
        text = await unit_text(runner.folders, unit)
    except ToolError as exc:
        async with runner.db.connection() as conn:
            await rows.save(
                conn,
                task["id"],
                fhash,
                unit["id"],
                unit["name"],
                "",
                [(None, {}, f"could not be read: {exc}", False)],
            )
        return
    text_hash = hashlib.sha256(text.encode()).hexdigest()[:32]
    async with runner.db.connection() as conn:
        if await _take_again(conn, task["id"], fhash, unit, text_hash):
            return
    fields = rows.describe(form)
    many = (
        'One file may hold several rows: give each as an object in "rows" (an empty list '
        "when the file has none).\n"
        if form["many"]
        else ""
    )
    example = MANY if form["many"] else ONE
    parts = pieces(text, budget)
    earlier = ""
    kept, why = [], None
    for k, piece in enumerate(parts, start=1):
        prompt = EXTRACT.format(
            goal=goal_text(task["goal"]),
            row=form["row"],
            fields=fields,
            many=many,
            example=example,
            name=unit["name"],
            piece=f" (part {k} of {len(parts)})" if len(parts) > 1 else "",
            text=piece,
        )
        if k > 1:
            prompt += PIECE.format(k=k, n=len(parts), earlier=earlier)
        key = f"extract:{fhash}:{unit['id']}:{k}"
        label = f"Read {unit['name']}" + (f", part {k}" if len(parts) > 1 else "")
        answer = await _ask(runner, task, prompt, key, label)
        kept, why = read_answer(form, answer, text)
        wrong = why or "\n".join(f"- {p}" for _, _, ps in kept for p in ps)
        if wrong and answer is not None:
            again = await _ask(
                runner,
                task,
                prompt
                + f"\n\nYour answer was:\n{_cut(answer, 3000)}"
                + REDO.format(problems=wrong if why is None else f"- {why}"),
                f"{key}:redo",
                label + ", again",
            )
            if again is not None:
                kept2, why2 = read_answer(form, again, text)
                if why2 is None or why is not None:
                    kept, why = kept2, why2
        earlier = json.dumps([{**d, "quotes": q} for d, q, _ in kept], ensure_ascii=False)[:4000]
    if why is not None:
        stored = [(None, {}, why, False)]
    else:
        stored = [(data, quotes, "; ".join(ps) or None, True) for data, quotes, ps in kept]
    async with runner.db.connection() as conn:
        await rows.save(conn, task["id"], fhash, unit["id"], unit["name"], text_hash, stored)


async def _take_again(conn, task_id: int, fhash: str, unit: dict, text_hash: str) -> bool:
    """The rows an earlier task took out of the same text by the same form, copied
    to this task: an unchanged file is not read again. Rows that could not be
    read are not taken: that file is read again."""
    earlier = await (
        await conn.execute(
            "SELECT task_id FROM extract_rows WHERE form_hash = %s AND name = %s"
            " AND text_hash = %s AND task_id <> %s"
            " GROUP BY task_id HAVING bool_and(ok) ORDER BY task_id DESC LIMIT 1",
            (fhash, unit["name"], text_hash, task_id),
        )
    ).fetchone()
    if earlier is None:
        return False
    await conn.execute(
        "DELETE FROM extract_rows WHERE task_id = %s AND form_hash = %s AND unit = %s",
        (task_id, fhash, unit["id"]),
    )
    await conn.execute(
        "INSERT INTO extract_rows (task_id, form_hash, unit, name, text_hash, item, data,"
        " quotes, problem, ok, taken_from)"
        " SELECT %s, form_hash, %s, name, text_hash, item, data, quotes, problem, ok, task_id"
        " FROM extract_rows WHERE task_id = %s AND form_hash = %s AND name = %s"
        " AND text_hash = %s",
        (task_id, unit["id"], earlier["task_id"], fhash, unit["name"], text_hash),
    )
    return True


async def earlier_form(runner, task: dict) -> dict | None:
    """The form of the latest finished task with the same goal and files: a task
    run again keeps its form, so the files that did not change are not read again."""
    async with runner.db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT id, form FROM tasks WHERE id <> %s AND form IS NOT NULL"
                " AND status = 'done' AND goal = %s AND files IS NOT DISTINCT FROM %s"
                " AND project_id IS NOT DISTINCT FROM %s ORDER BY id DESC LIMIT 1",
                (
                    task["id"],
                    task["goal"],
                    json.dumps(task.get("files")) if task.get("files") is not None else None,
                    task["project_id"],
                ),
            )
        ).fetchone()
    if row is None:
        return None
    try:
        return {**row["form"], "form": rows.check_form(row["form"]["form"]), "task": row["id"]}
    except (rows.FormError, KeyError, TypeError):
        return None


async def spot_check(
    runner, task: dict, form: dict, fhash: str, found: list[dict], budget: int
) -> dict:
    """A judge reads some files again and says whether their rows are right."""
    from prophet.tasks import loose_json

    async with runner.db.connection() as conn:
        read = await (
            await conn.execute(
                "SELECT unit, json_agg(data ORDER BY item) AS rows FROM extract_rows"
                " WHERE task_id = %s AND form_hash = %s AND ok AND data IS NOT NULL"
                " GROUP BY unit",
                (task["id"], fhash),
            )
        ).fetchall()
    by_unit = {r["unit"]: r["rows"] for r in read}
    chosen = sample([u for u in found if u["id"] in by_unit], SPOT_FILES)
    fields = rows.describe(form)
    agreed, wrong, unread = 0, [], 0

    async def one(unit: dict) -> None:
        nonlocal agreed, unread
        try:
            text = await unit_text(runner.folders, unit)
        except ToolError:
            unread += 1
            return
        prompt = SPOT.format(
            row=form["row"],
            fields=fields,
            rows=json.dumps(by_unit[unit["id"]], ensure_ascii=False),
            name=unit["name"],
            text=text if len(text) <= budget else text[:budget] + "\n[… the file goes on]",
        )
        answer = await _ask(
            runner, task, prompt, f"spot:{fhash}:{unit['id']}", f"Check {unit['name']}", "judge"
        )
        got = loose_json(answer or "")
        if not isinstance(got, dict) or not isinstance(got.get("agree"), bool):
            unread += 1
            return
        if got["agree"] and not got.get("wrong"):
            agreed += 1
        else:
            said = got.get("wrong") if isinstance(got.get("wrong"), dict) else {}
            wrong.append(
                f"{unit['name']}: "
                + (
                    "; ".join(f"{k}: {str(v)[:120]}" for k, v in list(said.items())[:4])
                    or "a value is wrong"
                )
            )

    await asyncio.gather(*(one(u) for u in chosen))
    return {"checked": len(chosen) - unread, "agreed": agreed, "wrong": wrong}


def _spot_text(spot: dict) -> str:
    if not spot["checked"]:
        return "Spot check: no row could be checked."
    text = (
        f"Spot check: a judge read {spot['checked']} files again and agreed with the rows of "
        f"{spot['agreed']} of them."
    )
    if spot["wrong"]:
        text += " Where it did not:\n" + "\n".join(f"- {w}" for w in spot["wrong"][:10])
    return text


async def extract_all(runner, task: dict, form: dict, fhash: str, found: list[dict], budget: int):
    """Every file not read yet, side by side as the model's slots allow; the
    step shows how many are read."""
    from prophet.tasks import CHECKS_PER_SLOT, _Cancelled

    lim = task["limits"]
    model = await runner.runner.model_for("check", task["project_id"])
    slots = await runner.runner.llm.capacity(model)
    gate = asyncio.Semaphore(max(1, min(lim["parallel_checks"], CHECKS_PER_SLOT * slots)))
    async with runner.db.connection() as conn:
        done = await rows.done_units(conn, task["id"], fhash)
    todo = [u for u in found if u["id"] not in done]
    count = {"done": len(done), "shown": 0.0}
    position = 2

    async def progress(final: bool = False) -> None:
        now = time.monotonic()
        if not final and now - count["shown"] < PROGRESS_SECONDS:
            return
        count["shown"] = now
        text = f"Read {count['done']} of {len(found)} files."
        await runner._set_step(task["id"], position, "done" if final else "running", text)

    async with runner.db.connection() as conn:
        await conn.execute(
            "INSERT INTO task_steps (task_id, position, kind, title, status, result)"
            " VALUES (%s, %s, 'check', %s, 'running', %s)"
            " ON CONFLICT (task_id, position) DO UPDATE SET status = 'running'",
            (
                task["id"],
                position,
                f"Read each of {len(found)} files",
                f"Read {len(done)} of {len(found)} files.",
            ),
        )

    async def one(unit: dict) -> None:
        async with gate:
            if await runner._cancelled(task["id"]):
                raise _Cancelled
            await extract_one(runner, task, form, fhash, unit, budget)
            count["done"] += 1
            await progress()

    jobs = [asyncio.create_task(one(u)) for u in todo]
    try:
        await asyncio.gather(*jobs)
    finally:
        for job in jobs:
            job.cancel()
    await progress(final=True)


async def _spot_step(runner, task, form, fhash, found, budget) -> dict:
    """The spot check as a step of the task, so the owner sees it."""
    async with runner.db.connection() as conn:
        await conn.execute(
            "INSERT INTO task_steps (task_id, position, kind, title, status)"
            " VALUES (%s, 3, 'review', 'Spot check', 'running')"
            " ON CONFLICT (task_id, position) DO UPDATE SET status = 'running'",
            (task["id"],),
        )
    spot = await spot_check(runner, task, form, fhash, found, budget)
    await runner._set_step(task["id"], 3, "done", _spot_text(spot))
    return spot


def _summary_text(s: dict, failed: list[dict]) -> str:
    lines = [
        f"Files read: {s['files']}; rows: {s['rows']}; files with nothing for the form: "
        f"{s['empty']}; files that could not be read as rows: {s['failed']}; rows with a "
        f"value struck by code: {s['struck']}."
    ]
    for f in failed[:10]:
        lines.append(f"- {f['name']}: {f['problem']}")
    return "\n".join(lines)


async def work(runner, task: dict, found: list[dict], about: str, left: list[str]) -> None:
    """The rest of a General task once its plan chose to read each file by a form."""
    from prophet.tasks import _cut

    goal = task["goal"]
    model = await runner.runner.model_for("check", task["project_id"])
    budget = general.step_budget(await runner.runner.llm.context_size(model))
    prompt = await form_prompt(runner, task, found, about, budget)
    again = await earlier_form(runner, task)
    if again is not None:  # the same task once more: its form, so unchanged files are kept
        form = again["form"]
        about = again.get("about") or about
        await runner._set_step(
            task["id"], 1, "done", f"The form of task #{again['task']} is used again."
        )
        async with runner.db.connection() as conn:
            await conn.execute(
                "INSERT INTO task_steps (task_id, position, kind, title, status, result)"
                " VALUES (%s, 1, 'plan', 'Form', 'done', %s) ON CONFLICT (task_id, position)"
                " DO NOTHING",
                (task["id"], f"The form of task #{again['task']} is used again."),
            )
    else:
        form = await make_form(runner, task, prompt)
    if len(found) >= CARD_MIN:  # hours of reading: the owner checks the form first
        form = await confirm_form(runner, task, form, prompt, found, budget)
    fhash = await _set_form(runner, task, form, about)
    await extract_all(runner, task, form, fhash, found, budget)
    spot = await _spot_step(runner, task, form, fhash, found, budget)
    async with runner.db.connection() as conn:
        s = await rows.summary(conn, task["id"], fhash)
        failed = await rows.failures(conn, task["id"], fhash)
    summary = _summary_text(s, failed) + "\n" + _spot_text(spot)
    fields = rows.describe(form)
    prompt = COUNT.format(goal=goal_text(goal), row=form["row"], fields=fields, summary=summary)
    answer = await runner._step(
        task,
        "check",
        "Count and answer",
        prompt,
        position=4,
        only=(*TOOLS, "compute", "read_skill"),
        also=TOOLS,
    )
    audit = "- " + summary.replace("\n", "\n  ")
    if left:
        audit += "\n- not read, not text, too big or machine-made: " + "; ".join(left[:20])
    review = await runner._step(
        task,
        "review",
        "Review",
        REVIEW.format(
            goal=goal_text(goal),
            row=form["row"],
            fields=fields,
            answer=_cut(answer, 8000),
            audit=audit,
        ),
        position=5,
        only=(*TOOLS, "compute", "read_skill"),
        also=TOOLS,
        instructions=f"Checks done in code:\n{audit}",
    )
    reviewed = (
        "(The review failed: it gave no answer. Say in the report that there was no review.)"
        if general.stub(review)
        else _cut(review, await runner._answer_room(task["project_id"], ("report",)))
    )
    report = await runner._step(
        task,
        "report",
        "Report",
        general.REPORT.format(
            goal=goal_text(goal), answer=f"The answer:\n{answer}", review=reviewed, audit=audit
        ),
        position=6,
        use_tools=False,
    )
    unbacked = await runner._unbacked(task, report, [answer, review or ""])
    report += _notes(s, failed, len(found), spot)
    report += general._left_note(left)
    report += unbacked
    await runner._end(task["id"], "done", report=report)


def _notes(s: dict, failed: list[dict], files: int, spot: dict) -> str:
    """What code adds under the report: how the files were read."""
    lines = [
        f"Checked in code: each of {files} files was read on its own by one form; "
        f"{s['rows']} rows, counted by code (count_rows)."
    ]
    if s["taken"]:
        lines.append(
            f"{s['taken']} files had not changed since an earlier run of this task: "
            "their rows were taken again, not read again."
        )
    lines.append(_spot_text(spot))
    if s["failed"]:
        lines.append(f"{s['failed']} files could not be read as rows and are not counted.")
    if s["struck"]:
        lines.append(
            f"In {s['struck']} rows code struck a value that did not fit the form or whose quote "
            "is not in the file; it counts as empty."
        )
    shown = [f for f in failed if f["problem"]][:5]
    if shown:
        lines.append("For example:\n" + "\n".join(f"- {f['name']}: {f['problem']}" for f in shown))
    return "\n\n---\n" + "\n".join(lines)
