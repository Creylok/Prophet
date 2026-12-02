"""Goals: a long question answered by checking hypotheses one by one.

A goal belongs to a project. When it is created, its data is split in two
periods: the search period and the held-out period. The order of the work
is fixed here, in code; the models fill it in:

1. passport:  a task over the search period collects what every check
              needs (tables, volumes, base rates, the event's definition,
              traps); its report is the goal's passport;
2. hypotheses come from the owner (theories) or from the generator, a run
              without tools that reads the passport and the board; each
              has its prediction fixed before any check;
3. search:    the owner starts a check: a task over the search period. A
              query that names the held-out days is refused in code
              (`guard`). It ends with "Outcome: supported", "not
              supported" or "cannot test";
4. judge:     only a supported hypothesis is judged: a task that tests the
              same prediction once on the held-out days. Its significance
              level is 0.05 divided by the number of the goal's tests so far,
              a count kept here. It ends with "Verdict: …";
5. the board: the code turns the judge's verdict into the hypothesis's
              status. A "confirmed" that the code checks (audit.py) find a
              serious fault with is not confirmed: it is "untestable" with
              the findings. Findings that only ask for a second look stay
              beside a "confirmed" as notes; the owner sees both.

A hypothesis may instead carry a check over a query template
(`goals_check.py`): then no model runs at all. The code runs the template on
the four weeks before the last two (search) and, if supported, on the last
two full weeks (judge), and decides from the numbers.

The owner starts each check by a task and each round of the generator by
hand. Checks by code also run on their own, in a loop (`tick`), while the
goal is active and its project has query templates: the owner's theories
first, then the generator's; when none is queued the generator is asked for
more. A confirmed check becomes a proposal to the owner (Needs you,
Telegram): Applied or Not needed. Each new week a confirmed check is run on
that week again; one that fails two weeks in a row no longer holds
("faded"). Pause stops the loop. A model never sets a status; it writes text
that the code reads.
"""

import asyncio
import logging
import re
import time
from datetime import UTC, date, datetime, timedelta

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from prophet import audit, clock, evidence, query_templates
from prophet import goals_check as gc
from prophet.checks import NO_MODEL
from prophet.sources import usable
from prophet.tasks import TaskRunner, loose_json
from prophet.tools import ToolError

log = logging.getLogger("prophet.goals")

ALPHA = 0.05
GENERATE_MAX = 5
BOARD_LINES = 40  # the generator sees a short board, not the history
TEXT_CUT = 6000
LOOP_ON = True  # tests switch the loop off and call tick() themselves
LOOP_TICK = 60  # seconds between the loop's looks at the open goal
IDLE = timedelta(minutes=30)  # after a generator round that queued no check (owner, 19.11)
RETRY = timedelta(minutes=30)  # after a generator round that failed
WATCH_KEPT = 12  # weekly re-checks kept in a hypothesis's result
REDO = ("refuted", "untestable", "error", "faded", "dropped")  # the owner may ask again

PASSPORT = """\
Write the data passport for a long research goal of this project.

The goal: {goal}

Look only at {search}. The days {holdout} are held out to confirm findings \
later: never query them (such queries are refused), and give every query an \
explicit date range inside {search}.

Collect what every later check of this goal will start from, as facts with \
query numbers: the tables and columns that matter; the days that have data \
and the daily volumes; the objects (for example customers or devices) and how \
many are active per day; the base rates (for example the share of failed \
orders); how \
the event in the goal can be defined, with exact thresholds, and how many \
objects and object-days it catches; traps (gaps, codes that mean the same \
thing, changes of mix). No hypotheses: the report is the passport."""

SEARCH = """\
A step of a long research goal: check one hypothesis.

The goal: {goal}

The data passport (facts checked earlier, with query numbers):
{passport}

The hypothesis: {statement}
Its prediction, fixed before this check: {prediction}

Use only {search}. The days {holdout} are held out for the judge: queries \
that name them are refused, so give every query an explicit date range \
inside {search}. Use the passport's definitions. Compare with a control \
group (other objects on the same days) and with the mirror: how often the \
same pattern goes the other way. Give the effect with its query numbers.

The outcome is decided by the prediction exactly as written: its groups, \
its scale, its threshold. A rule that is not in it (a majority of hours, \
halves instead of quarters, a count of cells) is a caveat, never the \
outcome. Count each share as a ratio of sums over its group. Check that \
the effect holds without its strongest case (the one day or object that \
adds the most): if it holds only because of that case, the outcome is \
"cannot test", and say which case it is.

End the report with one line, exactly one of:
Outcome: supported
Outcome: not supported
Outcome: cannot test"""

JUDGE = """\
You are the judge of one hypothesis of a long research goal.

The goal: {goal}

The data passport:
{passport}

The hypothesis: {statement}
Its prediction, fixed before any check: {prediction}

The search over {search} found it supported:
{found}

Test the same prediction once, with the same definitions and thresholds, \
on the held-out days {holdout} only. Do not tune anything on them: no new \
thresholds, no new subsets, no rule that is not in the prediction (a \
majority of hours, another split): the verdict is the prediction as \
written, counted as ratios of sums. Say whether it holds without its \
strongest case (the one day or object that adds the most). Include the \
control group and the mirror. This \
is test number {k} of this goal, so it counts as confirmed only when the \
effect holds on the held-out days at a significance level of {alpha} \
(0.05 divided by {k}) and the mirror effect is clearly smaller. Get the \
p-value from the analyze tool with tests={k}, over a saved query with one row \
per held-out day (compare_paired for the object against its control on the \
same days, compare_means for two groups of days); say which call it was.

End the report with one line, exactly one of:
Verdict: confirmed
Verdict: refuted
Verdict: cannot test"""

GENERATE = """\
A long research goal of this project: {goal}
What counts as the answer: {criterion}

The data passport (facts checked earlier):
{passport}

The board so far (do not repeat these; build on what was confirmed, avoid \
what was refuted; the owner's theories are marked):
{board}

Propose up to {n} new hypotheses worth checking next. Each is one \
sentence, with a prediction fixed in advance: which number on which scale, \
compared with what, and the threshold that counts as support. Use only the \
columns and definitions of the passport.{templates} Answer with JSON only, \
for example:
{{"hypotheses": [{{"statement": "...", "prediction": "..."}}]}}"""

TEMPLATES = """

Query templates can check a hypothesis by code, with no SQL to write; \
prefer them. For a hypothesis one of them can measure, add "check": run the \
template with "values" (leave out its two dates: the code runs it on each of \
the last weeks), keep the result rows that match "where", and compare the \
share "count"/"total" of group "a" with group "b" (rows matching each \
{{column: value or [values]}}), day by day. "a" and "b" name the same \
columns and differ in ONE of them, the thing compared; put what they share in \
"where" (a check that changes two things at once is refused). "measure": \
"share" (count out of total, the default) or "ratio" (count per unit of \
total, such as a cost per answered one). "direction": "higher" (a's value \
above b's) or "lower"; "min_diff": the smallest difference that counts: for \
a share in points (0.03 = 3 points), for a ratio relative to b's (0.1 = 10%); \
"min_total": the least "total" each group needs; \
"cost": a column to sum, optional, shown per 1000 "count". The result must \
have a column "day" (or name it in "day"). The code sums the rows by day and \
by the columns "a", "b" and "where" name, so keep those few: at most 500 such \
rows a week. Give each value the type and, where listed, one of the choices \
the template names. The templates:
{listed}
Example of an item with a check:
{{"statement": "...", "prediction": "...", "check": {{"source": "s", \
"template": "t", "values": {{"region": ["north"]}}, "a": {{"route": "x"}}, \
"b": {{"route": "y"}}, "count": "ok", "total": "tries", "direction": \
"higher", "min_diff": 0.03, "min_total": 300}}}}"""

# The last line of a search and of a judge. Their words differ, so either
# label is read: task #35's report wrote "**Verdict: supported.**".
_OUTCOME = re.compile(r"(?im)^\W*(?:outcome|verdict):\W*(supported|not supported|cannot test)\b")
_VERDICT = re.compile(r"(?im)^\W*(?:verdict|outcome):\W*(confirmed|refuted|cannot test)\b")
_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_OP = re.compile(r"(<=|>=|<|>)\s*(?:\w+\(\s*)?'?$")


class GoalError(Exception):
    """A request about a goal that cannot be done; the text says why."""


def span(text: str, default_year: int) -> tuple[date, date]:
    """The one period a text names (30.09–11.10.2026, 2026-10-12 to 2026-10-23)."""
    found = audit.periods(text or "", audit.year_of(text or "", default=default_year))
    if len(found) != 1:
        raise GoalError(f'"{text}": write one period, such as 30.09–11.10.2026')
    return found[0]


def fmt(a: date, b: date) -> str:
    return f"{a:%d.%m.%Y}–{b:%d.%m.%Y}"


def touches(sql: str, a: date, b: date) -> bool:
    """Whether a query's date literals reach into the days a..b.

    A literal after "<" is an exclusive end (the day before counts). A lower
    bound with no upper bound after it is open to the future, an upper bound
    with no lower one before it is open to the past; two plain literals in a
    row are a BETWEEN.
    """
    lits = []
    for m in _DATE.finditer(sql):
        try:
            d = date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            continue
        op = _OP.search(sql[max(0, m.start() - 16) : m.start()])
        op = op[1] if op else ""
        if op == "<":
            d -= timedelta(days=1)
        kind = "upper" if op.startswith("<") else "lower" if op.startswith(">") else "plain"
        lits.append((kind, d))
    if any(a <= d <= b for _, d in lits):
        return True
    lower = plain = None
    for kind, d in lits:
        if kind == "lower":
            if lower is not None and lower <= b:  # the earlier lower bound was left open
                return True
            lower = d
        elif kind == "upper":
            start = lower if lower is not None else date.min
            if start <= b and d >= a:
                return True
            lower = None
        elif plain is None:
            plain = d
        else:
            if plain <= b and d >= a:
                return True
            plain = None
    return lower is not None and lower <= b


def again(h: dict) -> bool:
    """Whether a hypothesis may be checked: queued, or its search failed
    before a judge opened the held-out days (no test number)."""
    return h["status"] == "queued" or (h["status"] == "error" and h["test_number"] is None)


def outcome(report: str | None) -> str | None:
    m = _OUTCOME.findall(report or "")
    return m[-1].lower() if m else None


def verdict(report: str | None) -> str | None:
    m = _VERDICT.findall(report or "")
    return m[-1].lower() if m else None


def parse_hypotheses(text: str) -> list[dict]:
    data = loose_json(text)
    if data is None:
        raise GoalError("the generator's answer is not JSON")
    items = data.get("hypotheses") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise GoalError("the generator's answer has no hypotheses")
    out = []
    for item in items[:GENERATE_MAX]:
        if not isinstance(item, dict):
            continue
        statement, prediction = item.get("statement"), item.get("prediction", "")
        if isinstance(statement, str) and statement.strip() and isinstance(prediction, str):
            found = {"statement": statement.strip()[:1000], "prediction": prediction[:1000]}
            if isinstance(item.get("check"), dict):
                found["check"] = item["check"]
            out.append(found)
    if not out:
        raise GoalError("the generator proposed no hypotheses")
    return out


class GoalRunner:
    def __init__(self, db, tasks: TaskRunner, sources=None):
        self.db = db
        self.tasks = tasks
        self.runner = tasks.runner
        self.sources = sources  # prophet.sources.Sources: checks over query templates
        self._generators: set[asyncio.Task] = set()
        self._loop: asyncio.Task | None = None
        self.notify = None  # async (text, **extra): the owner's Telegram
        tasks.on_end.append(self.on_task_end)
        self.runner.sql_guards.append(self.guard)

    # ---- the owner's actions ----------------------------------------------

    async def create(
        self, project_id: int, goal: str, criterion: str, search: str, holdout: str
    ) -> int:
        year = date.today().year
        (sa, sb), (ha, hb) = span(search, year), span(holdout, year)
        if not (hb < sa or sb < ha):
            raise GoalError("the search and held-out periods overlap")
        async with self.db.connection() as conn:
            async with conn.transaction():
                project = await (
                    await conn.execute("SELECT id FROM projects WHERE id = %s", (project_id,))
                ).fetchone()
                if project is None:
                    raise GoalError("no_such_project")
                if await (
                    await conn.execute("SELECT 1 FROM goals WHERE status <> 'closed'")
                ).fetchone():
                    raise GoalError("a goal is open: close it first (one goal at a time)")
                conv = await (
                    await conn.execute(
                        "INSERT INTO conversations (title) VALUES (%s) RETURNING id",
                        (f"Goal: {goal[:80]}",),
                    )
                ).fetchone()
                row = await (
                    await conn.execute(
                        "INSERT INTO goals (project_id, goal, criterion, search_from, search_to,"
                        " holdout_from, holdout_to, status, conversation_id)"
                        " VALUES (%s, %s, %s, %s, %s, %s, %s, 'active', %s) RETURNING id",
                        (project_id, goal, criterion, sa, sb, ha, hb, conv["id"]),
                    )
                ).fetchone()
        goal_id = row["id"]
        g = await self.get(goal_id)
        task_id = await self.tasks.create(
            PASSPORT.format(goal=goal, search=fmt(sa, sb), holdout=fmt(ha, hb)),
            project_id,
            goal_id=goal_id,
            goal_role="passport",
        )
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE goals SET passport_task_id = %s WHERE id = %s", (task_id, goal_id)
            )
        await self._say(
            g, f"Goal #{goal_id} started: {goal}\nThe data passport is task #{task_id}."
        )
        return goal_id

    async def add(
        self, goal_id: int, statement: str, prediction: str, source="owner", check=None
    ) -> int:
        g = await self._open(goal_id)
        if not statement.strip():
            raise GoalError("empty_statement")
        spec = key = None
        if check is not None:
            try:
                spec = gc.clean(check, await self._templates(g["project_id"]))
            except gc.CheckError as exc:
                raise GoalError(f"the check: {exc}") from None
            prediction = prediction.strip() or gc.describe(spec)
            key = gc.key(spec)
        async with self.db.connection() as conn:
            if key is not None:
                same = await (
                    await conn.execute(
                        "SELECT id, status FROM hypotheses WHERE goal_id = %s AND check_key = %s",
                        (g["id"], key),
                    )
                ).fetchone()
                # The owner may ask again for a check that was decided: the old one keeps
                # its verdict and leaves the board's dedup; the generator may not.
                again_ok = source == "owner" and same and same["status"] in REDO
                if same and not again_ok:
                    raise GoalError(
                        f"the same check is on the board already: #{same['id']} ({same['status']})"
                    )
                if again_ok:
                    await conn.execute(
                        "UPDATE hypotheses SET check_key = NULL WHERE id = %s", (same["id"],)
                    )
            try:
                row = await (
                    await conn.execute(
                        "INSERT INTO hypotheses (goal_id, source, statement, prediction, status,"
                        " spec, check_key) VALUES (%s, %s, %s, %s, 'queued', %s, %s) RETURNING id",
                        (
                            g["id"],
                            source,
                            statement.strip(),
                            prediction.strip(),
                            Jsonb(spec) if spec else None,
                            key,
                        ),
                    )
                ).fetchone()
            except UniqueViolation:
                raise GoalError("the same check is on the board already") from None
        return row["id"]

    async def check(self, hypothesis_id: int) -> int | None:
        """Start the search task of a queued hypothesis, or again of one whose
        search failed (cancelled, no outcome line) before any judge opened the
        held-out days. A hypothesis with a check runs it in code (no task: None)."""
        async with self.db.connection() as conn:
            h = await (
                await conn.execute("SELECT * FROM hypotheses WHERE id = %s", (hypothesis_id,))
            ).fetchone()
        if h is None:
            raise GoalError("no_such_hypothesis")
        g = await self._open(h["goal_id"], active=True)
        if not again(h):
            raise GoalError(f"hypothesis #{h['id']} is {h['status']}, not queued")
        if h["spec"]:
            return await self._start_check(g, h)
        if not g["passport"]:
            raise GoalError("the data passport is not ready yet")
        text = SEARCH.format(
            goal=g["goal"],
            passport=_cut(g["passport"]),
            statement=h["statement"],
            prediction=h["prediction"] or "(none given: state one before checking)",
            search=fmt(g["search_from"], g["search_to"]),
            holdout=fmt(g["holdout_from"], g["holdout_to"]),
        )
        async with self.db.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "UPDATE hypotheses SET status = 'searching', verdict = NULL,"
                    " decided_at = NULL, judge_task_id = NULL WHERE id = %s"
                    " AND (status = 'queued' OR (status = 'error' AND test_number IS NULL))",
                    (h["id"],),
                )
                if cur.rowcount != 1:
                    raise GoalError(f"hypothesis #{h['id']} is already being checked")
        try:
            task_id = await self.tasks.create(
                text, g["project_id"], goal_id=g["id"], goal_role="search"
            )
        except Exception:
            async with self.db.connection() as conn:
                await conn.execute(
                    "UPDATE hypotheses SET status = 'queued' WHERE id = %s", (h["id"],)
                )
            raise
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE hypotheses SET search_task_id = %s WHERE id = %s", (task_id, h["id"])
            )
        return task_id

    async def drop(self, hypothesis_id: int) -> None:
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE hypotheses SET status = 'dropped', decided_at = now()"
                " WHERE id = %s AND status = 'queued'",
                (hypothesis_id,),
            )
        if cur.rowcount != 1:
            raise GoalError("only a queued hypothesis can be dropped")

    async def generate(self, goal_id: int) -> int:
        """Ask the generator for new hypotheses; they join the queue when it answers."""
        g = await self._open(goal_id, active=True)
        if not g["passport"]:
            raise GoalError("the data passport is not ready yet")
        if g["generator_run_id"]:
            async with self.db.connection() as conn:
                run = await (
                    await conn.execute(
                        "SELECT status FROM runs WHERE id = %s", (g["generator_run_id"],)
                    )
                ).fetchone()
            if run and run["status"] not in ("done", "failed", "cancelled"):
                raise GoalError("the generator is already working")
        prompt = GENERATE.format(
            goal=g["goal"],
            criterion=g["criterion"] or "(not set)",
            passport=_cut(g["passport"]),
            board=await self._board(goal_id),
            n=GENERATE_MAX,
            templates=await self._templates_text(g["project_id"]),
        )
        system = await self.runner.system_prompt(g["project_id"])
        run_id = await self.runner.start(
            g["conversation_id"],
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            use_tools=False,
            project_id=g["project_id"],
            role="goals",
        )
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE goals SET generator_run_id = %s WHERE id = %s", (run_id, goal_id)
            )
        job = asyncio.create_task(self._collect(goal_id, run_id))
        self._generators.add(job)
        job.add_done_callback(self._generators.discard)
        return run_id

    async def edit(self, goal_id: int, goal: str, criterion: str) -> None:
        """The owner's new words for an open goal. The generator reads them from
        its next round on; the board, the periods and the passport stay."""
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE goals SET goal = %s, criterion = %s WHERE id = %s AND status <> 'closed'",
                (goal, criterion, goal_id),
            )
        if cur.rowcount != 1:
            raise GoalError(f"goal #{goal_id} is closed or gone")

    async def set_status(self, goal_id: int, status: str) -> None:
        allowed = {"paused": ("active",), "active": ("paused",), "closed": ("active", "paused")}
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE goals SET status = %s,"
                " closed_at = CASE WHEN %s = 'closed' THEN now() END"
                " WHERE id = %s AND status = ANY(%s)",
                (status, status, goal_id, list(allowed[status])),
            )
        if cur.rowcount != 1:
            raise GoalError(f"goal #{goal_id} cannot become {status} now")

    async def delete(self, goal_id: int) -> None:
        """Delete a goal and its hypotheses. Its tasks, runs and traces stay
        (rule 5): the tasks keep their goal_role, so chats still leave them out.
        Refused while any of its work is running or can go on."""
        async with self.db.connection() as conn:
            async with conn.transaction():
                g = await (
                    await conn.execute(
                        "SELECT id, generator_run_id FROM goals WHERE id = %s FOR UPDATE",
                        (goal_id,),
                    )
                ).fetchone()
                if g is None:
                    raise GoalError("no_such_goal")
                busy = await (
                    await conn.execute(
                        "SELECT 1 FROM tasks WHERE goal_id = %s"
                        " AND status IN ('running', 'interrupted')"
                        " UNION ALL SELECT 1 FROM runs WHERE id = %s"
                        " AND status IN ('running', 'paused', 'waiting')"
                        " UNION ALL SELECT 1 FROM hypotheses WHERE goal_id = %s"
                        " AND status IN ('searching', 'judging') LIMIT 1",
                        (goal_id, g["generator_run_id"], goal_id),
                    )
                ).fetchone()
                if busy:
                    raise GoalError("goal_is_working")
                await conn.execute("UPDATE tasks SET goal_id = NULL WHERE goal_id = %s", (goal_id,))
                await conn.execute("DELETE FROM goals WHERE id = %s", (goal_id,))

    async def get(self, goal_id: int) -> dict:
        async with self.db.connection() as conn:
            g = await (
                await conn.execute("SELECT * FROM goals WHERE id = %s", (goal_id,))
            ).fetchone()
        if g is None:
            raise GoalError("no_such_goal")
        return g

    # ---- the order of work -------------------------------------------------

    async def guard(self, run_id: int, sql: str) -> None:
        """Refuse a query of a goal's passport or search that names its held-out days."""
        async with self.db.connection() as conn:
            g = await (
                await conn.execute(
                    "SELECT g.holdout_from, g.holdout_to FROM runs r"
                    " JOIN tasks t ON t.conversation_id = r.conversation_id"
                    " JOIN goals g ON g.id = t.goal_id"
                    " WHERE r.id = %s AND t.goal_role IN ('passport', 'search')",
                    (run_id,),
                )
            ).fetchone()
        if g and touches(sql, g["holdout_from"], g["holdout_to"]):
            raise ToolError(
                f"refused: the days {fmt(g['holdout_from'], g['holdout_to'])} are held out for "
                "the judge. Give the query an explicit date range that ends before them "
                "(or starts after them)."
            )

    async def on_task_end(self, task_id: int) -> None:
        async with self.db.connection() as conn:
            t = await (
                await conn.execute(
                    "SELECT id, goal_id, goal_role, status, report, error FROM tasks"
                    " WHERE id = %s AND goal_id IS NOT NULL",
                    (task_id,),
                )
            ).fetchone()
        if t is None:
            return
        g = await self.get(t["goal_id"])
        if t["goal_role"] == "passport":
            if t["status"] == "done":
                async with self.db.connection() as conn:
                    await conn.execute(
                        "UPDATE goals SET passport = %s WHERE id = %s", (t["report"], g["id"])
                    )
                await self._say(
                    g, f"Goal #{g['id']}: the data passport is ready (task #{t['id']})."
                )
            else:
                await self._say(
                    g,
                    f"Goal #{g['id']}: the data passport task #{t['id']} {t['status']}"
                    f"{': ' + t['error'] if t['error'] else ''}. Without it no check can start.",
                )
            return
        async with self.db.connection() as conn:
            h = await (
                await conn.execute(
                    "SELECT * FROM hypotheses WHERE search_task_id = %s OR judge_task_id = %s",
                    (task_id, task_id),
                )
            ).fetchone()
        if h is None:
            return
        if t["status"] != "done":
            await self._decide(g, h, "error", f"task #{t['id']} {t['status']}: {t['error'] or ''}")
        elif t["goal_role"] == "search":
            await self._after_search(g, h, t)
        else:
            await self._after_judge(g, h, t)

    async def _after_search(self, g: dict, h: dict, t: dict) -> None:
        said = outcome(t["report"])
        if said == "not supported":
            await self._decide(
                g, h, "refuted", f"not supported on the search period (task #{t['id']})"
            )
            return
        if said == "cannot test":
            await self._decide(
                g, h, "untestable", f"the search could not test it (task #{t['id']})"
            )
            return
        if said != "supported":  # a fault of the report, not an answer: Check again
            await self._decide(g, h, "error", f"the search gave no outcome line (task #{t['id']})")
            return
        async with self.db.connection() as conn:
            async with conn.transaction():
                await conn.execute("SELECT 1 FROM goals WHERE id = %s FOR UPDATE", (g["id"],))
                k = (
                    await (
                        await conn.execute(
                            "SELECT count(*) AS n FROM hypotheses"
                            " WHERE goal_id = %s AND test_number IS NOT NULL",
                            (g["id"],),
                        )
                    ).fetchone()
                )["n"] + 1
                await conn.execute(
                    "UPDATE hypotheses SET status = 'judging', test_number = %s WHERE id = %s",
                    (k, h["id"]),
                )
        text = JUDGE.format(
            goal=g["goal"],
            passport=_cut(g["passport"]),
            statement=h["statement"],
            prediction=h["prediction"] or "(none was given)",
            search=fmt(g["search_from"], g["search_to"]),
            found=_cut(t["report"]),
            holdout=fmt(g["holdout_from"], g["holdout_to"]),
            k=k,
            alpha=f"{ALPHA / k:.4g}",
        )
        try:
            judge = await self.tasks.create(
                text, g["project_id"], goal_id=g["id"], goal_role="judge"
            )
        except Exception as exc:
            await self._decide(g, h, "error", f"the judge could not start: {exc}")
            return
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE hypotheses SET judge_task_id = %s WHERE id = %s", (judge, h["id"])
            )

    async def _after_judge(self, g: dict, h: dict, t: dict) -> None:
        said = verdict(t["report"])
        if said == "refuted":
            await self._decide(g, h, "refuted", f"refuted on the held-out days (task #{t['id']})")
        elif said == "confirmed":
            found, notes = _against(
                await self.tasks._audit(await self.tasks._task(t["id"])),
                g["holdout_from"],
                g["holdout_to"],
            )
            if found:
                await self._decide(
                    g,
                    h,
                    "untestable",
                    f"the judge said confirmed (task #{t['id']}), but the code checks found:\n"
                    + "\n".join(f"- {f}" for f in found + notes),
                )
            elif notes:
                await self._decide(
                    g,
                    h,
                    "confirmed",
                    f"confirmed on the held-out days (task #{t['id']}), with notes from the "
                    "code checks for the owner to look at:\n" + "\n".join(f"- {f}" for f in notes),
                )
            else:
                await self._decide(
                    g, h, "confirmed", f"confirmed on the held-out days (task #{t['id']})"
                )
        elif said == "cannot test":
            await self._decide(g, h, "untestable", f"the judge could not test it (task #{t['id']})")
        else:
            # Counted as a test already (its test_number stays), so not checked again.
            await self._decide(g, h, "error", f"the judge gave no verdict line (task #{t['id']})")

    async def _decide(self, g: dict, h: dict, status: str, note: str) -> None:
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE hypotheses SET status = %s, verdict = %s, decided_at = now() WHERE id = %s",
                (status, note, h["id"]),
            )
        label = "cannot test" if status == "untestable" else status
        await self._say(
            g,
            f'Goal #{g["id"]}, hypothesis #{h["id"]} "{h["statement"][:200]}": {label}. '
            + note[:1].upper()
            + note[1:],
        )

    async def _collect(self, goal_id: int, run_id: int) -> None:
        status, answer = await self.tasks._await_run(run_id)
        g = await self.get(goal_id)
        if status != "done" or not answer:
            await self._next_round(goal_id, RETRY)
            await self._say(g, f"Goal #{goal_id}: the generator ended {status} (run #{run_id}).")
            return
        try:
            found = parse_hypotheses(answer)
        except GoalError as exc:
            await self._next_round(goal_id, RETRY)
            await self._say(g, f"Goal #{goal_id}: {exc} (run #{run_id}).")
            return
        queued, checks, skipped = 0, 0, []
        for item in found:
            try:
                await self.add(
                    goal_id,
                    item["statement"],
                    item["prediction"],
                    source="generator",
                    check=item.get("check"),
                )
                queued += 1
                checks += isinstance(item.get("check"), dict)
            except GoalError as exc:
                skipped.append(f'"{item["statement"][:120]}": {exc}')
        # The loop asks again at once while rounds bring checks; else it waits.
        await self._next_round(goal_id, None if checks else IDLE)
        text = f"Goal #{goal_id}: the generator queued {queued} hypotheses."
        if skipped:
            text += " Left out:\n" + "\n".join(f"- {s}" for s in skipped)
        await self._say(g, text)

    async def recover(self) -> None:
        """After a restart: a goal's tasks were ended by TaskRunner.recover; move
        their hypotheses on, so none waits for a task that will never end."""
        async with self.db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT t.id FROM hypotheses h JOIN tasks t"
                    " ON t.id = CASE h.status WHEN 'searching' THEN h.search_task_id"
                    " ELSE h.judge_task_id END"
                    " WHERE h.status IN ('searching', 'judging') AND t.status <> 'running'"
                )
            ).fetchall()
        for r in rows:
            await self.on_task_end(r["id"])
        async with self.db.connection() as conn:
            stuck = await (
                await conn.execute(
                    "SELECT h.*, g.project_id FROM hypotheses h JOIN goals g ON g.id = h.goal_id"
                    " WHERE h.spec IS NOT NULL AND h.status IN ('searching', 'judging')"
                )
            ).fetchall()
        for h in stuck:
            await self._decide(await self.get(h["goal_id"]), h, "error", "stopped by a restart")

    async def shutdown(self) -> None:
        if self._loop is not None:
            self._loop.cancel()
            await asyncio.gather(self._loop, return_exceptions=True)
        for job in list(self._generators):
            job.cancel()
        await asyncio.gather(*self._generators, return_exceptions=True)

    # ---- the loop over the open goal ---------------------------------------------

    async def start(self) -> None:
        if LOOP_ON:
            self._loop = asyncio.create_task(self._run_loop())

    async def _run_loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # the loop keeps going
                log.exception("goal loop tick failed")
            await asyncio.sleep(LOOP_TICK)

    async def tick(self) -> str | None:
        """One step of the loop over the active goal, if its project has query
        templates: a weekly re-check of a confirmed check, else the next queued
        check (the owner's first), else a round of the generator. One thing at a
        time; what it did, in a word (None: nothing to do)."""
        async with self.db.connection() as conn:
            g = await (await conn.execute("SELECT * FROM goals WHERE status = 'active'")).fetchone()
        if g is None:
            return None
        templates = await self._templates(g["project_id"])
        if not templates:
            return None
        async with self.db.connection() as conn:
            if await (
                await conn.execute(
                    "SELECT 1 FROM hypotheses WHERE goal_id = %s AND spec IS NOT NULL"
                    " AND status IN ('searching', 'judging')",
                    (g["id"],),
                )
            ).fetchone():
                return "busy"
            held = gc.last_week(await clock.today(conn))
            due = await (
                await conn.execute(
                    "SELECT * FROM hypotheses WHERE goal_id = %s AND spec IS NOT NULL"
                    " AND status = 'confirmed' AND proposal IS DISTINCT FROM 'declined'"
                    " AND (watched_to IS NULL OR watched_to < %s) ORDER BY id LIMIT 1",
                    (g["id"], held[0]),  # due once the newest week lies past the last one
                )
            ).fetchone()
            queued = await (
                await conn.execute(
                    "SELECT id FROM hypotheses WHERE goal_id = %s AND spec IS NOT NULL"
                    " AND status = 'queued' ORDER BY source = 'owner' DESC, id LIMIT 1",
                    (g["id"],),
                )
            ).fetchone()
        if due is not None:
            await self._watch(g, due, held, templates)
            return "watched"
        if queued is not None:
            await self.check(queued["id"])
            return "checking"
        if not g["passport"]:
            return None
        if g["next_round_at"] is not None and g["next_round_at"] > datetime.now(UTC):
            return None
        try:
            await self.generate(g["id"])
        except GoalError as exc:
            if "already working" in str(exc):
                return "busy"
            raise
        except Exception:
            await self._next_round(g["id"], RETRY)
            raise
        return "generating"

    async def looping(self, g: dict) -> bool:
        """Whether the loop works on this goal: active, with query templates."""
        return g["status"] == "active" and bool(await self._templates(g["project_id"]))

    async def _next_round(self, goal_id: int, wait: timedelta | None) -> None:
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE goals SET next_round_at = %s WHERE id = %s",
                (datetime.now(UTC) + wait if wait else None, goal_id),
            )

    async def _watch(self, g: dict, h: dict, held, templates) -> None:
        """A confirmed check on the newest week: still holds, or a miss. Two
        misses in a row: it no longer holds. Fails once, waits for next week."""
        c = h["spec"]
        template = templates.get((c["source"], c["template"]))
        run_id = await self._new_run(g, h)
        entry = {"period": fmt(*held)}
        try:
            if template is None:
                raise gc.CheckError(f"the template {c['source']}/{c['template']} is gone")
            rows, query_id = await self._run_template(run_id, 1, template, c, *held)
            said, r = gc.watch(c, gc.days(c, *rows))
            entry.update(said=said, diff=r["week"]["diff"], p=r["week"]["p"], query=query_id)
            ended = "done"
        except Exception as exc:  # a fault of the run, not of the hypothesis
            log.warning("goal %s, hypothesis %s: the weekly check failed", g["id"], h["id"])
            entry.update(said="error", error=str(exc)[:300])
            ended = "failed"
        misses = 0 if entry["said"] == "confirmed" else h["misses"] + (entry["said"] == "refuted")
        faded = misses >= gc.WATCH_MISSES
        result = dict(h["result"] or {})
        result["watch"] = [*result.get("watch", []), _json(entry)][-WATCH_KEPT:]
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE runs SET status = %s, finished_at = now() WHERE id = %s", (ended, run_id)
            )
            await conn.execute(
                "UPDATE hypotheses SET watched_to = %s, misses = %s, result = %s,"
                " status = CASE WHEN %s THEN 'faded' ELSE status END,"
                " decided_at = CASE WHEN %s THEN now() ELSE decided_at END WHERE id = %s",
                (held[1], misses, Jsonb(result), faded, faded, h["id"]),
            )
        week = (
            f"{entry['period']}: difference {gc.diff_text(c, entry.get('diff'))}"
            + (f", p = {entry['p']:.3g}" if entry.get("p") is not None else "")
            + (f", query #{entry['query']}" if entry.get("query") else "")
            if entry["said"] != "error"
            else f"{entry['period']}: the check failed: {entry['error']}"
        )
        head = f'Goal #{g["id"]}, hypothesis #{h["id"]} "{h["statement"][:200]}"'
        if faded:
            text = f"{head}: no longer holds ({gc.WATCH_MISSES} weeks in a row). {week}."
        elif h["proposal"] == "applied":  # the owner follows a change made on it
            text = f"{head}, applied: this week {entry['said']}. {week}."
        elif entry["said"] == "error":
            text = f"{head}: {week}."
        else:
            return
        await self._say(g, text)
        if faded or h["proposal"] == "applied":
            await self._tell(text)

    async def _tell(self, text: str, **extra) -> None:
        if self.notify is None:
            return
        try:
            await self.notify(text, **extra)
        except Exception as exc:  # Needs you and the project chat show it anyway
            log.warning("goal news: Telegram failed: %s", type(exc).__name__)

    # ---- checks over query templates (goals_check.py) -------------------------

    async def _templates(self, project_id: int) -> dict[tuple[str, str], dict]:
        """The query templates of the sources this project may use, by (source, name)."""
        if self.sources is None:
            return {}
        allowed = {
            s["id"] for s in await self.sources.all() if s["enabled"] and usable(s, project_id)
        }
        async with self.db.connection() as conn:
            listed = await query_templates.listed(conn)
        return {(t["source"], t["name"]): t for t in listed if t["source_id"] in allowed}

    async def _last_columns(self, source: str, name: str) -> list[str]:
        """The result columns of the template's last run, if it ran."""
        async with self.db.connection() as conn:
            last = await (
                await conn.execute(
                    "SELECT columns FROM queries WHERE source = %s"
                    " AND arguments->>'template' = %s AND arguments->>'summed' IS NULL"
                    " ORDER BY id DESC LIMIT 1",
                    (source, name),
                )
            ).fetchone()
        return [
            c["name"] if isinstance(c, dict) else str(c) for c in (last or {}).get("columns") or []
        ]

    async def _templates_text(self, project_id: int) -> str:
        templates = await self._templates(project_id)
        if not templates:
            return ""
        lines = []
        for (source, name), t in sorted(templates.items())[: query_templates.SHOWN]:
            cols = await self._last_columns(source, name)
            mark = "checked" if t["checked_at"] else "not checked yet"
            lines.append(
                f"- {source}/{name} ({mark}): {t['description']} Values: "
                + query_templates.signature(t)
                + (
                    f". Result columns: {', '.join(cols)}"
                    if cols
                    else ". Result columns: not seen yet"
                )
            )
        return TEMPLATES.format(listed="\n".join(lines))

    async def _start_check(self, g: dict, h: dict) -> None:
        if self.sources is None:
            raise GoalError("checks over query templates are not set up")
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE hypotheses SET status = 'searching', verdict = NULL, result = NULL,"
                " decided_at = NULL WHERE id = %s"
                " AND (status = 'queued' OR (status = 'error' AND test_number IS NULL))",
                (h["id"],),
            )
            if cur.rowcount != 1:
                raise GoalError(f"hypothesis #{h['id']} is already being checked")
        job = asyncio.create_task(self._run_check(g, h))
        self._generators.add(job)
        job.add_done_callback(self._generators.discard)
        return None

    async def _run_check(self, g: dict, h: dict) -> None:
        try:
            await self._check_by_code(g, h)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a fault of the check: Check again, if never judged
            log.exception("goal %s, hypothesis %s: the check failed", g["id"], h["id"])
            text = str(exc) if isinstance(exc, gc.CheckError | ToolError) else repr(exc)
            async with self.db.connection() as conn:
                row = await (
                    await conn.execute("SELECT * FROM hypotheses WHERE id = %s", (h["id"],))
                ).fetchone()
            await self._decide(g, row or h, "error", f"the check failed: {text}")

    async def _check_by_code(self, g: dict, h: dict) -> None:
        c = h["spec"]
        templates = await self._templates(g["project_id"])
        template = templates.get((c["source"], c["template"]))
        if template is None:
            raise gc.CheckError(
                f"the template {c['source']}/{c['template']} is gone or not allowed"
            )
        async with self.db.connection() as conn:
            today = await clock.today(conn)
        run_id, step, queries = await self._new_run(g, h), [0], []

        async def per_day(a: date, b: date) -> dict:
            step[0] += 1
            rows, query_id = await self._run_template(run_id, step[0], template, c, a, b)
            queries.append(query_id)
            return gc.days(c, *rows)

        try:
            held, weeks = gc.weeks(today)
            by_week = [await per_day(a, b) for a, b in weeks]
            said, found = gc.search(c, by_week)
            found["period"] = fmt(weeks[0][0], weeks[-1][1])
            found["queries"] = list(queries)
            lines = [
                f"Search {found['period']}: " + gc.summary(c, found["whole"]),
                "Weeks: "
                + "; ".join(
                    f"{fmt(a, b)} {gc.diff_text(c, r['diff'])}"
                    for (a, b), r in zip(weeks, found["weeks"], strict=True)
                ),
            ]
            if "without_top" in found:
                lines.append(
                    "Without the week that adds the most: " + gc.summary(c, found["without_top"])
                )
            lines.append("Queries " + ", ".join(f"#{q}" for q in queries) + ".")
            if said != "supported":
                why = found.get("why") or "the search did not meet the prediction"
                await self._finish_check(
                    run_id,
                    h,
                    "refuted" if said == "not supported" else "untestable",
                    {"search": found},
                    f"{said} ({why}). " + "\n".join(lines),
                    g,
                )
                return
            async with self.db.connection() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT 1 FROM goals WHERE id = %s FOR UPDATE", (g["id"],))
                    counts = await (
                        await conn.execute(
                            "SELECT count(*) FILTER (WHERE test_number IS NOT NULL) AS k,"
                            " count(*) FILTER (WHERE status IN ('confirmed', 'faded')) AS found"
                            " FROM hypotheses WHERE goal_id = %s AND spec IS NOT NULL",
                            (g["id"],),
                        )
                    ).fetchone()
                    k = counts["k"] + 1
                    alpha = gc.level(k, counts["found"])
                    await conn.execute(
                        "UPDATE hypotheses SET status = 'judging', test_number = %s, alpha = %s,"
                        " result = %s WHERE id = %s",
                        (k, alpha, Jsonb(_json({"search": found})), h["id"]),
                    )
            queries.clear()
            judged: dict = {}
            for a, b in held:
                judged.update(await per_day(a, b))
            said, verdict_r = gc.judge(c, judged, alpha)
            period = (held[0][0], held[-1][1])
            verdict_r["period"] = fmt(*period)
            verdict_r["queries"] = list(queries)
            gain = gc.gain_per_day(c, verdict_r["week"], 7 * len(held))
            jl = [
                f"Judge {fmt(*period)} (test {k}, level {alpha:.3g}): "
                + gc.summary(c, verdict_r["week"])
                + (gc.gain_text(c, gain) if gain and gain > 0 else "")
                + f". Query #{verdict_r['queries'][0]}.",
            ]
            status = {"confirmed": "confirmed", "refuted": "refuted"}.get(said, "untestable")
            if status == "confirmed":  # a proposal to the owner, re-checked from next week
                async with self.db.connection() as conn:
                    await conn.execute(
                        "UPDATE hypotheses SET proposal = 'open', watched_to = %s, misses = 0"
                        " WHERE id = %s",
                        (period[1], h["id"]),
                    )
            await self._finish_check(
                run_id,
                h,
                status,
                {"search": found, "judge": verdict_r},
                f"{said}. " + "\n".join(jl + lines),
                g,
            )
            if status == "confirmed":
                await self._tell(
                    f"Goal #{g['id']} proposes: {h['statement'][:300]}\n" + "\n".join(jl),
                    reply_markup=proposal_buttons(h["id"]),
                )
        except BaseException:
            async with self.db.connection() as conn:
                await conn.execute(
                    "UPDATE runs SET status = 'failed', finished_at = now() WHERE id = %s",
                    (run_id,),
                )
            raise

    async def _new_run(self, g: dict, h: dict) -> int:
        """A "(no model)" run in the project's chat for one check of a hypothesis."""
        async with self.db.connection() as conn:
            project = await (
                await conn.execute(
                    "SELECT conversation_id FROM projects WHERE id = %s", (g["project_id"],)
                )
            ).fetchone()
            run = await (
                await conn.execute(
                    "INSERT INTO runs (conversation_id, status, model, state, project_id)"
                    " VALUES (%s, 'running', %s, %s, %s) RETURNING id",
                    (
                        project["conversation_id"],
                        NO_MODEL,
                        Jsonb({"messages": [], "goal_id": g["id"], "hypothesis_id": h["id"]}),
                        g["project_id"],
                    ),
                )
            ).fetchone()
            await conn.execute(
                "UPDATE hypotheses SET check_run_id = %s WHERE id = %s", (run["id"], h["id"])
            )
        return run["id"]

    async def _finish_check(self, run_id, h, status, result, note, g) -> None:
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE runs SET status = 'done', finished_at = now() WHERE id = %s", (run_id,)
            )
            await conn.execute(
                "UPDATE hypotheses SET result = %s WHERE id = %s", (Jsonb(_json(result)), h["id"])
            )
        await self._decide(g, h, status, note)

    async def _run_template(self, run_id, step, template, c, a: date, b: date):
        """One run of the template, traced and kept as a query: ((columns, rows), query id)."""
        values = gc.values_for(c, a, b)
        name = query_templates.tool_name(c["source"])
        # Summed in SQL only once the template's own columns are known (a run
        # without the sum, such as Try or a first check): then a missing column
        # reads as the check's fault, not as an error of the database.
        known = await self._last_columns(c["source"], c["template"])
        args = {"template": c["template"], "values": values}
        started, t0 = datetime.now(UTC), time.monotonic()
        output, error, node = None, None, None
        try:
            if known:
                gc.has_columns(c, known)
            source = await self.sources._source(name=c["source"])
            node = source["node"] if source else None
            raw = query_templates.render(template["kind"], template, values)
            while True:
                sql = raw
                if known and (wrapped := gc.summed(template["kind"], raw, c)) != raw:
                    sql, args["summed"] = wrapped, True
                got = await self.sources.run(c["source"], sql)
                if not evidence.is_sql_result(got):
                    raise gc.CheckError("the source gave no query result")
                output = await evidence.record(
                    self.db, run_id, step, node, name, dict(args), got, source=c["source"]
                )
                rows = got.get("rows") or []
                if got.get("row_count", len(rows)) <= len(rows):
                    break
                if not known:  # the first run of the template: now its columns are known
                    known = [
                        x["name"] if isinstance(x, dict) else str(x)
                        for x in got.get("columns") or []
                    ]
                    gc.has_columns(c, known)
                    if gc.summed(template["kind"], raw, c) != raw:
                        continue
                raise gc.CheckError(
                    f"{got['row_count']} rows for {fmt(a, b)}, but only {len(rows)} reach the core:"
                    " narrow the values (one region, fewer groups)"
                )
            return (got.get("columns") or [], rows), output["query_id"]
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            raise
        finally:
            await self.runner._span(
                run_id,
                step,
                "tool",
                name,
                {"arguments": args},
                output,
                started,
                t0,
                error=error,
                node=node,
            )

    # ---- storage ----------------------------------------------------------

    async def _open(self, goal_id: int, active: bool = False) -> dict:
        g = await self.get(goal_id)
        if g["status"] == "closed" or (active and g["status"] != "active"):
            raise GoalError(f"goal #{goal_id} is {g['status']}")
        return g

    async def _board(self, goal_id: int) -> str:
        async with self.db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT id, source, statement, status, verdict, spec FROM hypotheses"
                    " WHERE goal_id = %s AND status <> 'dropped' ORDER BY id DESC LIMIT %s",
                    (goal_id, BOARD_LINES),
                )
            ).fetchall()
        if not rows:
            return "(empty)"
        lines = []
        for r in reversed(rows):
            mark = " [owner's theory]" if r["source"] == "owner" else ""
            note = f" — {r['verdict'][:150]}" if r["verdict"] else ""
            check = f" (check: {gc.brief(r['spec'])})" if r["spec"] else ""
            lines.append(f"#{r['id']} [{r['status']}]{mark} {r['statement'][:200]}{check}{note}")
        if len(rows) == BOARD_LINES:
            lines.insert(0, "(earlier ones not shown; a check already made is refused)")
        return "\n".join(lines)

    async def _say(self, g: dict, text: str) -> None:
        """A short message to the goal's project chat."""
        async with self.db.connection() as conn:
            await conn.execute(
                "INSERT INTO messages (conversation_id, role, content, channel)"
                " SELECT conversation_id, 'assistant', %s, 'prophet' FROM projects WHERE id = %s",
                (text, g["project_id"]),
            )


# Findings that only ask for a second look: the step's numbers still have
# queries behind them (task #46: a verdict step that ran out of steps, a
# step that re-read another step's table).
_NOTES = ("ran out of steps", "its helper runs", "but it ran no query of its own")


def _against(found: list[str], a: date, b: date) -> tuple[list[str], list[str]]:
    """The code checks' findings on a judge's "confirmed": (serious, notes).

    A serious one (a made-up query, numbers with nothing behind them, work
    not done, held-out days no query looked at) stands against the verdict.
    A note is shown beside it for the owner. A step may name the search
    period to repeat its definitions; only a period on the held-out days
    must be covered. An owner's answer is not a fault of the judge.
    """
    serious, notes = [], []
    for f in found:
        if f.startswith("The owner answered"):
            continue
        if f.startswith("Step ") and " should cover " in f:
            named = audit.periods(f.split(", but", 1)[0], a.year)
            if not any(x <= b and y >= a for x, y in named):
                continue
        (notes if any(n in f for n in _NOTES) else serious).append(f)
    return serious, notes


def _cut(text: str | None) -> str:
    text = (text or "").strip() or "(none)"
    return text if len(text) <= TEXT_CUT else text[:TEXT_CUT] + " …[cut]"


def _json(value):
    """Numbers and text only, for a jsonb column (dates as text)."""
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json(v) for v in value]
    if isinstance(value, date):
        return value.isoformat()
    return value


# ---- proposals: a confirmed check, for the owner to act on -----------------------

PROPOSALS = ("applied", "declined")


def proposal_buttons(hypothesis_id: int) -> dict:
    return {
        "inline_keyboard": [
            [
                {"text": "Applied", "callback_data": f"gp:applied:{hypothesis_id}"},
                {"text": "Not needed", "callback_data": f"gp:declined:{hypothesis_id}"},
            ]
        ]
    }


async def decide_proposal(conn, hypothesis_id: int, decision: str) -> bool:
    """The owner applied a proposal, or does not need it (either may change later).
    A declined one is not re-checked each week; an applied one is, and told."""
    if decision not in PROPOSALS:
        raise GoalError("decision: applied or declined")
    cur = await conn.execute(
        "UPDATE hypotheses SET proposal = %s, proposal_at = now()"
        " WHERE id = %s AND proposal IS NOT NULL",
        (decision, hypothesis_id),
    )
    return cur.rowcount == 1


async def proposal_answer(db, data: str) -> str | None:
    """A Telegram button on a proposal ("gp:applied:12"): what to say back."""
    _, decision, hypothesis_id = (data.split(":") + ["", ""])[:3]
    try:
        hypothesis_id = int(hypothesis_id)
    except ValueError:
        return None
    async with db.connection() as conn:
        try:
            done = await decide_proposal(conn, hypothesis_id, decision)
        except GoalError:
            return None
    if not done:
        return f"Hypothesis #{hypothesis_id} is not a proposal."
    if decision == "applied":
        return f"Marked applied: hypothesis #{hypothesis_id} is re-checked each week."
    return f"Marked not needed: hypothesis #{hypothesis_id}."
