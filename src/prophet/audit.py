"""Checks in code over a task's steps, before the reviewer reads them.

The reviewer is a model and misses things a few lines of code catch every
time. After the checks, the task runner collects the steps, their saved
queries and the owner's answers, and this module lists what does not hold
up:

- a step cites a query this task did not run;
- a step's instructions name a period, but it ran no query over it (a step
  that combines two or more other steps is judged by the queries it cites);
- a period a step's instructions (or the goal) name is not covered by the
  dates of its queries: the windows of their date filters (a much wider
  window beside a narrow one is a cohort, not the days analysed) and the
  dates in their results;
- a step with numbers saved no query and cites none;
- a step ran out of steps and its result was written from partial work;
- a step's result says part of its work was not done ("the chunks were not
  run");
- a helper of a step ran out of steps, so what it gave back is partial;
- a step started before the owner answered a question asked in another
  step, so it did not get the answer;
- a query of a step has a known SQL trap: a day-of-week set written as if
  Sunday were day 1 (`toDayOfWeek` counts from Monday = 1), or AND and OR
  mixed in one filter without brackets (tasks #51 and #53).

Whether a number in a result is in the query it cites is not checked here:
tried on tasks #20–#26, codes, thresholds, parts of dates and numbers
written as "23,3 млн" made nearly every hit a false alarm.

The findings are text for the reviewer and the report, and they are shown
on the review step. They never change a result: the reviewer decides what
to strike, and the owner sees both.
"""

import json
import re
from datetime import date, timedelta

STORED_ROWS = 500  # evidence.STORED_ROWS: a result with more rows is incomplete here
MIN_GAP_DAYS = 3  # shorter gaps are often weekends or the end of a chunk
MAX_PERIOD_DAYS = 400

_DASH = r"\s*(?:–|—|-|\.\.|to|до|по)\s*"
_D = r"(\d{1,2})\.(\d{2})(?:\.(\d{4}))?"
_FULL_RANGE = re.compile(rf"(?<![\d.]){_D}{_DASH}{_D}(?![\d])")
_DAY_RANGE = re.compile(rf"(?<![\d.])(\d{{1,2}})\s*(?:–|—|-)\s*{_D}(?![\d])")
_ISO = r"(\d{4})-(\d{2})-(\d{2})"
_ISO_RANGE = re.compile(rf"{_ISO}(?:[ T][\d:]+)?\s*(?:–|—|\s-\s|\.\.|to|and|до|по)\s*{_ISO}")
_ISO_DATE = re.compile(rf"(?<!\d){_ISO}(?!\d)")
_SHORT_DATE = re.compile(rf"(?<![\d.]){_D}(?![\d])")
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_YEAR = re.compile(r"\b(20\d{2})\b")

# "query #12", "queries #3, #4 and #5", "queries #7–9", "запрос #7", "(q12)".
_CITES = re.compile(
    # "q" only with "#": Q1–Q4 are quartiles (task #37), "q#12" is a query.
    r"(?i)\b(?:quer(?:y|ies)|запрос\w*|q(?=\s*#))\s*((?:#?\d+(?:\s*(?:,|and|и|&|–|-)\s*)?)+)"
)
_ID = re.compile(r"(#?)(\d+)(?:\s*[–-]\s*#?(\d+))?")


# A result that says its own work was not done: the subject is the work, so
# "calls not completed" (a fact of the data) does not count.
_WORK = r"(?:step|query|queries|chunks?|parts?|analysis|computation|calculation|sql|work|test)"
_UNDONE = re.compile(
    rf"(?i)\b{_WORK}\s+(?:[\w.,()–-]+\s+){{0,3}}?(?:was|were|is|are|has|have|had)?\s*"
    r"(?:not|never)\s+(?:been\s+|yet\s+)?"
    r"(?:run|executed|completed|computed|finished|done|performed|reached)\b"
    r"|\bnot (?:yet )?executed\b"
    r"|\b(?:could|did) not (?:run|execute|finish|complete|compute)\b"
    r"|\bran out of (?:steps|time)\b"
    r"|\bне\s+(?:выполн|запуск|посчит|успел|удалось\s+(?:выполн|посчит|запуст))\w*"
)


def undone(text: str) -> str | None:
    """The sentence where a result says part of its work was not done."""
    m = _UNDONE.search(text or "")
    if not m:
        return None
    start = max(text.rfind(c, 0, m.start()) for c in ".!?\n") + 1
    end = min([i for i in (text.find(c, m.end()) for c in ".!?\n") if i >= 0] or [len(text)])
    sentence = " ".join(text[start:end].split())
    return sentence if len(sentence) <= 200 else sentence[:200] + "…"


def _day(d: str, m: str, y: str | None, year: int) -> date | None:
    try:
        return date(int(y) if y else year, int(m), int(d))
    except ValueError:
        return None


def periods(text: str, year: int) -> list[tuple[date, date]]:
    """The date ranges a text names: 30.09–11.10, 12–23.10.2026, 2026-10-12 to 2026-10-23."""
    found, rest = [], text
    for m in _ISO_RANGE.finditer(rest):
        a = _day(m[3], m[2], m[1], year)
        b = _day(m[6], m[5], m[4], year)
        found.append((a, b))
    rest = _ISO_RANGE.sub(" ", rest)
    for m in _FULL_RANGE.finditer(rest):
        y2 = m[6] or m[3]
        a = _day(m[1], m[2], m[3] or y2, year)
        b = _day(m[4], m[5], y2, year)
        found.append((a, b))
    rest = _FULL_RANGE.sub(" ", rest)
    for m in _DAY_RANGE.finditer(rest):
        a = _day(m[1], m[3], m[4], year)
        b = _day(m[2], m[3], m[4], year)
        found.append((a, b))
    out = []
    for a, b in found:
        if a and b and a <= b and (b - a).days <= MAX_PERIOD_DAYS and (a, b) not in out:
            out.append((a, b))
    return out


def disjoint(spans: list[tuple[date, date]]) -> list[tuple[date, date]]:
    """The most periods that do not overlap: the parts a period is split into.

    "Find in 30.09–11.10, confirm in 12–23.10, over 30.09–23.10" gives two.
    """
    out: list[tuple[date, date]] = []
    for a, b in sorted(spans, key=lambda s: (s[1], s[0])):
        if not out or a > out[-1][1]:
            out.append((a, b))
    return out


def year_of(*texts: str, default: int) -> int:
    for text in texts:
        m = _YEAR.search(text or "")
        if m:
            return int(m[1])
    return default


def _dates_in(value) -> list[date]:
    out = []
    for m in _ISO_DATE.finditer(str(value)):
        try:
            out.append(date(int(m[1]), int(m[2]), int(m[3])))
        except ValueError:
            pass
    return out


_IN_LIST = re.compile(r"(?i)\bIN\s*\(([^()]*)\)")
# The column a date literal is compared with: "d >= '", "toDate(start) < toDate('".
_COLUMN = re.compile(r"(?i)([A-Za-z_][\w.]*)\)?\s*(?:>=|<=|>|<|=|between)\s*(?:\w+\(\s*)?'?$")


def _literals(sql: str) -> list[tuple[date, str | None]]:
    """The date literals outside IN lists, each with the column it is compared
    with when that can be read off ("BETWEEN a AND b": b has none of its own)."""
    rest = _IN_LIST.sub(lambda m: " " * len(m[0]), sql)
    out = []
    for m in _ISO_DATE.finditer(rest):
        try:
            day = date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            continue
        col = _COLUMN.search(rest[max(0, m.start() - 80) : m.start()])
        out.append((day, col[1].lower() if col else None))
    return out


def _windows(sql: str) -> list[tuple[date, date]]:
    """The date windows of a query's filters.

    Literals in an IN list are days of their own. The others pair up in the
    order they appear (BETWEEN a AND b, >= a AND < b). The widest window is
    left out when it is more than twice as wide as the next one and filters
    another column: that is a cohort or a pool (customers first_seen in
    30.09–12.10), not the days analysed. A week and a day of the same column
    both count (goal #1: 19–23.10 against 26.10). When a column cannot be
    read, width alone decides.
    """
    spans = [(d, d) for m in _IN_LIST.finditer(sql) for d in _dates_in(m[1])]
    found = _literals(sql)
    literals = [d for d, _ in found]
    pairs = [
        (a[0], b[0], a[1] or b[1])
        for a, b in zip(found[::2], found[1::2], strict=False)
        if a[0] <= b[0]
    ]
    if len(pairs) >= 2:
        widths = sorted(((b - a).days, i) for i, (a, b, _) in enumerate(pairs))
        widest = widths[-1][1]
        if widths[-1][0] > 2 * max(widths[-2][0], 1):
            col = pairs[widest][2]
            others = [c for i, (_, _, c) in enumerate(pairs) if i != widest]
            if col is None or None in others or col not in others:
                pairs.pop(widest)
    if pairs:
        spans += [(a, b) for a, b, _ in pairs]
    elif len(literals) >= 2:
        spans.append((min(literals), max(literals)))
    return spans


def query_spans(query: dict) -> list[tuple[date, date]]:
    """The days a saved query looked at: its date filters and the dates in its result.

    Dates in the result give the days themselves when it goes day by day (a
    missing day is a day it did not see), and a range otherwise (by week).
    """
    spans = _windows(query["sql"])
    days = set()
    for row in (query.get("rows") or [])[:STORED_ROWS]:
        for cell in row if isinstance(row, list) else []:
            if isinstance(cell, str) and len(cell) <= 40:
                days.update(_dates_in(cell))
    ordered = sorted(days)
    gaps = sorted((b - a).days for a, b in zip(ordered, ordered[1:], strict=False))
    if gaps and gaps[len(gaps) // 2] <= 1:
        spans += [(d, d) for d in ordered]
    elif ordered:
        spans.append((ordered[0], ordered[-1]))
    return spans


def uncovered(period: tuple[date, date], spans: list[tuple[date, date]]) -> list[tuple[date, date]]:
    """The stretches of MIN_GAP_DAYS or more days of a period that no span covers."""
    a, b = period
    gaps, start = [], None
    day = a
    while day <= b + timedelta(days=1):
        covered = day <= b and any(s <= day <= e for s, e in spans)
        if day <= b and not covered:
            start = start or day
        elif start:
            end = day - timedelta(days=1)
            if (end - start).days + 1 >= MIN_GAP_DAYS:
                gaps.append((start, end))
            start = None
        day += timedelta(days=1)
    return gaps


def _overlaps(period: tuple[date, date], other: tuple[date, date] | None) -> bool:
    return other is not None and period[0] <= other[1] and other[0] <= period[1]


def _fmt(d: date) -> str:
    return d.strftime("%d.%m")


def _range(a: date, b: date) -> str:
    return _fmt(a) if a == b else f"{_fmt(a)}–{_fmt(b)}"


def cited(text: str) -> list[int]:
    """The query numbers a text cites. When a list marks them with "#", a bare
    number in it is something else ("query #1088, 8 chunks")."""
    out = []
    for m in _CITES.finditer(text or ""):
        ids = _ID.findall(m[1])
        marked = any(hash_ for hash_, _, _ in ids)
        for hash_, first, last in ids:
            if marked and not hash_:
                continue
            a, b = int(first), int(last or first)
            for n in range(a, b + 1) if 0 <= b - a <= 50 else (a,):
                if n not in out:
                    out.append(n)
    return out


def _masked(sentence: str) -> str:
    """The sentence without dates, times, periods and query numbers."""
    for pattern in (_ISO_RANGE, _FULL_RANGE, _DAY_RANGE, _ISO_DATE, _SHORT_DATE, _TIME, _CITES):
        sentence = pattern.sub(" ", sentence)
    return re.sub(r"#\d+", " ", sentence)


def findings(
    goal: str,
    steps: list[dict],
    queries: dict[int, dict],
    answers: list[dict],
    year: int,
    excluded: tuple[date, date] | None = None,
) -> list[str]:
    """What does not hold up, one line each, for the reviewer.

    `steps`: position, title, instructions, result, query_ids (its own and its
    helpers'), started_at, rewritten (its result came from a run without
    tools), helpers_cut (ids of its helper runs that ran out of steps).
    `queries`: every saved query of this task by id (sql, rows, row_count).
    `answers`: the owner's answers in this task: question, answer, position
    of the step that asked, answered_at.
    `excluded`: a period the task must not look at (a goal's other period):
    a period that overlaps it is not one to cover ("never query 13–16.10").
    """
    out: list[str] = []
    owner = {i: s["position"] for s in steps for i in s["query_ids"]}
    for s in steps:
        n, result = s["position"], s["result"] or ""
        for i in s["query_ids"]:
            for trap in sql_traps(queries[i].get("sql") or ""):
                out.append(f"Step {n}, query #{i}: {trap}")
        ids = cited(result)
        # "step 1 = #1340": a bare number with "#" that is a query of this task
        # counts as cited (task #28); one that is not is left alone ("task #22").
        known = [i for i in ids if i in queries]
        known += [
            i for i in map(int, re.findall(r"#(\d+)", result)) if i in queries and i not in known
        ]
        foreign = [i for i in ids if i not in queries]
        if foreign:
            listed = ", ".join(f"#{i}" for i in foreign)
            out.append(
                f"Step {n} cites {listed}: not a query of this task (made up, or another "
                "task's). Open it or strike it."
            )
        if not s["query_ids"] and not known:
            if re.search(r"\d", _masked(result)):
                out.append(
                    f"Step {n} saved no query and cites none: its numbers have nothing behind them."
                )
        said = undone(result)
        if said:
            out.append(
                f'Step {n} says part of its work was not done: "{said}". Its conclusion '
                "covers only what was run; it is not a result for the rest."
            )
        cut = s.get("helpers_cut") or []
        if cut:
            listed = ", ".join(f"#{r}" for r in cut)
            out.append(
                f"Step {n}: its helper runs {listed} ran out of steps, so what they gave back "
                "is partial. Check that the step does not treat it as complete."
            )
        if s["rewritten"]:
            out.append(
                f"Step {n} ran out of steps: its result was written afterwards from partial "
                "work. Check that its conclusion does not go beyond its queries."
            )
        spans = [sp for i in s["query_ids"] for sp in query_spans(queries[i])]
        named = [p for p in periods(s["instructions"] or "", year) if not _overlaps(p, excluded)]
        others = {owner[i] for i in known if owner.get(i) not in (None, n)}
        if named and not s["query_ids"] and len(others) >= 2:
            # A step that combines the results of two or more other steps: the
            # period is covered by the queries it cites (task #28's last step).
            spans = [sp for i in known for sp in query_spans(queries[i])]
        if named and not spans:  # one line for the step, not one per chunk it names
            listed = ", ".join(_range(*p) for p in named)
            if not s["query_ids"]:
                out.append(
                    f"Step {n} should cover {listed}, but it ran no query of its own: "
                    "what it says about that period rests on other steps' numbers or on none."
                )
            else:
                out.append(
                    f"Step {n} should cover {listed}, but none of its queries shows "
                    "which days it looked at (no date filter, no dates in the result)."
                )
            continue
        for period in named:
            gaps = uncovered(period, spans)
            if gaps:
                out.append(
                    f"Step {n} should cover {_range(*period)}, but none of its queries looks at "
                    + ", ".join(_range(*g) for g in gaps)
                    + ". A result for the whole period is not proven."
                )
    every = [sp for q in queries.values() for sp in query_spans(q)]
    for period in periods(goal, year):
        if _overlaps(period, excluded):
            continue
        gaps = uncovered(period, every)
        if gaps and every:
            out.append(
                f"The goal names {_range(*period)}, but no query of the task looks at "
                + ", ".join(_range(*g) for g in gaps)
                + "."
            )
    for a in answers:
        missed = [
            s["position"]
            for s in steps
            if s["position"] != a["position"]
            and s["started_at"] is not None
            and s["started_at"] < a["answered_at"]
        ]
        if missed:
            listed = ", ".join(str(p) for p in missed)
            out.append(
                f'The owner answered "{a["question"][:200]}" with "{a["answer"][:300]}" after '
                f"steps {listed} had started: they did not get this answer. Check that their "
                "definitions and conclusions agree with it."
            )
    return out


# A number as people and tools write it: "4 868 472", "2,022,178", "33.95",
# "33,95", "0.3395". Thousands come in groups of exactly three digits.
_NUMBER = re.compile(r"(?<![\w#.,])(\d{1,3}(?:[   ,]\d{3})+|\d+)(?:[.,](\d+))?(?![\w])")
_FULL_DATE = re.compile(r"(?<![\d.])\d{1,2}\.\d{2}\.\d{2,4}(?!\d)")
# How a number may be shown again: as is, as a percent of a share or the
# share of a percent, or in thousands, millions or billions.
_SCALES = (1, 100, 0.01, 1e-3, 1e-6, 1e-9)


def _numbers(text: str, dates: bool = True) -> list[tuple[str, float, int]]:
    """(as written, value, decimals) of each number in the text."""
    if dates:
        for pattern in (_ISO_RANGE, _ISO_DATE, _FULL_DATE, _TIME, _CITES):
            text = pattern.sub(" ", text)
        text = re.sub(r"#\d+", " ", text)
    out = []
    for m in _NUMBER.finditer(text):
        whole, frac = re.sub(r"\D", "", m[1]), m[2] or ""
        out.append((m[0], float(f"{whole}.{frac or 0}"), len(frac)))
    return out


def unbacked(report: str, sources: list[str]) -> list[str]:
    """Numbers in the report that no source has, even rounded or rescaled.

    Only numbers a reader would take as results are checked: whole numbers of
    1000 and more and any number with decimals. "26.10" may be a day: it is
    left alone. `sources` are the steps' results, the review and the outputs
    of the task's tools (queries and computations).
    """
    known = {v for s in sources for _, v, _ in _numbers(s, dates=False)}
    out: list[str] = []
    for written, v, d in _numbers(report):
        if d == 0 and v < 1000:
            continue
        a, _, b = written.partition(".")
        a = re.sub(r"\D", "", a)  # "27 489.26": the whole part has group spaces
        if d == 2 and b and 1 <= int(a or 0) <= 31 and 1 <= int(b) <= 12:
            continue  # "26.10": a day, not a number
        step = 10.0**-d
        if any(abs(k * s - v) <= step / 2 + 1e-9 for k in known for s in _SCALES):
            continue
        if written not in out:
            out.append(written)
    return out


_A_YEAR = re.compile(r"(?<![\d.,])(?:19|20)\d\d(?![\d,]|[.,]\d)")


def chat_unbacked(answer: str, messages: list[dict]) -> list[str]:
    """Result numbers in a chat answer that no tool output and no message of the
    owner (or the system prompt) has.

    Only after the run called a tool: an answer from what the model knows is
    not checked. Years are left alone. The model's own earlier answers and
    tool arguments are not sources: run #2807 repeated "3335" from its last
    wrong answer, and wrote its wrong counts into start_task's goal.
    """
    if not any(m.get("role") == "tool" for m in messages):
        return []
    sources = [
        c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        for m in messages
        if m.get("role") in ("tool", "user", "system") and (c := m.get("content"))
    ]
    return unbacked(_A_YEAR.sub(" ", answer or ""), sources)


def unbacked_alone(answer: str, messages: list[dict]) -> list[str]:
    """Result numbers in a chat answer that neither the owner's messages nor the
    system prompt have, for an answer that called no tool: its numbers have no
    other source. Years are left alone; earlier tool outputs of the chat count."""
    sources = [
        c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        for m in messages
        if m.get("role") in ("tool", "user", "system") and (c := m.get("content"))
    ]
    return unbacked(_A_YEAR.sub(" ", answer or ""), sources)


# ---- SQL traps --------------------------------------------------------------

_SQL_NOISE = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^'\\]|\\.)*'", re.S)
_WEEKDAY = re.compile(r"(?i)\btoDayOfWeek\s*\(")
_DAY_SET = re.compile(r"(?i)\s*(?:NOT\s+)?IN\s*\(\s*([\d\s,]+)\)")
_DAY_RANGE_SQL = re.compile(r"(?i)\s*(?:NOT\s+)?BETWEEN\s+(\d)\s+AND\s+(\d)")
_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_CLAUSE = {"WHERE", "PREWHERE", "HAVING"}
_CLAUSE_END = {"GROUP", "ORDER", "LIMIT", "SETTINGS", "UNION", "WINDOW", "QUALIFY", "FORMAT"}
_SEPARATORS = {"CASE", "WHEN", "THEN", "ELSE", "END", "SELECT"}


def _close(sql: str, start: int) -> int:
    """The index just after the bracket that closes the one before `start`."""
    depth = 1
    for i in range(start, len(sql)):
        if sql[i] == "(":
            depth += 1
        elif sql[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(sql)


def _weekday_traps(sql: str) -> list[str]:
    out = []
    for m in _WEEKDAY.finditer(sql):
        end = _close(sql, m.end())
        inner, level, args = sql[m.end() : end - 1], 0, 1
        for ch in inner:
            level += (ch == "(") - (ch == ")")
            args += ch == "," and level == 0
        if args > 1:
            continue  # toDayOfWeek(t, mode): the mode decides the numbering
        rest = sql[end:]
        days: set[int] = set()
        if s := _DAY_SET.match(rest):
            days = {int(x) for x in re.findall(r"\d+", s[1])}
        elif r := _DAY_RANGE_SQL.match(rest):
            days = set(range(int(r[1]), int(r[2]) + 1))
        if days in ({1, 7}, {2, 3, 4, 5, 6}):
            listed = ", ".join(map(str, sorted(days)))
            out.append(
                f"toDayOfWeek(...) with days {listed}: in ClickHouse 1 is Monday and 7 is "
                "Sunday, so this set is not the weekend or the working week it looks like "
                "(Saturday and Sunday are 6 and 7)."
            )
    return out


def _mixed_logic(sql: str) -> list[str]:
    """Filters where AND and OR meet at one bracket level (AND binds first)."""
    out: list[str] = []
    frames: list[dict] = []  # one per open bracket inside a filter clause
    in_clause = False
    clause_depth = 0
    depth = 0
    i = 0

    def done(frame: dict) -> None:
        if frame["and"] and frame["or"]:
            text = " ".join(sql[frame["start"] : i].split())
            out.append(
                f'AND and OR without brackets in "{text[:120]}": AND binds before OR, so the '
                "OR may cover more of the filter than meant."
            )
        frame.update({"and": False, "or": False, "between": False, "start": i})

    while i < len(sql):
        ch = sql[i]
        if ch == "(":
            depth += 1
            if in_clause:
                frames.append({"and": False, "or": False, "between": False, "start": i + 1})
            i += 1
            continue
        if ch == ")":
            if in_clause and depth > clause_depth and frames:
                done(frames.pop())
            depth -= 1
            if in_clause and depth < clause_depth:
                for frame in frames:
                    done(frame)
                frames, in_clause = [], False
            i += 1
            continue
        m = _WORD.match(sql, i)
        if not m:
            i += 1
            continue
        word = m[0].upper()
        if word in _CLAUSE:
            if in_clause and frames:
                done(frames[0])
            in_clause, clause_depth = True, depth
            frames = [{"and": False, "or": False, "between": False, "start": m.end()}]
        elif in_clause and depth == clause_depth and word in _CLAUSE_END:
            done(frames[0])
            frames, in_clause = [], False
        elif in_clause and frames:
            frame = frames[-1]
            if word == "BETWEEN":
                frame["between"] = True
            elif word == "AND":
                if frame["between"]:
                    frame["between"] = False
                else:
                    frame["and"] = True
            elif word == "OR":
                frame["or"] = True
            elif word in _SEPARATORS:
                done(frame)
        i = m.end()
    if in_clause:
        for frame in frames:
            done(frame)
    return out


def sql_traps(sql: str) -> list[str]:
    """Known mistakes in one query, as lines for the reviewer and the step judge."""
    bare = _SQL_NOISE.sub(lambda m: "''" if m[0].startswith("'") else " ", sql)
    return _weekday_traps(bare) + _mixed_logic(bare)
