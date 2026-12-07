"""Tasks: a goal that needs a plan, several checks, combining, a review and a report.

The order of the work is fixed here, in code; the model only fills it in:

1. plan:   one run proposes hypotheses to check, as JSON (validated here);
2. check:  each hypothesis is its own run with a fresh context, given the
           goal, its own instructions and short results of earlier steps;
           when its context fills up or its steps run out, it writes a
           legacy and a new generation goes on (agent.py, "Legacy");
   judge:  a run without tools compares the check's result with its own
           instructions and saved queries; a step it fails is done again
           with the judge's findings, up to the owner's limit;
3. combine: a run joins all results into one answer to the goal, keeping
           every finding that has queries behind it;
4. review: a run re-reads the results like a picky analyst, re-checks
           doubtful numbers with queries and marks each finding confirmed,
           disputed or not backed; it strikes only the not backed ones;
5. report: a run without tools writes the report for the owner, with
           disputed findings in a section of their own (code adds any it
           leaves out).

Every step is an ordinary run, so it has a full trace, its SQL is kept as
evidence, and the owner can stop, resume or cancel it. Cancelling a task
cancels all its unfinished runs, helpers too.

A task cut off by a restart of the core is "interrupted": its finished
steps, its paused runs and their saved history stay. Resuming it drives the
same fixed order again; each step's run carries a key (kind, position,
attempt), so a step that ran before is not started again: a finished run
gives its answer, a paused one goes on from its last saved model step.
Helpers cut off by the restart are cancelled; their check asks again.
A goal's task still fails on a restart: the goal moves on by itself.
"""

import asyncio
import json
import logging
import re
from datetime import UTC, datetime

from psycopg.types.json import Jsonb

from prophet import audit, context, develop, general, limits, projects, skills, swarm
from prophet.agent import MAIN_CONVERSATION, AgentRunner
from prophet.folders import READ_TOOLS
from prophet.folders import within as folders_within
from prophet.tools import Tool, ToolError

log = logging.getLogger("prophet.tasks")

# How many checks, steps, generations and helpers a task gets are limits the
# owner sets in Omniscient (`prophet/limits.py`), read when the task starts.
# A check whose context fills up or whose steps run out passes a legacy to a
# fresh generation, up to its generations, before it is finished without tools.
POLL = 1.0
FINAL = {"done", "failed", "cancelled"}
STEP_CANCELLED = (
    "a step's run was cancelled on its own, so the task stopped; cancel the task itself "
    "to stop all of it"
)
NO_TASKS = ("start_task",)  # a task's own runs do not start tasks
DELEGATE = "delegate"
CHAIN_MIN = 4  # a plan this long must not be one chain
CHUNKS_MAX = 3  # separate periods in one step: chunks that should be steps
MAX_LAYERS = 4  # foundation (up to 2), main steps, synthesis
CHECKS_PER_SLOT = 2  # checks at once per model slot: the others wait on SQL
# A helper does one narrow job: it neither asks the owner nor proposes notes.
HELPER_EXCLUDE = (*NO_TASKS, "ask_owner", "propose_note")
GOAL_MAX = 4000  # an Analysis goal; a General one may carry long material
FILES_MAX = 300  # files or folders named as one General task's material
LONG_FILE = 2000  # lines: a file given whole past this gets one question about its lines
LONG_SHOWN = 10  # long files named in that question
FILE_LINES = re.compile(r"(.+):(\d+)-(\d*)")  # "node:/path:120-480": only those lines
# A path the goal names, with its node or not: "prophet:/root/chats", "/root/chats".
GOAL_PATH = re.compile(
    r"(?:(?<![\w/])([A-Za-z0-9][\w.-]*):)?(?<![\w/])((?:~|/)[^\s`'\"<>()\[\],;]+)"
)
# The reviewer reads saved results and recomputes; new SQL is the checks' job.
REVIEW_TOOLS = ("get_query", "compute", "analyze", "read_skill")
INTERRUPTED = "interrupted by a restart of the core"

PLAN = """\
The owner's goal:
{goal}

Make a plan to check: up to {max_checks} hypotheses worth checking to \
answer the goal. A simple question (count, list or describe something, \
with no "why" to find) needs one step and no hypotheses: do not invent \
checks it did not ask for. First, if needed, look at the data so the \
hypotheses rest on real columns: search_past for earlier tasks on the same \
question (reuse their definitions), describe_source for a table's columns and \
values, and at most three short queries (a few rows, a count). Do not compute \
the answer or its main numbers here: that is the steps' work, and the plan has \
only {plan_steps} steps for this look. Each hypothesis is a separate \
step, done by a separate worker who sees only the goal, its own step and the \
results of earlier steps. So write everything needed in the step: which \
columns, which period, what to count and what to compare it with.

If the goal compares objects over time (numbers, customers, devices), make \
the first step a check of the population: how many objects there are in \
each part of the period and how much the parts overlap (the same objects or \
new ones); a goal that only maps the data (tables, processes, volumes) needs \
no such step. If the objects change during the period, a fixed-date baseline is \
wrong: compute each object's usual level over its own days. Measure how long \
an object lives as object-days divided by objects, and check it against the \
number of objects active per day; never infer it from the overlap of two \
parts. If the goal asks why something fails, include a step that finds where \
it fails: which share is stopped on our side and which by the other party, \
decided by a column that shows it, not by the name of a code; then split the \
failures on the object's bad days by the dimensions that could explain them \
(for example destination or price). Make that a step of its own, always, \
even when the goal asks only for a sign (a sign that is really a change of \
destination mix is not a sign of the object): compare the \
object on its bad day with other objects on the same day AND the same value \
of that dimension; a comparison by day alone cannot tell an effect of the \
object from an effect of the day or the mix. If the failures split into \
several mechanisms (for example a limit on our side and rejections by the \
other party), do this comparison for each mechanism, not only for one. Keep \
each step narrow enough \
for about ten queries; split a broad question (such as "early signs") into \
separate steps. When a query is too heavy for the whole period and must run \
in parts by days, make each part its own main step (the same instructions, \
its own days), so the parts run side by side, and add one step after them \
that combines their results: a step whose instructions list three or more \
separate periods is refused, because one worker runs them one by one and \
runs out of steps. At most {max_checks} steps in all.

If the goal states a criterion, a prediction or a threshold, test it exactly \
as written: the same groups, the same scale, the same threshold, in one \
step that names it. Add no rule of your own that decides the outcome (a \
majority of hours, a count of cells, a different split); an extra cut can \
be a step, but its result is a caveat, not the answer. A share over a group \
is one ratio of sums (the events summed over the group divided by the total \
summed over the group), never the mean of the cells' shares; write this \
into every step that counts a share, so all steps count it the same way.

Define the event once, in an early step, and write the exact definition into \
every later step's instructions (thresholds, minimum volume, days), so all \
steps count the same set of objects; a later step must not invent its own. \
Test an early sign with one simple comparison on one scale: the share of \
event days that had the sign on the day before, against the share of normal \
days that had it. If the goal asks to catch an event early or within the \
same day, add a step that measures the sign inside the day: the first hours \
(or the first attempts) of event days against the same hours of normal days, \
and from which hour the sign tells them apart, with the share caught and the \
share of false alarms at that hour. Define the normal days once (which \
object-days count as normal) and measure the false alarms of every candidate \
sign and threshold on that same set, so the signs can be compared.

Think about traps: compare with a control group; define an event relative to \
the object's own usual level, not only by a global threshold; do not define an \
event by the same days you then compare (regression to the mean); do not mix \
denominators; do not draw conclusions from small samples; check whether \
different columns encode the same thing (a code and its text reason) before \
counting them as different signs. Compute the object's usual level only from \
days before the event, or it leaks the future. Count the share of events caught \
and the share of false alarms on one scale (both by days or both by objects). \
Claim nothing about a period with no data. Check that the event definition \
separates it from noise: if a large share of objects falls under it, or it is \
mostly single days, make it stricter; if it catches only a handful of objects \
(well under 1%), it is broken too: say so and propose another one, do not \
build conclusions on those few.

Shape the plan in layers, so steps run at the same time: \
(1) a foundation of one or two steps that look at the data, fix the \
definitions and compute the base numbers the other steps share; \
(2) the main steps: every hypothesis, split or comparison that needs only the \
foundation, side by side; (3) at most one or two steps that join parts or \
cross-check the main steps' results. After the steps the task itself \
combines all their results into the answer to the goal, so do not add a step \
that only sums up. A later step reuses the foundation's \
numbers by its query numbers (get_query) instead of computing them again, so \
put what the main steps share into the foundation. Give every step "after": \
the numbers of the earlier steps whose results it needs (its worker sees only \
those results); use [] for a step that needs none, such as the first one. List \
a step only when its numbers are used: a main step lists the foundation, not \
the other main steps. A step without "after" waits for all earlier steps. A \
plan where every step waits for the one before it is asked again.
{skills}
Answer with JSON only, no explanations, for example:
{{"checks": [{{"title": "short: the base numbers", "instructions": "what to compute and how", \
"after": []}}, {{"title": "...", "instructions": "...", "after": [1]}}, \
{{"title": "...", "instructions": "...", "after": [1]}}, \
{{"title": "...", "instructions": "...", "after": [1]}}, \
{{"title": "cross-check", "instructions": "...", "after": [2, 3, 4]}}]}}
"""

PLAN_SKILLS = """
Skills give a step the method of a field; a skill includes the ones above it. \
Give each step "skills": a list with the name of the most specific skill \
below that fits the step. A step that needs two fields at once (for example \
calls and sales) gets one skill of each, at most {most}; leave it out when \
none fits{default}.
{lines}
"""

HELPER = """\
The task's goal:
{goal}

A worker on the step "{step}" handed you one narrow job:
{job}

Do only this job, economically: a few well-thought queries; independent \
queries go in one reply as several calls and run at the same time. At the \
end write the result, starting with the word "Result": the key numbers \
with query numbers and what they show. If the data is not enough, say so.
"""

CHECK = """\
The task's goal:
{goal}

Your step {n} of {total}: {title}
What to do: {instructions}

Results of earlier steps:
{earlier}

Do only this step, economically: a few well-thought queries are better than \
many small ones. Each call runs one query; put independent queries in the \
same reply as several calls: they run at the same time. Open numbers from \
earlier steps with get_query by the query number; do not look for them in \
system tables. At the end write the step's result, starting with the word \
"Result": what was computed, the key numbers with query numbers, the \
conclusion (confirmed / not confirmed / unclear) and why. If the data is not enough, say so.

Judge by the criterion the goal or your step states, exactly as written; a \
rule you add (a majority of hours, another split) is a caveat, never the \
conclusion. A share over a group is the ratio of sums over the group, not \
the mean of per-cell shares. Say whether the main effect holds without its \
strongest case: the one day, object or group that adds the most to it. A \
p-value, a correlation or a confidence interval comes from the analyze tool \
over a saved query (one row per day or object), never from an estimate.

A query error (an unknown column or alias, a syntax or type error, a limit) \
is a mistake in your query, not a lack of access: read the message, fix the \
query and run it again, simpler if needed. Never write that data is blocked \
or unavailable because a query failed; say only what a correct query showed.

The explanation must agree with your own numbers: if the numbers contradict \
it, the explanation is wrong. Do not infer what a code or a column means from \
its name: check it with a query (for example, how many such rows went on to \
the next stage) or take it from the notes, and cite that query. If your \
definition catches no objects or only a handful, that is not a finding: \
loosen it step by step (for example 0.6, 0.5, 0.4 of the usual level), show \
how the count changes with a query for each, and build on a level that \
catches a real share; never conclude "there is no such event" from a \
threshold that caught nothing. A claim that rules out a method \
("a baseline is impossible", "objects live only a few days") needs a query \
and a cross-check with a second count; do not narrow the step on it \
otherwise. So does a claim that a period is incomplete or its data is cut \
off: compare its first and last hour (or its volume) with the same edges of \
other periods; a day that starts and ends like the others is complete, its \
quiet hours are the working pattern. Before you ask the owner, read your \
step's instructions and the earlier \
results: a term or threshold the plan already defined is not a question; use \
that definition. If the conclusion depends on how the owner's \
process works or what the owner's term means, and the data and notes are not \
enough, ask the owner (ask_owner) instead of guessing, for example when the data \
changed in a way the owner may know about. The owner's answer overrides your \
own choices: redo the counts it changes (definition, threshold, metric, \
comparison) before you conclude, and say in the result how you applied it; \
when the answer defines a term or a threshold, propose saving it to the \
notes so later tasks use it. Propose saving to the notes \
(propose_note) a surprising fact about the data that you checked with a \
query, or a fact the owner confirmed.

If a part of the step is a separate, narrow question, hand it to a helper \
with delegate (at most {max_delegations} per step). Independent jobs go \
together: several delegate calls in one answer run at the same time. \
Typical jobs: compare the \
objects on their bad days with other objects on the same day and the same \
destination; or test one threshold or one candidate sign over all objects. \
The helper starts with a fresh context, \
sees the goal and your job text only, and returns its result and "queries", \
the numbers of the queries it saved: open and cite only those numbers, never \
a number you guess. Write the job completely: columns, period, definitions, \
what to compare.
"""

JUDGE = """\
You check ONE step of a data analysis task. You do not redo the analysis: \
you compare the step's written result with its own instructions and its own \
saved queries (their SQL and first rows).

The task's goal:
{goal}

The step's instructions:
{instructions}

The step's result:
{result}

The step's saved queries (its own first, then the ones it cites from other \
steps):
{queries}

Checks done in code on these queries:
{traps}

Answer each question separately with "yes", "no" or "cannot check", and \
for every "no" quote the exact words of the result or the SQL that fail:
Q1. Does the step cover exactly the period, hours, days and groups its \
instructions name? Check the SQL filters: date ranges, hours, day-of-week \
functions (in ClickHouse toDayOfWeek gives 1 = Monday, 7 = Sunday), time zones, \
AND/OR without brackets.
Q2. Is every key number in the result present in, or directly computable \
from, the rows of a query it cites? When a query has more rows than are \
shown, a number from the rows not shown is "cannot check", not "no".
Q3. Does every query number the result cites exist in the list above?
Q4. Does the step use one definition of each metric, the one its \
instructions and the rules ask for?
Q5. If the result says data or a source was unavailable, is that backed by \
an error, or did the step simply not query it?
Q6. Do the conclusions stay within what the queries show?

Then the verdict: "redo" if any "no" changes a number or a conclusion, \
otherwise "pass". Reply with JSON only:
{{"answers": {{"Q1": "yes", "Q2": "no", ...}}, "problems": ["..."], "verdict": "pass"}}
"""

REDO = """

A checker compared your earlier result for this step with its queries and \
found these problems:
{problems}

The earlier result, for reference:
{earlier}

Do the step again and fix them. Reuse the earlier queries that are right \
(get_query with their numbers) and run new ones only where needed. Write the \
whole result again, not only the corrections.
"""

# The judge's answers that make a step be done again whatever its verdict
# says: the 27B judge saw wrong numbers and still passed the step (30.10).
JUDGE_HARD = ("Q2", "Q3")
JUDGE_SQL_CHARS = 1500
JUDGE_ROWS = 12
JUDGE_ROW_CHARS = 1200
JUDGE_SHARE = 0.7  # of the judge model's budget for the result and the queries

COMBINE = """\
The task's goal:
{goal}

Results of the steps the workers did:
{results}

You combine these results into one answer to the goal. You re-check, you do \
not research: open a query (get_query) or recompute (compute) only where two \
steps disagree or a number the answer rests on is unclear. Result, starting \
with the word "Result":
- the answer to the goal, by its criterion as written;
- the findings it rests on: each with its numbers, its query numbers, the \
step that found it, and the denominator of every share (per what: final \
orders, customers, visits, days);
- where steps disagree: both readings with their query numbers and what \
would settle it. Never drop a step's finding that has query numbers behind \
it, even when another step or the majority says otherwise; a finding seen \
by one step only is still a finding;
- what stays open.
"""

REVIEW = """\
The task's goal:
{goal}

Results of the steps the workers did:
{results}

The combined answer to review:
{combined}

Checks done in code over these steps, their saved queries and the owner's \
answers (facts found by code, not opinions; settle each one in your result):
{audit}

You are the reviewer. You re-check, you do not research: pick the few numbers \
and claims the main conclusions rest on and open at most 6 queries. Read the \
results critically, like an experienced analyst:
- do the numbers match the queries (open a query with get_query);
- is there regression to the mean, a leak of the future, different \
denominators, a comparison without a control group, conclusions from small samples;
- are columns that encode the same thing called different signals \
(identical totals in different queries are a sign of this);
- do the steps contradict each other;
- which conclusions do not follow from the numbers, and does an explanation \
contradict the numbers of its own queries (for example, "because of \
returns" when there are no returns in those rows);
- are the share of caught events and the share of false alarms on one scale;
- are there claims about a period with no data, or absurd numbers \
(an average of thousands of days is a sign of NULL in a date difference);
- is a claim about what a code or a column means ("this is our own \
rejection", "this went to the carrier") backed by a query, not by the code's \
name; strike such claims that have no query;
- did the objects change during the period (a fixed baseline then compares \
different objects), and does a conclusion about the whole rest on a handful \
of cases;
- does a conclusion "there is no such event" rest on a definition that \
caught none or a handful: that is a broken definition, not a finding;
- if a step asked the owner, did it apply the answer (definition, threshold, \
comparison) or keep its own earlier choice;
- does a number appear with no query number or compute behind it (for \
example a threshold or a price named in the text only): find its query or \
strike it as unproven;
- does a step say data is blocked, unavailable or needs access: open the \
failed query; an error in the worker's SQL is not a limit, so strike the \
claim and any question to the owner built on it;
- does a step's own caveat break its headline number;
- was the goal's criterion or prediction tested exactly as written (groups, \
scale, threshold)? An outcome decided by a rule the goal did not state (a \
majority of hours, a count of cells, halves instead of quarters) is an \
error: recompute the criterion as written and give that result;
- is one share counted two ways (the mean of cells' shares in one step, \
the ratio of sums in another)? The ratio of sums counts;
- does the main conclusion hold without its strongest case: find the one \
day, object, group or source that adds the most to the effect and \
recompute without it (compute, or one query). If the effect disappears or \
turns over, the conclusion rests on that case: say so plainly;
- does a claim rule out a method or narrow the analysis ("a baseline is \
impossible", "objects live a few days"): recompute it first, for example \
lifetime as object-days divided by objects; if it is wrong, the steps built \
on it do not hold;
- does a step call a day or period incomplete, cut off or missing data: \
compare its first and last hour with other days (one query); if they match, \
strike the claim and any question to the owner built on it.
Open doubtful numbers (get_query) and recompute them (compute). You mark \
findings; you do not remove them. A finding with query numbers behind it \
that you doubt stays, under "Disputed". Result, starting with the word \
"Result", in four parts:
- "Confirmed:" conclusions that hold up, with query numbers;
- "Disputed:" each finding you doubt: the finding and its query numbers, \
your objection (with the skill rule or your own query behind it) and what \
would settle it;
- "Not backed:" claims with no query or computation behind them, or that \
their own query contradicts, with the correction; only these are struck;
- "Questions:" for the owner: what cannot be checked with data and what the \
workers assumed.
"""

REPORT = """\
The owner's goal:
{goal}

Results of the steps:
{results}

The combined answer:
{combined}

The reviewer's remarks:
{review}

Checks done in code (a number or period they flag is not proven unless the \
reviewer found where it was computed):
{audit}

Write the report for the owner, in the language of the goal. The owner reads \
it to act, so lead with what to do and keep the rest short. Sections, in this \
order, named in the goal's language:
1. What to do: at most three concrete actions the confirmed findings support, \
each in one or two sentences with the number it rests on (with its query \
number) and a confidence: high, medium or low. Say when an action rests on \
one case (one day, one object). If nothing confirmed supports an action, say \
so in one sentence and name the one check that would.
2. The result: what the goal asked for (a table, a list, a number), as \
complete as the numbers above allow, by the goal's criterion as written and \
as the reviewer recomputed it; a rule a step added is a caveat. Lead with \
what holds for the whole population; a definition that caught only a \
handful of objects is a failed attempt, not the answer. Where the result \
lies only in a query, name that query in one line.
3. What is missing for a decision: only gaps and disputes that would change \
an action above, each in one or two sentences with the one step that \
settles it. Do not decide a disputed finding yourself.
4. Questions for the owner: at most three, each an assumption the owner \
should confirm or correct.
5. Details, last and brief: surprising facts about the data to confirm \
(for example, the objects changed during the period), each disputed finding \
with both readings and their query numbers, and what else to check.
Use numbers only with query numbers, taking the reviewer's remarks into \
account. Leave out what the reviewer lists as not backed. Short sentences, \
no repetition between sections. You have no tools: use only numbers that \
appear above, and do not add up, average or derive new ones; a total nobody \
computed is left out. Notes proposed with propose_note are not saved until \
the owner accepts them in Omniscient: say "proposed", never "saved".
"""


CORRECTIONS = """

The owner corrected this task while it runs (newest last). The corrections \
override the goal, the plan and your step's instructions where they differ; \
apply them:
{corrections}"""
CORRECTION_MAX = 2000  # characters in one correction
CORRECTIONS_MAX = 10  # corrections to one task

ANSWERS = """\
The owner's answers to questions asked in this task (they override the plan \
and your own choices; apply them):
{answers}"""


# Other steps' results in one prompt (a later check's, the reviewer's, the
# report's) take at most this share of the context budget, and each keeps at
# least RESULT_MIN_CHARS.
RESULTS_SHARE = 0.4
RESULT_MIN_CHARS = 400
# The combined answer and the review, as later steps read them: each takes at
# most this share of the readers' context budget, and at least ANSWER_MIN_CHARS
# (a fixed 6000 cut a long combined answer mid-section in task #78).
ANSWER_SHARE = 0.2
ANSWER_MIN_CHARS = 6000


class TaskError(Exception):
    pass


class _Cancelled(Exception):
    """The owner cancelled the task."""


def loose_json(text: str) -> object | None:
    """The first JSON object in a model's answer, forgiving a bracket slip at its end.

    Text after the object (an extra closing bracket, a code fence) is ignored,
    and brackets left open at the very end are closed. Anything else that is
    not valid JSON stays an error: nothing inside the object is guessed.
    """
    start = text.find("{")
    if start < 0:
        return None
    body = text[start:]
    try:
        return json.JSONDecoder().raw_decode(body)[0]
    except ValueError:
        pass
    body = body.rstrip().removesuffix("```").rstrip()
    stack, in_string, escaped = [], False, False
    for ch in body:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
    if in_string or not stack:
        return None
    try:
        return json.loads(body + "".join(reversed(stack)))
    except ValueError:
        return None


def parse_plan(
    text: str,
    max_checks: int = limits.LIMITS["max_checks"].default,
    strict: bool = False,
    year: int | None = None,
) -> list[dict]:
    """The checks from the planner's answer; a malformed plan is an error, not a guess.

    `strict` also refuses a plan of several steps where no step gives "after":
    such a plan runs every step one by one, so the planner is asked again.
    It refuses a plan longer than `max_checks` (cutting it would drop the
    steps that combine the others) and a step that names several separate
    periods: those are chunks of one job, each a step of its own.
    """
    year = year or datetime.now(UTC).year
    data = loose_json(text)
    if data is None:
        raise TaskError("the plan is not JSON")
    checks = data.get("checks") if isinstance(data, dict) else None
    if not isinstance(checks, list) or not checks:
        raise TaskError("the plan has no steps")
    if strict and len(checks) > 1 and not any(isinstance(c, dict) and "after" in c for c in checks):
        raise TaskError('no plan step gives "after"')
    if strict and len(checks) > max_checks:
        raise TaskError(
            f"the plan has {len(checks)} steps, at most {max_checks} are allowed: merge or drop "
            "the least useful ones, keep the steps that combine the others"
        )
    out = []
    for item in checks[:max_checks]:
        if not isinstance(item, dict):
            raise TaskError("a plan step must be an object")
        title, instructions = item.get("title"), item.get("instructions", "")
        if not isinstance(title, str) or not title.strip() or not isinstance(instructions, str):
            raise TaskError("a plan step has no title")
        n = len(out) + 1
        after = item.get("after")
        if isinstance(after, list):
            # Only earlier steps: a plan cannot make a cycle.
            after = sorted({d for d in after if type(d) is int and 1 <= d < n})
        else:  # not given: the step needs all earlier ones, as before
            after = list(range(1, n))
        if strict:
            chunks = audit.disjoint(
                audit.periods(instructions, audit.year_of(instructions, default=year))
            )
            if len(chunks) >= CHUNKS_MAX:
                raise TaskError(
                    f"step {n} names {len(chunks)} separate periods ("
                    + ", ".join(f"{a:%d.%m}–{b:%d.%m}" for a, b in chunks)
                    + "): one worker runs them one by one and runs out of steps. "
                    "Make each part its own step that runs beside the others, and one step "
                    "after them that combines their results"
                )
        named = item.get("skills", item.get("skill"))
        named = [named] if isinstance(named, str) else named if isinstance(named, list) else []
        named = [x.strip().lower()[:48] for x in named if isinstance(x, str) and x.strip()]
        out.append(
            {
                "title": title.strip()[:200],
                "instructions": instructions.strip()[:2000],
                "after": after,
                # The plan's choice of domain skills; one the step may not use is ignored later.
                "skills": list(dict.fromkeys(named))[: skills.BRANCHES_MAX],
            }
        )
    if strict and len(out) >= CHAIN_MIN:
        depth: list[int] = []
        for c in out:
            depth.append(1 + max((depth[d - 1] for d in c["after"]), default=0))
        if max(depth) > MAX_LAYERS or max(depth) == len(out):
            raise TaskError("the plan is a chain: its steps cannot run side by side")
    return out


def by_weight(checks: list[dict]) -> dict[int, int]:
    """How many later steps wait on each step, directly or not: those start first."""
    waiting_on: dict[int, set[int]] = {i: set() for i in range(1, len(checks) + 1)}
    for i in range(len(checks), 0, -1):
        for d in checks[i - 1]["after"]:
            waiting_on[d] |= {i} | waiting_on[i]
    return {i: len(w) for i, w in waiting_on.items()}


FINISH = {
    "plan": "Tools are no longer available. Answer only with the JSON plan in the format "
    '{"checks": [{"title": "...", "instructions": "...", "after": []}]}, no explanations. '
    'Every step gives "after": the numbers of the earlier steps whose results it needs, '
    "[] for none. Make layers: a foundation of one or two steps, then main steps that "
    "list only the foundation and run side by side, then at most two steps that combine "
    "them; not a chain where each step waits for the one before it. At most {max_checks} "
    "steps. A step covers one period: when a job is split into parts by days, each part "
    "is its own main step, and one step after them combines them.",
    "check": "Tools are no longer available. From what was already found above, write the "
    'result of this step only ("{title}"): what was computed, the key numbers with query '
    "numbers, the conclusion (confirmed / not confirmed / unclear) and why, and what is left "
    "undone. Not the results of other steps, not a summary of the whole task. Start with "
    'the word "Result".',
    "combine": "Tools are no longer available. From the steps' results and what was "
    "checked above, write the combined answer to the goal: the findings with numbers and "
    "query numbers, disagreements with both readings, what stays open. Start with the "
    'word "Result".',
    "review": "Tools are no longer available. From what was already checked above, write "
    'the review\'s result in four parts: "Confirmed:", "Disputed:", "Not backed:" and '
    '"Questions:", with query numbers. Start with the word "Result".',
    "report": "Write the whole report, briefly.",
}


def stub(answer: str | None) -> bool:
    """No answer, or the agent loop's stand-in for one."""
    return not answer or not answer.strip() or answer.lstrip().startswith("Could not answer")


def _problem(kind: str, status: str, answer: str | None, max_checks: int) -> str | None:
    """Why this is not a finished result of the step (a stub, a thought cut
    short, a plan that breaks the rules), or None when it is one."""
    if stub(answer):
        return "no answer"
    if kind == "plan":
        try:
            parse_plan(answer, max_checks, strict=True)
        except TaskError as exc:
            return str(exc)
        return None
    if kind in ("check", "combine", "review") and not (
        status == "done" and "result" in answer.lower()
    ):
        return "no result"
    return None


DISPUTE_HEADS = ("confirmed", "not backed", "questions", "disputed")


def disputes(review: str) -> list[str]:
    """The items of the review's "Disputed:" part, one per bullet or line."""
    items, inside = [], False
    for line in review.splitlines():
        bare = line.strip().lstrip("-*#• ").strip("*_ ").lower()
        head = next((h for h in DISPUTE_HEADS if bare.startswith(h)), None)
        if head and (":" in bare[: len(head) + 3] or bare == head):
            inside = head == "disputed"
            rest = line.split(":", 1)[1].strip() if ":" in line else ""
            if inside and rest and rest.lower() not in ("none", "nothing", "-"):
                items.append(rest)
            continue
        if inside and line.strip():
            items.append(line.strip().lstrip("-*• ").strip())
    return [i for i in items if i]


def _refs(text: str) -> list[int]:
    """Query numbers in a text: cited ones and bare "#123"."""
    return audit.cited(text) + [int(n) for n in re.findall(r"(?<![\w#])#(\d+)\b", text)]


def kept_disputes(review: str, report: str) -> str:
    """A note with the disputed findings whose queries the report never names.

    The reviewer marks a doubtful finding instead of striking it, and the
    report must show it with both readings; a 27B reviewer threw away a
    correct finding in task #50. Code makes sure none is lost.
    """
    named = set(_refs(report))
    lost = [d for d in disputes(review) if (refs := _refs(d)) and not set(refs) & named]
    if not lost:
        return ""
    return (
        "\n\n---\nAdded in code: the reviewer disputed these findings, and the report does not "
        "show them. They are not settled:\n" + "\n".join(f"- {d}" for d in lost)
    )


def _cut(text: str | None, limit: int = limits.LIMITS["result_chars"].default) -> str:
    text = (text or "").strip() or "(no result)"
    return text if len(text) <= limit else text[:limit] + " …[cut]"


def judge_problems(answer: str | None) -> list[str] | None:
    """What the step judge's answer asks to fix: [] when the step passes.

    The verdict is the judge's, except that a "no" on a hard question (a
    number not in its query, a query that does not exist) fails the step
    whatever the verdict says. None: no JSON with answers or a verdict.
    """
    data = loose_json(answer or "")
    if not isinstance(data, dict):
        return None
    answers = data.get("answers") if isinstance(data.get("answers"), dict) else {}
    verdict = str(data.get("verdict", "")).strip().lower()
    if not answers and verdict not in ("pass", "redo"):
        return None
    hard = [q for q in JUDGE_HARD if str(answers.get(q, "")).strip().lower() == "no"]
    if verdict != "redo" and not hard:
        return []
    problems = [str(p).strip() for p in data.get("problems") or [] if str(p).strip()]
    if not problems:  # a failing verdict with no words: name the questions
        failed = [q for q, a in answers.items() if str(a).strip().lower() == "no"]
        problems = [f"{q}: no" for q in failed] or ["the judge failed the step without a reason"]
    return [p[:600] for p in problems[:10]]


def _judge_queries(own: list[dict], cited: list[dict], room: int) -> tuple[str, str]:
    """The step's queries as the judge sees them, cut to `room` characters,
    and the SQL traps code finds in them."""
    parts, traps = [], []
    for q, label in [(q, "") for q in own] + [(q, ", cited from another step") for q in cited]:
        rows = json.dumps((q["rows"] or [])[:JUDGE_ROWS], ensure_ascii=False, default=str)
        parts.append(
            f"#{q['id']}{label}, {q['row_count']} rows\n"
            f"SQL: {_cut(q['sql'], JUDGE_SQL_CHARS)}\n"
            f"columns: {json.dumps(q['columns'], ensure_ascii=False)[:400]}\n"
            f"first rows: {_cut(rows, JUDGE_ROW_CHARS)}"
        )
        traps += [f"- query #{q['id']}: {x}" for x in audit.sql_traps(q["sql"] or "")]
    out, used = [], 0
    for n, p in enumerate(parts):
        if used + len(p) > room:
            out.append(f"[{len(parts) - n} more queries not shown for lack of room]")
            break
        out.append(p)
        used += len(p)
    return "\n\n".join(out) or "(the step saved no queries)", "\n".join(traps) or "- nothing found"


async def _file_error(folders, given: str, node: str, error: str) -> str:
    """The error for a path, naming the granted folders when its node has none:
    task #88's model wrote "node:x:/path", heard "no folder on node is granted"
    and asked for the folder again three times."""
    grants = await folders.granted()
    if not grants or any(g["node"] == node for g in grants):
        return error
    return (
        f"{given!r}: there is no node {node!r} with a granted folder. Write each path "
        "as <node>:/full/path with one of these: "
        + ", ".join(f"{g['node']}:{g['path']}" for g in grants)
    )


class TaskRunner:
    def __init__(self, db, runner: AgentRunner):
        self.db = db
        self.runner = runner
        self._drivers: dict[int, asyncio.Task] = {}
        self.asked_lines: set[int] = set()  # runs asked once about long files
        self._helper_locks: dict[int, asyncio.Lock] = {}
        self._closing = False
        # Called with a task's id once it has ended, however it ended (goals).
        self.on_end: list = []
        self.folders = None  # granted folders on nodes (prophet/folders.py), set by the app
        self.commands = None  # shell commands on nodes (prophet/commands.py), set by the app

    # ---- public API -------------------------------------------------------

    async def default_kind(self, project_id: int | None) -> str:
        """The kind a project's tasks get when none is named."""
        if project_id is None:
            return "analysis"
        async with self.db.connection() as conn:
            row = await (
                await conn.execute("SELECT default_kind FROM projects WHERE id = %s", (project_id,))
            ).fetchone()
        return row["default_kind"] if row else "analysis"

    async def create(
        self,
        goal: str,
        project_id: int | None = None,
        *,
        goal_id: int | None = None,
        goal_role: str | None = None,
        kind: str | None = "analysis",
        files: list[str] | None = None,
        again_of: int | None = None,
        case_id: int | None = None,
    ) -> int:
        """Start a task. A goal's task has no card or report in the chat: the
        goal reports on its hypotheses there itself.

        `kind` is "analysis", "general", "swarm" (many agents, `swarm.py`) or
        "auto" (code chooses, see `general.choose`; never Swarm); None is the
        project's default kind (Analysis without a project). A goal longer
        than GOAL_MAX is only for General.
        `files` ("node:/path", each in a folder the owner granted) are material
        for a General task; with files, Auto and no kind mean General.
        `case_id`: the agent's case whose task stage started it (`cases.py`).
        """
        await self.runner.model_for("plan", project_id)  # fail now if no model is chosen
        reason = None
        if not files and kind in (None, "auto"):
            files = await self.named_files(goal)  # "read /root/chats" with no files given
        if files and kind in (None, "auto") and general.NAMED_DEVELOPMENT.search(goal):
            kind, reason = "development", "the goal names a Development task"
        if kind == "development":
            material = await self._workspace(files)
        else:
            material = await self._files(files) if files else None
        if material and kind in (None, "auto"):
            kind, reason = "general", "files to read"
        if kind is None:
            kind = await self.default_kind(project_id)
        if material and kind not in ("general", "development"):
            raise TaskError("files are material for a General task, not for Analysis")
        if kind == "auto":
            async with self.db.connection() as conn:
                has_sources = bool(await skills._source_kinds(conn, project_id))
            kind, reason = general.choose(goal, has_sources)
        if kind not in general.KINDS:
            raise TaskError(f"unknown task kind {kind!r}")
        if kind in ("analysis", "swarm") and len(goal) > GOAL_MAX:
            raise TaskError(
                f"an {kind.title()} goal has at most {GOAL_MAX} characters; "
                "a long text to work over is a General task"
            )
        async with self.db.connection() as conn:
            conv = await (
                await conn.execute(
                    "INSERT INTO conversations (title) VALUES (%s) RETURNING id",
                    (f"Task: {goal[:80]}",),
                )
            ).fetchone()
            task = await (
                await conn.execute(
                    "INSERT INTO tasks (goal, status, conversation_id, project_id, goal_id,"
                    " goal_role, kind, kind_reason, files, again_of, case_id)"
                    " VALUES (%s, 'running', %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                    (
                        goal,
                        conv["id"],
                        project_id,
                        goal_id,
                        goal_role,
                        kind,
                        reason,
                        Jsonb(material) if material else None,
                        again_of,
                        case_id,
                    ),
                )
            ).fetchone()
            if goal_id is None:
                # The task's card in its chat: the chat draws its live status.
                chat = await self._chat(conn, project_id)
                by = ""
                if case_id is not None:
                    agent = await (
                        await conn.execute(
                            "SELECT a.name FROM agent_cases c JOIN agents a ON a.id = c.agent_id"
                            " WHERE c.id = %s",
                            (case_id,),
                        )
                    ).fetchone()
                    by = f" by {agent['name'] if agent else 'an agent'}, case #{case_id}"
                await conn.execute(
                    "INSERT INTO messages (conversation_id, role, content, channel, task_id)"
                    " VALUES (%s, 'assistant', %s, 'task', %s)",
                    (chat, f"Task #{task['id']} started{by}: {goal[:4000]}", task["id"]),
                )
        self._start_driver(task["id"])
        return task["id"]

    def _start_driver(self, task_id: int, resuming: bool = False) -> None:
        driver = asyncio.create_task(self._drive(task_id, resuming))
        self._drivers[task_id] = driver
        driver.add_done_callback(lambda _: self._drivers.pop(task_id, None))

    async def _workspace(self, files: list[str] | None) -> list[dict]:
        """A Development task's folder: one "node:/path", granted for writing,
        on a node where commands may run."""
        if not files or len(files) != 1:
            raise TaskError(
                "a Development task works in one folder: give it as files, "
                '["node:/full/path"], a folder the owner granted for writing'
            )
        node, sep, path = str(files[0]).strip().removeprefix("node:").partition(":")
        if not sep or not node or not path or FILE_LINES.fullmatch(path):
            raise TaskError(f"{files[0]!r}: the folder as node:/full/path")
        if self.folders is None or self.commands is None:
            raise TaskError("Development tasks cannot run here")
        try:
            root, real = await self.folders.root_for(node, path, write=True)
            await self.commands.node(node)
        except ToolError as exc:
            raise TaskError(
                f"{exc}. A Development task needs its folder granted for writing (ask "
                "with request_folder and write true) and commands allowed on the node"
            ) from None
        return [{"node": node, "path": real, "root": root}]

    async def whole_files(self, files: list[str]) -> list[tuple[str, int]]:
        """The text files given whole (no lines), with their lines."""
        if self.folders is None:
            return []
        long = []
        for entry in await self._files(files):
            if entry.get("lines"):
                continue
            found = await self.folders.listing(entry["node"], entry["path"])
            for f in found["files"]:
                if f.get("lines"):
                    long.append((f"{entry['node']}:{f['path']}", f["lines"]))
        return long

    async def named_files(self, goal: str) -> list[str] | None:
        """Paths the goal names that lie in a folder the owner granted, as
        node:/path. A path without its node counts when a grant on exactly one
        node covers it. Code finds them, so a task asked for in words ("go over
        the chats in /root/whatsapp") reads them even when no files were given."""
        if self.folders is None:
            return None
        grants = await self.folders.granted()
        if not grants:
            return None
        found: list[str] = []
        for node, path in GOAL_PATH.findall(goal):
            path = path.rstrip(".:!?")
            nodes = {
                g["node"]
                for g in grants
                if (not node or g["node"] == node) and folders_within(path, g["path"])
            }
            if len(nodes) == 1 and (named := f"{nodes.pop()}:{path}") not in found:
                found.append(named)
        return found[:FILES_MAX] or None

    async def _files(self, files: list[str]) -> list[dict]:
        """Each "node:/path" checked: in a folder the owner granted, as the node sees it.

        A file may end in ":first-last" (or ":first-"): only those lines are read,
        e.g. the part of a long log or chat that a `grep -n` showed is the period
        asked about (task #88 read 13,148 lines of a chat for its last 700)."""
        if self.folders is None:
            raise TaskError("files cannot be read here")
        if len(files) > FILES_MAX:
            raise TaskError(f"at most {FILES_MAX} files or folders in one task")
        out = []
        for given in files:
            text = str(given).strip()
            if re.match(r"node:[\w.-]+:[/~]", text):
                text = text[len("node:") :]  # "node:mac:/x", the template written literally
            node, sep, path = text.partition(":")
            if not sep or not node or not path:
                raise TaskError(f"{given!r}: write a file or folder as node:/full/path")
            entry: dict = {}
            if m := FILE_LINES.fullmatch(path):
                path, first, last = m.group(1), int(m.group(2)), m.group(3)
                last = int(last) if last else None
                if first < 1 or (last is not None and last < first):
                    raise TaskError(f"{given!r}: lines are :first-last, from 1, first ≤ last")
                entry["lines"] = [first, last]
            try:
                root, real = await self.folders.root_for(node, path)
            except ToolError as exc:
                raise TaskError(await _file_error(self.folders, given, node, str(exc))) from None
            out.append({"node": node, "path": real, "root": root, **entry})
        return out

    async def again(self, task_id: int, goal: str | None = None) -> int | None:
        """Run a finished task again (Run again), or with a changed goal (Change and
        run): its kind, files and project, as a new task that names the old one.
        None when there is no such task; TaskError for a goal's task."""
        async with self.db.connection() as conn:
            old = await (
                await conn.execute(
                    "SELECT goal, project_id, kind, files, goal_id FROM tasks WHERE id = %s",
                    (task_id,),
                )
            ).fetchone()
        if old is None:
            return None
        if old["goal_id"] is not None:
            raise TaskError("a goal's task runs again from its goal's page")
        files = [
            f"{f['node']}:{f['path']}"
            + (f":{f['lines'][0]}-{f['lines'][1] or ''}" if f.get("lines") else "")
            for f in old["files"] or []
        ]
        goal = (goal or "").strip() or old["goal"]
        return await self.create(
            goal, old["project_id"], kind=old["kind"], files=files or None, again_of=task_id
        )

    @staticmethod
    async def _chat(conn, project_id: int | None) -> int:
        """The conversation of the chat a task belongs to."""
        if project_id is None:
            return MAIN_CONVERSATION
        row = await (
            await conn.execute("SELECT conversation_id FROM projects WHERE id = %s", (project_id,))
        ).fetchone()
        return row["conversation_id"] if row else MAIN_CONVERSATION

    async def cancel(self, task_id: int) -> bool:
        """Cancel a running or interrupted task and every unfinished run of it
        (steps, helpers, judges). A task that already ended can still have
        runs left over (a restart before interrupted tasks existed): they are
        cancelled too. False when there was nothing to cancel."""
        async with self.db.connection() as conn:
            was = await (
                await conn.execute("SELECT status FROM tasks WHERE id = %s", (task_id,))
            ).fetchone()
            cur = await conn.execute(
                "UPDATE tasks SET status = 'cancelled', finished_at = now()"
                " WHERE id = %s AND status IN ('running', 'interrupted')",
                (task_id,),
            )
        ended = cur.rowcount == 1
        left = await self.open_runs(task_id)
        for run_id in left:
            await self.runner.cancel(run_id)
        if ended:
            await self._close_steps(task_id, "cancelled")
            await self._ended(task_id)
        # A cancelled task's step that was starting is not news to the owner.
        return ended or (bool(left) and was is not None and was["status"] != "cancelled")

    async def resume(self, task_id: int) -> bool:
        """Drive an interrupted task again from where it stopped."""
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE tasks SET status = 'running', error = NULL, finished_at = NULL"
                " WHERE id = %s AND status = 'interrupted'",
                (task_id,),
            )
            if cur.rowcount != 1:
                return False
            # A helper's call was not saved in its check's history: the check
            # asks again, so the old helper would only take a place.
            helpers = await (
                await conn.execute(
                    "SELECT r.id FROM runs r JOIN tasks t ON t.conversation_id = r.conversation_id"
                    " WHERE t.id = %s AND r.state ? 'parent_run'"
                    " AND r.status IN ('running', 'paused', 'waiting')",
                    (task_id,),
                )
            ).fetchall()
        for h in helpers:
            await self.runner.cancel(h["id"])
        self._start_driver(task_id, resuming=True)
        return True

    async def open_runs(self, task_id: int) -> list[int]:
        """The task's runs that have not ended."""
        async with self.db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT r.id FROM runs r JOIN tasks t ON t.conversation_id = r.conversation_id"
                    " WHERE t.id = %s AND r.status IN ('running', 'paused', 'waiting')"
                    " ORDER BY r.id",
                    (task_id,),
                )
            ).fetchall()
        return [r["id"] for r in rows]

    async def _ended(self, task_id: int) -> None:
        for hook in self.on_end:
            try:
                await hook(task_id)
            except Exception:
                log.exception("after task %s ended", task_id)

    async def recover(self) -> None:
        """After a restart no task is being driven: the owner's tasks wait as
        interrupted (resume or cancel); a goal's tasks fail with their runs."""
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE tasks SET status = 'interrupted', error = %s"
                " WHERE status = 'running' AND goal_id IS NULL",
                (INTERRUPTED,),
            )
            await conn.execute(
                "UPDATE task_steps SET status = 'failed' WHERE status IN ('pending', 'running')"
                " AND task_id IN (SELECT id FROM tasks WHERE status = 'running')"
            )
            failed = await (
                await conn.execute(
                    "UPDATE tasks SET status = 'failed', finished_at = now(), error = %s"
                    " WHERE status = 'running' RETURNING id",
                    (INTERRUPTED,),
                )
            ).fetchall()
        for t in failed:
            for run_id in await self.open_runs(t["id"]):
                await self.runner.cancel(run_id)

    async def wait(self, task_id: int) -> None:
        driver = self._drivers.get(task_id)
        if driver is not None:
            await asyncio.gather(driver, return_exceptions=True)

    async def shutdown(self) -> None:
        self._closing = True
        for driver in list(self._drivers.values()):
            driver.cancel()
        await asyncio.gather(*self._drivers.values(), return_exceptions=True)

    # ---- the fixed order of work -------------------------------------------

    async def _drive(self, task_id: int, resuming: bool = False) -> None:
        try:
            await self._work(task_id, resuming)
        except asyncio.CancelledError:
            pass  # shutdown: recover() marks the task at the next start
        except _Cancelled:
            if await self._cancelled(task_id):
                await self._close_steps(task_id, "cancelled")
            else:
                # Only a step's run was cancelled (its own Cancel, not the
                # task's): the task cannot go on without it, and left "running"
                # it hung for good (task #124).
                await self._cancel_running(task_id)
                await self._end(task_id, "failed", error=STEP_CANCELLED)
        except TaskError as exc:
            await self._end(task_id, "failed", error=str(exc))
        except Exception as exc:
            log.exception("task %s failed", task_id)
            await self._end(task_id, "failed", error=f"{type(exc).__name__}: {exc}")

    async def _work(self, task_id: int, resuming: bool = False) -> None:
        task = await self._task(task_id)
        task["limits"] = lim = await limits.read(self.db)  # for the whole task
        task["resuming"] = resuming
        if task["kind"] == "general":
            await general.work(self, task)
            return
        if task["kind"] == "swarm":
            await swarm.work(self, task)
            return
        if task["kind"] == "development":
            await develop.work(self, task)
            return
        goal = task["goal"]

        plan = await self._step(
            task,
            "plan",
            "Plan",
            PLAN.format(
                goal=goal,
                max_checks=lim["max_checks"],
                plan_steps=lim["plan_steps"],
                skills=await self._skill_list(task),
            ),
        )
        try:
            checks = parse_plan(plan, lim["max_checks"])
        except TaskError as exc:
            raise TaskError(f"{exc}; the planner's answer is saved in the plan step") from None

        async with self.db.connection() as conn:
            for i, check in enumerate(checks, start=1):
                await conn.execute(
                    "INSERT INTO task_steps (task_id, position, kind, title, instructions, status)"
                    " VALUES (%s, %s, 'check', %s, %s, 'pending')"
                    " ON CONFLICT (task_id, position) DO NOTHING",  # a resumed task has them
                    (task_id, i, check["title"], check["instructions"]),
                )

        results = await self._checks(task, checks)
        # The review and the report need the fields of the checks they read:
        # the ones the most checks got.
        chosen = [x for c in checks for x in c["skills"]]
        field = sorted(set(chosen), key=lambda x: (-chosen.count(x), chosen.index(x)))
        await self._finish(task, results, field[: skills.BRANCHES_MAX], len(checks))

    async def _finish(
        self, task: dict, results: dict[int, str], field: list[str], last: int
    ) -> None:
        """Combine, review and report over the steps' results; the task ends done.

        `field` is the skills the later steps get, `last` the position of the
        last step before them. Another kind of task may end the same way.
        """
        goal = task["goal"]
        everything = "\n\n".join(results[i] for i in sorted(results))
        joined = "\n\n".join(
            await self._fitted(
                [results[i] for i in sorted(results)],
                task["project_id"],
                ("combine", "review", "report"),
            )
        )
        found = await self._audit(task)
        flagged = "\n".join(f"- {f}" for f in found) or "- nothing found"
        combined = await self._step(
            task,
            "combine",
            "Combine",
            COMBINE.format(goal=goal, results=joined),
            position=last + 1,
            only=REVIEW_TOOLS,
            domains=field,
        )
        combined = (
            "(Combining failed: it gave no answer. Work from the steps' results.)"
            if stub(combined)
            else _cut(combined, await self._answer_room(task["project_id"], ("review", "report")))
        )
        review = await self._step(
            task,
            "review",
            "Review",
            REVIEW.format(goal=goal, results=joined, combined=combined, audit=flagged),
            position=last + 2,
            only=REVIEW_TOOLS,
            domains=field,
            instructions=f"Checks done in code:\n{flagged}",
        )
        reviewed = (
            "(The review failed: it gave no answer. Nothing was re-checked; weigh the checks'"
            " results against the checks done in code yourself, and say in the report that"
            " there was no review.)"
            if stub(review)
            else _cut(review, await self._answer_room(task["project_id"], ("report",)))
        )
        report = await self._step(
            task,
            "report",
            "Report",
            REPORT.format(
                goal=goal, results=joined, combined=combined, review=reviewed, audit=flagged
            ),
            position=last + 3,
            use_tools=False,
            domains=field,
        )
        report += kept_disputes(review or "", report)
        report += await self._unbacked(task, report, [everything, combined, review or ""])
        await self._end(task["id"], "done", report=report)

    async def _answer_room(self, project_id: int | None, roles: tuple[str, ...]) -> int:
        """How much of the combined answer or the review the models of `roles` read."""
        sizes = [
            await self.runner.llm.context_size(await self.runner.model_for(r, project_id))
            for r in roles
        ]
        return max(ANSWER_MIN_CHARS, int(context.budget(min(sizes)) * ANSWER_SHARE))

    async def _fitted(
        self, parts: list[str], project_id: int | None, roles: tuple[str, ...]
    ) -> list[str]:
        """Other steps' results cut so that together they take at most
        RESULTS_SHARE of the context of the models that read them (`roles`):
        eight full results and the reviewer's instructions outgrew a 16k
        context in task #47."""
        if not parts:
            return parts
        sizes = [
            await self.runner.llm.context_size(await self.runner.model_for(r, project_id))
            for r in roles
        ]
        room = context.budget(min(sizes)) * RESULTS_SHARE
        each = max(RESULT_MIN_CHARS, int(room / len(parts)))
        return [_cut(p, each) for p in parts]

    async def _unbacked(self, task: dict, report: str, texts: list[str]) -> str:
        """A note listing the report's numbers that nothing in the task produced.

        The report writer has no tools, so a number it adds up itself is not
        checked by anyone (task #42 invented a total). The sources are the
        steps' results, the review and every tool output of the task.
        """
        async with self.db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT s.output::text AS out FROM trace_spans s JOIN runs r ON r.id = s.run_id"
                    " WHERE r.conversation_id = %s AND s.kind = 'tool' AND s.output IS NOT NULL",
                    (task["conversation_id"],),
                )
            ).fetchall()
        found = audit.unbacked(report, texts + [task["goal"]] + [r["out"] for r in rows])
        if not found:
            return ""
        return (
            "\n\n---\nChecked in code: no step, query or computation of this task produced "
            f"{', '.join(found)}. Treat these numbers as unproven."
        )

    async def _checks(self, task: dict, checks: list[dict], first: int = 1) -> dict[int, str]:
        """Run the checks, each as soon as the steps it needs are done.

        The checks take the positions from `first` on ("after" counts from 1
        all the same), so rounds of checks can run one after another.

        At most `width` run at once, up to the owner's limit: twice the slots
        for the model in the pool, because a check spends much of its time
        waiting for SQL, not for the model. The width is counted again before
        each start, so a server that comes up (or goes) during a task counts.
        """
        lim = task["limits"]
        model = await self.runner.model_for("check", task["project_id"])

        async def width() -> int:
            slots = await self.runner.llm.capacity(model)
            return max(1, min(lim["parallel_checks"], CHECKS_PER_SLOT * slots))

        results: dict[int, str] = {}
        waiting = dict(enumerate(checks, start=first))
        running: dict[asyncio.Task, int] = {}

        async def one(i: int, check: dict) -> str:
            earlier = "\n\n".join(
                await self._fitted(
                    [results[d + first - 1] for d in check["after"]],
                    task["project_id"],
                    ("check",),
                )
            )
            answers = await self._answers(task)
            if answers:  # asked in another step: they hold for this one too
                earlier = (earlier + "\n\n" if earlier else "") + ANSWERS.format(answers=answers)
            prompt = CHECK.format(
                goal=task["goal"],
                n=i - first + 1,
                total=len(checks),
                title=check["title"],
                instructions=check["instructions"],
                earlier=earlier or "(this step does not need the results of other steps)",
                max_delegations=lim["helpers_per_check"],
            )
            result = await self._step(
                task, "check", check["title"], prompt, position=i, domains=check["skills"]
            )
            result = await self._judged(task, i, check, prompt, result)
            return f"Step {i}. {check['title']}\n{_cut(result, lim['result_chars'])}"

        try:
            weight = by_weight(checks)
            while waiting or running:
                room = await width()
                # The step most others wait on starts first, so the longest branch is not last.
                for i in sorted(waiting, key=lambda i: (-weight[i - first + 1], i)):
                    if len(running) >= room:
                        break
                    if all(d + first - 1 in results for d in waiting[i]["after"]):
                        check = waiting.pop(i)
                        running[asyncio.create_task(one(i, check))] = i
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for finished in done:
                    results[running.pop(finished)] = finished.result()
        finally:
            if running:
                for left in running:
                    left.cancel()
                await asyncio.gather(*running, return_exceptions=True)
                if not self._closing:  # a failed check stops the others' runs too
                    await self._cancel_running(task["id"])
        return results

    async def _judged(self, task: dict, i: int, check: dict, prompt: str, result: str) -> str:
        """The check's result once the step judge passes it, or after the last redo.

        Each attempt is judged; a failed one is done again as a new run of
        the same step, given the judge's problems. What the judge found stays
        in the step's result, so the reviewer and the report see it.
        """
        redos = task["limits"]["judge_redos"]
        if not redos or stub(result):
            return result
        notes: list[str] = []
        for attempt in range(redos + 1):
            problems = await self._judge(task, i, check, result)
            if problems is None:  # the judge gave no usable answer: the step stands
                if notes:
                    notes.append("The step judge gave no answer on the new result.")
                break
            if not problems:
                if notes:
                    notes.append("The step judge passed the new result.")
                break
            listed = "\n".join(f"- {p}" for p in problems)
            if attempt == redos:
                notes.append(f"The step judge still finds:\n{listed}")
                break
            notes.append(f"Done again after the step judge found:\n{listed}")
            result = await self._step(
                task,
                "check",
                check["title"],
                prompt + REDO.format(problems=listed, earlier=_cut(result, 4000)),
                position=i,
                domains=check["skills"],
            )
            if stub(result):
                break
        if notes:
            result += "\n\n---\n" + "\n\n".join(notes)
            await self._set_step(task["id"], i, "failed" if stub(result) else "done", result)
        return result

    async def _judge(self, task: dict, i: int, check: dict, result: str) -> list[str] | None:
        """The step judge's problems with one check's result ([] when it passes),
        or None when it gave no usable answer. The judge is a run without tools,
        so it is traced like every other model call."""
        async with self.db.connection() as conn:
            step = await (
                await conn.execute(
                    "SELECT run_id FROM task_steps WHERE task_id = %s AND position = %s",
                    (task["id"], i),
                )
            ).fetchone()
            saved = await (
                await conn.execute(
                    "SELECT q.id, q.sql, q.columns, q.rows, q.row_count, q.run_id,"
                    " (r.state->>'parent_run')::bigint AS parent"
                    " FROM queries q JOIN runs r ON r.id = q.run_id"
                    " WHERE r.conversation_id = %s ORDER BY q.id",
                    (task["conversation_id"],),
                )
            ).fetchall()
            given = await skills.for_step(conn, "judge", task["project_id"], check["skills"])
        run = step["run_id"] if step else None
        own = [q for q in saved if run is not None and run in (q["run_id"], q["parent"])]
        named = set(audit.cited(result)) | {int(n) for n in re.findall(r"#(\d+)", result)}
        named |= set(audit.cited(check["instructions"]))
        cited = [q for q in saved if q["id"] in named and q not in own]
        model = await self.runner.model_for("judge", task["project_id"])
        room = int(context.budget(await self.runner.llm.context_size(model)) * JUDGE_SHARE)
        shown = _cut(result, max(RESULT_MIN_CHARS, room // 3))
        queries, traps = _judge_queries(own, cited, room - len(shown))
        system = await self.runner.system_prompt(
            task["project_id"], code=task.get("kind") == "development"
        )
        system += skills.prompt_part(given, tools=False)
        prompt = JUDGE.format(
            goal=task["goal"],
            instructions=check["instructions"] or check["title"],
            result=shown,
            queries=queries,
            traps=traps,
        )
        key = self._key(task, f"judge:{i}")
        judge = await self._saved_run(task, key) or await self.runner.start(
            task["conversation_id"],
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            use_tools=False,
            exclude=NO_TASKS,
            project_id=task["project_id"],
            role="judge",
            label=check["title"],
            step_key=key,
        )
        status, answer = await self._await_run(judge)
        return judge_problems(answer) if status == "done" else None

    async def _cancel_running(self, task_id: int) -> None:
        async with self.db.connection() as conn:
            runs = await (
                await conn.execute(
                    "SELECT run_id FROM task_steps WHERE task_id = %s AND status = 'running'",
                    (task_id,),
                )
            ).fetchall()
        for row in runs:
            if row["run_id"] is not None:
                await self.runner.cancel(row["run_id"])

    async def _file_tools(
        self, kind: str, use_tools: bool, only: tuple[str, ...] | None
    ) -> tuple[str, ...]:
        """Reading granted folders, for a step that plans or checks while the
        owner has granted one: a goal may name a file the owner gave in a chat."""
        if kind not in ("plan", "check") or not use_tools or only is not None:
            return ()
        if self.folders is None or not await self.folders.granted():
            return ()
        return READ_TOOLS

    async def _step(
        self,
        task: dict,
        kind: str,
        title: str,
        prompt: str,
        *,
        position: int = 0,
        use_tools: bool = True,
        only: tuple[str, ...] | None = None,
        domains: list[str] | None = None,
        instructions: str = "",
        exclude: tuple[str, ...] = NO_TASKS,
        also: tuple[str, ...] | None = None,
        problem=None,
        finish: str | None = None,
        role: str | None = None,
    ) -> str:
        """Run one step as its own run and return its answer.

        A step that ran out of steps, stopped mid-thought or (for the plan)
        did not give JSON gets one more run without tools over everything
        it found, asked only for the result. Another task kind gives its own
        `problem(status, answer)` and `finish` text for this, its own tools
        (`exclude`, `also`) and its own model role (`role`, default the step's
        kind); role skills are those of the task's kind.
        """
        if await self._cancelled(task["id"]):
            raise _Cancelled
        lim = task.get("limits") or limits.merge(None)
        async with self.db.connection() as conn:
            given = await skills.for_step(
                conn,
                kind,
                task["project_id"],
                domains,
                # A kind whose steps work like another kind's takes that kind's role skills.
                task_kind=task.get("skill_kind") or task.get("kind", "analysis"),
            )
        system = await self.runner.system_prompt(
            task["project_id"], code=task.get("kind") == "development"
        )
        system += skills.prompt_part(given, tools=use_tools)
        prompt += await self._corrections(task["id"])
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        key = self._key(task, f"{kind}:{position}")
        run_id = await self._saved_run(task, key) or await self.runner.start(
            task["conversation_id"],
            messages,
            use_tools=use_tools,
            exclude=exclude,
            only=only,
            project_id=task["project_id"],
            max_steps={
                "plan": lim["plan_steps"],
                "check": lim["check_steps"],
                "combine": lim["review_steps"],
                "review": lim["review_steps"],
            }.get(kind),
            handoffs=lim["check_generations"] - 1 if kind == "check" else 0,
            also=(
                also
                if also is not None
                else (DELEGATE,)
                if kind == "check" and lim["helpers_per_check"]
                else ()
            )
            + await self._file_tools(kind, use_tools, only),
            role=role or kind,
            step_key=key,
        )
        async with self.db.connection() as conn:
            await conn.execute(
                "INSERT INTO task_steps"
                " (task_id, position, kind, title, instructions, status, run_id, skills)"
                " VALUES (%s, %s, %s, %s, %s, 'running', %s, %s)"
                " ON CONFLICT (task_id, position) DO UPDATE"
                " SET status = 'running', run_id = %s, skills = %s",
                (
                    task["id"],
                    position,
                    kind,
                    title,
                    instructions,
                    run_id,
                    Jsonb(skills.used(given)),
                    run_id,
                    Jsonb(skills.used(given)),
                ),
            )
        if await self._cancelled(task["id"]):  # cancelled while this step started
            await self.runner.cancel(run_id)
        status, answer = await self._await_run(run_id)
        if status == "cancelled":
            await self._set_step(task["id"], position, "cancelled", answer)
            raise _Cancelled
        wrong = (
            problem(status, answer)
            if problem
            else _problem(kind, status, answer, lim["max_checks"])
        )
        if wrong:
            problem = wrong
            await self._set_step(task["id"], position, "running", answer)
            history = await self._messages(run_id)
            finish = finish or FINISH[kind].replace("{max_checks}", str(lim["max_checks"]))
            finish = finish.replace("{title}", title)
            if kind == "plan" and answer and answer.strip():
                finish += f"\n\nYour plan was refused: {problem}."
            history.append({"role": "user", "content": finish})
            # The question stays the step's prompt: a cut of the context keeps it
            # and shortens the work after it, not the other way round (task #26).
            again = await self._saved_run(task, f"{key}:finish") or await self.runner.start(
                task["conversation_id"],
                history,
                use_tools=False,
                exclude=NO_TASKS,
                project_id=task["project_id"],
                question=1,
                role=role or kind,
                label=title,
                step_key=f"{key}:finish",
            )
            status, answer = await self._await_run(again)
            if status == "cancelled":
                await self._set_step(task["id"], position, "cancelled", answer)
                raise _Cancelled
            if answer and not stub(answer):
                answer += f"\n\n(result written by a separate run #{again} from what was found)"
        # A stub ("Could not answer: out of steps.") is a failed step, not a
        # result (goal #1's review); the task goes on without it.
        step_status = "failed" if stub(answer) else "done"
        await self._set_step(task["id"], position, step_status, answer)
        if not answer:
            raise TaskError(f'step "{title}" gave no answer')
        return answer

    @staticmethod
    def _key(task: dict, base: str) -> str:
        """The key of a step's run: what it is, where, and which attempt. The
        order of work is fixed in code, so a resumed task gives the same keys."""
        tries = task.setdefault("tries", {})
        tries[base] = tries.get(base, 0) + 1
        return f"{base}:{tries[base]}"

    async def _saved_run(self, task: dict, key: str) -> int | None:
        """On a resumed task, the run a step had before (a paused one goes on);
        None when the step has to start."""
        if not task.get("resuming"):
            return None
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT id, status FROM runs WHERE conversation_id = %s"
                    " AND state->>'step_key' = %s AND status <> 'cancelled'"
                    " ORDER BY id DESC LIMIT 1",
                    (task["conversation_id"], key),
                )
            ).fetchone()
        if row is None:
            return None
        if row["status"] == "paused":
            await self.runner.resume(row["id"])
        return row["id"]

    async def _set_step(self, task_id: int, position: int, status: str, result) -> None:
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE task_steps SET status = %s, result = %s"
                " WHERE task_id = %s AND position = %s",
                (status, result, task_id, position),
            )

    async def _messages(self, run_id: int) -> list[dict]:
        async with self.db.connection() as conn:
            run = await (
                await conn.execute("SELECT state FROM runs WHERE id = %s", (run_id,))
            ).fetchone()
        return list(run["state"]["messages"])

    async def delegate(self, parent_run: int, job: str) -> dict:
        """Run a helper for one narrow job of a check and return its result."""
        # Helpers of one check can start at the same time: count and start
        # them one by one, so the limit holds.
        lock = self._helper_locks.setdefault(parent_run, asyncio.Lock())
        async with lock:
            helper, lim = await self._start_helper(parent_run, job)
        return await self._helper_result(helper, lim)

    async def _start_helper(self, parent_run: int, job: str):
        async with self.db.connection() as conn:
            step = await (
                await conn.execute(
                    "SELECT s.title, s.skills, t.id, t.goal, t.conversation_id, t.project_id"
                    " FROM task_steps s JOIN tasks t ON t.id = s.task_id"
                    " WHERE s.run_id = %s AND s.kind = 'check'",
                    (parent_run,),
                )
            ).fetchone()
            if step is None:
                raise ToolError("delegate works only in a task's check")
            done = await (
                await conn.execute(
                    "SELECT count(*) AS n FROM runs WHERE (state->>'parent_run')::bigint = %s"
                    " AND status <> 'cancelled'",
                    (parent_run,),
                )
            ).fetchone()
        lim = await limits.read(self.db)
        if done["n"] >= lim["helpers_per_check"]:
            raise ToolError(
                f"at most {lim['helpers_per_check']} helpers per step; do the rest yourself"
            )
        if await self._cancelled(step["id"]):
            raise ToolError("the task was cancelled")
        # A helper works in the fields of its check: the same domain branches.
        domain = [x for x in step["skills"] or [] if x.get("axis") == "domain"]
        field = [x["name"] for x in domain if x.get("leaf")] or [x["name"] for x in domain[-1:]]
        async with self.db.connection() as conn:
            given = await skills.for_step(conn, "helper", step["project_id"], field)
        system = await self.runner.system_prompt(step["project_id"])
        system += skills.prompt_part(given)
        prompt = HELPER.format(goal=step["goal"], step=step["title"], job=job)
        helper = await self.runner.start(
            step["conversation_id"],
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            exclude=HELPER_EXCLUDE,
            project_id=step["project_id"],
            max_steps=lim["helper_steps"],
            parent=parent_run,
            label=job,
        )
        return helper, lim

    async def _helper_result(self, helper: int, lim: dict) -> dict:
        try:
            status, answer = await self._await_run(helper)
        except asyncio.CancelledError:  # the check was cancelled: so is its helper
            await self.runner.cancel(helper)
            raise
        async with self.db.connection() as conn:
            saved = await (
                await conn.execute(
                    "SELECT id FROM queries WHERE run_id = %s ORDER BY id", (helper,)
                )
            ).fetchall()
        # The real numbers of the helper's saved queries, for get_query and compute:
        # the model must not guess them from the text.
        return {
            "run_id": helper,
            "status": status,
            "result": _cut(answer, lim["result_chars"]),
            "queries": [q["id"] for q in saved],
        }

    async def _await_run(self, run_id: int) -> tuple[str, str | None]:
        """Wait for a run to end; a paused run is waited for until it is resumed or cancelled."""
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

    async def correct(self, task_id: int, text: str) -> list[dict]:
        """The owner's correction to a running task (Prophet_v2#278): every step that
        starts after it reads it with the goal. TaskError when the task is not
        running or has too many."""
        text = (text or "").strip()
        if not text:
            raise TaskError("empty_correction")
        if len(text) > CORRECTION_MAX:
            raise TaskError("correction_too_long")
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "UPDATE tasks SET corrections = corrections || %s"
                    " WHERE id = %s AND status = 'running'"
                    " AND jsonb_array_length(corrections) < %s RETURNING corrections",
                    (
                        Jsonb([{"text": text, "at": datetime.now(UTC).isoformat()}]),
                        task_id,
                        CORRECTIONS_MAX,
                    ),
                )
            ).fetchone()
            if row is None:
                task = await (
                    await conn.execute(
                        "SELECT status, jsonb_array_length(corrections) AS n FROM tasks"
                        " WHERE id = %s",
                        (task_id,),
                    )
                ).fetchone()
                if task is None:
                    raise TaskError("no_such_task")
                if task["status"] != "running":
                    raise TaskError("task_not_running")
                raise TaskError("too_many_corrections")
        log.info("task %s: the owner corrected it", task_id)
        return row["corrections"]

    async def _corrections(self, task_id: int) -> str:
        """The owner's corrections so far, for a step that starts now."""
        async with self.db.connection() as conn:
            row = await (
                await conn.execute("SELECT corrections FROM tasks WHERE id = %s", (task_id,))
            ).fetchone()
        given = (row or {}).get("corrections") or []
        if not given:
            return ""
        return CORRECTIONS.format(corrections="\n".join(f"- {c['text']}" for c in given))

    async def _answers(self, task: dict) -> str:
        """The owner's answers so far in this task, for steps that start now."""
        async with self.db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT q.question, q.answer FROM questions q JOIN runs r ON r.id = q.run_id"
                    " WHERE r.conversation_id = %s AND q.status = 'answered' ORDER BY q.id",
                    (task["conversation_id"],),
                )
            ).fetchall()
        return "\n".join(f"- Q: {r['question']}\n  A: {r['answer']}" for r in rows)

    async def _audit(self, task: dict) -> list[str]:
        """Checks in code over the finished checks (`prophet/audit.py`)."""
        conv = task["conversation_id"]
        async with self.db.connection() as conn:
            steps = await (
                await conn.execute(
                    "SELECT s.position, s.title, s.instructions, s.result, s.run_id, r.started_at"
                    " FROM task_steps s LEFT JOIN runs r ON r.id = s.run_id"
                    " WHERE s.task_id = %s AND s.kind = 'check' ORDER BY s.position",
                    (task["id"],),
                )
            ).fetchall()
            saved = await (
                await conn.execute(
                    "SELECT q.id, q.sql, q.rows, q.row_count, q.run_id,"
                    " (r.state->>'parent_run')::bigint AS parent"
                    " FROM queries q JOIN runs r ON r.id = q.run_id WHERE r.conversation_id = %s",
                    (conv,),
                )
            ).fetchall()
            asked = await (
                await conn.execute(
                    "SELECT q.question, q.answer, q.answered_at, q.run_id,"
                    " (r.state->>'parent_run')::bigint AS parent"
                    " FROM questions q JOIN runs r ON r.id = q.run_id"
                    " WHERE r.conversation_id = %s AND q.status = 'answered' ORDER BY q.id",
                    (conv,),
                )
            ).fetchall()
            # Helpers that ended at their step limit (agent._out_of_steps).
            cut = await (
                await conn.execute(
                    "SELECT id, (state->>'parent_run')::bigint AS parent FROM runs"
                    " WHERE conversation_id = %s AND state ? 'parent_run'"
                    " AND status = 'failed' AND (error LIKE 'the limit of %%'"
                    " OR error LIKE 'the model twice gave no complete answer%%') ORDER BY id",
                    (conv,),
                )
            ).fetchall()
            plan = await (
                await conn.execute(
                    "SELECT run_id FROM task_steps WHERE task_id = %s AND kind = 'plan'",
                    (task["id"],),
                )
            ).fetchone()
        position = {s["run_id"]: s["position"] for s in steps if s["run_id"]}
        if plan and plan["run_id"]:
            position[plan["run_id"]] = 0

        def owner(row) -> int | None:  # the step of a run or of its helper
            return position.get(row["run_id"], position.get(row["parent"]))

        queries = {q["id"]: q for q in saved}
        found = [
            {
                **s,
                "query_ids": [q["id"] for q in saved if owner(q) == s["position"]],
                "rewritten": "(result written by a separate run #" in (s["result"] or ""),
                "helpers_cut": [h["id"] for h in cut if position.get(h["parent"]) == s["position"]],
            }
            for s in steps
        ]
        answers = [{**a, "position": owner(a)} for a in asked]
        goal, excluded = task["goal"], None
        if task.get("goal_role"):
            # A goal's task text names both of the goal's periods and quotes
            # earlier reports: the period this task must cover is the one it may see.
            async with self.db.connection() as conn:
                g = await (
                    await conn.execute(
                        "SELECT search_from, search_to, holdout_from, holdout_to FROM goals"
                        " WHERE id = %s",
                        (task["goal_id"],),
                    )
                ).fetchone()
            search = (g["search_from"], g["search_to"])
            holdout = (g["holdout_from"], g["holdout_to"])
            (a, b), excluded = (
                (holdout, search) if task["goal_role"] == "judge" else (search, holdout)
            )
            goal = f"{a:%Y-%m-%d} to {b:%Y-%m-%d}"
        year = audit.year_of(goal, default=task["created_at"].year)
        return audit.findings(goal, found, queries, answers, year, excluded)

    async def _skill_list(self, task: dict) -> str:
        """The domain skills the planner may give steps, as a part of its prompt."""
        async with self.db.connection() as conn:
            listed = await skills.catalog(conn, task["project_id"])
            own = await skills.project_skills(conn, task["project_id"])
        if not listed:
            return ""
        lines = "\n".join(
            f"- {s['name']}: {s['summary']}" + (f" (adds to {s['parent']})" if s["parent"] else "")
            for s in listed
        )
        named = ", ".join(f'"{x}"' for x in own)
        default = f"; then the project's skills {named} are used" if own else ""
        return PLAN_SKILLS.format(default=default, lines=lines, most=skills.BRANCHES_MAX)

    # ---- storage ----------------------------------------------------------

    async def _task(self, task_id: int) -> dict:
        async with self.db.connection() as conn:
            return await (
                await conn.execute("SELECT * FROM tasks WHERE id = %s", (task_id,))
            ).fetchone()

    async def _cancelled(self, task_id: int) -> bool:
        return (await self._task(task_id))["status"] == "cancelled"

    async def _close_steps(self, task_id: int, status: str) -> None:
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE task_steps SET status = %s"
                " WHERE task_id = %s AND status IN ('pending', 'running')",
                (status, task_id),
            )

    async def _end(
        self, task_id: int, status: str, report: str | None = None, error: str | None = None
    ) -> None:
        if status != "done":
            await self._close_steps(task_id, status)
        async with self.db.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "UPDATE tasks SET status = %s, report = %s, error = %s, finished_at = now()"
                    " WHERE id = %s AND status = 'running'",
                    (status, report, error, task_id),
                )
                ended = cur.rowcount == 1
                quiet = (
                    ended
                    and (
                        await (
                            await conn.execute(
                                "SELECT goal_id IS NOT NULL AS quiet FROM tasks WHERE id = %s",
                                (task_id,),
                            )
                        ).fetchone()
                    )["quiet"]
                )
                if ended and not quiet:
                    text = (
                        f"Report on task #{task_id}:\n\n{report}"
                        if report
                        else f"Task #{task_id} failed: {error}"
                    )
                    project = await (
                        await conn.execute(
                            "SELECT p.name, p.conversation_id FROM tasks t"
                            " JOIN projects p ON p.id = t.project_id WHERE t.id = %s",
                            (task_id,),
                        )
                    ).fetchone()
                    # The report goes to the project's chat; the main chat gets a pointer.
                    await conn.execute(
                        "INSERT INTO messages (conversation_id, role, content, channel, task_id)"
                        " VALUES (%s, 'assistant', %s, 'prophet', %s)",
                        (
                            project["conversation_id"] if project else MAIN_CONVERSATION,
                            text,
                            task_id,
                        ),
                    )
                    if project:
                        done = "is done" if report else "failed"
                        await conn.execute(
                            "INSERT INTO messages (conversation_id, role, content, channel)"
                            " VALUES (%s, 'assistant', %s, 'prophet')",
                            (
                                MAIN_CONVERSATION,
                                f'Task #{task_id} in the project "{project["name"]}" {done}: '
                                "the report is in the project's chat.",
                            ),
                        )
        if ended:
            await self._ended(task_id)


def delegate_tool(tasks: TaskRunner) -> Tool:
    """Lets a task's check hand one narrow job to a helper with a fresh context."""

    async def run(args: dict, ctx) -> dict:
        job = args["job"].strip()
        if not 20 <= len(job) <= 4000:
            raise ToolError("job: from 20 to 4000 characters")
        return await tasks.delegate(ctx.run_id, job)

    return Tool(
        DELEGATE,
        "Hand one narrow job of this step to a helper agent with a fresh context and wait "
        "for its result (with query numbers). Several delegate calls in one answer run at "
        "the same time. The helper sees the task's goal and the job text only, so write "
        "the job completely: columns, period, definitions, what to compare. The step's "
        "prompt says how many helpers it may start.",
        {
            "type": "object",
            "properties": {"job": {"type": "string", "description": "the job, complete"}},
            "required": ["job"],
        },
        run,
        concurrent=True,
    )


def _owner_text(run: dict | None) -> str:
    """The owner's message this run answers, or "" when there is none."""
    state = (run or {}).get("state") or {}
    messages, at = state.get("messages") or [], state.get("question")
    if isinstance(at, int) and 0 <= at < len(messages):
        content = messages[at].get("content")
        return content if isinstance(content, str) else str(content or "")
    return ""


def start_task_tool(tasks: TaskRunner) -> Tool:
    """Lets Prophet turn a big request in the chat into a task."""

    async def run(args: dict, ctx) -> dict:
        goal = args["goal"].strip()
        if not 10 <= len(goal) <= 4000:
            raise ToolError("goal: from 10 to 4000 characters")
        async with ctx.db.connection() as conn:
            run = await (
                await conn.execute(
                    "SELECT project_id, state FROM runs WHERE id = %s", (ctx.run_id,)
                )
            ).fetchone()
            project_id = run["project_id"] if run else None  # the chat's own project
            if args.get("project"):
                named = await projects.by_name(conn, args["project"])
                # Another project only when the owner named it ("по <проект>: …"): the
                # model alone moved a WhatsApp task from the main chat into
                # Production (task #86).
                if named["id"] != project_id:
                    if named["name"].casefold() not in _owner_text(run).casefold():
                        raise ToolError(
                            f'the owner did not name the project "{named["name"]}": leave '
                            "project out, and the task stays in this chat"
                        )
                    project_id = named["id"]
        kind = args.get("kind") or None  # None: the project's default kind
        if kind not in (None, "auto", "analysis", "general", "swarm", "development"):
            raise ToolError('kind: "auto", "analysis", "general", "swarm" or "development"')
        files = args.get("files") or None
        if files is not None and (
            not isinstance(files, list) or not all(isinstance(f, str) for f in files)
        ):
            raise ToolError('files: a list such as ["mac:/Users/me/Work/project"]')
        if files is None and kind == "general" and (named := await tasks.named_files(goal)):
            # Task #86: 98 chats named in the goal's text, no files, so the task saw
            # only its text and read the chats one by one in a single step.
            raise ToolError(
                f"the goal names {', '.join(named[:3])} but files is empty, so the task "
                "would read none of it. Give in files the full path of each file the goal is "
                f'about, every one of them ("node:/full/path", at most {FILES_MAX}); give the '
                "folder only when the goal is about every file in it (a folder is read whole)"
            )
        if files and kind != "development" and ctx.run_id not in tasks.asked_lines:
            # Task #89: 98 chats read from 2024 for a period of three weeks, though
            # the description says how to give lines. Asked once per run, naming
            # every long file (run #3132 heard "5 are long" with 3 names, and asked
            # again) and reminding that short files can have lines too.
            try:
                whole = await tasks.whole_files(files)
            except TaskError as exc:
                raise ToolError(str(exc)) from None
            long = sorted((w for w in whole if w[1] > LONG_FILE), key=lambda w: -w[1])
            if long:
                tasks.asked_lines.add(ctx.run_id)
                shown = ", ".join(f"{name}: {n} lines" for name, n in long[:LONG_SHOWN])
                more = f" and {len(long) - LONG_SHOWN} more" if len(long) > LONG_SHOWN else ""
                raise ToolError(
                    f"{len(whole)} files are given whole ({sum(n for _, n in whole)} lines in "
                    f"all); {len(long)} of them are long: {shown}{more}. If the goal is about "
                    "part of each (a period, one client, a section), find with run_command "
                    "(grep -n, one command for all files) the line where that part starts in "
                    "every file, short ones too, and give each as node:/full/path:first-last "
                    "(or :first- to the end): the task then reads only those lines. If every "
                    "line is meant, call start_task again unchanged."
                )
        try:
            task_id = await tasks.create(goal, project_id, kind=kind, files=files)
        except TaskError as exc:
            raise ToolError(str(exc)) from None
        return {
            "task_id": task_id,
            "note": "the task started and runs in the background; its card with live status "
            "is in this chat and the report comes here. Tell the owner its number and that "
            "it is running: the work is not done yet, so do not say it is",
        }

    return Tool(
        "start_task",
        "Start a task for a big goal that needs a plan and several checks "
        "(for example, find the causes or early signs of a problem). The task runs in the "
        "background: a plan of hypotheses, a check of each, a reviewer, a report to this "
        "chat. Do not use it for simple questions.",
        {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "the goal in the owner's words"},
                "project": {
                    "type": "string",
                    "description": "only when the owner named a project for the task; "
                    "otherwise leave it out and the task stays in this chat",
                },
                "kind": {
                    "type": "string",
                    "enum": ["auto", "analysis", "general", "swarm", "development"],
                    "description": "only when the owner named it: analysis (numbers from data "
                    "sources), general (work over texts, notes, files), swarm (only when the "
                    "owner asks for many agents or a swarm on one goal: they work alone from "
                    "different angles, then check each other's claims), development (when "
                    "the owner asks to write or change a program, a script or code and wants "
                    "it built and checked as a task: files is then the one folder it works "
                    "in, granted for writing) or auto (code chooses); otherwise leave it "
                    "out and the project's default is used",
                },
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "files or folders to read, as node:/full/path, each in a "
                    "folder the owner granted (list_files without arguments shows them); "
                    f"at most {FILES_MAX}; makes the task General. Give them whenever the "
                    "goal is work over files or chats in a folder: the full path of each "
                    "file to read (not just names in the goal); the folder only when every "
                    "file in it is to be read. When only part of a long file matters (a "
                    "period, one client, one section), add its lines as "
                    "node:/full/path:first-last (or :first- to the end), found first with "
                    "run_command (grep -n) or search_files: the task reads only those lines",
                },
            },
            "required": ["goal"],
        },
        run,
    )


async def _get_query(args: dict, ctx) -> dict:
    from prophet.evidence import model_view

    query_id = args["query_id"]
    if type(query_id) is not int:
        raise ToolError("query_id: a number")
    async with ctx.db.connection() as conn:
        q = await (
            await conn.execute(
                "SELECT id, sql, columns, rows, row_count FROM queries WHERE id = %s", (query_id,)
            )
        ).fetchone()
    if q is None:
        raise ToolError(
            f"no query #{query_id}: use only query numbers from tool results"
            ' (a helper\'s are in its "queries"), never guess the next number'
        )
    view = model_view(q["id"], q["columns"], q["rows"], q["row_count"], q["sql"])
    return {"sql": q["sql"], **view}


GET_QUERY = Tool(
    "get_query",
    "Open a saved query by its number: its SQL and the first rows of its result.",
    {
        "type": "object",
        "properties": {"query_id": {"type": "integer"}},
        "required": ["query_id"],
    },
    _get_query,
)
