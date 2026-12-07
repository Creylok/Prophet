"""Development: a script or a change to code in one folder, built step by step
and accepted only by commands that pass.

A Development task works in one folder the owner granted for writing (its
workspace, given as the task's one file "node:/path"). The order of the work
is fixed here, in code; the models fill it in:

1. plan:    one run (the role Plan) looks at the folder and answers with JSON
            (validated here): steps, each with a check, a shell command that
            exits 0 when the step is done, and one test for the whole work;
2. steps:   one at a time, as checks run (they change the same files): the
            step's run writes and changes files and runs commands in the
            workspace, with fresh generations when its steps or context run
            out. Then the code runs the step's check, read-only, in the
            node's sandbox, without a card. When it fails, the step is done
            again with the check's output, at most "Redos after the step
            judge" times; a check that still fails is kept as failed, and the
            next steps go on. A step that shows its check is broken ("Check
            broken:") gets the planner (role dev_plan) to look at the check
            once; a corrected one is run at once and replaces it;
3. test:    the code runs the whole work's test the same way;
4. review:  one run (the role Review) reads the changed files against the goal
            and the checks' outputs, and may run read-only commands; it ends
            with "Verdict: fix" or "Verdict: done";
5. fixes:   on "Verdict: fix", one step (the role of the steps) fixes what the
            review found, accepted by the whole work's test like a step by its
            check (task #111: the review found the page ignored the data and
            the task ended there);
6. report:  one run (the role Report) writes what was built, the files, how to
            run it and what is known not to work. The outputs of the checks
            are put under it by the code, word for word, so a check the
            report calls green while it failed shows.

Each part has its own model role (Settings → Models, and per project):
Development: plan, steps, review, report; one not set takes the model of the
general role (Plan, Checks, Review, Report), `models.FALLBACK`.

Writing, the network and approvals are those of any run of the project's chat
(`commands.py`): a writing command waits for the owner's card unless the chat
is in Auto, the network always asks but for package installs in Auto. A check
never writes and never has the network. Nothing here knows a language or a
domain: the plan's commands come from the goal and the folder.

To remove the kind, drop this module, its branch in `TaskRunner._work`,
"development" in `general.KINDS` and the start_task / New task options;
migration 0091 only widens a CHECK.
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime

from psycopg.types.json import Jsonb

CHECK_CHARS = 1000  # a check is one command line
CHECK_TIMEOUT = 300  # seconds a check may run, at most the owner's "Longest command"
DESIGN_CHARS = 6000  # characters of the planner's design each step, fix and review see
OUTPUT_SHOWN = 3000  # characters of a check's output a step, the review and the report see
NO_MODEL = "(no model)"

PLAN = """\
The owner's goal:
{goal}

The workspace: the folder {node}:{path}. Everything is made and changed in \
it. Look at it first (list_files, read_file, read-only commands with \
run_command and path {path}) to see what is there.

Plan the work as at most {max_steps} steps done one after another. Each step \
makes one part work and has a check: one shell command, run in the workspace \
after the step, that exits 0 only when that part works (a test, the program \
run on a small example with its output checked, a syntax check for a \
start). A check runs read-only: it must not write files in the workspace, \
need the network or wait for input, and it ends within a few minutes. Only \
$TMPDIR is writable, a private folder that is emptied after: write test \
output there by its name ("$TMPDIR/out.html", \
d=$(mktemp -d "$TMPDIR/c.XXXXXX"); a bare `mktemp` may pick a folder the \
check cannot write). Give one test too: a \
command that checks the whole work at the end, the same way. Every \
requirement of the goal that can be measured (how fast, how much memory, \
how big an input, an exact output format, a count) is checked by a step's \
check or by the test, on an input of that size (made under $TMPDIR by the \
check itself), with a limit such as `timeout 10`: a requirement no check \
measures is not met.

The steps are done by a model that sees only your plan and the files, so \
say how, not only what. First "design": the files, the functions or \
commands with their arguments and what they return, the data structures, \
the algorithm in a few lines with what must always hold (for example "every \
recursive call works on a strictly smaller part"), and the traps known for \
this kind of work. Then for each step "instructions": what to build, how, \
step by step, the edge cases to handle (empty input, a missing last newline, \
a very large input, other encodings), and a small example to try by hand \
with its expected output. When the owner's goal already gives a plan, a \
design or a way to do it, that is the owner's decision: keep it, carry its \
details into "design" and the steps' instructions word for word where they \
are concrete, and add only what it leaves open.
{skills}
Answer with JSON only, no explanations, for example:
{{"design": "rename.py: main(argv) reads EXIF dates ...", "steps": \
[{{"title": "short", "instructions": "what to build and how, edge cases, a \
small example", "check": "python3 rename.py --help"}}], "test": "python3 \
rename.py --dry-run samples | grep -q 'IMG_1.jpg -> 2026-01-02'"}}
"""

PLAN_FINISH = (
    "Tools are no longer available. Answer only with the JSON plan in the format "
    '{"design": "...", "steps": [{"title": "...", "instructions": "...", "check": "..."}], '
    '"test": "..."}, '
    "at most {max_steps} steps, each check one read-only shell command that exits 0 when "
    "the step works (it may write only under $TMPDIR, by name); no explanations."
)

STEP = """\
The owner's goal:
{goal}

The workspace: the folder {node}:{path}. Write and change files only there \
(write_file, edit_file, make_folder; run_command with path {path}).

The plan (steps in order, with their checks):
{plan}
{design}
What the earlier steps did:
{before}

Your step, {k} of {n}: {title}
{instructions}

When you are done, the code runs this check in the workspace, read-only \
(only $TMPDIR is writable there): `{check}`. It must exit 0. Run it \
yourself first, and run what you write: fix what fails before you answer. \
Keep the earlier steps working. The check is fixed by the plan: if it fails \
for a reason in the check itself or its sandbox and not in your files (your \
code works when you run it another way), do not try to get around the \
sandbox; stop and say so in your answer, with what shows it, in a line \
starting with "Check broken:" (the planner then looks at the check). End \
with an answer starting with the word "Result": what you made or changed (files), \
how it is run, and the check's last output."""

REDO = """

---
The code ran the check after your work and it failed (exit {code}):
{output}
Fix it: find the cause, change the files, run the check yourself until it \
passes. If the cause is in the check itself and not in your files, say so \
with what shows it, in a line starting with "Check broken:", and stop. Try \
{attempt} of {attempts}."""

STEP_FINISH = (
    "Tools are no longer available. From what was done above, write the result of this "
    'step only ("{title}"): the files made or changed, how it is run, and the check\'s last '
    'output. Start with the word "Result".'
)

REVIEW = """\
The owner's goal:
{goal}

The workspace: the folder {node}:{path}.
{design}
What the steps did:
{steps}

The checks, run by the code (outputs as they were):
{checks}

You are the reviewer. Read the files the steps made or changed (list_files, \
read_file; read-only commands with run_command and path {path} if useful) and \
compare them with the goal. Look for: parts of the goal not done; a check \
that passes without proving the part works; inputs the code does not handle \
(empty, missing, very large, other encodings or formats); a step that \
breaks an earlier one; anything that deletes or overwrites the owner's \
files without being asked. Do not change files. Result, starting with the \
word "Result", in three parts: "Works:" with what shows it, "Problems:" each \
with the file and line, "Not checked:" what no check covers. End with one \
line: "Verdict: fix" when a problem needs the files changed (the goal not \
met, wrong results), else "Verdict: done"."""

FIX = """\
The owner's goal:
{goal}

The workspace: the folder {node}:{path}. Write and change files only there \
(write_file, edit_file, make_folder; run_command with path {path}).

The plan (steps in order, with their checks):
{plan}
{design}
What the steps did:
{steps}

The reviewer read the work and found problems:
{review}

Fix the problems the reviewer lists under "Problems" that need the files \
changed; leave what is only "Not checked". Keep every step's check \
passing. When you are done, the code runs the test of the whole work, \
read-only (only $TMPDIR is writable there): `{check}`. It must exit 0. Run \
it yourself first. The test is fixed by the plan: if it fails for a reason \
in the test itself and not in your files, say so with what shows it, in a \
line starting with "Check broken:", and stop. End with an answer starting \
with the word "Result": each problem, fixed (how) or not (why), and the \
test's last output."""

FIX_TITLE = "Fixes from the review"

RECHECK = """\
The owner's goal:
{goal}

The workspace: the folder {node}:{path}.

You made the plan. {what} is this check: `{check}`
It runs in the workspace read-only, in the node's sandbox: it must not write \
files in the workspace, need the network or wait for input; only $TMPDIR is \
writable, by name (d=$(mktemp -d "$TMPDIR/c.XXXXXX")).

After the work, the code ran it and it failed (exit {code}):
{output}

The step that did the work says the cause is in the check, not in its files:
{result}

Look at the files and run read-only commands (run_command with path {path}) \
to see who is right. If the check is wrong, give a corrected one that proves \
the same thing, no weaker (the same requirement, the same sizes and limits). \
If the check is right, give it unchanged. Answer with JSON only: \
{{"check": "the command"}}"""

RECHECK_FINISH = (
    "Tools are no longer available. Answer only with JSON: "
    '{"check": "one read-only shell command that exits 0 when the work is right"}.'
)

REPORT = """\
The owner's goal:
{goal}

The workspace: the folder {node}:{path}.

What the steps did:
{steps}

The checks, run by the code:
{checks}

The reviewer's remarks:
{review}
{fixes}
Write the report for the owner, in the language of the goal, short: what \
was built or changed and the files; how to run it (the exact command); \
which checks passed and which failed, as the code ran them; what is known \
not to work or was not checked. Do not call a failed check passed."""

FIXED = """
After the review, a step fixed what it could (its result is the last in \
"What the steps did", and the code ran the test again after it): say which \
of the reviewer's problems are fixed and which are left.
"""


def needs_fix(review: str) -> bool:
    """The reviewer's last verdict line asks for a change of the files."""
    verdicts = re.findall(r"verdict\W*(fix|done)", review or "", re.I)
    return bool(verdicts) and verdicts[-1].lower() == "fix"


def check_broken(result: str) -> bool:
    """The step's answer says its check, not its work, is wrong (STEP, REDO, FIX)."""
    return bool(re.search(r"check broken\s*:", result or "", re.I))


def parse_check(answer: str) -> str | None:
    """The command of the planner's {"check": ...} answer, or None."""
    text = (answer or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(text[start : end + 1])
        return _command(data.get("check"), "the check")
    except (ValueError, AttributeError):  # PlanError is a ValueError
        return None


class PlanError(ValueError):
    pass


def parse_plan(answer: str, max_steps: int) -> dict:
    """The plan from the planner's answer: {"design", "steps": [{title,
    instructions, check}], "test"}; a plan without a design has "" there.
    PlanError says what is wrong."""
    text = (answer or "").strip()
    if m := re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL):
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise PlanError("the plan is not JSON")
    try:
        data = json.loads(text[start : end + 1])
    except ValueError as exc:
        raise PlanError(f"the plan is not valid JSON ({exc})") from None
    steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(steps, list) or not steps:
        raise PlanError('the plan has no "steps"')
    if len(steps) > max_steps:
        raise PlanError(f"{len(steps)} steps; at most {max_steps}")
    out = []
    for i, s in enumerate(steps, start=1):
        if not isinstance(s, dict):
            raise PlanError(f"step {i} is not an object")
        title, instructions, check = s.get("title"), s.get("instructions"), s.get("check")
        if not isinstance(title, str) or not title.strip():
            raise PlanError(f"step {i} has no title")
        if not isinstance(instructions, str) or not instructions.strip():
            raise PlanError(f"step {i} has no instructions")
        out.append(
            {
                "title": " ".join(title.split())[:120],
                "instructions": instructions.strip(),
                "check": _command(check, f"step {i}'s check"),
            }
        )
    test = data.get("test")
    design = data.get("design")
    if isinstance(design, (dict, list)):
        design = json.dumps(design, ensure_ascii=False, indent=1)
    return {
        "steps": out,
        "test": _command(test, "the test") if test else out[-1]["check"],
        "design": design.strip() if isinstance(design, str) else "",
    }


def _command(value, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlanError(f"{what}: one shell command that exits 0 when it works")
    if len(value) > CHECK_CHARS or "\0" in value:
        raise PlanError(f"{what}: at most {CHECK_CHARS} characters")
    return value.strip()


def workspace(task: dict) -> dict:
    """The task's folder: {"node", "path", "root"}."""
    files = task.get("files") or []
    if len(files) != 1 or files[0].get("lines"):
        raise PlanError("a Development task works in one folder")
    return files[0]


def shown(out: dict) -> str:
    """A check's result as a step, the review and the report read it."""
    if out.get("error"):
        return f"not run: {out['error']}"
    text = (out.get("output") or "").strip()
    if len(text) > OUTPUT_SHOWN:
        text = "…" + text[-OUTPUT_SHOWN:]
    state = "passed" if passed(out) else f"FAILED (exit {out.get('exit_code')})"
    if out.get("timed_out"):
        state = "FAILED (stopped: it ran too long)"
    return f"{state}\n{text}" if text else state


def passed(out: dict) -> bool:
    return not out.get("error") and out.get("exit_code") == 0 and not out.get("timed_out")


async def run_check(runner, task: dict, title: str, command: str) -> dict:
    """Run a check in the workspace, read-only, without the network or a card;
    traced as a run of its own ("(no model)") with one run_command span."""
    from prophet import limits as limits_mod
    from prophet.commands import NAME as RUN_COMMAND

    ws = workspace(task)
    lim = task.get("limits") or limits_mod.merge(None)
    timeout = min(CHECK_TIMEOUT, lim["command_seconds"])
    async with runner.db.connection() as conn:
        run = await (
            await conn.execute(
                "INSERT INTO runs (conversation_id, status, model, state, project_id)"
                " VALUES (%s, 'running', %s, %s, %s) RETURNING id",
                (
                    task["conversation_id"],
                    NO_MODEL,
                    Jsonb({"messages": [], "label": f"check: {title}"[:80]}),
                    task["project_id"],
                ),
            )
        ).fetchone()
    args = {"node": ws["node"], "path": ws["path"], "command": command, "timeout": timeout}
    started, t0 = datetime.now(UTC), time.monotonic()
    out, error = None, None
    try:
        if runner.commands is None:
            raise RuntimeError("commands cannot run here")
        node = await runner.commands.node(ws["node"])
        mode = "normal" if node["mode"] == "wild" else node["mode"]  # a check is sandboxed
        out = await runner.commands.run(
            ws["node"], ws["root"], ws["path"], command, False, timeout, False, mode
        )
        if not isinstance(out, dict):
            raise RuntimeError("the node gave no result")
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    await runner.runner._span(
        run["id"],
        0,
        "tool",
        RUN_COMMAND,
        {"arguments": args},
        out,
        started,
        t0,
        error=error,
        node=ws["node"],
    )
    async with runner.db.connection() as conn:
        await conn.execute(
            "UPDATE runs SET status = %s, finished_at = now(), error = %s, steps = 1 WHERE id = %s",
            ("failed" if error else "done", error, run["id"]),
        )
    return {"error": error} if error else out


async def recheck(runner, task: dict, what: str, check: str, out: dict, result: str) -> str | None:
    """The planner (role dev_plan) looks at a check the step says is broken;
    its corrected command, or None when it keeps the check or gives none.
    A run of its own (traced), not a step of the task."""
    from prophet.commands import NAME as RUN_COMMAND
    from prophet.folders import READ_TOOLS
    from prophet.tasks import NO_TASKS, _cut

    ws = workspace(task)
    lim = task.get("limits") or {}
    prompt = RECHECK.format(
        goal=task["goal"],
        node=ws["node"],
        path=ws["path"],
        what=what,
        check=check,
        code=out.get("exit_code"),
        output=shown(out),
        result=_cut(result, lim.get("result_chars", 4000)),
    )
    system = await runner.runner.system_prompt(task["project_id"], code=True)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    key = runner._key(task, f"recheck:{what}")
    run_id = await runner._saved_run(task, key) or await runner.runner.start(
        task["conversation_id"],
        messages,
        exclude=NO_TASKS,
        also=(*READ_TOOLS, RUN_COMMAND),
        project_id=task["project_id"],
        max_steps=lim.get("plan_steps"),
        role="dev_plan",
        label=f"check: {what}"[:80],
        step_key=key,
    )
    _, answer = await runner._await_run(run_id)
    new = parse_check(answer)
    if new is None and answer:  # out of steps or not JSON: once more, without tools
        history = await runner._messages(run_id)
        history.append({"role": "user", "content": RECHECK_FINISH})
        again = await runner._saved_run(task, f"{key}:finish") or await runner.runner.start(
            task["conversation_id"],
            history,
            use_tools=False,
            exclude=NO_TASKS,
            project_id=task["project_id"],
            question=1,
            role="dev_plan",
            label=f"check: {what}"[:80],
            step_key=f"{key}:finish",
        )
        _, answer = await runner._await_run(again)
        new = parse_check(answer)
    return new if new and new != check else None


async def work(runner, task: dict) -> None:
    """Run a Development task (`runner` is the TaskRunner)."""
    from prophet.commands import NAME as RUN_COMMAND
    from prophet.folders import READ_TOOLS, WRITE_TOOLS
    from prophet.tasks import TaskError, _cut, stub

    lim = task["limits"]
    try:
        ws = workspace(task)
    except PlanError as exc:
        raise TaskError(str(exc)) from None
    node, path = ws["node"], ws["path"]
    max_steps = lim["max_checks"]
    reading = (*READ_TOOLS, RUN_COMMAND)

    def plan_problem(status: str, answer: str | None) -> str | None:
        if status != "done" or stub(answer):
            return "it gave no plan"
        try:
            parse_plan(answer, max_steps)
        except PlanError as exc:
            return str(exc)
        return None

    answer = await runner._step(
        task,
        "plan",
        "Plan",
        PLAN.format(
            goal=task["goal"],
            node=node,
            path=path,
            max_steps=max_steps,
            skills=await runner._skill_list(task),
        ),
        also=reading,
        problem=plan_problem,
        role="dev_plan",
        finish=PLAN_FINISH.replace("{max_steps}", str(max_steps)),
    )
    try:
        plan = parse_plan(answer, max_steps)
    except PlanError as exc:
        raise TaskError(f"{exc}; the planner's answer is saved in the plan step") from None
    steps = plan["steps"]
    n = len(steps)
    async with runner.db.connection() as conn:
        for i, s in enumerate(steps, start=1):
            await conn.execute(
                "INSERT INTO task_steps (task_id, position, kind, title, instructions, status)"
                " VALUES (%s, %s, 'check', %s, %s, 'pending')"
                " ON CONFLICT (task_id, position) DO NOTHING",  # a resumed task has them
                (task["id"], i, s["title"], f"{s['instructions']}\n\nCheck: {s['check']}"),
            )

    design = (
        "\nThe design, from the planner (follow it; where a check shows it wrong, "
        "do what works and say in your result what differs and why):\n"
        + _cut(plan["design"], DESIGN_CHARS)
        + "\n"
        if plan["design"]
        else ""
    )

    def overview() -> str:
        return "\n".join(
            f"{i}. {s['title']} (check: {s['check']})" for i, s in enumerate(steps, start=1)
        )

    def step_problem(status: str, answer: str | None) -> str | None:
        if stub(answer) or "result" not in (answer or "").lower():
            return "no result"
        return None

    done: list[str] = []  # each step's result, cut
    checks: list[str] = []  # each check as the code ran it
    attempts = lim["judge_redos"] + 1

    async def accept(title, position, instructions, build, check, what, check_title):
        """Run a step until `check` passes, at most `attempts` times (the
        check's output goes back to it). When the step says the check itself
        is broken, the planner looks at it once and may give a corrected one,
        run at once (task #114: `seq 30>s` in a read-only check). Returns the
        step's answer, the check's last result, the check, and the old check
        when it was replaced."""
        prompt, result, out, old = build(check), "", {}, None
        for attempt in range(1, attempts + 1):
            result = await runner._step(
                task,
                "check",
                title,
                prompt,
                position=position,
                instructions=instructions,
                also=(*READ_TOOLS, *WRITE_TOOLS, RUN_COMMAND),
                problem=step_problem,
                finish=STEP_FINISH,
                role="dev_step",
            )
            out = await run_check(runner, task, check_title, check)
            if passed(out) or out.get("error"):
                break
            if old is None and check_broken(result):
                new = await recheck(runner, task, what, check, out, result)
                if new:
                    old, check = check, new
                    out = await run_check(runner, task, check_title, check)
                    if passed(out) or out.get("error"):
                        break
            if attempt < attempts:
                prompt = build(check) + REDO.format(
                    code=out.get("exit_code"),
                    output=shown(out),
                    attempt=attempt + 1,
                    attempts=attempts,
                )
        return result, out, check, old

    def replaced(old: str | None) -> str:
        return (
            f" (the planner replaced the check `{old}`, which the step showed broken)"
            if old
            else ""
        )

    for k, s in enumerate(steps, start=1):
        before = "\n\n".join(done) or "(this is the first step)"

        def build(check: str, k=k, s=s, before=before) -> str:
            return STEP.format(
                goal=task["goal"],
                node=node,
                path=path,
                plan=overview(),
                before=before,
                k=k,
                n=n,
                title=s["title"],
                instructions=s["instructions"],
                check=check,
                design=design,
            )

        result, out, check, old = await accept(
            s["title"], k, s["instructions"], build, s["check"], f"step {k}", s["title"]
        )
        if old:
            s["check"] = check
            if plan["test"] == old:  # a plan without a test tests with the last check
                plan["test"] = check
            async with runner.db.connection() as conn:
                await conn.execute(
                    "UPDATE task_steps SET instructions = %s WHERE task_id = %s AND position = %s",
                    (f"{s['instructions']}\n\nCheck: {check}", task["id"], k),
                )
        line = f"Step {k} check `{s['check']}`{replaced(old)}: {shown(out)}"
        checks.append(line)
        if not passed(out):
            await runner._set_step(task["id"], k, "failed", f"{result}\n\nCheck: {shown(out)}")
        done.append(f"Step {k}. {s['title']}\n{_cut(result, lim['result_chars'])}\n{line}")

    test = await run_check(runner, task, "the whole work", plan["test"])
    checks.append(f"Test of the whole work `{plan['test']}`: {shown(test)}")
    everything, checked = "\n\n".join(done), "\n\n".join(checks)

    def review_problem(status: str, answer: str | None) -> str | None:
        return "no result" if stub(answer) or "result" not in (answer or "").lower() else None

    review = await runner._step(
        task,
        "review",
        "Review",
        REVIEW.format(
            goal=task["goal"],
            node=node,
            path=path,
            design=design,
            steps=everything,
            checks=checked,
        ),
        position=n + 1,
        also=reading,
        problem=review_problem,
        role="dev_review",
    )
    fixes, last = "", n + 2
    if needs_fix(review):
        # One round of fixes from the review, accepted by the test of the whole work.
        def build_fix(check: str) -> str:
            return FIX.format(
                goal=task["goal"],
                node=node,
                path=path,
                plan=overview(),
                design=design,
                steps=everything,
                review=_cut(review, lim["result_chars"]),
                check=check,
            )

        result, out, plan["test"], old = await accept(
            FIX_TITLE,
            n + 2,
            "What the review found, fixed; then the test of the whole work.",
            build_fix,
            plan["test"],
            "the test of the whole work",
            "the whole work, after the fixes",
        )
        line = (
            f"Test of the whole work after the fixes `{plan['test']}`{replaced(old)}: {shown(out)}"
        )
        checks.append(line)
        if not passed(out):
            await runner._set_step(task["id"], n + 2, "failed", f"{result}\n\nCheck: {shown(out)}")
        done.append(f"{FIX_TITLE}\n{_cut(result, lim['result_chars'])}\n{line}")
        everything, checked = "\n\n".join(done), "\n\n".join(checks)
        fixes, last = FIXED, n + 3
    report = await runner._step(
        task,
        "report",
        "Report",
        REPORT.format(
            goal=task["goal"],
            node=node,
            path=path,
            steps=everything,
            checks=checked,
            review=review,
            fixes=fixes,
        ),
        position=last,
        use_tools=False,
        role="dev_report",
    )
    report = report.strip() + "\n\n---\nChecks, as the code ran them:\n\n" + checked
    await runner._end(task["id"], "done", report=report)
