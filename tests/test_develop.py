"""Task kind Development: steps accepted by check commands the code runs."""

import json

import pytest
from fake_ollama import FakeOllama, say
from test_tasks import tool_names, wait_task

from prophet import develop

PLAN = json.dumps(
    {
        "design": "parse.py: count(path) -> int, lines split on b'\\n'.",
        "steps": [
            {
                "title": "Parser",
                "instructions": "Write parse.py.",
                "check": "python3 -m py_compile parse.py",
            },
            {
                "title": "Run it",
                "instructions": "Add main.",
                "check": "python3 parse.py sample.txt",
            },
        ],
        "test": "python3 parse.py sample.txt | grep -q 3",
    }
)


class FakeCommands:
    """Commands on a node as the task's checks see them: scripted results."""

    def __init__(self, results):
        self.results = list(results)
        self.ran: list[tuple] = []

    async def node(self, name):
        if name != "mac":
            from prophet.tools import ToolError

            raise ToolError(f"no node {name!r}")
        return {"id": 1, "mode": "wild"}

    async def run(self, node, root, cwd, command, write, timeout, network=False, mode="safe"):
        self.ran.append((node, cwd, command, write, network, mode))
        return self.results.pop(0)


class FakeFolders:
    async def root_for(self, node, path, write=False):
        from prophet.tools import ToolError

        if not write or not path.startswith("/w"):
            raise ToolError(f"{path} is not in a folder granted for writing")
        return "/w", path

    async def granted(self, node=None, write=False):
        return []


def ok(output=""):
    return {"exit_code": 0, "output": output, "timed_out": False}


def fail(output):
    return {"exit_code": 1, "output": output, "timed_out": False}


def _client(make_client, fake, results):
    client = make_client(fake)
    tasks = client.app.state.tasks
    tasks.commands = FakeCommands(results)
    tasks.folders = FakeFolders()
    return client, tasks


def test_a_development_task_redoes_a_step_until_its_check_passes(make_client):
    fake = FakeOllama(
        models=("qwen:27b", "coder:32b"),
        replies=[
            say(PLAN),
            say("Result: parse.py written."),
            say("Result: main added."),
            say("Result: main fixed, it prints 3."),
            say("Result: Works: both checks. Problems: none. Not checked: big files."),
            say("Built parse.py; run python3 parse.py <file>."),
        ],
    )
    client, tasks = _client(make_client, fake, [ok(), fail("NameError: main"), ok("3"), ok("3")])
    # Code work has its own model; the other parts take the general roles'.
    assert client.put("/api/settings/models", json={"dev_step": "coder:32b"}).is_success
    started = client.post(
        "/api/tasks", json={"goal": "count lines", "kind": "development", "files": ["mac:/w/p"]}
    )
    assert started.is_success, started.text
    task = wait_task(client, started.json()["task_id"])
    assert task["status"] == "done", task
    assert [c["model"] for c in fake.chats] == [
        "qwen:27b",
        "coder:32b",
        "coder:32b",
        "coder:32b",
        "qwen:27b",
        "qwen:27b",
    ]
    # Checks ran read-only, without the network, sandboxed even on a wild node.
    assert tasks.commands.ran == [
        ("mac", "/w/p", "python3 -m py_compile parse.py", False, False, "normal"),
        ("mac", "/w/p", "python3 parse.py sample.txt", False, False, "normal"),
        ("mac", "/w/p", "python3 parse.py sample.txt", False, False, "normal"),
        ("mac", "/w/p", "python3 parse.py sample.txt | grep -q 3", False, False, "normal"),
    ]
    # The step writes and runs code; the redo is told what failed.
    step = fake.chats[1]
    assert {"write_file", "edit_file", "run_command", "read_file"} <= tool_names(step)
    assert "start_task" not in tool_names(step)
    # Every step sees the planner's design.
    assert "count(path) -> int" in step["messages"][-1]["content"]
    # Code work gets the code rules, not the SQL and memory rules of the chat.
    rules = step["messages"][0]["content"]
    assert "working on code" in rules and "query number" not in rules
    redo = fake.chats[3]["messages"][-1]["content"]
    assert "failed (exit 1)" in redo and "NameError: main" in redo and "Try 2 of 2" in redo
    # The report ends with the checks as the code ran them.
    assert task["report"].startswith("Built parse.py")
    assert "Step 2 check `python3 parse.py sample.txt`: passed" in task["report"]
    assert "Test of the whole work" in task["report"]


def test_a_check_that_keeps_failing_is_reported_as_failed(make_client):
    one = json.dumps({"steps": [{"title": "S", "instructions": "x", "check": "make test"}]})
    fake = FakeOllama(
        replies=[
            say(one),
            say("Result: done."),
            say("Result: done again."),
            say("Result: Problems: tests fail."),
            say("It does not work yet."),
        ]
    )
    client, _ = _client(make_client, fake, [fail("1 failed"), fail("1 failed"), fail("1 failed")])
    r = client.post(
        "/api/tasks",
        json={"goal": "fix the failing tests", "kind": "development", "files": ["mac:/w"]},
    )
    assert r.is_success, r.text
    task_id = r.json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    assert "FAILED (exit 1)" in task["report"]
    steps = {s["position"]: s for s in task["steps"]}
    assert steps[1]["status"] == "failed"


def test_a_review_that_asks_for_fixes_gets_one_round_of_them(make_client):
    """Task #111: the review found the page ignored the data, and the task ended there."""
    one = json.dumps(
        {"steps": [{"title": "Tree", "instructions": "x", "check": "true"}], "test": "make t"}
    )
    fake = FakeOllama(
        models=("qwen:27b", "coder:32b"),
        replies=[
            say(one),
            say("Result: tree.py written."),
            say(
                "Result: Works: tests. Problems: tree.py:40 the page ignores TREE_DATA.\n"
                "Verdict: fix"
            ),
            say("Result: the page draws TREE_DATA now; make t passes."),
            say("Built tree.py; the review's problem is fixed."),
        ],
    )
    client, tasks = _client(make_client, fake, [ok(), ok(), ok("all good")])
    assert client.put("/api/settings/models", json={"dev_step": "coder:32b"}).is_success
    r = client.post(
        "/api/tasks", json={"goal": "draw a tree page", "kind": "development", "files": ["mac:/w"]}
    )
    assert r.is_success, r.text
    task = wait_task(client, r.json()["task_id"])
    assert task["status"] == "done", task
    assert [c["model"] for c in fake.chats][3] == "coder:32b"
    fix = fake.chats[3]["messages"][-1]["content"]
    assert "the page ignores TREE_DATA" in fix and "`make t`" in fix
    assert [c[2] for c in tasks.commands.ran] == ["true", "make t", "make t"]
    steps = {s["position"]: s for s in task["steps"]}
    assert steps[3]["title"] == develop.FIX_TITLE and steps[4]["kind"] == "report"
    assert "after the fixes `make t`: passed" in task["report"]
    assert "which of the reviewer's problems are fixed" in fake.chats[4]["messages"][-1]["content"]


def test_a_check_the_step_shows_broken_is_rewritten_by_the_planner(make_client):
    """Task #114: the plan's check wrote `seq 30>s` in the read-only workspace."""
    one = json.dumps(
        {"steps": [{"title": "Diff", "instructions": "x", "check": "seq 30>s && ./d s s"}]}
    )
    fake = FakeOllama(
        models=("qwen:27b", "coder:32b"),
        replies=[
            say(one),
            say("Check broken: the check writes s in a read-only folder.\nResult: d works."),
            say('{"check": "seq 30 > $TMPDIR/s && ./d $TMPDIR/s $TMPDIR/s"}'),
            say("Result: Works: diff. Problems: none.\nVerdict: done"),
            say("Built d."),
        ],
    )
    client, tasks = _client(make_client, fake, [fail("s: Read-only file system"), ok(), ok()])
    assert client.put("/api/settings/models", json={"dev_plan": "coder:32b"}).is_success
    r = client.post(
        "/api/tasks", json={"goal": "write a diff", "kind": "development", "files": ["mac:/w"]}
    )
    assert r.is_success, r.text
    task = wait_task(client, r.json()["task_id"])
    assert task["status"] == "done", task
    # The planner's model looked at the check, with read-only tools.
    assert fake.chats[2]["model"] == "coder:32b"
    assert "Read-only file system" in fake.chats[2]["messages"][-1]["content"]
    assert "write_file" not in tool_names(fake.chats[2])
    assert [c[2] for c in tasks.commands.ran] == [
        "seq 30>s && ./d s s",
        "seq 30 > $TMPDIR/s && ./d $TMPDIR/s $TMPDIR/s",
        "seq 30 > $TMPDIR/s && ./d $TMPDIR/s $TMPDIR/s",  # the test is the last check
    ]
    assert "replaced the check `seq 30>s && ./d s s`" in task["report"]
    steps = {s["position"]: s for s in task["steps"]}
    assert steps[1]["status"] == "done" and "$TMPDIR/s" in steps[1]["instructions"]


def test_a_check_is_looked_at_only_when_the_step_says_it_is_broken():
    assert develop.check_broken("x\nCheck broken: writes in the workspace")
    assert not develop.check_broken("Result: the check fails, my code is wrong")
    assert develop.parse_check('```json\n{"check": "make t"}\n```') == "make t"
    assert develop.parse_check("I think it is fine") is None
    assert develop.parse_check('{"check": ""}') is None


def test_a_plan_measures_every_measurable_requirement():
    assert "requirement no check" in develop.PLAN and "timeout 10" in develop.PLAN


def test_the_verdict_is_the_reviews_last():
    assert develop.needs_fix("Problems: x.\nVerdict: fix")
    assert develop.needs_fix("**Verdict:** FIX")
    assert not develop.needs_fix("Problems: none.\nVerdict: done")
    assert not develop.needs_fix("Verdict: fix? No.\nVerdict: done")
    assert not develop.needs_fix("Problems: none.")


def test_a_development_task_needs_one_folder_granted_for_writing(make_client):
    client, _ = _client(make_client, FakeOllama(), [])
    for files, error in [
        (None, "works in one folder"),
        (["mac:/w/a", "mac:/w/b"], "works in one folder"),
        (["mac:/elsewhere"], "granted for writing"),
        (["pc:/w"], "no node"),
    ]:
        body = {"goal": "write a small parser", "kind": "development"} | (
            {"files": files} if files else {}
        )
        r = client.post("/api/tasks", json=body)
        assert r.status_code in (409, 422) and error in r.text, (files, r.text)


def test_a_plan_is_steps_with_checks():
    plan = develop.parse_plan("```json\n" + PLAN + "\n```", 8)
    assert [s["check"] for s in plan["steps"]] == [
        "python3 -m py_compile parse.py",
        "python3 parse.py sample.txt",
    ]
    assert plan["test"] == "python3 parse.py sample.txt | grep -q 3"
    no_test = json.dumps({"steps": [{"title": "a", "instructions": "b", "check": "true"}]})
    assert develop.parse_plan(no_test, 8)["test"] == "true"
    assert plan["design"].startswith("parse.py: count(path)")
    assert develop.parse_plan(no_test, 8)["design"] == ""
    for bad, error in [
        ("no json", "not JSON"),
        ('{"steps": []}', 'no "steps"'),
        (json.dumps({"steps": [{"title": "a", "instructions": "b"}]}), "check"),
        (PLAN, "at most 1"),
    ]:
        with pytest.raises(develop.PlanError, match=error):
            develop.parse_plan(bad, 1 if bad == PLAN else 8)


def test_as_task_with_a_goal_that_names_development_is_development(make_client):
    """Task #117: "As task" on "Запусти задачу Development в папке mac:/w" ran as General."""
    one = json.dumps({"steps": [{"title": "S", "instructions": "x", "check": "true"}]})
    fake = FakeOllama(
        replies=[say(one), say("Result: done."), say("Result: ok.\nVerdict: done"), say("Done.")]
    )
    client, tasks = _client(make_client, fake, [ok(), ok()])
    goal = "Запусти задачу Development в папке mac:/w/p: напиши скрипт"
    r = client.post("/api/tasks", json={"goal": goal, "files": ["mac:/w/p"]})
    assert r.is_success, r.text
    task = wait_task(client, r.json()["task_id"])
    assert task["kind"] == "development" and task["status"] == "done", task
    assert [c[2] for c in tasks.commands.ran] == ["true", "true"]


def test_the_planner_says_how_and_keeps_the_owners_own_plan():
    assert '"design"' in develop.PLAN and "edge cases" in develop.PLAN
    assert "the owner's decision: keep it" in develop.PLAN
