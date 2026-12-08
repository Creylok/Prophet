"""Tasks: plan, one run per check, review, report; in a fixed order."""

import dataclasses
import json
import time

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet.tasks import PLAN as PLAN_PROMPT
from prophet.tasks import TaskError, parse_plan


def use_limits(monkeypatch, **values):
    """Change the default of some limits for one test."""
    from prophet import limits

    for name, value in values.items():
        monkeypatch.setitem(
            limits.LIMITS, name, dataclasses.replace(limits.LIMITS[name], default=value)
        )


PLAN = json.dumps(
    {
        "checks": [
            {"title": "Refusal codes by CID", "instructions": "share of 603 by day", "after": []},
            {"title": "Carriers", "instructions": "refusal share by carrier_name", "after": [1]},
        ]
    },
    ensure_ascii=False,
)


def wait_task(client, task_id, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = client.get(f"/api/tasks/{task_id}").json()
        if task["status"] != "running":
            return task
        time.sleep(0.05)
    raise AssertionError(f"task still running: {task}")


def tool_names(chat):
    return {t["function"]["name"] for t in chat.get("tools") or []}


def test_a_task_runs_plan_checks_combine_review_and_report(make_client):
    fake = FakeOllama(
        combine=None,
        replies=[
            say("Here is the plan:\n" + PLAN),
            say("Result: 603 grows a day before the failure (query #1)."),
            say("Result: carriers have no effect (query #2)."),
            say("Result: 603 grows (query #1), carriers do not matter (query #2)."),
            say("Result: an error in step 1, no control group."),
            say("Report: little was confirmed."),
        ],
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs of CID degradation"})
    task = wait_task(client, task_id.json()["task_id"])

    assert task["status"] == "done" and task["report"] == "Report: little was confirmed."
    steps = task["steps"]
    assert [s["kind"] for s in steps] == ["plan", "check", "check", "combine", "review", "report"]
    assert [s["title"] for s in steps[1:3]] == ["Refusal codes by CID", "Carriers"]
    assert all(s["status"] == "done" and s["run_id"] for s in steps)
    assert len({s["run_id"] for s in steps}) == 6  # each step is its own run

    # Each check starts fresh: its goal, its own step and earlier results only.
    second = fake.chats[2]["messages"]
    assert len(second) == 2 and second[0]["role"] == "system"
    assert "Step 1. Refusal codes by CID" in second[1]["content"]
    assert "603 grows" in second[1]["content"] and "Your step 2 of 2" in second[1]["content"]
    # Combining sees every result; the reviewer also sees the combined answer,
    # and the report sees both and the review.
    assert "carriers have no effect" in fake.chats[3]["messages"][1]["content"]
    assert tool_names(fake.chats[3]) == {"get_query", "compute", "analyze", "read_skill"}
    review = fake.chats[4]["messages"][1]["content"]
    assert "carriers have no effect" in review and "carriers do not matter" in review
    assert "Disputed" in review and tool_names(fake.chats[4]) == tool_names(fake.chats[3])
    report = fake.chats[5]["messages"][1]["content"]
    assert "no control group" in report and "carriers do not matter" in report
    assert fake.chats[5]["tools"] == []
    # A task's runs cannot start tasks; the chat can.
    assert all("start_task" not in tool_names(c) for c in fake.chats)

    # The main chat has the task's card and its report; step answers stay in the
    # task's own conversation.
    card, report = client.get("/api/messages").json()
    assert card["channel"] == "task" and card["task_id"] == task["id"]
    assert card["task"]["status"] == "done" and card["task"]["steps_done"] == 6
    assert report["content"].startswith(f"Report on task #{task['id']}:")
    assert report["content"].endswith("little was confirmed.") and report["task"] is None
    assert report["task_id"] == task["id"]
    listed = client.get("/api/tasks").json()[0]
    assert listed["steps"] == 6 and listed["steps_done"] == 6
    # Omniscient shows how long the task and each step took.
    assert listed["created_at"] <= listed["finished_at"]
    assert all(s["started_at"] <= s["finished_at"] for s in steps)
    runs = client.get("/api/runs").json()
    assert {r["task_step"] for r in runs} >= {"Plan", "Carriers", "Report"}


def test_a_disputed_finding_the_report_leaves_out_is_added_by_code(make_client):
    # Task #50: the reviewer threw away a correct finding as a "unit mix-up".
    fake = FakeOllama(
        combine=None,
        replies=[
            say("Here is the plan:\n" + PLAN),
            say("Result: 603 grows a day before the failure (query #1)."),
            say("Result: carrier A refuses 44% of its legs on Tuesday (query #2)."),
            say("Result: 603 grows (query #1); carrier A refuses 44% of legs (query #2)."),
            say(
                "Result\n**Confirmed:**\n- 603 grows (query #1)\n**Disputed:**\n"
                "- carrier A refuses 44% of legs (query #2): per leg, not per attempt; "
                "settle with refusals per attempt\n- a guess with no query\n"
                "**Not backed:** none\n**Questions:** none"
            ),
            say("Report: 603 grows (query #1)."),
        ],
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Why was Tuesday bad?"}).json()
    task = wait_task(client, task_id["task_id"])

    assert task["status"] == "done"
    report = task["report"]
    assert report.startswith("Report: 603 grows (query #1).")
    assert "the reviewer disputed these findings" in report
    assert "- carrier A refuses 44% of legs (query #2)" in report
    assert "a guess with no query" not in report and "603 grows (query #1)\n" not in report


def test_disputes_are_read_from_the_review():
    from prophet.tasks import disputes, kept_disputes

    review = (
        "Result.\nConfirmed: x (query #1)\nDisputed: y holds (query #4)\n"
        "* z is per leg (#7, queries #8–9)\n\nNot backed:\n- w (query #5)\nQuestions: none"
    )
    assert disputes(review) == ["y holds (query #4)", "z is per leg (#7, queries #8–9)"]
    assert disputes("Result: fine.\nDisputed: none") == []
    assert kept_disputes(review, "Report: y holds (query #4); z (query #9).") == ""
    note = kept_disputes(review, "Report: y holds (query #4).")
    assert note.endswith("- z is per leg (#7, queries #8–9)")


def test_a_report_number_that_nothing_computed_is_flagged(make_client):
    # Task #42: the report writer, without tools, added up a total of its own.
    one = json.dumps({"checks": [{"title": "Share", "instructions": "x", "after": []}]})
    fake = FakeOllama(
        replies=[
            say(one),
            call("compute", formula="a / b", inputs={"a": 3588589, "b": 10570431}),
            say("Result: 3 588 589 of 10 570 431 calls answered (query #1)."),
            say("Result: step 1 holds."),
            say("Report: 3 588 589 answered, 33.95 % (2.02 млн on av35); 4 868 472 → 46.06 %."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Share answered on 26.10"}).json()
    task = wait_task(client, task_id["task_id"])

    assert task["status"] == "done"
    report = task["report"]
    assert report.startswith("Report: 3 588 589 answered")
    # 33.95 is the computed share as a percent; only the made-up pair is named.
    assert report.endswith("produced 4 868 472, 46.06. Treat these numbers as unproven.")
    assert "only numbers that appear above" in fake.chats[-1]["messages"][1]["content"]


def test_a_plan_that_is_not_json_fails_the_task(make_client):
    fake = FakeOllama(replies=[say("I will check everything."), say("Still no JSON.")])
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "failed" and "JSON" in task["error"]
    # One more run without tools was asked for the JSON only.
    assert fake.chats[1]["tools"] == [] and "JSON" in fake.chats[1]["messages"][-1]["content"]
    assert task["steps"][0]["result"].startswith("Still no JSON.")
    assert "failed" in client.get("/api/messages").json()[-1]["content"]


def test_a_check_that_stops_mid_thought_is_asked_for_its_result(make_client):
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "603"}]})
    fake = FakeOllama(
        replies=[
            say(one),
            say("Now I will check false alarms…"),  # no result: stopped mid-thought
            say("Result: 603 does not lead (query #4)."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    check = task["steps"][1]
    assert (
        check["result"].startswith("Result: 603 does not lead")
        and "separate run #" in check["result"]
    )
    finish = fake.chats[2]
    assert finish["tools"] == [] and "Now I will check" in finish["messages"][-2]["content"]
    # Task #47: a rewrite wrote other steps' synthesis into its own step.
    asked = finish["messages"][-1]["content"]
    assert 'this step only ("Codes")' in asked and "Not the results of other steps" in asked
    assert "603 does not lead" in fake.chats[3]["messages"][1]["content"]  # the reviewer sees it


def test_checks_and_the_review_get_their_own_step_budgets(make_client, monkeypatch):

    use_limits(monkeypatch, check_steps=4)  # the chat keeps its own 16
    use_limits(monkeypatch, review_steps=5)
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "603"}]})
    fake = FakeOllama(
        replies=[
            say(one),
            call("current_time"),
            say("Result: 603 does not lead (query #1)."),
            call("get_query", query_id=1),
            call("get_query", query_id=1),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    assert wait_task(client, task_id)["status"] == "done"
    warned = ["Only 3 steps are left" in c["messages"][-1]["content"] for c in fake.chats]
    # 3 steps left: the review's third call (5 - 2). The check is not told to wrap
    # up: it would hand a legacy to a new generation instead.
    assert warned == [False, False, False, False, False, True, False]


def test_a_check_out_of_steps_hands_a_legacy_to_a_new_generation(make_client, monkeypatch):
    from prophet import agent

    monkeypatch.setattr(agent, "LEGACY_MIN_CHARS", 10)

    use_limits(monkeypatch, check_steps=2)
    use_limits(monkeypatch, check_generations=2)
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    fake = FakeOllama(
        replies=[
            say(one),
            call("current_time"),
            call("current_time"),
            say("1. 603 is 4% (query #1). 4. Left: compare with 503."),
            say("Result: 603 does not lead (query #1)."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    check = task["steps"][1]
    assert check["status"] == "done" and check["result"].startswith("Result: 603")

    legacy = fake.chats[3]
    assert legacy["tools"] == [] and "step budget has run out" in legacy["messages"][-1]["content"]
    # The next generation starts fresh: the instructions plus the legacy, nothing else.
    fresh = fake.chats[4]["messages"]
    assert [m["role"] for m in fresh] == ["system", "user"]
    assert fresh[1]["content"].startswith("The task's goal")
    assert "generation 2" in fresh[1]["content"] and "compare with 503" in fresh[1]["content"]
    assert fake.chats[4]["tools"]

    run = client.get(f"/api/runs/{check['run_id']}").json()
    spans = [(s["step"], s["name"]) for s in run["spans"] if s["kind"] == "llm"]
    assert spans == [(1, "qwen:27b"), (2, "qwen:27b"), (3, "legacy"), (4, "qwen:27b")]
    assert run["spans"][-1]["output"]["content"].startswith("Result")


def test_each_generation_gets_only_the_newest_legacy(make_client, monkeypatch):
    # Task #47: legacies were appended to the previous one; four piled up in
    # the instructions until they no longer fit the model's context.
    from prophet import agent

    monkeypatch.setattr(agent, "LEGACY_MIN_CHARS", 10)
    use_limits(monkeypatch, check_steps=2, check_generations=3)
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    fake = FakeOllama(
        replies=[
            say(one),
            call("current_time"),
            call("current_time"),
            say("First legacy: 603 is 4% (query #1)."),
            call("current_time"),
            call("current_time"),
            say("Second legacy: 503 is 2% (query #2)."),
            say("Result: 603 does not lead (query #1)."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    third = fake.chats[7]["messages"][1]["content"]
    assert "generation 3" in third and "Second legacy" in third
    assert "First legacy" not in third and "generation 2" not in third
    assert third.count("Legacy:") == 1 and third.startswith("The task's goal")


def test_a_check_whose_context_fills_up_hands_off(make_client, monkeypatch):
    from prophet import agent

    monkeypatch.setattr(agent, "LEGACY_MIN_CHARS", 10)

    use_limits(monkeypatch, check_generations=2)
    monkeypatch.setattr(agent, "HANDOFF_CONTEXT", 0)  # any history counts as full
    monkeypatch.setattr(agent, "HANDOFF_MIN_STEPS", 1)
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    fake = FakeOllama(
        replies=[
            say(one),
            call("current_time"),
            say("1. Time checked. 4. Left: nothing."),
            say("Result: done."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    assert wait_task(client, task_id)["status"] == "done"
    assert "context is nearly full" in fake.chats[2]["messages"][-1]["content"]
    assert "Left: nothing" in fake.chats[3]["messages"][1]["content"]


def test_the_chat_does_not_hand_off():
    from prophet.agent import AgentRunner

    assert AgentRunner.start.__kwdefaults__["handoffs"] == 0


def test_cancelling_a_task_cancels_its_current_run(make_client):
    fake = FakeOllama(replies=["hang"])
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    deadline = time.monotonic() + 5
    while not fake.chats and time.monotonic() < deadline:
        time.sleep(0.02)
    assert client.post(f"/api/tasks/{task_id}/cancel").json() == {"ok": True}
    task = wait_task(client, task_id)
    assert task["status"] == "cancelled"
    run = client.get(f"/api/runs/{task['steps'][0]['run_id']}").json()
    assert run["status"] == "cancelled"
    assert client.post(f"/api/tasks/{task_id}/cancel").status_code == 409


def restart(make_client, client, fake):
    """Stop the core as a restart does and start it again over the same database."""
    client.__exit__(None, None, None)
    return make_client(fake, model=None, nodes=())


def wait_for(check, timeout=5):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_a_restart_interrupts_a_task_and_resume_goes_on_from_the_last_step(make_client):
    plan = json.dumps(
        {
            "checks": [
                {"title": "Codes", "instructions": "share of 603", "after": []},
                {"title": "Carriers", "instructions": "by carrier", "after": [1]},
            ]
        }
    )
    fake = FakeOllama(
        replies=[
            say(plan),
            say("Result: 603 grows (query #1)."),
            call("current_time"),
            "hang",  # the core restarts while the second check thinks
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    wait_for(lambda: len(fake.chats) == 4)
    before = client.get(f"/api/tasks/{task_id}").json()
    second = before["steps"][2]["run_id"]

    after = FakeOllama(
        replies=[
            say("Result: carriers do not matter."),
            say("Result: no errors found."),
            say("Report: little was confirmed."),
        ]
    )
    client = restart(make_client, client, after)
    task = client.get(f"/api/tasks/{task_id}").json()
    assert task["status"] == "interrupted" and "restart" in task["error"]
    assert [s["status"] for s in task["steps"]] == ["done", "done", "running"]
    assert task["steps"][2]["run_status"] == "paused" and task["open_runs"] == 1

    assert client.post(f"/api/tasks/{task_id}/resume").json() == {"ok": True}
    task = wait_task(client, task_id)
    assert task["status"] == "done" and task["report"].startswith("Report: little")
    # Nothing done before was done again: the plan and the first check were not
    # asked, and the second check went on in its own run after its tool call.
    assert len(after.chats) == 3
    went_on = after.chats[0]["messages"]
    assert any(m["role"] == "tool" for m in went_on) and "Carriers" in went_on[1]["content"]
    assert task["steps"][2]["run_id"] == second
    assert [s["status"] for s in task["steps"]] == ["done"] * 6
    assert client.post(f"/api/tasks/{task_id}/resume").status_code == 409


def crashed_helper(database_url, client, fake):
    """Start a task whose check's helper thinks; returns the task and the helper."""
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    wait_for(lambda: len(fake.chats) == 3)
    with psycopg.connect(database_url) as conn:
        helper = conn.execute("SELECT id FROM runs WHERE state ? 'parent_run'").fetchone()[0]
    return task_id, helper


def test_cancel_ends_an_interrupted_task_with_all_its_runs(make_client, database_url):
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    fake = FakeOllama(
        replies=[
            say(one),
            call("delegate", job="Count the share of 603 by day in October."),
            "hang",
        ]
    )
    client = make_client(fake)
    task_id, helper = crashed_helper(database_url, client, fake)
    client = restart(make_client, client, FakeOllama())
    # A crash leaves the helper paused (a clean stop cancels it with its check's call).
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "UPDATE runs SET status = 'paused', finished_at = NULL WHERE id = %s", (helper,)
        )
    task = client.get(f"/api/tasks/{task_id}").json()
    assert task["status"] == "interrupted" and task["open_runs"] == 2  # the check, its helper

    assert client.post(f"/api/tasks/{task_id}/cancel").json() == {"ok": True}
    task = client.get(f"/api/tasks/{task_id}").json()
    assert task["status"] == "cancelled" and task["open_runs"] == 0
    assert task["steps"][1]["status"] == "cancelled"
    assert client.get(f"/api/runs/{helper}").json()["status"] == "cancelled"
    assert client.post(f"/api/tasks/{task_id}/cancel").status_code == 409


def test_a_resumed_check_asks_its_helper_again(make_client, database_url):
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    job = "Count the share of 603 by day in October."
    fake = FakeOllama(replies=[say(one), call("delegate", job=job), "hang"])
    client = make_client(fake)
    task_id, helper = crashed_helper(database_url, client, fake)
    after = FakeOllama(
        replies=[
            call("delegate", job=job),  # the check's last step was not saved: asked again
            say("Result: 603 is 4%."),
            say("Result: 603 is rare (helper)."),
            say("Result: no errors found."),
            say("Report: little was confirmed."),
        ]
    )
    client = restart(make_client, client, after)
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "UPDATE runs SET status = 'paused', finished_at = NULL WHERE id = %s", (helper,)
        )
    assert client.post(f"/api/tasks/{task_id}/resume").json() == {"ok": True}
    task = wait_task(client, task_id)
    assert task["status"] == "done" and task["open_runs"] == 0
    # The old helper is cancelled and does not take a place: a new one did the job.
    assert client.get(f"/api/runs/{helper}").json()["status"] == "cancelled"
    check = client.get(f"/api/runs/{task['steps'][1]['run_id']}").json()
    span = [s for s in check["spans"] if s["kind"] == "tool"][-1]
    assert span["name"] == "delegate" and span["output"]["status"] == "done"
    assert span["output"]["run_id"] != helper


def test_the_chat_can_start_a_task(make_client, monkeypatch):
    fake = FakeOllama(
        replies=[call("start_task", goal="Find early signs of CID degradation"), say("Started.")]
    )
    client = make_client(fake)

    async def no_work(task_id, resuming=False):  # the task's own runs are tested above
        pass

    monkeypatch.setattr(client.app.state.tasks, "_drive", no_work)
    run_id = client.post("/api/messages", json={"text": "look into CID"}).json()["run_id"]
    deadline = time.monotonic() + 5
    while client.get(f"/api/runs/{run_id}").json()["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    run = client.get(f"/api/runs/{run_id}").json()
    tool = [s for s in run["spans"] if s["kind"] == "tool"][0]
    assert tool["name"] == "start_task" and tool["output"]["task_id"] == 1
    assert client.get("/api/tasks").json()[0]["goal"] == "Find early signs of CID degradation"


def test_an_answer_naming_a_task_that_does_not_exist_goes_back_once(make_client, monkeypatch):
    fake = FakeOllama(
        replies=[
            say("Запускаю задачу #6: воронка по всем файлам."),  # no call behind it
            call("start_task", goal="Build the sales funnel over all files"),
            say("Task #1 started."),
            say("Task #1 is running; see task #1."),  # a real task: no second look
        ]
    )
    client = make_client(fake)

    async def no_work(task_id, resuming=False):
        pass

    monkeypatch.setattr(client.app.state.tasks, "_drive", no_work)

    def ask(text):
        run_id = client.post("/api/messages", json={"text": text}).json()["run_id"]
        deadline = time.monotonic() + 5
        while client.get(f"/api/runs/{run_id}").json()["status"] == "running":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        return client.get(f"/api/runs/{run_id}").json()

    run = ask("build the funnel again")
    assert run["status"] == "done"
    sent = fake.chats[1]["messages"][-1]["content"]
    assert sent.startswith("Your answer names task #6, but there is no such task")
    assert [t["goal"] for t in client.get("/api/tasks").json()] == [
        "Build the sales funnel over all files"
    ]
    assert ask("and now?")["status"] == "done"
    assert len(fake.chats) == 4  # the answer about task #1 went out as it was


def test_an_answer_that_calls_an_ended_task_running_goes_back_once(make_client, monkeypatch):
    """The TestDev chat said "task #116 is already running" of a cancelled task."""
    fake = FakeOllama(
        replies=[
            say("Задача #1 уже запущена и выполняется в фоне."),
            call("start_task", goal="Build it again"),
            say("Task #2 started."),
        ]
    )
    client = make_client(fake)

    async def no_work(task_id, resuming=False):
        pass

    monkeypatch.setattr(client.app.state.tasks, "_drive", no_work)
    r = client.post("/api/tasks", json={"goal": "Build the funnel"})
    assert r.is_success, r.text
    task_id = r.json()["task_id"]
    assert client.post(f"/api/tasks/{task_id}/cancel").is_success
    run_id = client.post("/api/messages", json={"text": "build it"}).json()["run_id"]
    deadline = time.monotonic() + 5
    while client.get(f"/api/runs/{run_id}").json()["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    sent = fake.chats[1]["messages"][-1]["content"]
    assert sent.startswith("Your answer says task #1 is running, but it is not")
    assert "cancelled" in sent
    assert len(client.get("/api/tasks").json()) == 2


def test_a_task_needs_a_model_and_a_sign_in(make_client):
    client = make_client(FakeOllama(), model=None)
    assert client.post("/api/tasks", json={"goal": "Find early signs"}).status_code == 409
    client.post("/api/logout")
    assert client.get("/api/tasks").status_code == 401


def test_parse_plan():
    assert parse_plan("```json\n" + PLAN + "\n```")[1]["title"] == "Carriers"
    many = {"checks": [{"title": f"t{i}", "instructions": ""} for i in range(20)]}
    assert len(parse_plan(json.dumps(many))) == 8
    for bad in ("no", '{"checks": []}', '{"checks": [{"instructions": "x"}]}', "{oops}"):
        with pytest.raises(TaskError):
            parse_plan(bad)


def test_a_bracket_slip_at_the_end_of_the_plan_is_forgiven():
    # Task #41: the planner dropped the last "}", then on the retry added one too many.
    one = '{"checks": [{"title": "Count", "instructions": "x", "after": [], "skills": ["cdr"]}]'
    assert parse_plan(one)[0]["title"] == "Count"
    assert parse_plan("```json\n" + one + "\n```")[0]["title"] == "Count"
    assert parse_plan(one + "}}")[0]["title"] == "Count"
    # Only the end is forgiven: a wrong bracket or a cut string is still an error.
    for bad in ('{"checks": [{"title": "Count"]}', '{"checks": [{"title": "Cou'):
        with pytest.raises(TaskError):
            parse_plan(bad)


def test_a_plan_without_after_is_asked_again(make_client):
    two = [{"title": "Codes", "instructions": "603"}, {"title": "Carriers", "instructions": "x"}]
    fixed = [{**two[0], "after": []}, {**two[1], "after": []}]
    fake = FakeOllama(
        replies=[
            say(json.dumps({"checks": two})),
            say(json.dumps({"checks": fixed})),
            say("Result: a."),
            say("Result: b."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    # The plan of two steps with no "after" would run them one by one: asked once more.
    assert fake.chats[1]["tools"] == [] and '"after"' in fake.chats[1]["messages"][-1]["content"]
    assert [s["title"] for s in task["steps"][1:3]] == ["Codes", "Carriers"]
    # A plan that still gives no "after" is run, one step after another.
    assert len(parse_plan(json.dumps({"checks": two}))) == 2
    with pytest.raises(TaskError):
        parse_plan(json.dumps({"checks": two}), strict=True)


def test_a_plan_asked_again_on_a_full_context_keeps_the_goal(make_client, monkeypatch):
    from prophet import context

    monkeypatch.setattr(context, "SHARE", 0.2)  # a small window: the plan's history fills it
    two = [{"title": "Codes", "instructions": "603"}, {"title": "Carriers", "instructions": "x"}]
    fixed = [{**two[0], "after": []}, {**two[1], "after": []}]
    big = "y" * 3000
    fake = FakeOllama(
        replies=[
            call("echo", text=big),
            call("echo", text=big),
            say(json.dumps({"checks": two})),
            say(json.dumps({"checks": fixed})),
            say("Result: a."),
            say("Result: b."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)

    async def echo(args, ctx):
        return {"text": args["text"]}

    async def source(project_id=None):
        from prophet.tools import Tool

        params = {"type": "object", "properties": {"text": {"type": "string"}}}
        return [Tool("echo", "echo", params, echo)]

    client.app.state.runner.tool_source = source
    goal = "Test the honeypot DNIS hypothesis on acme"
    task_id = client.post("/api/tasks", json={"goal": goal}).json()["task_id"]
    assert wait_task(client, task_id)["status"] == "done"
    again = fake.chats[3]["messages"]  # the plan asked once more, without tools
    assert '"after"' in again[-1]["content"]
    assert any(goal in m["content"] for m in again if m["role"] == "user")


def test_a_plan_step_needs_only_earlier_steps():
    steps = parse_plan(
        json.dumps(
            {
                "checks": [
                    {"title": "a", "after": [1, 2]},
                    {"title": "b", "after": []},
                    {"title": "c", "after": [1, 3, 9, True, "2"]},
                    {"title": "d"},
                ]
            }
        )
    )
    # A step never waits for itself or a later one; without "after" it waits for all.
    assert [s["after"] for s in steps] == [[], [], [1], [1, 2, 3]]


def test_the_plan_prompt_example_has_side_by_side_steps():
    prompt = PLAN_PROMPT.format(goal="g", max_checks=6, plan_steps=6, skills="")
    example = prompt[prompt.index('{"checks"') :]
    steps = parse_plan(example, strict=True)
    # The example shows layers: a foundation, main steps side by side, a synthesis.
    assert [s["after"] for s in steps] == [[], [1], [1], [1], [2, 3, 4]]


def test_independent_checks_run_at_the_same_time(make_client):
    plan = json.dumps(
        {
            "checks": [
                {"title": "Codes", "instructions": "603", "after": []},
                {"title": "Carriers", "instructions": "who", "after": []},
                {"title": "Both", "instructions": "join", "after": [1, 2]},
            ]
        }
    )
    fake = FakeOllama(
        replies=[
            say(plan),
            "gate",  # the first check to ask waits here until the other has run
            say("Result: second to ask, done first."),
            say("Result: first to ask, done last."),
            say("Result: Both C."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    nodes = (("gpu", "http://gpu:11434"), ("gpu2", "http://gpu2:11434"))  # two slots
    client = make_client(fake, nodes=nodes)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    deadline = time.monotonic() + 5
    while len(fake.chats) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(fake.chats) == 3  # both checks asked the model before either finished
    fake.gate.set()
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    assert [s["status"] for s in task["steps"]] == ["done"] * 7
    first = [c["messages"][1]["content"] for c in fake.chats[1:3]]
    assert {"Codes" in p for p in first} == {True, False}
    assert all("does not need the results" in p for p in first)
    both = fake.chats[3]["messages"][1]["content"]  # a gated call is one chat
    assert "Your step 3 of 3: Both" in both
    assert "done first" in both and "done last" in both
    # The review gets the steps in plan order.
    review = fake.chats[4]["messages"][1]["content"]
    assert review.index("Step 1. Codes") < review.index("Step 2. Carriers")


def test_with_one_check_at_a_time_checks_go_one_by_one(make_client, monkeypatch):
    use_limits(monkeypatch, parallel_checks=1)
    plan = json.dumps(
        {
            "checks": [
                {"title": "Codes", "instructions": "603", "after": []},
                {"title": "Carriers", "instructions": "who", "after": []},
            ]
        }
    )
    fake = FakeOllama(
        replies=[
            say(plan),
            say("Result: A."),
            say("Result: B."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    assert wait_task(client, task_id)["status"] == "done"
    assert "Codes" in fake.chats[1]["messages"][1]["content"]
    assert "Carriers" in fake.chats[2]["messages"][1]["content"]


def test_get_query_opens_a_saved_query(make_client):
    from test_evidence import ROWS, sql_result

    from prophet.agent import Context
    from prophet.evidence import record
    from prophet.tasks import GET_QUERY
    from prophet.tools import ToolError

    client = make_client(FakeOllama())
    runner = client.app.state.runner

    async def go():
        view = await record(runner.db, None, None, "mac", "clickhouse_query", {}, sql_result(ROWS))
        ctx = Context(runner.llm, 0, runner.db)
        found = await GET_QUERY.run({"query_id": view["query_id"]}, ctx)
        try:
            await GET_QUERY.run({"query_id": 999}, ctx)
        except ToolError as exc:
            return found, str(exc)

    found, missing = client.portal.call(go)
    assert found["sql"].startswith("SELECT day") and len(found["rows"]) == 25
    assert "#999" in missing


def test_a_check_delegates_a_narrow_job_to_a_helper(make_client):
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    job = "Compare the share of 603 with 503 over all CIDs in October."
    fake = FakeOllama(
        replies=[
            say(one),
            call("delegate", job=job),
            say("Result: 603 is 4%, 503 is 9% (query #1)."),
            say("Result: 603 is rarer than 503 (helper, query #1)."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    chats = [c for c in fake.chats if "Find early signs" in json.dumps(c["messages"])]
    check, helper = chats[1], chats[2]
    assert "delegate" in tool_names(check)
    assert job in helper["messages"][1]["content"] and "Codes" in helper["messages"][1]["content"]
    # A helper cannot delegate, start tasks, ask the owner or propose notes.
    assert not tool_names(helper) & {"delegate", "start_task", "ask_owner", "propose_note"}
    # The check got the helper's result as the tool's output.
    run = client.get(f"/api/runs/{task['steps'][1]['run_id']}").json()
    span = [s for s in run["spans"] if s["kind"] == "tool"][0]
    assert span["name"] == "delegate" and span["output"]["status"] == "done"
    assert span["output"]["result"].startswith("Result: 603 is 4%")
    assert span["output"]["queries"] == []  # the helper saved no query here
    helper_run = client.get(f"/api/runs/{span['output']['run_id']}").json()
    assert helper_run["status"] == "done"
    # Live shows the helper under the check's task.
    live = {r["id"]: r for r in client.get("/api/live").json()["runs"]}
    shown = live[helper_run["id"]]
    assert shown["kind"] == "helper" and shown["step"] == "Codes"
    assert shown["task_id"] == task_id and shown["parent"] == run["id"]
    # Traces name the helper by its task, its check and its job (Prophet_v2#154).
    runs = {r["id"]: r for r in client.get("/api/runs").json()}
    named = runs[helper_run["id"]]
    assert (named["task_id"], named["task_role"], named["task_step"]) == (
        task_id,
        "helper",
        "Codes",
    )
    assert named["label"] == job
    assert runs[run["id"]]["task_role"] is None  # the check itself is a step


def test_the_chat_has_no_delegate(make_client):
    fake = FakeOllama(replies=[say("Hi.")])
    client = make_client(fake)
    wait_status(client, client.post("/api/messages", json={"text": "hi"}).json()["run_id"])
    assert "delegate" not in tool_names(fake.chats[0])
    assert "start_task" in tool_names(fake.chats[0])


def test_a_check_has_a_limit_of_helpers(make_client, monkeypatch):

    use_limits(monkeypatch, helpers_per_check=1)
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    job = "Compare the share of 603 with 503 over all CIDs in October."
    fake = FakeOllama(
        replies=[
            say(one),
            call("delegate", job=job),
            say("Result: helper done."),
            call("delegate", job=job + " Again."),
            say("Result: done myself."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    run = client.get(f"/api/runs/{task['steps'][1]['run_id']}").json()
    spans = [s for s in run["spans"] if s["kind"] == "tool"]
    assert spans[0]["error"] is None and "at most 1 helpers" in spans[1]["error"]


def test_an_empty_legacy_is_asked_again_then_written_by_the_code(make_client, monkeypatch):

    use_limits(monkeypatch, check_steps=1)
    use_limits(monkeypatch, check_generations=2)
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    fake = FakeOllama(
        replies=[
            say(one),
            {**call("current_time"), "content": "Now I will check the share of 603 per day."},
            say(""),
            say("Too short."),
            say("Result: 603 does not lead."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["steps"][1]["status"] == "done"
    first, second = fake.chats[2], fake.chats[3]
    assert first["tools"] == [] and "legacy" in first["messages"][-1]["content"]
    # The second attempt sees a shorter history.
    assert len(json.dumps(second["messages"])) <= len(json.dumps(first["messages"]))
    fresh = fake.chats[4]["messages"][1]["content"]
    assert "The agent wrote no legacy" in fresh and "share of 603 per day" in fresh
    run = client.get(f"/api/runs/{task['steps'][1]['run_id']}").json()
    assert [s["name"] for s in run["spans"] if s["kind"] == "llm"].count("legacy") == 2


def test_a_slot_takes_two_checks_since_checks_mostly_wait_on_sql(make_client):
    plan = json.dumps(
        {
            "checks": [
                {"title": "Codes", "instructions": "603", "after": []},
                {"title": "Carriers", "instructions": "who", "after": []},
                {"title": "Hours", "instructions": "when", "after": []},
            ]
        }
    )
    # The first check holds the only slot at the gate; a second check starts
    # beside it and waits for the slot, the third waits for a check to end.
    fake = FakeOllama(
        replies=["gate"] + [say("Result: x.")] * 3 + [say("Result: no errors."), say("Report.")],
        plans=[say(plan)],
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]

    def running():
        steps = client.get(f"/api/tasks/{task_id}").json()["steps"]
        return [s["status"] for s in steps if s["kind"] == "check"]

    deadline = time.monotonic() + 5
    while running().count("running") < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.2)
    assert running().count("running") == 2
    fake.gate.set()
    assert wait_task(client, task_id)["status"] == "done"


def test_helpers_called_in_one_answer_run_at_the_same_time(make_client, monkeypatch):
    use_limits(monkeypatch, helpers_per_check=2)
    one = json.dumps({"checks": [{"title": "Codes", "instructions": "Check 603."}]})
    job = "Compare the share of 603 with 503 over all CIDs in October, job "
    three = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "delegate", "arguments": {"job": job + n}}}
            for n in ("one", "two", "three")
        ],
    }
    fake = FakeOllama(
        replies=[
            three,
            "gate",
            "gate",
            say("Result: helper done."),
            say("Result: helper done."),
            say("Result: both helpers agree."),
            say("Result: no errors."),
            say("Report."),
        ],
        plans=[say(one)],
    )
    client = make_client(fake, nodes=())
    body = {"name": "gpu", "base_url": "http://gpu:11434", "max_parallel": 3}
    assert client.post("/api/llm-nodes", json=body).is_success
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    # Both helpers ask the model before either of them has an answer.
    deadline = time.monotonic() + 5
    while len(fake.chats) < 4 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(fake.chats) == 4 and not fake.gate.is_set()
    fake.gate.set()
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    run = client.get(f"/api/runs/{task['steps'][1]['run_id']}").json()
    spans = [s for s in run["spans"] if s["kind"] == "tool"]
    assert [s["name"] for s in spans].count("delegate") == 3
    errors = [s["error"] for s in spans if s["error"]]
    assert len(errors) == 1 and "at most 2 helpers" in errors[0]
    # The answers go back in the order of the calls.
    check = [c for c in fake.chats if "Your step 1" in json.dumps(c["messages"][:2])][-1]
    tool_answers = [m for m in check["messages"] if m["role"] == "tool"]
    assert len(tool_answers) == 3 and "at most 2 helpers" in tool_answers[2]["content"]


def test_a_plan_that_is_one_chain_is_asked_again():
    from prophet.tasks import by_weight

    def plan(*afters):
        return json.dumps(
            {
                "checks": [
                    {"title": f"S{i}", "instructions": "x", "after": a}
                    for i, a in enumerate(afters)
                ]
            }
        )

    with pytest.raises(TaskError, match="chain"):
        parse_plan(plan([], [1], [2], [3]), strict=True)
    with pytest.raises(TaskError, match="chain"):  # more than four layers
        parse_plan(plan([], [1], [2], [3], [4], [1]), strict=True)
    layered = parse_plan(plan([], [1], [1], [1], [1], [2, 3, 4, 5]), strict=True)
    assert len(layered) == 6
    # A short plan may be a chain; without strict any plan is taken.
    assert len(parse_plan(plan([], [1], [2]), strict=True)) == 3
    assert len(parse_plan(plan([], [1], [2], [3]))) == 4
    # The step most others wait on starts first.
    assert by_weight(parse_plan(plan([], [], [2], [2], [3]))) == {1: 0, 2: 3, 3: 1, 4: 0, 5: 0}


def test_a_task_shows_its_tokens_and_load(make_client):
    fake = FakeOllama(
        replies=[say(PLAN), say("Result: A."), say("Result: B."), say("Result: no errors.")]
        + [say("Report.")]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    u = task["usage"]
    # Six model calls (combine too), each 10 tokens in and 5 out (fake_ollama).
    assert u["model_calls"] == 6 and u["tokens_in"] == 60 and u["tokens_out"] == 30
    assert u["slots"] == 1 and 0 <= u["load"] <= 1 and u["wall_ms"] > 0
    assert u["agents_now"] == 0 and u["slots_now"] == 0
    listed = client.get("/api/tasks").json()[0]
    assert listed["id"] == task_id and listed["usage"]["tokens_out"] == 30
    live_task = client.get("/api/live").json()["tasks"]
    assert all("usage" in t for t in live_task)


def test_a_plan_with_chunks_in_one_step_or_too_many_steps_is_asked_again(make_client):
    # Task #27: one step held every chunk of a heavy query and ran out of steps.
    chunked = [
        {"title": "Base", "instructions": "event definition", "after": []},
        {
            "title": "Event study",
            "instructions": "run it in chunks 30.09–02.10, 03–05.10, 06–08.10, 09–11.10",
            "after": [1],
        },
    ]
    with pytest.raises(TaskError, match="step 2 names 4 separate periods"):
        parse_plan(json.dumps({"checks": chunked}), strict=True)
    # Periods that overlap are not chunks: find in one part, confirm in the other.
    two = [{**chunked[0]}, {**chunked[1], "instructions": "30.09–23.10: 30.09–11.10 vs 12–23.10"}]
    assert len(parse_plan(json.dumps({"checks": two}), strict=True)) == 2
    many = [{"title": f"t{i}", "instructions": "", "after": []} for i in range(4)]
    with pytest.raises(TaskError, match="the plan has 4 steps, at most 3"):
        parse_plan(json.dumps({"checks": many}), 3, strict=True)
    assert len(parse_plan(json.dumps({"checks": many}), 3)) == 3  # the last resort

    split = [chunked[0]] + [
        {"title": f"Part {d}", "instructions": f"the event study for {d}", "after": [1]}
        for d in ("30.09–05.10", "06–11.10")
    ]
    fake = FakeOllama(
        replies=[
            say(json.dumps({"checks": chunked})),
            say(json.dumps({"checks": split})),
            say("Result: base."),
            say("Result: a."),
            say("Result: b."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    asked = fake.chats[1]["messages"][-1]["content"]
    assert "Your plan was refused: step 2 names 4 separate periods" in asked
    assert "its own main step" in asked and "{max_checks}" not in asked
    assert [s["title"] for s in task["steps"][1:4]] == ["Base", "Part 30.09–05.10", "Part 06–11.10"]


def test_the_planner_only_looks_and_the_steps_judge_by_the_goal_s_criterion(
    make_client, monkeypatch
):
    # Task #38: the planner computed the main split itself until its steps ran
    # out, and a rule of its own ("6 of 12 hours") decided the outcome.
    use_limits(monkeypatch, plan_steps=2)
    one = json.dumps({"checks": [{"title": "Split", "instructions": "555 share by volume"}]})
    fake = FakeOllama(
        replies=[
            call("current_time"),
            call("current_time"),
            say(one),  # written without tools, once the plan's steps ran out
            say("Result: 28.1% against 22.7% (query #1)."),
            say("Result: no errors."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    goal = "Is the 555 share at least 5 pp lower in quiet hours?"
    task = wait_task(client, client.post("/api/tasks", json={"goal": goal}).json()["task_id"])
    assert task["status"] == "done"
    planner = fake.chats[0]["messages"][1]["content"]
    assert "at most three short queries" in planner and "only 2 steps" in planner
    assert "test it exactly as written" in planner and "never the mean" in planner
    assert fake.chats[2]["tools"] == []  # the plan was finished without tools
    check = fake.chats[3]["messages"][1]["content"]
    assert "strongest case" in check and "ratio of sums" in check
    reviewer = fake.chats[4]["messages"][1]["content"]
    assert "tested exactly as written" in reviewer and "without its strongest case" in reviewer


def test_a_day_is_called_incomplete_only_against_other_days():
    # Task #44: a normal 9-to-19 working day was reported as "cut off at 19 h".
    from prophet.tasks import CHECK, REVIEW

    assert "first and last hour" in CHECK and "starts and ends like the others" in CHECK
    assert "incomplete, cut off or missing data" in REVIEW


def test_other_steps_results_are_cut_to_fit_the_context(make_client, monkeypatch):
    # Task #47: eight full results plus the reviewer's instructions outgrew
    # the model's context, and the review failed twice.
    from prophet import tasks

    monkeypatch.setattr(tasks, "RESULTS_SHARE", 0.05)  # about 900 characters for all
    two = [
        {"title": "Codes", "instructions": "603", "after": []},
        {"title": "Carriers", "instructions": "x", "after": []},
    ]
    long = "Result: " + "603 grows. " * 100 + "END OF RESULT"
    fake = FakeOllama(
        replies=[say(json.dumps({"checks": two})), say(long), say(long)]
        + [say("Result: no errors."), say("Report.")]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    reviewer = fake.chats[3]["messages"][1]["content"]
    assert reviewer.count("Result: 603 grows.") == 2 and "END OF RESULT" not in reviewer
    assert reviewer.count("…[cut]") == 2
    # The step itself keeps its whole result.
    assert task["steps"][1]["result"].endswith("END OF RESULT")


FAIL = json.dumps(
    {
        "answers": {"Q1": "yes", "Q2": "no", "Q3": "yes"},
        "problems": ["603 share 12% is not in query #1 (it shows 9%)"],
        "verdict": "pass",
    }
)


def test_the_step_judge_sends_a_failed_check_back_once(make_client):
    # Q2 "no" fails the step even though the judge's verdict says pass.
    fake = FakeOllama(
        judges=[FAIL],
        replies=[
            say('{"checks": [{"title": "Refusal codes", "instructions": "share of 603"}]}'),
            say("Result: 603 share is 12% (query #1)."),
            say("Result: 603 share is 9% (query #1)."),
            say("Result: 603 is 9%."),
            say("Report: 9%."),
        ],
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Why calls are refused"}).json()["task_id"]
    task = wait_task(client, task_id)

    assert task["status"] == "done"
    assert len(fake.judged) == 2  # the first result and the redone one
    first = fake.judged[0]["messages"][1]["content"]
    assert "share of 603" in first and "603 share is 12%" in first
    assert fake.judged[0]["tools"] == []  # the judge has no tools
    redo = fake.chats[2]["messages"][1]["content"]
    assert "found these problems" in redo and "it shows 9%" in redo and "is 12%" in redo
    check = next(s for s in task["steps"] if s["kind"] == "check")
    assert check["result"].startswith("Result: 603 share is 9%")
    assert "Done again after the step judge found:\n- 603 share 12%" in check["result"]
    assert check["result"].endswith("The step judge passed the new result.")
    # The judge is a run of its own, traced like every model call.
    runs = client.get("/api/runs").json()
    assert sum(1 for r in runs if r["model"] == "qwen:27b") >= 7
    # Traces name the judge's runs by their task and check (Prophet_v2#154).
    judges = [r for r in runs if r["task_role"] == "judge"]
    assert len(judges) == 2
    assert all(r["task_id"] == task_id and r["label"] == "Refusal codes" for r in judges)


def test_the_step_judge_notes_what_still_fails_after_the_last_redo(make_client, monkeypatch):
    use_limits(monkeypatch, judge_redos=1)
    fake = FakeOllama(
        judges=[FAIL, FAIL],
        replies=[
            say('{"checks": [{"title": "Refusal codes", "instructions": "share of 603"}]}'),
            say("Result: 603 share is 12% (query #1)."),
            say("Result: 603 share is 12% again (query #1)."),
            say("Result: unclear."),
            say("Report: unclear."),
        ],
    )
    client = make_client(fake)
    task = wait_task(
        client, client.post("/api/tasks", json={"goal": "Why calls are refused"}).json()["task_id"]
    )
    check = next(s for s in task["steps"] if s["kind"] == "check")
    assert len(fake.judged) == 2
    assert "The step judge still finds:\n- 603 share 12%" in check["result"]
    # The reviewer reads what the judge still finds.
    review = next(c for c in fake.chats if "Disputed" in c["messages"][1]["content"])
    assert "still finds" in review["messages"][1]["content"]


def test_no_step_judge_when_its_redos_are_zero(make_client, monkeypatch):
    use_limits(monkeypatch, judge_redos=0)
    fake = FakeOllama(
        judges=[FAIL],
        replies=[
            say('{"checks": [{"title": "Refusal codes", "instructions": "share of 603"}]}'),
            say("Result: 603 share is 12% (query #1)."),
            say("Result: 12%."),
            say("Report: 12%."),
        ],
    )
    client = make_client(fake)
    task = wait_task(
        client, client.post("/api/tasks", json={"goal": "Why calls are refused"}).json()["task_id"]
    )
    assert task["status"] == "done" and fake.judged == []


def test_the_judge_s_answer_is_read_in_code():
    from prophet.tasks import judge_problems

    assert judge_problems('{"answers": {"Q1": "yes"}, "verdict": "pass"}') == []
    assert judge_problems(FAIL) == ["603 share 12% is not in query #1 (it shows 9%)"]
    # A failing verdict without words names the questions that failed.
    assert judge_problems('{"answers": {"Q1": "no", "Q2": "yes"}, "verdict": "redo"}') == ["Q1: no"]
    # A "no" on a soft question with a pass stays a pass.
    assert judge_problems('{"answers": {"Q6": "no"}, "verdict": "pass"}') == []
    assert judge_problems("I think it is fine.") is None
    assert judge_problems('{"something": 1}') is None


def test_a_general_task_naming_a_granted_folder_needs_its_files(make_client, monkeypatch):
    # Task #86: 98 chats named only in the goal's text, files left out.
    fake = FakeOllama(
        replies=[
            call(
                "start_task",
                goal="Funnel over mac:/Users/me/whatsapp/<chat>/chat.md",
                kind="general",
            ),
            say("I will pass the files."),
        ]
    )
    client = make_client(fake)

    async def named(goal):
        return ["mac:/Users/me/whatsapp/"]

    monkeypatch.setattr(client.app.state.tasks, "named_files", named)
    run_id = client.post("/api/messages", json={"text": "funnel"}).json()["run_id"]
    deadline = time.monotonic() + 5
    while client.get(f"/api/runs/{run_id}").json()["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    run = client.get(f"/api/runs/{run_id}").json()
    [span] = [s for s in run["spans"] if s["name"] == "start_task"]
    assert "files is empty" in span["error"] and "mac:/Users/me/whatsapp/" in span["error"]
    assert client.get("/api/tasks").json() == []


def test_long_files_given_whole_get_one_question_about_their_lines(make_client, monkeypatch):
    # Task #89: 98 chats read from 2024 for a period of three weeks.
    files = ["mac:/w/a/chat.md", "mac:/w/b/chat.md"]
    fake = FakeOllama(
        replies=[
            call("start_task", goal="Funnel from 19.10 over the chats", files=files),
            call("start_task", goal="Funnel from 19.10 over the chats", files=files),
            say("Started."),
        ]
    )
    client = make_client(fake)
    tasks = client.app.state.tasks

    async def whole_files(given):
        return [("mac:a/chat.md", 13148), ("mac:b/chat.md", 40)]

    async def create(goal, project_id, kind=None, files=None):
        return 7

    monkeypatch.setattr(tasks, "whole_files", whole_files)
    monkeypatch.setattr(tasks, "create", create)
    run_id = client.post("/api/messages", json={"text": "funnel"}).json()["run_id"]
    deadline = time.monotonic() + 5
    while client.get(f"/api/runs/{run_id}").json()["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    spans = [s for s in client.get(f"/api/runs/{run_id}").json()["spans"]]
    first, second = [s for s in spans if s["name"] == "start_task"]
    assert "2 files are given whole (13188 lines in all); 1 of them are long" in first["error"]
    assert "mac:a/chat.md: 13148 lines" in first["error"] and "short ones too" in first["error"]
    assert second["output"]["task_id"] == 7  # asked once: the same call again goes on


def test_a_chat_answer_with_numbers_no_tool_gave_goes_back_once(make_client):
    # Run #2788: its command gave 98 files and 3212 messages; it said 97 and 3335.
    fake = FakeOllama(
        replies=[
            call("compute", formula="a + b + c", inputs={"a": 397, "b": 206, "c": 2609}),
            say("98 files, 3335 messages in 2026."),
            say("98 files, 3212 messages."),
            call("compute", formula="a + b", inputs={"a": 1000, "b": 2212}),
            say("3212 messages."),
        ]
    )
    client = make_client(fake)

    def ask(text):
        run_id = client.post("/api/messages", json={"text": text}).json()["run_id"]
        deadline = time.monotonic() + 5
        while client.get(f"/api/runs/{run_id}").json()["status"] == "running":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        return client.get(f"/api/runs/{run_id}").json()

    assert ask("count")["status"] == "done"
    sent = fake.chats[2]["messages"][-1]["content"]
    assert sent.startswith("Checked in code: no tool output") and "3335" in sent
    assert "2026" not in sent  # a year is not a result
    messages = client.get("/api/messages").json()
    assert messages[-1]["content"] == "98 files, 3212 messages."
    assert ask("again")["status"] == "done"
    assert len(fake.chats) == 5  # 3212 came from compute: no second look


def test_an_answer_saying_number_n_and_a_question_about_a_made_up_task_go_back(
    make_client, monkeypatch
):
    """1.2.12, TestDev: "Задача запущена — номер **#125**" with no start_task call,
    then an ask_owner question whether to wait for that task."""
    fake = FakeOllama(
        replies=[
            say("Задача запущена — номер **#125**, работает в фоне."),
            say("No task was started."),
            call("ask_owner", question="Задача #125 уже выполняется: ждать или отменить?"),
            say("That task does not exist: none is running."),
        ]
    )
    client = make_client(fake)

    async def no_work(task_id, resuming=False):
        pass

    monkeypatch.setattr(client.app.state.tasks, "_drive", no_work)

    def ask(text):
        run_id = client.post("/api/messages", json={"text": text}).json()["run_id"]
        deadline = time.monotonic() + 5
        while client.get(f"/api/runs/{run_id}").json()["status"] == "running":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        return client.get(f"/api/runs/{run_id}").json()

    assert ask("start it")["status"] == "done"
    assert fake.chats[1]["messages"][-1]["content"].startswith("Your answer names task #125")
    again = ask("start it again")
    assert again["status"] == "done"
    answer = fake.chats[3]["messages"][-1]
    assert answer["role"] == "tool" and "task #125, but there is no such task" in answer["content"]


def test_a_cancelled_step_run_ends_its_task(make_client):
    """1.2.12, task #124: a step's run cancelled on its own left the task running for good."""
    from prophet.tasks import STEP_CANCELLED

    fake = FakeOllama(replies=["hang"])
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    wait_for(lambda: fake.chats and client.get(f"/api/tasks/{task_id}").json()["steps"])
    run_id = client.get(f"/api/tasks/{task_id}").json()["steps"][0]["run_id"]
    assert client.post(f"/api/runs/{run_id}/cancel").is_success
    task = wait_task(client, task_id)
    assert task["status"] == "failed" and task["error"] == STEP_CANCELLED
    assert task["steps"][0]["status"] == "cancelled"


def test_a_chat_answer_citing_a_query_no_run_made_goes_back_once(make_client):
    # 1.2.13: a project chat answered with "query #94".."#99" and made no call at all.
    fake = FakeOllama(
        replies=[
            say("Coverage (query #94): 635 rows."),
            say("I have no result yet: the data was not queried."),
        ]
    )
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "overview"}).json()["run_id"]
    wait_status(client, run_id, ("done",))
    sent = fake.chats[1]["messages"][-1]["content"]
    assert sent.startswith("Checked in code: your answer cites query #94")
    assert "this answer ran none" in sent
    assert client.get("/api/messages").json()[-1]["content"].startswith("I have no result")
    assert len(fake.chats) == 2  # once


def test_a_query_the_owner_names_may_be_cited(make_client):
    fake = FakeOllama(replies=[say("Query #12 was the coverage query.")])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "what was query #12?"}).json()["run_id"]
    wait_status(client, run_id, ("done",))
    assert len(fake.chats) == 1


def test_an_answer_with_numbers_and_no_tool_call_goes_back_once(make_client):
    fake = FakeOllama(
        replies=[
            say("September 3 789.10, October 4 183.53, November 3 973.93."),
            say("I have not queried anything yet."),
        ]
    )
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "spending by month"}).json()["run_id"]
    wait_status(client, run_id, ("done",))
    sent = fake.chats[1]["messages"][-1]["content"]
    assert sent.startswith("Checked in code: you called no tool in this answer")
    assert "3 789.10" in sent and "4 183.53" in sent
    assert len(fake.chats) == 2


def test_an_answer_with_few_numbers_and_no_tool_call_stays(make_client):
    fake = FakeOllama(replies=[say("Python 3.12 came out in 2023; about 1500 changes.")])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "python?"}).json()["run_id"]
    wait_status(client, run_id, ("done",))
    assert len(fake.chats) == 1
