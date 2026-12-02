"""Goals: a passport, hypotheses, a search that cannot see the held-out days, a judge."""

import json
import time
from datetime import date

import psycopg
from fake_ollama import FakeOllama, call, say
from test_evidence import sql_result
from test_projects import project
from test_tasks import wait_task

from prophet import goals
from prophet.tools import Tool

A, B = date(2026, 10, 12), date(2026, 10, 23)


def test_a_query_that_reaches_the_held_out_days():
    def t(where):
        return goals.touches(f"SELECT count() FROM t WHERE {where}", A, B)

    assert not t("d >= '2026-09-30' AND d < '2026-10-12'")  # "<" ends the day before
    assert not t("d BETWEEN '2026-09-30' AND '2026-10-11'")
    assert not t("d >= toDate('2026-09-30') AND d <= toDate('2026-10-11')")
    assert not t("first_seen < '2026-09-30'")  # open to the past only
    assert t("d >= '2026-09-30' AND d <= '2026-10-12'")
    assert t("d >= '2026-09-30'")  # open to the future
    assert t("d BETWEEN '2026-10-01' AND '2026-10-30'")  # spans them
    assert t("d IN ('2026-10-15')")
    assert t("d > '2026-10-24' OR d < '2026-10-20'")
    assert not t("d >= '2026-10-24' AND d <= '2026-10-30'")  # after them


def test_outcomes_verdicts_and_the_generator_s_answer():
    assert goals.outcome("Report.\n\nOutcome: supported") == "supported"
    assert goals.outcome("**Outcome: not supported** (query #3)") == "not supported"
    assert goals.outcome("supported, I think") is None
    assert goals.verdict("Verdict: cannot test\n") == "cannot test"
    # Task #35's report wrote the search's outcome with the judge's label.
    assert goals.outcome("Report.\n\n**Verdict: supported.**") == "supported"
    assert goals.outcome("Verdict: confirmed") is None
    assert goals.verdict("**Outcome: refuted**") == "refuted"
    found = goals.parse_hypotheses(
        '```json\n{"hypotheses": [{"statement": "Short calls grow first", '
        '"prediction": "x2 the day before"}, {"prediction": "no statement"}]}\n```'
    )
    assert found == [{"statement": "Short calls grow first", "prediction": "x2 the day before"}]
    # A step that names the search period only does not stand against a verdict.
    kept, notes = goals._against(
        [
            "Step 1 should cover 30.09–11.10, but it ran no query of its own: …",
            "Step 2 should cover 12.10–23.10, but none of its queries looks at 15.10–20.10. …",
            'The owner answered "x" with "y" after steps 1 had started: …',
        ],
        A,
        B,
    )
    assert kept == [
        "Step 2 should cover 12.10–23.10, but none of its queries looks at 15.10–20.10. …"
    ]
    assert notes == []
    # Task #46: a step that re-read another step's table and a verdict step
    # that ran out of steps are notes beside "confirmed", not faults.
    kept, notes = goals._against(
        [
            "Step 2 should cover 13.10–23.10, but it ran no query of its own: …",
            "Step 4 ran out of steps: its result was written afterwards from partial work. …",
            "Step 3 cites #99: not a query of this task (made up, or another task's). …",
        ],
        A,
        B,
    )
    assert [f[:6] for f in notes] == ["Step 2", "Step 4"]
    assert kept == ["Step 3 cites #99: not a query of this task (made up, or another task's). …"]


def plan(title):
    return say(json.dumps({"checks": [{"title": title, "instructions": "", "after": []}]}))


def sql(where):
    return call("mac__clickhouse_query", sql=f"SELECT count() FROM t WHERE {where}")


def wait_board(client, goal_id, hypothesis_id, statuses, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        g = client.get(f"/api/goals/{goal_id}").json()
        h = next(h for h in g["hypotheses"] if h["id"] == hypothesis_id)
        if h["status"] in statuses:
            return g, h
        time.sleep(0.05)
    raise AssertionError(f"hypothesis still {h['status']}")


def test_a_goal_from_passport_to_a_confirmed_hypothesis(make_client):
    search_period = "d BETWEEN '2026-09-30' AND '2026-10-11'"
    fake = FakeOllama(
        replies=[
            # The passport.
            plan("Volumes"),
            sql(search_period),
            say("Result: 5 CIDs a day (query #1)."),
            say("Result: no errors."),
            say("Passport: 5 CIDs a day (query #1)."),
            # The owner's theory: the search, which may not look at the held-out days.
            plan("Short calls"),
            sql("d >= '2026-09-30'"),
            sql(search_period),
            say("Result: short calls x3 the day before (query #2)."),
            say("Result: no errors."),
            say("Short calls grow 3x the day before (query #2).\n\nOutcome: supported"),
            # The judge, on the held-out days.
            plan("Held out"),
            sql("d BETWEEN '2026-10-12' AND '2026-10-23'"),
            say("Result: x2.5 on the held-out days, mirror x1.1 (query #3)."),
            say("Result: no errors."),
            say("It holds: x2.5 against x1.1 (query #3).\nVerdict: confirmed"),
            # The generator, then a search that does not support its first hypothesis.
            say(
                json.dumps(
                    {
                        "hypotheses": [
                            {"statement": "Night calls grow", "prediction": "x2 at night"},
                            {"statement": "Codes 503 grow", "prediction": "share > 10%"},
                        ]
                    }
                )
            ),
            plan("Night"),
            sql(search_period),
            say("Result: no difference at night (query #4)."),
            say("Result: no errors."),
            say("No difference (query #4).\nOutcome: not supported"),
        ]
    )
    client = make_client(fake)

    async def query(args, ctx):
        return sql_result([["2026-10-01", 1]], sql=args["sql"])

    tool = Tool(
        "mac__clickhouse_query",
        "[node mac] SQL",
        {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
        query,
        node="mac",
        remote="clickhouse_query",
    )

    async def source(project_id=None):
        return [tool]

    client.app.state.runner.tool_source = source
    project_id = project(client)
    body = {
        "project_id": project_id,
        "goal": "What predicts that an acme CID goes bad today",
        "criterion": "a sign that catches most bad days a day ahead",
        "search": "30.09–11.10.2026",
        "holdout": "12–23.10.2026",
    }
    assert client.post("/api/goals", json={**body, "holdout": "05–20.10.2026"}).status_code == 409
    goal_id = client.post("/api/goals", json=body).json()["goal_id"]
    assert client.post("/api/goals", json=body).status_code == 409  # one goal at a time

    g = client.get(f"/api/goals/{goal_id}").json()
    assert (g["search_from"], g["holdout_to"]) == ("2026-09-30", "2026-10-23")
    passport = wait_task(client, g["passport_task_id"])
    assert passport["status"] == "done" and "12.10.2026–23.10.2026" in passport["goal"]
    theory = client.post(
        f"/api/goals/{goal_id}/hypotheses",
        json={"statement": "Short calls grow the day before", "prediction": "x2 or more"},
    ).json()["hypothesis_id"]
    g = client.get(f"/api/goals/{goal_id}").json()
    assert g["passport"].startswith("Passport: 5 CIDs") and g["passport_status"] == "done"

    search_task = client.post(f"/api/hypotheses/{theory}/check").json()["task_id"]
    assert client.post(f"/api/hypotheses/{theory}/check").status_code == 409
    g, h = wait_board(client, goal_id, theory, ("confirmed", "refuted", "untestable", "error"))
    assert h["status"] == "confirmed", h["verdict"]
    assert h["search_task_id"] == search_task and h["test_number"] == 1

    # The search's query over the held-out days was refused in code, never run.
    search = client.get(f"/api/tasks/{search_task}").json()
    check_run = next(s for s in search["steps"] if s["kind"] == "check")["run_id"]
    spans = client.get(f"/api/runs/{check_run}").json()["spans"]
    refused = [s["error"] for s in spans if s["kind"] == "tool" and s["error"]]
    assert len(refused) == 1 and "held out for the judge" in refused[0]
    assert search["steps"][1]["queries"] == [2]
    # The search was given the passport; the judge, the search's report and the correction.
    assert "Passport: 5 CIDs a day" in search["goal"] and "x2 or more" in search["goal"]
    judge = client.get(f"/api/tasks/{h['judge_task_id']}").json()
    assert "Short calls grow 3x" in judge["goal"] and "test number 1" in judge["goal"]
    assert "significance level of 0.05" in judge["goal"]

    # The owner steers in words; the generator reads them.
    # The Goals page hears of it through /api/goals/events and redraws in place.
    steer = {"goal": "What predicts a bad CID, by hour first", "criterion": "Hours before days"}
    with client.stream("GET", "/api/goals/events") as events:
        time.sleep(0.5)  # the stream has read the board once
        assert client.put(f"/api/goals/{goal_id}", json=steer).is_success
        lines = events.iter_lines()
        assert next(line for line in lines if line.startswith("event:")) == "event: change"
    g = client.get(f"/api/goals/{goal_id}").json()
    assert (g["goal"], g["criterion"]) == (steer["goal"], steer["criterion"])
    assert client.put(f"/api/goals/{goal_id}", json={"goal": "short"}).status_code == 422

    # The generator's hypotheses join the queue; a search that does not support one
    # refutes it without opening the held-out days, so it is not counted as a test.
    client.post(f"/api/goals/{goal_id}/generate")
    deadline = time.monotonic() + 10
    while len(client.get(f"/api/goals/{goal_id}").json()["hypotheses"]) < 3:
        assert time.monotonic() < deadline, "the generator queued nothing"
        time.sleep(0.05)
    board = client.get(f"/api/goals/{goal_id}").json()["hypotheses"]
    assert [(x["source"], x["status"]) for x in board] == [
        ("owner", "confirmed"),
        ("generator", "queued"),
        ("generator", "queued"),
    ]
    asked = fake.chats[16]["messages"][1]["content"]
    assert "#1 [confirmed] [owner's theory] Short calls" in asked
    assert "by hour first" in asked and "Hours before days" in asked
    night = board[1]["id"]
    client.post(f"/api/hypotheses/{night}/check")
    _, h = wait_board(client, goal_id, night, ("confirmed", "refuted", "untestable", "error"))
    assert h["status"] == "refuted" and h["judge_task_id"] is None and h["test_number"] is None
    assert client.post(f"/api/hypotheses/{board[2]['id']}/drop").json() == {"ok": True}

    # The project's chat follows the goal; goal tasks add no cards of their own.
    chat = client.get("/api/messages", params={"project_id": project_id}).json()
    said = [m["content"] for m in chat]
    assert said[0].startswith(f"Goal #{goal_id} started")
    assert any("Short calls grow the day before" in m and ": confirmed." in m for m in said)
    assert not any(m["task"] for m in chat)

    # Paused: nothing new starts. Closed: another goal may start.
    assert client.put(f"/api/goals/{goal_id}/status", json={"status": "paused"}).is_success
    assert client.post(f"/api/goals/{goal_id}/generate").status_code == 409
    assert client.put(f"/api/goals/{goal_id}/status", json={"status": "closed"}).is_success
    assert client.put(f"/api/goals/{goal_id}", json=steer).status_code == 409
    listed = client.get("/api/goals").json()[0]
    assert (listed["status"], listed["confirmed"], listed["refuted"]) == ("closed", 1, 1)
    assert client.post("/api/goals/999/generate").status_code == 404


def test_a_confirmed_verdict_the_code_checks_fault_is_not_confirmed(make_client):
    fake = FakeOllama(
        replies=[
            plan("Volumes"),
            say("Result: a passport."),
            say("Result: ok."),
            say("Passport."),
            plan("Search"),
            say("Result: x3."),
            say("Result: ok."),
            say("Outcome: supported"),
            plan("Judge"),
            say("Result: x2.5 on the held-out days."),  # no query behind it
            say("Result: ok."),
            say("Verdict: confirmed"),
        ]
    )
    client = make_client(fake)
    project_id = project(client)
    goal_id = client.post(
        "/api/goals",
        json={
            "project_id": project_id,
            "goal": "What predicts a bad CID day",
            "search": "30.09–11.10.2026",
            "holdout": "12–23.10.2026",
        },
    ).json()["goal_id"]
    wait_task(client, client.get(f"/api/goals/{goal_id}").json()["passport_task_id"])
    hid = client.post(
        f"/api/goals/{goal_id}/hypotheses", json={"statement": "Short calls grow first"}
    ).json()["hypothesis_id"]
    client.post(f"/api/hypotheses/{hid}/check")
    _, h = wait_board(client, goal_id, hid, ("confirmed", "refuted", "untestable", "error"))
    assert h["status"] == "untestable"
    assert "the judge said confirmed" in h["verdict"] and "saved no query" in h["verdict"]


def test_a_search_with_no_outcome_line_is_an_error_checked_again(make_client):
    fake = FakeOllama(
        replies=[
            plan("Volumes"),
            say("Result: a passport."),
            say("Result: ok."),
            say("Passport."),
            plan("Search"),
            say("Result: x3."),
            say("Result: ok."),
            say("Short calls grow 3x."),  # no outcome line
            plan("Search"),
            say("Result: no difference."),
            say("Result: ok."),
            say("No difference.\nOutcome: not supported"),
        ]
    )
    client = make_client(fake)
    project_id = project(client)
    goal_id = client.post(
        "/api/goals",
        json={
            "project_id": project_id,
            "goal": "What predicts a bad CID day",
            "search": "30.09–11.10.2026",
            "holdout": "12–23.10.2026",
        },
    ).json()["goal_id"]
    wait_task(client, client.get(f"/api/goals/{goal_id}").json()["passport_task_id"])
    hid = client.post(
        f"/api/goals/{goal_id}/hypotheses", json={"statement": "Short calls grow first"}
    ).json()["hypothesis_id"]
    client.post(f"/api/hypotheses/{hid}/check")
    _, h = wait_board(client, goal_id, hid, ("confirmed", "refuted", "untestable", "error"))
    assert h["status"] == "error" and "no outcome line" in h["verdict"]
    assert client.post(f"/api/hypotheses/{hid}/check").is_success
    _, h = wait_board(client, goal_id, hid, ("confirmed", "refuted", "untestable"))
    assert h["status"] == "refuted" and h["test_number"] is None


def test_the_owner_deletes_a_goal_and_its_tasks_stay(make_client, database_url):
    fake = FakeOllama(
        replies=[
            plan("Volumes"),
            say("Result: 5 CIDs a day."),
            say("Result: no errors."),
            say("Passport: 5 CIDs a day."),
        ]
    )
    client = make_client(fake)
    project_id = project(client)
    body = {
        "project_id": project_id,
        "goal": "What predicts a bad day",
        "search": "30.09–11.10.2026",
        "holdout": "12–23.10.2026",
    }
    goal_id = client.post("/api/goals", json=body).json()["goal_id"]
    passport_id = client.get(f"/api/goals/{goal_id}").json()["passport_task_id"]
    assert wait_task(client, passport_id)["status"] == "done"
    client.post(f"/api/goals/{goal_id}/hypotheses", json={"statement": "Short calls grow"})

    # Work that can go on (here a task a restart interrupted) keeps the goal.
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("UPDATE tasks SET status = 'interrupted' WHERE id = %s", (passport_id,))
        refused = client.delete(f"/api/goals/{goal_id}")
        assert (refused.status_code, refused.json()["detail"]) == (409, "goal_is_working")
        conn.execute("UPDATE tasks SET status = 'done' WHERE id = %s", (passport_id,))

    assert client.delete(f"/api/goals/{goal_id}").json() == {"ok": True}
    assert client.get(f"/api/goals/{goal_id}").status_code == 404
    assert client.get("/api/goals").json() == []
    assert client.delete(f"/api/goals/{goal_id}").status_code == 404
    # Its task stays, without the goal, and still out of the project's chat.
    task = client.get(f"/api/tasks/{passport_id}").json()
    assert (task["status"], task["goal_id"]) == ("done", None)
    with psycopg.connect(database_url) as conn:
        assert conn.execute(
            "SELECT goal_role FROM tasks WHERE id = %s", (passport_id,)
        ).fetchone() == ("passport",)
    # A new goal can start: the deleted one no longer counts as open.
    assert client.post("/api/goals", json=body).status_code == 200
