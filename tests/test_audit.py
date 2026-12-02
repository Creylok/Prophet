"""Checks in code over a task's steps: citations, numbers, dates, owner answers."""

import json
import time
from datetime import UTC, date, datetime

from fake_ollama import FakeOllama, call, say
from test_evidence import fake_node_tool, sql_result
from test_tasks import wait_task

from prophet import audit

T0 = datetime(2026, 10, 28, 1, 0, tzinfo=UTC)


def query(sql, rows):
    return {"sql": sql, "rows": rows, "row_count": len(rows)}


def step(position, result, query_ids, instructions="", started=T0, rewritten=False, cut=()):
    return {
        "helpers_cut": list(cut),
        "position": position,
        "title": f"Step {position}",
        "instructions": instructions,
        "result": result,
        "query_ids": query_ids,
        "started_at": started,
        "rewritten": rewritten,
    }


def test_periods_in_the_forms_the_owner_and_the_planner_write():
    y = 2026
    assert audit.periods("Use only 30.09–23.10.2026 (older rows are excluded)", y) == [
        (date(2026, 9, 30), date(2026, 10, 23))
    ]
    assert audit.periods("find in 30.09–11.10, confirm in 12–23.10", y) == [
        (date(2026, 9, 30), date(2026, 10, 11)),
        (date(2026, 10, 12), date(2026, 10, 23)),
    ]
    assert audit.periods("from 2026-10-12 to 2026-10-15", y) == [
        (date(2026, 10, 12), date(2026, 10, 15))
    ]
    # Numbers that are not dates: a share range, a threshold.
    assert audit.periods("loosen 0.6–0.4, at least 20 legs, 5.5–6.0", y) == []
    assert audit.year_of("only 30.09–23.10.2026", default=2025) == 2026


def test_cited_query_numbers():
    text = "Refusals 32.9% (query #12); both periods (queries #3, #4 and #5). Task #22 aside."
    assert audit.cited(text) == [12, 3, 4, 5]
    # Task #21: a bare number beside marked ones is not a query; a range is.
    assert audit.cited("(query #1088, 8 chunks), queries #1065–1068") == [
        1088,
        1065,
        1066,
        1067,
        1068,
    ]
    # Task #37: Q1–Q4 are quartiles, not queries; "q#12" is a query.
    assert audit.cited("lowest quarter Q1 vs Q4 (query #1534), Q1-Q4 and q#12") == [1534, 12]


def test_a_period_the_queries_do_not_cover_is_flagged():
    queries = {
        1: query("SELECT ... WHERE day >= '2026-09-30' AND day < '2026-10-03'", [[5]]),
        2: query("SELECT day, n FROM t GROUP BY day", [["2026-10-09", 1], ["2026-10-11", 2]]),
    }
    steps = [step(1, "Result: 5 (query #1).", [1, 2], instructions="events in 30.09–11.10")]
    found = audit.findings("goal", steps, queries, [], 2026)
    assert found == [
        "Step 1 should cover 30.09–11.10, but none of its queries looks at 04.10–08.10. "
        "A result for the whole period is not proven."
    ]
    # Covered: no finding. A gap of a weekend is not worth one.
    queries[1]["sql"] = "SELECT ... WHERE day BETWEEN '2026-09-30' AND '2026-10-06'"
    assert audit.findings("goal", steps, queries, [], 2026) == []


def test_a_step_that_names_a_period_and_ran_nothing_over_it():
    # Task #22: the P1 scan ran no query and cited the foundation's.
    queries = {1: query("SELECT ... WHERE d BETWEEN '2026-09-30' AND '2026-10-23'", [[5]])}
    steps = [
        step(1, "Result: 5 (query #1).", [1]),
        step(2, "Result: not run (query #1).", [], "30.09–11.10 in chunks 30.09–02.10, 03–05.10"),
        step(3, "Result: 7 (query #1).", [1, 2], "days 12–23.10"),
    ]
    queries[2] = query("SELECT count() FROM t", [[7]])
    steps[2]["query_ids"] = [2]
    found = audit.findings("goal", steps, queries, [], 2026)
    assert found == [
        "Step 2 should cover 30.09–11.10, 30.09–02.10, 03.10–05.10, but it ran no query of its "
        "own: what it says about "
        "that period rests on other steps' numbers or on none.",
        "Step 3 should cover 12.10–23.10, but none of its queries shows which days it looked "
        "at (no date filter, no dates in the result).",
    ]


def test_the_goal_s_period_is_checked_over_all_queries():
    queries = {1: query("SELECT ... WHERE day >= '2026-10-15' AND day <= '2026-10-18'", [[5]])}
    steps = [step(1, "Result: 5 (query #1).", [1])]
    found = audit.findings("Use only 30.09–23.10.2026.", steps, queries, [], 2026)
    assert found == [
        "The goal names 30.09–23.10, but no query of the task looks at 30.09–14.10, 19.10–23.10."
    ]


def test_steps_without_evidence_foreign_citations_and_cut_work():
    queries = {1: query("SELECT 1", [[42]])}
    steps = [
        step(1, "Result: the share is 37% and grows.", []),
        step(2, "Result: 42 (query #1), 17 (query #9).", [1]),
        step(3, "Result: 42 (query #1).", [1], rewritten=True),
    ]
    found = audit.findings("goal", steps, queries, [], 2026)
    assert found[0].startswith("Step 1 saved no query and cites none")
    assert "Step 2 cites #9: not a query of this task" in found[1]
    assert found[2].startswith("Step 3 ran out of steps")
    assert len(found) == 3


def test_an_owner_answer_that_other_steps_did_not_get():
    later = datetime(2026, 10, 28, 2, 0, tzinfo=UTC)
    steps = [step(1, "Result: ok.", [], started=T0), step(2, "Result: ok.", [], started=later)]
    answers = [
        {
            "question": "Count per leg?",
            "answer": "Yes, per leg",
            "position": 2,
            "answered_at": datetime(2026, 10, 28, 2, 30, tzinfo=UTC),
        }
    ]
    found = audit.findings("goal", steps, {}, answers, 2026)
    assert found == [
        'The owner answered "Count per leg?" with "Yes, per leg" after steps 1 had started: '
        "they did not get this answer. Check that their definitions and conclusions agree with it."
    ]


def test_a_task_hands_the_code_checks_to_the_reviewer_and_the_report(make_client):
    plan = json.dumps(
        {
            "checks": [
                {"title": "Calls", "instructions": "calls by day in 01.10–10.10", "after": []},
                {"title": "Share", "instructions": "refusal share", "after": [1]},
                {"title": "Again", "instructions": "refusal share by carrier", "after": [2]},
            ]
        }
    )
    fake = FakeOllama(
        replies=[
            say(plan),
            call("mac__clickhouse_query", sql="SELECT day, count() FROM t GROUP BY day"),
            say("Result: 160 calls on 16.10 and 999 in total (query #1)."),
            call("ask_owner", question="Per leg or per attempt?"),
            say("Result: per leg, 30% of legs are refused."),
            say("Result: by carrier, as the owner said."),
            say("Result: reviewed."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    rows = [[f"2026-10-{d:02d}", d * 10] for d in (1, 2, 3, 16)]
    tool = fake_node_tool(sql_result(rows))

    async def source(project_id=None):
        return [tool]

    client.app.state.runner.tool_source = source
    task_id = client.post("/api/tasks", json={"goal": "Count calls"}).json()["task_id"]
    deadline = time.monotonic() + 10
    while not (asked := client.get("/api/questions").json()) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert asked, "the check did not ask"
    # The question is saved a moment before its run waits for the answer.
    url = f"/api/questions/{asked[0]['id']}/answer"
    while client.post(url, json={"text": "Per leg."}).status_code == 409:
        assert time.monotonic() < deadline, "the run never waited for the answer"
        time.sleep(0.05)
    task = wait_task(client, task_id)
    assert task["status"] == "done"

    # A check that starts after the answer gets it.
    third = fake.chats[5]["messages"][1]["content"]
    assert "Q: Per leg or per attempt?" in third and "A: Per leg." in third

    review = next(s for s in task["steps"] if s["kind"] == "review")
    shown = review["instructions"]
    assert shown.startswith("Checks done in code:")
    assert "Step 1 should cover 01.10–10.10" in shown and "04.10–10.10" in shown
    assert "Step 2 saved no query and cites none" in shown
    assert 'answered "Per leg or per attempt?"' in shown and "steps 1 had started" in shown
    reviewer = fake.chats[6]["messages"][1]["content"]
    assert "Checks done in code over these steps" in reviewer and "04.10–10.10" in reviewer
    assert "04.10–10.10" in fake.chats[7]["messages"][1]["content"]


def test_a_pool_window_beside_the_event_window_is_not_coverage():
    # Task #22: CIDs first seen in 30.09–12.10, events only in 14–19.10.
    sql = (
        "WITH pool AS (SELECT ani FROM t WHERE first_seen BETWEEN '2026-09-30' AND "
        "'2026-10-12') SELECT ... WHERE in_callstart_time >= '2026-10-14' "
        "AND in_callstart_time < '2026-10-19'"
    )
    assert audit.query_spans(query(sql, [[1]])) == [(date(2026, 10, 14), date(2026, 10, 19))]
    # Before and after windows of the same width both count; an IN list gives days.
    both = (
        "WHERE d BETWEEN '2026-10-01' AND '2026-10-03' OR d BETWEEN '2026-10-04' AND '2026-10-06'"
    )
    assert len(audit.query_spans(query(both, []))) == 2
    listed = "WHERE d IN ('2026-10-01', '2026-10-05') AND x >= '2026-10-01' AND x < '2026-10-09'"
    assert audit.query_spans(query(listed, [])) == [
        (date(2026, 10, 1), date(2026, 10, 1)),
        (date(2026, 10, 5), date(2026, 10, 5)),
        (date(2026, 10, 1), date(2026, 10, 9)),
    ]


def test_work_a_step_says_it_did_not_do_and_helpers_cut_short():
    # Task #27: steps said "not completed", and helper 329 hit its step limit.
    assert audit.undone("Result: 12% of calls were not completed by the carrier.") is None
    assert audit.undone("Result: not confirmed (query #3).") is None
    for text in (
        "Result: chunks 3 and 4 were not run because of the step limit.",
        "The event study query was not executed.",
        "The analysis for 06–11.10 has not been completed yet.",
        "Шаги 2–3 не выполнены.",
    ):
        assert audit.undone(text), text
    queries = {1: query("SELECT 1", [[42]])}
    steps = [
        step(1, "Result: 42 (query #1). Chunks 3 and 4 were not run.", [1]),
        step(2, "Result: 42 (query #1).", [1], cut=[329]),
    ]
    assert audit.findings("goal", steps, queries, [], 2026) == [
        'Step 1 says part of its work was not done: "Chunks 3 and 4 were not run". Its '
        "conclusion covers only what was run; it is not a result for the rest.",
        "Step 2: its helper runs #329 ran out of steps, so what they gave back is partial. "
        "Check that the step does not treat it as complete.",
    ]


def test_separate_periods_of_a_step():
    y = 2026
    chunks = audit.periods("chunks 30.09–02.10, 03–05.10, 06–08.10", y)
    assert len(audit.disjoint(chunks)) == 3
    overlapping = audit.periods("30.09–23.10: find in 30.09–11.10, confirm in 12–23.10", y)
    assert len(audit.disjoint(overlapping)) == 2


def test_a_combining_step_with_bare_query_numbers():
    # Task #28: the last step cited "step 1 = #1340" and ran no query of its own.
    queries = {
        1340: query("SELECT ... WHERE d BETWEEN '2026-10-01' AND '2026-10-03'", [[5]]),
        1343: query("SELECT ... WHERE d BETWEEN '2026-10-01' AND '2026-10-03'", [[7]]),
    }
    steps = [
        step(1, "Result: 5 (query #1340).", [1340], "legs by day in 01–03.10"),
        step(2, "Result: 7 (query #1343).", [1343], "outcomes in 01–03.10"),
        step(3, "Result: step 1 = #1340, step 2 = #1343; task #22 aside.", [], "01–03.10"),
    ]
    assert audit.findings("goal", steps, queries, [], 2026) == []
    # Citing one other step is not combining: #22's scan leaned on the foundation.
    steps[2]["result"] = "Result: as in step 1 = #1340."
    found = audit.findings("goal", steps, queries, [], 2026)
    assert found == [
        "Step 3 should cover 01.10–03.10, but it ran no query of its own: what it says "
        "about that period rests on other steps' numbers or on none."
    ]


def test_goal_1_a_week_beside_a_day_of_the_same_column_and_the_held_out_days():
    # Goal #1: the week 19–23.10 against Monday 26.10, both on the same column.
    sql = (
        "SELECT ... WHERE (toDate(start) >= '2026-10-19' AND toDate(start) < '2026-10-24')"
        " OR (toDate(start) >= '2026-10-26' AND toDate(start) < '2026-10-27')"
    )
    assert audit.query_spans(query(sql, [])) == [
        (date(2026, 10, 19), date(2026, 10, 24)),
        (date(2026, 10, 26), date(2026, 10, 27)),
    ]
    # "Never query 13–16.10" names the held-out days: not a period to cover.
    queries = {1: query(sql, [[1]])}
    steps = [step(1, "Result: 34% (query #1).", [1], "19–26.10; never query 13–16.10")]
    assert audit.findings("goal", steps, queries, [], 2026) != []
    held_out = (date(2026, 10, 13), date(2026, 10, 16))
    assert audit.findings("goal", steps, queries, [], 2026, held_out) == []
    goal = "Search 19–26.10, held out 13–16.10"
    assert audit.findings(goal, steps, queries, [], 2026, held_out) == []


def test_a_review_with_no_answer_is_a_failed_step(make_client):
    plan = json.dumps({"checks": [{"title": "Calls", "instructions": "", "after": []}]})
    fake = FakeOllama(
        replies=[
            say(plan),
            say("Result: 5 calls."),
            say("Could not answer: out of steps."),
            say("Could not answer: out of steps."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Count calls"}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    review = next(s for s in task["steps"] if s["kind"] == "review")
    assert review["status"] == "failed"
    reporter = fake.chats[-1]["messages"][-1]["content"]
    assert "The review failed" in reporter and "Could not answer" not in reporter


def test_numbers_in_a_report_must_come_from_the_task():
    sources = ["av35 2022178 / 731943, total 10 570 431", '{"value": 0.33950}']
    report = (
        "On 26.10.2026 (query #1600, 17:54) 23 clusters: av35 2,02 млн / 731 943, "
        "share 33.95 % and 33,9 %; total 10 570 431, ok 4 868 472 = 46.06 %; day 26.10."
    )
    assert audit.unbacked(report, sources) == ["4 868 472", "46.06"]
    assert audit.unbacked("nothing to check: 12 rows, 3 days", []) == []
    # Task #62: a grouped number with decimals failed the whole task.
    assert audit.unbacked("a loss of 27 489.26 GEL and 1,274.43", ["27489.26"]) == ["1,274.43"]


def test_sql_traps_find_a_sunday_first_weekday_set_and_and_or_without_brackets():
    from prophet.audit import sql_traps

    # Task #53: "weekdays" that drop Mondays and keep Saturdays.
    (trap,) = sql_traps("SELECT count() FROM cdr WHERE toDayOfWeek(d) NOT IN (1, 7)")
    assert "1 is Monday" in trap
    assert sql_traps("SELECT count() FROM cdr WHERE toDayOfWeek(d) BETWEEN 2 AND 6")
    assert sql_traps("SELECT count() FROM cdr WHERE toDayOfWeek(d) NOT IN (6, 7)") == []
    assert sql_traps("SELECT 1 FROM cdr WHERE toDayOfWeek(d, 1) IN (1, 7)") == []
    # Task #51: the OR took the hour filter off one day.
    (trap,) = sql_traps(
        "SELECT 1 FROM cdr WHERE d = '2026-10-27' AND h >= 10 OR d = '2026-10-28' GROUP BY h"
    )
    assert "AND binds before OR" in trap
    for fine in (
        "SELECT 1 FROM cdr WHERE (d = 1 AND h >= 10) OR d = 2",
        "SELECT 1 FROM cdr WHERE d BETWEEN 1 AND 2 AND x = 'a OR b'",
        "SELECT countIf(a OR b) FROM cdr WHERE a = 1 AND (c = 1 OR c = 2)",
        "SELECT 1 FROM cdr WHERE CASE WHEN a = 1 OR b = 2 THEN 1 WHEN c = 1 AND d = 2 THEN 2 END",
        "SELECT 1 FROM cdr -- a OR b\nWHERE a = 1 AND b = 2",
    ):
        assert sql_traps(fine) == [], fine


def test_a_chat_answer_is_checked_against_tools_and_the_owner_not_itself():
    # Run #2807 repeated "3335" from its own last answer; its command gave 3212.
    messages = [
        {"role": "system", "content": "notes: 1500 clients"},
        {"role": "user", "content": "count the chats"},
        {"role": "assistant", "content": "98 files, 3335 messages."},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "", "tool_calls": [{"goal": "4444 rows"}]},
        {"role": "tool", "content": "98 files\n3212 messages"},
    ]
    assert audit.chat_unbacked("3335 messages, 4444 rows", messages) == ["3335", "4444"]
    assert audit.chat_unbacked("3212 messages of 1500 clients in 2026.", messages) == []
    assert audit.chat_unbacked("3335", messages[:4]) == []  # no tool: not checked
