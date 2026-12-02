"""Lessons from a source's own SQL errors: learned only from what the database said."""

import asyncio
import json
import time

import psycopg
from fake_ollama import FakeOllama, say
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from test_wait_stages import until

from prophet import source_lessons as sl

CH_FUNC = (
    'RuntimeError: ClickHouse: {"exception": "Code: 46. DB::Exception: Function with name '
    '`toDay` does not exist. In scope SELECT toDay(t) FROM x. (UNKNOWN_FUNCTION)"}'
)
CH_WHERE = (
    "ClickHouse: Code: 184. DB::Exception: Aggregate function argMin(dnis_state, lcr_depth)"
    " AS dnis_state is found in WHERE in query. (ILLEGAL_AGGREGATION) (version 25.7)"
)
CH_WHERE_2 = (
    "ClickHouse: Code: 184. DB::Exception: Aggregate function any(cluster_name) AS"
    " cluster_name is found in WHERE in query. (ILLEGAL_AGGREGATION)"
)
BAD = "SELECT toDay(in_callstart_time) AS d, count() AS n FROM cdr.calls GROUP BY d"
GOOD = "SELECT toDayOfMonth(in_callstart_time) AS d, count() AS n FROM cdr.calls GROUP BY d"


def test_only_the_database_s_own_errors_about_the_sql_are_classified():
    assert sl.classify(CH_FUNC) == ("46:toDay", "toDay")
    # The same mistake in another query, with other columns, is the same key.
    assert sl.classify(CH_WHERE) == sl.classify(CH_WHERE_2)
    assert sl.classify(CH_WHERE)[0] == "184:aggregate function is found in where"
    pg = 'PostgreSQL UndefinedColumn 42703: column "carrier" does not exist'
    assert sl.classify(pg) == ("42703:carrier", "carrier")
    assert sl.classify("MS SQL Server: 207: Invalid column name 'Amount'") == (
        "207:Amount",
        "Amount",
    )
    # Limits and a database that did not answer teach nothing.
    assert sl.classify("ClickHouse did not answer within 630 s") is None
    assert sl.classify("ClickHouse: Code: 159. DB::Exception: Timeout exceeded: 600") is None
    assert (
        sl.classify("ClickHouse: Code: 241. DB::Exception: Memory limit (total) exceeded") is None
    )
    assert sl.classify("compute: the formula could not be parsed") is None
    assert sl.classify(None) is None


def _span(run_id, sql, error=None, name="query_cdr"):
    return {"run_id": run_id, "name": name, "input": {"arguments": {"sql": sql}}, "error": error}


def test_a_pair_is_a_refused_query_and_the_next_accepted_fix_of_it():
    spans = [_span(1, BAD, CH_FUNC), _span(1, GOOD)]
    [p] = sl.pairs(spans)
    assert p["key"] == "46:toDay" and p["fixed"] == GOOD and "Code: 46" in p["error"]
    # Another query next is no fix; nor one in another run, nor on another source.
    other = "SELECT carrier_name, sum(cost) FROM cdr.rates WHERE cost > 0 GROUP BY 1"
    assert sl.pairs([_span(1, BAD, CH_FUNC), _span(1, other)]) == []
    assert sl.pairs([_span(1, BAD, CH_FUNC), _span(2, GOOD)]) == []
    assert sl.pairs([_span(1, BAD, CH_FUNC), _span(1, GOOD, name="query_sales")]) == []
    # A "fix" that still calls the unknown function passed for another reason.
    assert sl.pairs([_span(1, BAD, CH_FUNC), _span(1, BAD + " LIMIT 5")]) == []
    # A timeout followed by a smaller query teaches nothing.
    slow = "ClickHouse did not answer within 630 s"
    assert sl.pairs([_span(1, BAD, slow), _span(1, GOOD)]) == []
    # Statements of one batch call count one by one.
    batch = {
        "run_id": 1,
        "name": "query_cdr",
        "input": {"arguments": {"sql": [BAD, GOOD]}},
        "output": {"results": [{"sql": BAD, "error": CH_FUNC}, {"kind": "sql_result"}]},
        "error": None,
    }
    assert [p["key"] for p in sl.pairs([batch])] == ["46:toDay"]


def test_the_written_rule_is_checked_in_code():
    lesson = {"name": "toDay"}
    ex = [{"error": "Code: 46. Function with name `toDay` does not exist", "fixed": GOOD}]
    ok = "Use `toDayOfMonth(in_callstart_time)`: `toDay` does not exist."
    assert sl.check({"rule": ok}, lesson, ex) == (ok, "")
    # It must name what the database named, and nothing no accepted query has.
    assert sl.check({"rule": "Use `toDayOfMonth`."}, lesson, ex)[0] is None
    made_up = "`toDay` does not exist: use `toDayNum(route_name)`."
    rule, why = sl.check({"rule": made_up}, lesson, ex)
    assert rule is None and "route_name" in why and "toDayNum" in why
    assert sl.check({"none": "no general rule"}, lesson, ex) == (None, "no rule: no general rule")
    assert sl.check({"rule": "`toDay` " + "x" * 400}, lesson, ex)[1] == "the rule is too long"
    assert sl.check("toDay", lesson, ex)[0] is None


def _task(conn, n, *, status="done", review="Confirmed: all.", bad=BAD, good=GOOD):
    """A finished task whose run was refused once, then fixed."""
    conv = conn.execute("INSERT INTO conversations (title) VALUES ('t') RETURNING id").fetchone()[0]
    task = conn.execute(
        "INSERT INTO tasks (goal, status, conversation_id) VALUES (%s, %s, %s) RETURNING id",
        (f"goal {n}", status, conv),
    ).fetchone()[0]
    conn.execute(
        "INSERT INTO task_steps (task_id, position, kind, title, status, result)"
        " VALUES (%s, 1, 'review', 'Review', 'done', %s)",
        (task, review),
    )
    run = conn.execute(
        "INSERT INTO runs (conversation_id, status, model, state) VALUES (%s, 'done', 'm', '{}')"
        " RETURNING id",
        (conv,),
    ).fetchone()[0]
    for i, (sql, error) in enumerate(((bad, CH_FUNC), (good, None))):
        conn.execute(
            "INSERT INTO trace_spans (run_id, step, kind, name, input, error, started_at,"
            " duration_ms) VALUES (%s, %s, 'tool', 'query_cdr', %s, %s, now(), 1)",
            (run, i, Jsonb({"arguments": {"sql": sql}}), error),
        )
    return task


def _lessons(client):
    return next(s for s in client.get("/api/sources").json() if s["name"] == "cdr")["lessons"]


def _learn(client, task):
    """Rating a task 👍 learns from it, as the task's end does."""
    assert client.put(f"/api/tasks/{task}/rating", json={"good": True}).is_success


SOURCE = {
    "name": "cdr",
    "kind": "clickhouse",
    "url": "http://ch.test:8123",
    "username": "prophet_ro",
    "password": "pw",
}


def test_a_lesson_is_shown_only_when_proven_and_a_bad_task_takes_it_back(make_client, database_url):
    fake = FakeOllama(replies=[])
    client = make_client(fake)
    assert client.post("/api/sources", json=SOURCE).is_success
    with psycopg.connect(database_url, autocommit=True) as conn:
        disputed = _task(conn, 0, review="Confirmed: none.\nDisputed:\n- the peak hour (q #3)")
        unfinished = _task(conn, 9, status="failed")
        tasks = [_task(conn, n) for n in (1, 2, 3)]

    # Tasks whose review disputed findings, or that did not finish, teach nothing.
    for t in (disputed, unfinished):
        _learn(client, t)
    _learn(client, tasks[0])
    [watched] = until(lambda: _lessons(client))
    assert watched["status"] == "watching" and watched["rule"] is None
    assert watched["pairs"] == 1 and watched["tasks"] == [tasks[0]]
    assert watched["example"]["fixed"] == GOOD
    _learn(client, tasks[1])
    until(lambda: _lessons(client)[0]["pairs"] == 2)
    assert fake.chats == []  # nothing written, nothing shown: on probation

    # The third task proves it: the role Lessons writes it, code checks it.
    rule = "`toDay` does not exist: use `toDayOfMonth(in_callstart_time)`."
    fake.replies.append(say(json.dumps({"rule": rule})))
    _learn(client, tasks[2])
    shown = until(lambda: (ls := _lessons(client)) and ls[0]["status"] == "active" and ls[0])
    assert shown["rule"] == rule and shown["pairs"] == 3
    prompt = fake.chats[-1]["messages"][1]["content"]
    assert "Refused query" in prompt and GOOD in prompt and fake.chats[-1]["tools"] == []

    # Shown with the source's tool.
    async def described():
        async with await psycopg.AsyncConnection.connect(database_url) as conn:
            conn.row_factory = dict_row
            return await sl.shown(conn)

    [(_, rules)] = asyncio.run(described()).items()
    assert rules == [rule]
    assert rule in sl.describe(rules) and sl.describe([]) == ""

    # A 👎 on one of the proving tasks hides it again until it is proven again.
    assert client.put(f"/api/tasks/{tasks[1]}/rating", json={"good": False}).is_success
    back = until(lambda: (ls := _lessons(client)) and ls[0]["status"] == "watching" and ls[0])
    assert back["pairs"] == 2 and back["rule"] == rule
    assert asyncio.run(described()) == {}
    assert client.delete(f"/api/tasks/{tasks[1]}/rating").is_success
    until(lambda: _lessons(client)[0]["status"] == "active")


def test_the_owner_changes_or_deletes_a_lesson(make_client, database_url):
    client = make_client(FakeOllama(replies=[]))
    assert client.post("/api/sources", json=SOURCE).is_success
    with psycopg.connect(database_url, autocommit=True) as conn:
        task = _task(conn, 1)
    _learn(client, task)
    [lesson] = until(lambda: _lessons(client))
    url = f"/api/source-lessons/{lesson['id']}"
    # The owner's own words are shown at once, as written.
    assert client.put(url, json={"rule": "  Use `toDayOfMonth`, never toDay. "}).is_success
    [mine] = _lessons(client)
    assert mine["status"] == "active" and mine["edited"] and mine["rule"].startswith("Use ")
    assert client.put(url, json={"rule": "x" * 301}).status_code == 422
    assert client.put(url, json={"rule": " "}).status_code == 422
    # Deleted: gone, and the same mistake is not learned again.
    assert client.delete(url).is_success
    assert _lessons(client) == []
    with psycopg.connect(database_url, autocommit=True) as conn:
        again = _task(conn, 2)
    _learn(client, again)
    time.sleep(0.3)
    assert _lessons(client) == []
    assert client.delete(url).status_code == 404
