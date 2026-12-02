"""search_past: earlier tasks of the same project, by the words of their goal and report."""

import psycopg
from fake_ollama import FakeOllama, call, say
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from test_agent import wait_status

from prophet.past import search


def add_task(conn, goal, report, project_id=None, status="done", goal_role=None, sqls=()):
    """A finished task with one run and its queries; returns (task, run, query ids)."""
    conv = conn.execute(
        "INSERT INTO conversations (title) VALUES ('Task') RETURNING id"
    ).fetchone()["id"]
    task = conn.execute(
        "INSERT INTO tasks (goal, status, conversation_id, project_id, report, goal_role)"
        " VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
        (goal, status, conv, project_id, report, goal_role),
    ).fetchone()["id"]
    run = conn.execute(
        "INSERT INTO runs (conversation_id, status, model, state, project_id)"
        " VALUES (%s, 'done', 'm', '{}', %s) RETURNING id",
        (conv, project_id),
    ).fetchone()["id"]
    ids = [
        conn.execute(
            "INSERT INTO queries (run_id, node, tool, arguments, sql, columns, rows, row_count,"
            " result_sha256, source) VALUES (%s, 'mac', 'q', '{}', %s, %s, '[]', 3, %s, 'cdr')"
            " RETURNING id",
            (run, sql, Jsonb([{"name": "n"}]), "0" * 64),
        ).fetchone()["id"]
        for sql in sqls
    ]
    return task, run, ids


def project(conn, name):
    conv = conn.execute(
        "INSERT INTO conversations (title) VALUES (%s) RETURNING id", (name,)
    ).fetchone()["id"]
    return conn.execute(
        "INSERT INTO projects (name, conversation_id) VALUES (%s, %s) RETURNING id", (name, conv)
    ).fetchone()["id"]


def test_finds_earlier_tasks_of_the_project_with_their_cited_queries(make_client, database_url):
    client = make_client(FakeOllama())
    db = client.app.state.runner.db
    with psycopg.connect(database_url, row_factory=dict_row, autocommit=True) as conn:
        prod, other = project(conn, "Production"), project(conn, "Northwind")
        _, _, (q1, q2, q3) = add_task(
            conn,
            "Где теряются звонки VOXA на 555 по часам",
            "VOXA первым в часы 10–18. Отказы 555 растут днём.",
            prod,
            sqls=["SELECT 1", "SELECT hour, count() FROM cdr GROUP BY hour", "SELECT 3"],
        )
        conn.execute(
            "UPDATE tasks SET report = report || ' (query #' || %s || ')' WHERE goal LIKE 'Где%%'",
            (q2,),
        )
        add_task(conn, "Отказы 555 в Northwind", "Отказы 555 редки.", other, sqls=["SELECT 9"])
        add_task(conn, "Погода", "Ничего про звонки.", prod)
        add_task(conn, "Отказы 555, ещё идёт", None, prod, status="running")
        own, run, _ = add_task(conn, "Новая задача про отказы 555", None, prod, "running")

    out = client.portal.call(search, db, run, "отказ 555 VOXA")
    assert [t["goal"] for t in out["tasks"]] == ["Где теряются звонки VOXA на 555 по часам"]
    found = out["tasks"][0]
    assert found["queries"] == [
        {
            "query_id": q2,
            "rows": 3,
            "sql": "SELECT hour, count() FROM cdr GROUP BY hour",
            "source": "cdr",
        }
    ]
    assert "<b>" in found["excerpt"]  # the matched words are marked
    assert "get_query" in out["note"]
    assert q1 and q3

    # Any word may match; one that matches nothing gives an empty list.
    assert client.portal.call(search, db, run, "погода")["tasks"][0]["goal"] == "Погода"
    assert client.portal.call(search, db, run, "квазар")["tasks"] == []


def test_a_goal_search_never_sees_a_judge(make_client, database_url):
    client = make_client(FakeOllama())
    db = client.app.state.runner.db
    with psycopg.connect(database_url, row_factory=dict_row, autocommit=True) as conn:
        add_task(conn, "Судья: отказы 555 на отложенных днях", "Подтверждено.", goal_role="judge")
        add_task(conn, "Поиск: отказы 555", "Похоже на правду.", goal_role="search")
        _, search_run, _ = add_task(conn, "Поиск: ещё", None, status="running", goal_role="search")
        _, plain_run, _ = add_task(conn, "Обычная задача", None, status="running")
    seen = client.portal.call(search, db, search_run, "отказы 555")["tasks"]
    assert [t["goal"] for t in seen] == ["Поиск: отказы 555"]
    seen = client.portal.call(search, db, plain_run, "отказы 555")["tasks"]
    assert len(seen) == 2


def test_the_agent_can_call_it(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    with psycopg.connect(database_url, row_factory=dict_row, autocommit=True) as conn:
        add_task(conn, "Доля успешных звонков за октябрь", "76,25 % успешных.", sqls=["SELECT 1"])
    fake.replies.extend([call("search_past", text="успешные звонки"), say("Было: 76,25 %.")])
    run = wait_status(client, client.post("/api/messages", json={"text": "?"}).json()["run_id"])
    span = next(s for s in run["spans"] if s["kind"] == "tool")
    assert span["output"]["tasks"][0]["goal"] == "Доля успешных звонков за октябрь"
    assert span["output"]["tasks"][0]["queries"][0]["sql"] == "SELECT 1"
