"""Long-term memory: notes, tasks and chat answers, found by meaning and by words."""

from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from test_agent import wait_status
from test_past import add_task, project

from prophet import memory, memory_files
from prophet.tools import ToolError


@pytest.fixture(autouse=True)
def no_help(monkeypatch):
    """Prophet's own help pages are left out here (tests/test_memory_files.py has them)."""
    monkeypatch.setattr(memory_files, "help_pages", dict)


def connect(database_url):
    return psycopg.connect(database_url, row_factory=dict_row, autocommit=True)


def chat_pair(conn, conversation, question, answer, project_id=None):
    run = conn.execute(
        "INSERT INTO runs (conversation_id, status, model, state, project_id)"
        " VALUES (%s, 'done', 'm', '{}', %s) RETURNING id",
        (conversation, project_id),
    ).fetchone()["id"]
    for role, text in (("user", question), ("assistant", answer)):
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, channel, run_id)"
            " VALUES (%s, %s, %s, 'web', %s)",
            (conversation, role, text, run),
        )
    return run


def a_run(conn, project_id=None):
    conv = conn.execute("INSERT INTO conversations (title) VALUES ('x') RETURNING id").fetchone()
    return conn.execute(
        "INSERT INTO runs (conversation_id, status, model, state, project_id)"
        " VALUES (%s, 'running', 'm', '{}', %s) RETURNING id",
        (conv["id"], project_id),
    ).fetchone()["id"]


def with_embeddings(fake=None):
    fake = fake or FakeOllama(models=("qwen:27b", "bge-m3"))
    fake.meaning = {w: 3 for w in ("звонящего", "звонили", "откуда", "номер", "ani")}
    return fake


def test_chunks_follow_headings_and_cut_long_paragraphs():
    body = "Intro line.\n\n# Nodes\n\nA node runs tools.\n\n## Files\n\nRead only.\n\n" + (
        "Long sentence here. " * 150
    )
    parts = memory.chunks("Doc", body)
    assert parts[0] == ("Doc", "Intro line.")
    assert parts[1] == ("Doc › Nodes", "A node runs tools.")
    assert parts[2][0] == "Doc › Nodes › Files"
    long = [t for h, t in parts[2:] if t.startswith("Long") or "Long" in t]
    assert len(long) >= 3 and all(len(t) <= memory.CHUNK_CHARS for t in long)
    assert memory.chunks("", "   \n\n ") == []


def test_indexes_notes_tasks_and_chat_answers(make_client, database_url):
    fake = with_embeddings()
    client = make_client(fake)
    indexer = client.app.state.indexer
    assert client.put("/api/settings/embed", json={"model": "bge-m3"}).json() == {"model": "bge-m3"}
    with connect(database_url) as conn:
        conn.execute("INSERT INTO settings (key, value) VALUES ('notes', '\"ANI is the caller\"')")
        prod = project(conn, "acme")
        conn.execute(
            "UPDATE projects SET notes = 'DNIS is the number called' WHERE id = %s", (prod,)
        )
        add_task(conn, "Отказы VOXA", "VOXA отказывает днём.", prod)
        add_task(conn, "Судья", "Секрет отложенных дней.", prod, goal_role="judge")
        add_task(conn, "Ещё идёт", None, prod, status="running")
        chat_pair(conn, 1, "Где Mac?", "Mac на 10.0.0.77.")
        conv = conn.execute(
            "SELECT conversation_id FROM projects WHERE id = %s", (prod,)
        ).fetchone()
        chat_pair(conn, conv["conversation_id"], "Что такое CID?", "Номер, который видит абонент.")
        task_conv = conn.execute(
            "SELECT conversation_id FROM tasks WHERE goal = 'Отказы VOXA'"
        ).fetchone()["conversation_id"]
        chat_pair(conn, task_conv, "step", "inside a task: not remembered")

    client.portal.call(indexer.run_pass)
    with connect(database_url) as conn:
        items = conn.execute(
            "SELECT source, kind, trust, project_id, title FROM memory_items ORDER BY id"
        ).fetchall()
        chunks = conn.execute("SELECT * FROM memory_chunks").fetchall()
        runs = conn.execute(
            "SELECT r.id, r.status, r.steps FROM runs r JOIN settings s ON s.key ="
            " 'memory_conversation' AND r.conversation_id = (s.value #>> '{}')::bigint"
        ).fetchall()
        spans = conn.execute("SELECT * FROM trace_spans WHERE run_id = %s", (runs[0]["id"],))
        spans = spans.fetchall()
    assert sorted(i["source"] for i in items) == [
        "message",
        "message",
        "notes",
        "project_notes",
        "task",
    ]
    by = {i["source"]: i for i in items}
    assert by["notes"]["trust"] == "confirmed" and by["notes"]["project_id"] is None
    assert by["task"]["kind"] == "episode" and by["task"]["project_id"] == prod
    assert len(chunks) == 5 and all(c["embed_model"] == "bge-m3" for c in chunks)
    # One traced run for the pass, one span per embedding call.
    assert [r["status"] for r in runs] == ["done"]
    assert [(s["kind"], s["name"], s["model"], s["node"]) for s in spans] == [
        ("llm", "embed", "bge-m3", "gpu")
    ]
    assert fake.embeds[0]["path"] == "/api/embed" and len(fake.embeds[0]["input"]) == 5

    # Nothing new: no call, no run.
    calls = len(fake.embeds)
    assert client.portal.call(indexer.run_pass) == {"synced": 0, "cut": 0, "embedded": 0}
    assert len(fake.embeds) == calls

    # Changed notes are cut and embedded again; emptied notes are forgotten.
    with connect(database_url) as conn:
        conn.execute("UPDATE settings SET value = '\"ANI: who calls\"' WHERE key = 'notes'")
        conn.execute("UPDATE projects SET notes = '' WHERE id = %s", (prod,))
    assert client.portal.call(indexer.run_pass) == {"synced": 1, "cut": 1, "embedded": 1}
    with connect(database_url) as conn:
        sources = {r["source"] for r in conn.execute("SELECT source FROM memory_items")}
        text = conn.execute(
            "SELECT c.text FROM memory_chunks c JOIN memory_items m ON m.id = c.item_id"
            " WHERE m.source = 'notes'"
        ).fetchone()["text"]
    assert "project_notes" not in sources and text == "ANI: who calls"


def test_finds_by_meaning_what_words_miss_and_keeps_projects_apart(make_client, database_url):
    fake = with_embeddings()
    client = make_client(fake)
    db, indexer = client.app.state.runner.db, client.app.state.indexer
    client.put("/api/settings/embed", json={"model": "bge-m3"})
    with connect(database_url) as conn:
        a, b = project(conn, "acme"), project(conn, "Northwind")
        conn.execute("UPDATE projects SET notes = 'ANI - номер звонящего' WHERE id = %s", (a,))
        conn.execute("UPDATE projects SET notes = 'ANI в Northwind - другое' WHERE id = %s", (b,))
        conn.execute("INSERT INTO settings (key, value) VALUES ('notes', '\"Отвечай кратко\"')")
        in_a, in_b, main = a_run(conn, a), a_run(conn, b), a_run(conn)
    client.portal.call(indexer.run_pass)

    out = client.portal.call(
        memory.search, db, llm := client.app.state.runner.llm, in_a, "откуда звонили"
    )
    top = out["found"][0]
    assert top["text"] == "ANI - номер звонящего"
    assert top["found_by"] == ["meaning"] and top["from"] == "the project's memory"
    assert top["trust"] == "confirmed"
    assert all("Northwind" not in f["text"] for f in out["found"])  # another project's memory
    assert "Memory, not proof" in out["note"]
    # The vector of the question is traced in the run that searched.
    with connect(database_url) as conn:
        span = conn.execute("SELECT * FROM trace_spans WHERE run_id = %s", (in_a,)).fetchone()
    assert (span["kind"], span["name"], span["input"]["text"]) == ("llm", "embed", "откуда звонили")

    seen_b = client.portal.call(memory.search, db, llm, in_b, "ANI")["found"]
    assert {f["text"] for f in seen_b} == {"ANI в Northwind - другое"}
    seen_main = client.portal.call(memory.search, db, llm, main, "ANI")["found"]
    assert len(seen_main) == 2  # the main chat sees every project

    # No Embeddings model: words only, and it says so.
    client.put("/api/settings/embed", json={"model": ""})
    out = client.portal.call(memory.search, db, llm, in_a, "откуда звонили")
    assert out["found"] == [] and "words only" in out["note"]
    out = client.portal.call(memory.search, db, llm, in_a, "номер ANI")
    assert out["found"][0]["found_by"] == ["words"]


def test_chunks_wait_while_no_server_has_the_model(make_client, database_url):
    fake = with_embeddings(FakeOllama(models=("qwen:27b",)))
    client = make_client(fake)
    indexer = client.app.state.indexer
    client.put("/api/settings/embed", json={"model": "bge-m3"})
    with connect(database_url) as conn:
        conn.execute("INSERT INTO settings (key, value) VALUES ('notes', '\"x\"')")
    assert client.portal.call(indexer.run_pass)["embedded"] == 0
    assert client.get("/api/settings/embed").json() == {
        "model": "bge-m3",
        "items": {"fact": 1},
        "chunks": 1,
        "embedded": 0,
    }
    with connect(database_url) as conn:
        runs = conn.execute("SELECT count(*) AS n FROM runs WHERE model = 'bge-m3'").fetchone()["n"]
    assert runs == 0 and fake.embeds == []

    # Another model: every chunk gets a vector of the new one.
    fake.models.append("e5")
    client.app.state.runner.llm._state.clear()  # forget the cached model lists
    client.put("/api/settings/embed", json={"model": "e5"})
    client.portal.call(indexer.run_pass)  # the change also wakes the background pass
    assert client.get("/api/settings/embed").json()["embedded"] == 1


def test_an_openai_compatible_server_embeds_too(make_client, database_url):
    fake = with_embeddings()
    client = make_client(fake, nodes=())
    assert client.post(
        "/api/llm-nodes", json={"name": "llama", "base_url": "http://llama:8080", "kind": "openai"}
    ).is_success
    client.put("/api/settings/embed", json={"model": "bge-m3"})
    with connect(database_url) as conn:
        conn.execute("INSERT INTO settings (key, value) VALUES ('notes', '\"x\"')")
    assert client.portal.call(client.app.state.indexer.run_pass)["embedded"] == 1
    assert fake.embeds[-1]["path"] == "/v1/embeddings"


def test_the_agent_can_call_it(make_client, database_url):
    fake = with_embeddings()
    client = make_client(fake)
    client.put("/api/settings/embed", json={"model": "bge-m3"})
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Где стоит Ollama?", "Ollama на 10.0.0.100.")
    client.portal.call(client.app.state.indexer.run_pass)
    fake.replies.extend([call("search_memory", text="Ollama"), say("На 10.0.0.100.")])
    run = wait_status(client, client.post("/api/messages", json={"text": "?"}).json()["run_id"])
    tool = next(s for s in run["spans"] if s["kind"] == "tool")
    assert tool["output"]["found"][0]["from"] == "chat prophet message #2"
    assert "10.0.0.100" in tool["output"]["found"][0]["text"]
    assert any(s["name"] == "embed" for s in run["spans"])


def test_traces_name_the_background_memory_runs(make_client, database_url):
    # These runs have no question; the Traces page shows what each one does.
    client = make_client(FakeOllama())
    kinds = [{}, {"facts": True}, {"links": True}, {"tidy": True}, {"check": True}, {"folder": 1}]
    with psycopg.connect(database_url, autocommit=True) as conn:
        for state in kinds:
            conn.execute(
                "INSERT INTO runs (conversation_id, status, model, state, finished_at)"
                " SELECT (value #>> '{}')::bigint, 'done', '', %s, now()"
                " FROM settings WHERE key = 'memory_conversation'",
                (Jsonb({"messages": [], **state}),),
            )
    runs = client.get("/api/runs").json()
    assert [r["background"] for r in reversed(runs)] == [
        "Embeddings",
        "Memory update",
        "Memory links",
        "Memory tidy",
        "Memory check",
        "Memory files",
    ]
    # Live names them the same way, not "chat".
    live = client.get("/api/live").json()["runs"]
    assert [r["background"] for r in live] == [
        "Embeddings",
        "Memory update",
        "Memory links",
        "Memory tidy",
        "Memory check",
        "Memory files",
    ]


def test_done_agent_cases_are_remembered(make_client, database_url):
    """What an agent found is found later; a shadow, failed or empty case is not."""
    client = make_client(FakeOllama())
    with connect(database_url) as conn:
        prod = project(conn, "Team")
        conv = conn.execute("SELECT conversation_id FROM projects WHERE id = %s", (prod,))
        conv = conv.fetchone()["conversation_id"]
        agent = conn.execute(
            "INSERT INTO agents (name, project_id, mode) VALUES ('Digest', %s, 'live')"
            " RETURNING id",
            (prod,),
        ).fetchone()["id"]

        def case(status, shadow, stages, note=""):
            c = conn.execute(
                "INSERT INTO agent_cases (agent_id, status, shadow, started_by, note,"
                " conversation_id) VALUES (%s, %s, %s, 'schedule', %s, %s) RETURNING id",
                (agent, status, shadow, note, conv),
            ).fetchone()["id"]
            for pos, rnd, name, st, result in stages:
                conn.execute(
                    "INSERT INTO agent_case_stages (case_id, position, round, name, status,"
                    " result) VALUES (%s, %s, %s, %s, %s, %s)",
                    (c, pos, rnd, name, st, result),
                )
            return c

        live = case(
            "done",
            False,
            [
                (1, 1, "Read", "done", "Old reading."),
                (2, 1, "Sum up", "done", "Too long."),
                (1, 2, "Read", "done", "42 new messages."),
                (2, 2, "Sum up", "done", "The release moves to Friday."),
            ],
            note="daily",
        )
        case("done", True, [(1, 1, "Read", "done", "Shadow finding.")])
        case("failed", False, [(1, 1, "Read", "done", "Half done.")])
        case("done", False, [(1, 1, "Read", "done", "  ")])
        run = a_run(conn, prod)

    client.portal.call(client.app.state.indexer.run_pass)
    with connect(database_url) as conn:
        items = conn.execute("SELECT * FROM memory_items WHERE source = 'case'").fetchall()
    assert [(i["source_id"], i["project_id"], i["kind"], i["trust"]) for i in items] == [
        (live, prod, "episode", "auto")
    ]
    assert items[0]["body"] == (
        "Agent: Digest\nNote: daily\n\n"
        "Stage Read:\n42 new messages.\n\nStage Sum up:\nThe release moves to Friday."
    )
    db, llm = client.app.state.runner.db, client.app.state.runner.llm
    found = client.portal.call(memory.search, db, llm, run, "release Friday")["found"]
    assert found and found[0]["from"] == f"agent digest, case #{live}"


def test_words_find_a_name_in_the_heading_and_by_its_start(make_client, database_url):
    """A chat's texts are found by the chat's name, which only their heading has,
    above other texts that only share a word of it; a word finds a longer one it
    starts (the owner asked about "nuts" for the chat "1c nutsinc")."""
    make_client(FakeOllama())

    def item(source_id, title, body):
        with connect(database_url) as conn:
            got = conn.execute(
                "INSERT INTO memory_items (kind, source, source_id, title, body, trust, hash)"
                " VALUES ('episode', 'test', %s, %s, %s, 'auto', 'h') RETURNING id",
                (source_id, title, body),
            ).fetchone()
            conn.execute(
                "INSERT INTO memory_chunks (item_id, ord, heading, text) VALUES (%s, 0, %s, %s)",
                (got["id"], title, body),
            )
            return got["id"]

    accounts = [item(i, "LEDGER", "1C: NUTS INC owes 25960 GEL, paid in 1C") for i in range(3)]
    chat = item(10, "Telegram: 1c nutsinc, 2026-11-09", "Anna: the invoice is sent")
    with connect(database_url) as conn:

        def words(text):
            rows = conn.execute(
                memory._BY_WORDS,
                {"text": text, "project": None, "limit": 30, "start": None, "end": None},
            ).fetchall()
            ids = [r["id"] for r in rows]
            return [
                conn.execute("SELECT item_id FROM memory_chunks WHERE id = %s", (i,)).fetchone()[
                    "item_id"
                ]
                for i in ids
            ]

        assert words("nutsinc")[0] == chat
        assert words("1C NUTS INC chat messages")[0] == chat  # "nuts" starts "nutsinc"
        assert set(words("NUTS INC")) == {*accounts, chat}
        assert words("ab") == []  # too short to be a start, and no such word


def test_a_period_lists_everything_that_came_in_then(make_client, database_url):
    """ "What is new today" lists every chat of the day, not only the best
    matches (the owner asked for today's Telegram and got one chat of four)."""
    client = make_client(FakeOllama())
    now = datetime.now(UTC).astimezone()
    # Inside today and yesterday at any hour (25 hours back was two days ago
    # in the first hour of the day).
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    today = max(midnight + timedelta(seconds=1), now - timedelta(minutes=5))
    yesterday = midnight - timedelta(hours=12)

    def item(source_id, title, body, when):
        with connect(database_url) as conn:
            got = conn.execute(
                "INSERT INTO memory_items (kind, source, source_id, title, body, trust, hash,"
                " happened_at) VALUES ('episode', 'client', %s, %s, %s, 'auto', 'h', %s)"
                " RETURNING id",
                (source_id, title, body, when),
            ).fetchone()
            conn.execute(
                "INSERT INTO memory_chunks (item_id, ord, heading, text) VALUES (%s, 0, %s, %s)",
                (got["id"], title, body),
            )

    for i, chat in enumerate(["Streem Support", "Globex", "1c nutsinc", "Babe"]):
        item(i, f"Telegram: {chat}, today", f"{chat}: message of today", today)
    item(9, "Telegram: Globex, yesterday", "Globex: old message", yesterday)
    with connect(database_url) as conn:
        run = a_run(conn)
    db, llm = client.app.state.runner.db, client.app.state.runner.llm

    def search(text, **days):
        got = client.portal.call(lambda: memory.search(db, llm, run, text, **days))
        return got, [f["from"] for f in got["found"]]

    got, chats = search("", since="today")
    assert sorted(chats) == sorted(
        f"Telegram: {c}, today" for c in ["Streem Support", "Globex", "1c nutsinc", "Babe"]
    )
    assert got["period"]["texts_not_shown"] == 0
    # A name puts its chat first and still lists the rest of the day.
    got, chats = search("nutsinc", since="today", until="today")
    assert chats[0] == "Telegram: 1c nutsinc, today" and len(chats) == 4
    got, chats = search("Globex", since="yesterday", until="yesterday")
    assert chats == ["Telegram: Globex, yesterday"]
    with pytest.raises(ToolError):
        search("", since="tomorrow")
    with pytest.raises(ToolError):
        search("", since="today", until="yesterday")
    with pytest.raises(ToolError):
        search("")
