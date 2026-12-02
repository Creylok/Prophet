"""Files in memory: folders on nodes the owner marks, and Prophet's own help."""

import psycopg
from fake_ollama import FakeOllama
from psycopg.rows import dict_row
from test_folders import home  # noqa: F401  (a fixture)
from test_memory import a_run
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)
from test_past import project

from prophet import memory, memory_files


def connect(database_url):
    return psycopg.connect(database_url, row_factory=dict_row, autocommit=True)


def test_only_text_files_are_taken_and_html_is_read_as_text():
    assert memory_files.taken("docs/Plan.MD") and memory_files.taken("a/b.py")
    assert not memory_files.taken("image.png") and not memory_files.taken("Makefile")
    page = (
        "<html><head><title>x</title><style>p{}</style></head><body>"
        "<h1>Nodes</h1><p>A node runs&nbsp;tools.</p><script>alert(1)</script>"
        "<h2>Files</h2><div>Read <b>only</b>.</div></body></html>"
    )
    assert memory_files.html_text(page) == (
        "# Nodes\n\nA node runs\xa0tools.\n\n## Files\n\nRead only."
    )
    assert memory.chunks("p", memory_files.as_text("p.html", page))[1][0] == "p › Nodes › Files"


def test_prophet_knows_its_own_help(make_client, database_url, monkeypatch):
    client = make_client(FakeOllama())
    runner, indexer = client.app.state.runner, client.app.state.indexer
    db, llm = runner.db, runner.llm
    pages = memory_files.help_pages()
    assert "overview.md" in pages and all(t.lstrip().startswith("# ") for t in pages.values())
    client.portal.call(indexer.run_pass)
    with connect(database_url) as conn:
        items = conn.execute("SELECT * FROM memory_items WHERE source = 'help'").fetchall()
        run = a_run(conn, project(conn, "acme"))
    assert len(items) == len(pages)
    assert all(i["trust"] == "confirmed" and i["project_id"] is None for i in items)
    assert all(i["title"].startswith("Prophet help: ") for i in items)

    # Found by words from inside any project, as the owner's own knowledge.
    found = client.portal.call(memory.search, db, llm, run, "join code")["found"]
    assert found and found[0]["from"].startswith("Prophet help: ")
    assert found[0]["trust"] == "confirmed"
    # How to give a node the internet is in the help too.
    found = client.portal.call(memory.search, db, llm, run, "SearXNG web_search")["found"]
    web = "Prophet help: Internet access and ready-made MCP servers"
    assert any(f["from"] == web for f in found)

    # A release that changes a page and drops another: memory follows it.
    newer = dict(pages, **{"overview.md": "# Prophet\n\nA new overview."})
    del newer["models.md"]
    monkeypatch.setattr(memory_files, "help_pages", lambda: newer)
    assert client.portal.call(indexer.run_pass)["synced"] == 2
    with connect(database_url) as conn:
        bodies = {
            r["title"]: r["body"]
            for r in conn.execute("SELECT title, body FROM memory_items WHERE source = 'help'")
        }
        files = conn.execute("SELECT count(*) AS n FROM memory_files").fetchone()["n"]
    assert bodies["Prophet help: Prophet"] == "# Prophet\n\nA new overview."
    assert len(bodies) == files == len(pages) - 1
    assert client.portal.call(indexer.run_pass)["synced"] == 0


def test_a_marked_folder_goes_into_memory_and_follows_its_files(
    live,  # noqa: F811
    tmp_path,
    home,  # noqa: F811
    database_url,
    monkeypatch,
):
    monkeypatch.setattr(memory_files, "help_pages", dict)
    core = live(FakeOllama())
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    folder = home / "Work" / "notes"
    with connect(database_url) as conn:
        fid = conn.execute(
            "INSERT INTO node_folders (node_id, path, status, decided_at)"
            " VALUES (%s, %s, 'granted', now()) RETURNING id",
            (node["id"], str(folder.resolve())),
        ).fetchone()["id"]
        asked = conn.execute(
            "INSERT INTO node_folders (node_id, path, status) VALUES (%s, '/elsewhere', 'asked')"
            " RETURNING id",
            (node["id"],),
        ).fetchone()["id"]
        prod = project(conn, "acme")

    def put(folder_id, **body):
        return core.http.put(f"/api/folders/{folder_id}/memory", json=body)

    def items():
        with connect(database_url) as conn:
            return {
                r["title"].split(" (")[0]: r
                for r in conn.execute("SELECT * FROM memory_items WHERE source = 'file'")
            }

    def shown():
        return next(f for f in core.http.get("/api/folders").json() if f["id"] == fid)

    assert put(asked, on=True, project_id=None).status_code == 409  # not granted
    assert put(fid, on=True, project_id=999).status_code == 422
    assert put(fid, on="yes", project_id=None).status_code == 422

    assert put(fid, on=True, project_id=None).json() == {"memory": True, "project_id": None}
    got = wait_until(lambda: (i := items()) and len(i) == 2 and i)
    assert set(got) == {"a.txt", "docs/plan.md"}  # no .env, no image, nothing from .git
    plan = got["docs/plan.md"]
    assert plan["body"] == "# Plan\nWe ship the release on Friday, says Anna."
    assert plan["trust"] == "auto" and plan["project_id"] is None and plan["kind"] == "document"
    assert plan["title"] == f"docs/plan.md (mac:{folder.resolve()})"
    state = wait_until(lambda: (f := shown())["memory_scanned_at"] and f)
    assert state["memory"] and state["memory_files"] == 2 and state["memory_error"] is None
    # Every node call is traced in the "Memory index" chat.
    with connect(database_url) as conn:
        spans = conn.execute(
            "SELECT s.name, s.kind, s.node FROM trace_spans s JOIN runs r ON r.id = s.run_id"
            " WHERE r.state->>'folder' = %s ORDER BY s.id",
            (str(fid),),
        ).fetchall()
    assert spans[0] == {"name": "mac/files_list", "kind": "tool", "node": "mac"}
    assert sorted(s["name"] for s in spans[1:]) == ["mac/files_read"] * 2

    # Changed, deleted and new files, and the folder now in one project's memory.
    (folder / "a.txt").write_text("only one line now\n")
    (folder / "docs" / "plan.md").unlink()
    (folder / "page.html").write_text("<h1>Release</h1><p>On Monday.</p>")
    assert put(fid, on=True, project_id=prod).is_success
    got = wait_until(lambda: (i := items()) and "page.html" in i and "docs/plan.md" not in i and i)
    assert got["a.txt"]["body"] == "only one line now"
    assert got["page.html"]["body"] == "# Release\n\nOn Monday."
    assert {i["project_id"] for i in got.values()} == {prod}

    # Out of memory: its files are forgotten.
    assert put(fid, on=False, project_id=None).is_success
    wait_until(lambda: not items())
    with connect(database_url) as conn:
        assert conn.execute("SELECT count(*) AS n FROM memory_files").fetchone()["n"] == 0
    assert shown()["memory"] is False


def test_a_listing_reports_when_a_file_changed(home):  # noqa: F811
    from prophet_node import files

    found = files.listing({"root": str(home / "Work" / "notes")})
    entry = next(f for f in found["files"] if f["path"] == "a.txt")
    assert entry["mtime"] == int((home / "Work" / "notes" / "a.txt").stat().st_mtime)


def test_a_folder_that_failed_while_its_node_was_away_is_read_when_it_connects(
    live,  # noqa: F811
    tmp_path,
    home,  # noqa: F811
    database_url,
    monkeypatch,
):
    monkeypatch.setattr(memory_files, "help_pages", dict)
    core = live(FakeOllama())
    config, _ = enroll(core, tmp_path)
    folder = home / "Work" / "notes"
    with connect(database_url) as conn:
        node = conn.execute("SELECT id FROM nodes WHERE name = 'mac'").fetchone()
        # The last scan failed while the node was offline, and it is not due for
        # another SCAN_EVERY seconds.
        fid = conn.execute(
            "INSERT INTO node_folders (node_id, path, status, decided_at, memory,"
            " memory_scanned_at, memory_error)"
            " VALUES (%s, %s, 'granted', now(), true, now(), 'node mac is offline') RETURNING id",
            (node["id"], str(folder.resolve())),
        ).fetchone()["id"]

    def shown():
        return next(f for f in core.http.get("/api/folders").json() if f["id"] == fid)

    assert shown()["memory_error"] == "node mac is offline"
    core.start_node(config)
    wait_until(lambda: connected(core))
    state = wait_until(lambda: (f := shown())["memory_files"] == 2 and f)
    assert state["memory_error"] is None and state["memory_scanned_at"]
