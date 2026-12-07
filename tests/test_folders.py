"""Folders on nodes: granted by the owner from a chat, read by the node, never its secrets."""

import os
import unicodedata

import pytest
from fake_ollama import FakeOllama, call, say
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)
from test_tasks import tool_names, wait_task

from prophet.folders import within
from prophet_node import files


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A made-up home folder with a project, keys, a .env and a backup in it."""
    h = tmp_path / "home"
    project = h / "Work" / "notes"
    (project / "docs").mkdir(parents=True)
    (project / "docs" / "plan.md").write_text("# Plan\nWe ship the release on Friday, says Anna.\n")
    (project / "a.txt").write_text("".join(f"line {n} of the notes file\n" for n in range(1, 31)))
    (project / ".env").write_text("TOKEN=s3cret\n")
    (project / "image.png").write_bytes(b"\x89PNG\0\0binary")
    (project / ".git").mkdir()
    (project / ".git" / "config").write_text("[core]\n")
    (h / ".ssh").mkdir()
    (h / ".ssh" / "id_ed25519").write_text("PRIVATE KEY\n")
    (h / ".config" / "prophet-node").mkdir(parents=True)
    (h / ".config" / "prophet-node" / "config.json").write_text('{"token": "x"}')
    (h / "prophet-backups").mkdir()
    (project / "keys").symlink_to(h / ".ssh")
    (project / "outside.txt").symlink_to(h / "prophet-backups")
    monkeypatch.setenv("HOME", str(h))
    return h


# ---- the node ------------------------------------------------------------------


def test_the_node_never_gives_out_keys_env_files_its_config_or_backups(home):
    for place in [
        "~/.ssh",
        "~/.ssh/id_ed25519",
        "~/.config/prophet-node/config.json",
        "~/prophet-backups",
        "~/Work/notes/.env",
    ]:
        with pytest.raises(files.FileError, match="never gives out"):
            files.stat({"path": place})
    # Not even inside a granted folder, through a link, or as the granted folder itself.
    root = str(home / "Work" / "notes")
    with pytest.raises(files.FileError, match="never gives out"):
        files.read({"root": root, "path": ".env"})
    with pytest.raises(files.FileError, match="outside the granted folder"):
        files.read({"root": root, "path": "keys/id_ed25519"})  # a link to ~/.ssh
    with pytest.raises(files.FileError, match="never gives out"):
        files.listing({"root": str(home / ".ssh")})
    with pytest.raises(files.FileError, match="outside the granted folder"):
        files.read({"root": str(home / "Work" / "notes" / "docs"), "path": "../a.txt"})
    with pytest.raises(files.FileError, match="a full path"):
        files.stat({"path": "Work/notes"})


def test_a_listing_skips_noise_and_secrets_and_marks_binaries(home):
    found = files.listing({"root": str(home / "Work" / "notes")})
    listed = {f["path"]: f for f in found["files"]}
    assert set(listed) == {"a.txt", "docs/plan.md", "image.png"}
    assert listed["a.txt"]["lines"] == 30 and listed["image.png"]["text"] is False
    assert found["skipped"] == {"binary or too big": 1, "never given": 1}
    assert found["root"] == str((home / "Work" / "notes").resolve())


def test_a_read_gives_numbered_lines_from_an_offset(home):
    root = str(home / "Work" / "notes")
    got = files.read({"root": root, "path": "a.txt", "offset": 5, "limit": 3})
    assert got["lines"] == [f"line {n} of the notes file" for n in (5, 6, 7)]
    assert got["total_lines"] == 30
    with pytest.raises(files.FileError, match="is a picture: look_at"):
        files.read({"root": root, "path": "image.png"})


def test_a_search_finds_lines_in_any_case_and_never_in_secrets(home):
    root = str(home / "Work" / "notes")
    (home / "Work" / "notes" / ".env").write_text("RELEASE_TOKEN=s3cret\n")
    got = files.search({"root": root, "texts": ["RELEASE", "line 7 of"], "context": 1})
    assert [(h["path"], h["line"]) for h in got["hits"]] == [("a.txt", 7), ("docs/plan.md", 2)]
    assert got["hits"][1] == {
        "path": "docs/plan.md",
        "line": 2,
        "text": "We ship the release on Friday, says Anna.",
        "before": ["# Plan"],
        "after": [],
    }
    assert got["files"] == 2 and not got["more"]
    assert got["skipped"] == {"binary or too big": 1, "never given": 1}
    got = files.search({"root": root, "path": "a.txt", "texts": ["of the"], "max_hits": 3})
    assert len(got["hits"]) == 3 and got["more"] and "before" not in got["hits"][0]
    for bad in [{"texts": []}, {"texts": ["a"] * 6}, {"texts": ["x"], "context": 9}]:
        with pytest.raises(files.FileError):
            files.search({"root": root, **bad})
    with pytest.raises(files.FileError, match="never gives out"):
        files.search({"root": str(home / ".ssh"), "texts": ["KEY"]})


def test_a_path_is_in_a_folder_only_under_it():
    assert within("/a/b", "/a/b") and within("/a/b/c.txt", "/a/b")
    assert not within("/a/bc", "/a/b") and not within("/a", "/a/b")


def test_the_node_spells_a_path_as_the_disk_does(home, monkeypatch):
    """On a Mac ~/work/Notes opens ~/Work/notes, and a name typed in NFC opens
    one kept in NFD; the node gives the disk's spelling, so a grant and the
    paths under it compare as the same place."""

    def same(a, b):  # as a case- and normalization-insensitive disk answers
        def key(p):
            return unicodedata.normalize("NFC", str(p)).casefold()

        return key(a) == key(b)

    monkeypatch.setattr(os.path, "samefile", same)
    assert files.true_names(home / "work" / "Notes" / "docs") == home / "Work" / "notes" / "docs"
    kept = "\u041c\u043e\u0438\u0306"  # "Мой" in NFD
    (home / "Work" / kept).mkdir()
    typed = unicodedata.normalize("NFC", kept)
    assert typed != kept
    assert files.true_names(home / "WORK" / typed) == home / "Work" / kept
    assert files.true_names(home / "Work" / "absent") == home / "Work" / "absent"


# ---- the core: asked in a chat, allowed on a card, read, revoked ----------------


def test_prophet_reads_a_folder_only_after_the_owner_allows_it(live, tmp_path, home):  # noqa: F811
    project = str(home / "Work" / "notes")
    fake = FakeOllama(
        replies=[
            call("list_files", node="mac", path=project),
            call("request_folder", node="mac", path="~/.ssh", why="keys"),
            call("request_folder", node="mac", path="~/Work/notes", why="to sum up the notes"),
            # The run waited for the owner's card and goes on in the same answer.
            call("read_file", node="mac", path=project + "/a.txt", offset=2, limit=2),
            call("list_files", node="mac", path=project),
            call("read_file", node="mac", path=project + "/.env"),
            call("search_files", node="mac", path="~/Work/notes", text="release"),
            say("Read."),
            call("request_folder", node="mac", path="~/Work", why="all my work"),
            say("Not allowed."),
            call("read_file", node="mac", path=project + "/a.txt"),
            say("Gone."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))

    def send(text):
        return core.http.post("/api/messages", json={"text": text}).json()["run_id"]

    def done(run_id):
        return wait_until(
            lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
        )

    def asked():
        return [f for f in core.http.get("/api/folders").json() if f["status"] == "asked"]

    run_id = send("sum up my notes in ~/Work/notes on mac")
    [card] = wait_until(asked)
    assert card["path"] == project and card["why"] == "to sum up the notes"
    assert core.http.get(f"/api/runs/{run_id}").json()["status"] == "running"
    assert core.http.post(f"/api/folders/{card['id']}", json={"action": "allow"}).is_success
    assert core.http.post(f"/api/folders/{card['id']}", json={"action": "allow"}).status_code == 409
    run = done(run_id)
    assert "request_folder" in tool_names(fake.chats[0])
    spans = [s for s in run["spans"] if s["kind"] == "tool"]
    assert "no folder on mac is granted" in spans[0]["error"]
    assert "never gives out ~/.ssh" in spans[1]["error"]
    assert spans[2]["output"]["status"] == "granted"
    assert spans[3]["output"]["text"] == "2| line 2 of the notes file\n3| line 3 of the notes file"
    assert spans[3]["output"]["note"] == "more: read_file with offset 4"
    assert {f["path"] for f in spans[4]["output"]["files"]} == {
        "a.txt",
        "docs/plan.md",
        "image.png",
    }
    assert "never gives out *.env files" in spans[5]["error"]
    found = spans[6]["output"]
    assert found["found"] == "1 lines in 1 of 2 text files"
    assert found["text"] == (
        f"{found['root']}/docs/plan.md\n  1- # Plan\n  2| We ship the release on Friday, says Anna."
    )
    assert "search_files" in tool_names(fake.chats[0])

    run_id = send("now read all of ~/Work")
    [card] = wait_until(asked)
    assert core.http.post(f"/api/folders/{card['id']}", json={"action": "deny"}).is_success
    run = done(run_id)
    assert "the owner did not allow" in [s for s in run["spans"] if s["kind"] == "tool"][0]["error"]

    [granted] = [f for f in core.http.get("/api/folders").json() if f["status"] == "granted"]
    assert core.http.post(f"/api/folders/{granted['id']}", json={"action": "revoke"}).is_success
    run = done(send("once more"))
    assert (
        "no folder on mac is granted"
        in [s for s in run["spans"] if s["kind"] == "tool"][0]["error"]
    )


def test_a_general_task_reads_files_on_a_node_as_its_material(
    live,  # noqa: F811
    tmp_path,
    home,
    database_url,
):
    project = str(home / "Work" / "notes")
    (home / "Work" / "notes" / "app.min.css").write_text("a{b:c}" * 500 + "\n")
    fake = FakeOllama(
        replies=[
            call("read_material", part="F1"),
            say('Result: Anna says "We ship the release on Friday" (F1:2).'),
            say("The release ships on Friday."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))
    refused = core.http.post(
        "/api/tasks", json={"goal": "What did we decide?", "files": [f"mac:{project}"]}
    )
    assert refused.status_code == 422 and "no folder on mac is granted" in refused.json()["detail"]

    import psycopg

    with psycopg.connect(database_url) as conn:  # as if the owner allowed it in a chat
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status) SELECT id, %s, 'granted'"
            " FROM nodes WHERE name = 'mac'",
            (project,),
        )
    r = core.http.post(
        "/api/tasks",
        json={"goal": "What did we decide?", "files": [f"mac:{project}/docs", f"mac:{project}"]},
    )
    task = wait_task(core.http, r.json()["task_id"])
    assert task["kind"] == "general" and task["kind_reason"] == "files to read"
    assert task["status"] == "done", task
    assert task["report"].startswith("The release ships on Friday.")
    # docs/plan.md is named twice (its folder and the project) and read once.
    # A picture is a part of its own, shown to the step that reads it.
    assert task["steps"][0]["material"] == ["F1", "F2", "F3"]
    step = fake.chats[0]["messages"][1]["content"]
    assert "- F1: mac:docs/plan.md (" in step and "- F2: mac:a.txt (" in step
    assert "- F3: mac:image.png (picture) (" in step
    assert "F3 (mac:image.png (picture)). No step read these parts." in task["report"]
    assert "/notes/app.min.css (machine-made: 3001 characters a line)" in task["report"]
    assert "Treat these numbers as unproven" not in task["report"]  # code's own notes


def test_a_general_task_searches_files_on_the_node_before_its_plan(
    live,  # noqa: F811
    tmp_path,
    home,
    database_url,
    monkeypatch,
):
    from test_tasks import use_limits

    from prophet import general

    use_limits(monkeypatch, general_steps=1)
    monkeypatch.setattr(general, "step_budget", lambda num_ctx: 300)  # a.txt alone is too big
    project = str(home / "Work" / "notes")
    fake = FakeOllama(
        combine=None,
        plans=[
            say('{"search": ["Release"]}'),
            say('{"steps": [{"title": "The plan file", "material": ["F3"]}]}'),
        ],
        replies=[
            call("read_material", part="F3"),
            say('Result: "We ship the release on Friday" (F3:2).'),
            say("Result: the release ships on Friday (F3:2)."),
            say("Result\nConfirmed.\nQuestions: none"),
            say("The release ships on Friday."),
        ],
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))
    import psycopg

    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status) SELECT id, %s, 'granted'"
            " FROM nodes WHERE name = 'mac'",
            (project,),
        )
    r = core.http.post(
        "/api/tasks", json={"goal": "When do we ship the release?", "files": [f"mac:{project}"]}
    )
    task = wait_task(core.http, r.json()["task_id"])
    assert task["status"] == "done", task
    again = [c for c in fake.chats if "Make a plan" in c["messages"][1]["content"]][-1]
    text = again["messages"][1]["content"]
    # The folder's own files come first (a.txt, then image.png, a picture), then docs/.
    assert "- F3: mac:docs/plan.md (" in text and "the search found lines 2" in text
    assert "F1:" not in text and "F2:" not in text
    assert (
        'The plan searched for "Release" and kept 1 parts with a line found; left out 2 parts '
        "with none: mac:a.txt, mac:image.png (picture)." in task["report"]
    )


def test_a_task_reads_a_granted_folder_its_goal_names_without_files(
    live,  # noqa: F811
    tmp_path,
    home,
    database_url,
):
    """Issue Prophet_v2#155: a task started without Files may still read a folder the
    owner granted in a chat; while none is granted it gets no file tools."""
    project = str(home / "Work" / "notes")
    fake = FakeOllama(
        replies=[
            say("Result: nothing to read."),
            say("No files."),
            call("read_file", node="mac", path=project + "/docs/plan.md"),
            call("write_file", node="mac", path=project + "/x.md", text="x"),
            say('Result: the plan says "We ship the release on Friday" (docs/plan.md:2).'),
            say("The release ships on Friday."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))
    goal = f"When do we ship? See docs/plan.md in {project} on mac."
    r = core.http.post("/api/tasks", json={"goal": goal, "kind": "general"})
    assert wait_task(core.http, r.json()["task_id"])["status"] == "done"
    assert not {"list_files", "read_file", "request_folder"} & tool_names(fake.chats[0])

    import psycopg

    with psycopg.connect(database_url) as conn:  # as if the owner allowed it in a chat
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status) SELECT id, %s, 'granted'"
            " FROM nodes WHERE name = 'mac'",
            (project,),
        )
    r = core.http.post("/api/tasks", json={"goal": goal, "kind": "general"})
    task = wait_task(core.http, r.json()["task_id"])
    assert task["status"] == "done", task
    assert task["report"].startswith("The release ships on Friday.")
    names = tool_names(fake.chats[2])
    assert {"list_files", "search_files", "read_file"} <= names
    # Reading only, and no card a task's owner would never see.
    assert not {"request_folder", "write_file", "edit_file", "make_folder"} & names
    assert fake.chats[5]["tools"] == []  # the report has no tools
    run = core.http.get(f"/api/runs/{task['steps'][0]['run_id']}").json()
    spans = [s for s in run["spans"] if s["kind"] == "tool"]
    assert spans[0]["output"]["text"].endswith("2| We ship the release on Friday, says Anna.")
    assert "write_file" in spans[1]["error"]  # a tool this run does not have
    assert "Treat" not in task["report"]  # the quote from read_file holds


# ---- writing ----------------------------------------------------------------------


def test_the_node_writes_only_inside_a_folder_and_never_in_secrets_or_git(home):
    root = str(home / "Work" / "notes")
    for path, error in [
        ("../elsewhere.txt", "without .."),
        (str(home / "Work" / "other.txt"), "outside the granted folder"),
        ("keys/new_key", "outside the granted folder"),  # a link to ~/.ssh
        (".env", "never gives out"),
        ("config/.env.local", "never gives out"),
        (".git/hooks/pre-commit", "nothing is written inside"),
    ]:
        with pytest.raises(files.FileError, match=error):
            files.write({"root": root, "path": path, "op": "create", "text": "x"})
    with pytest.raises(files.FileError, match="never gives out"):
        files.make_folder({"root": str(home / ".ssh"), "path": "more"})
    with pytest.raises(files.FileError, match="never gives out"):
        files.write(
            {"root": str(home), "path": ".local/share/prophet-node/x", "op": "create", "text": "x"}
        )
    assert not (home / "Work" / "other.txt").exists() and not (home / ".ssh" / "new_key").exists()


def test_the_node_makes_folders_creates_and_changes_files_and_keeps_old_versions(home):
    root = str(home / "Work" / "notes")
    made = files.make_folder({"root": root, "path": "reports/2026"})
    assert made["created"] and (home / "Work" / "notes" / "reports" / "2026").is_dir()
    assert files.make_folder({"root": root, "path": "reports/2026"})["created"] is False

    got = files.write({"root": root, "path": "drafts/new.md", "op": "create", "text": "a\nb\n"})
    assert got["created"] and got["lines"] == 2
    new = home / "Work" / "notes" / "drafts" / "new.md"
    assert new.read_text() == "a\nb\n"
    with pytest.raises(files.FileError, match="exists"):
        files.write({"root": root, "path": "drafts/new.md", "op": "create", "text": "lost"})

    plan = home / "Work" / "notes" / "docs" / "plan.md"
    plan.chmod(0o640)
    got = files.write(
        {"root": root, "path": "docs/plan.md", "op": "edit", "old": "Friday", "new": "Monday"}
    )
    assert got["changed"] and got["at_line"] == 2
    assert plan.read_text() == "# Plan\nWe ship the release on Monday, says Anna.\n"
    assert plan.stat().st_mode & 0o777 == 0o640
    kept = got["old_version"]
    assert kept.startswith(str(home / ".local" / "share" / "prophet-node" / "history"))
    assert open(kept).read() == "# Plan\nWe ship the release on Friday, says Anna.\n"

    for old, error in [("Sunday", "not found"), ("e", "found 5 times")]:
        with pytest.raises(files.FileError, match=error):
            files.write(
                {"root": root, "path": "docs/plan.md", "op": "edit", "old": old, "new": "x"}
            )
    with pytest.raises(files.FileError, match="binary"):
        files.write({"root": root, "path": "image.png", "op": "replace", "text": "x"})
    with pytest.raises(files.FileError, match="no such file"):
        files.write({"root": root, "path": "none.md", "op": "replace", "text": "x"})

    win = home / "Work" / "notes" / "win.txt"
    win.write_bytes(b"one\r\ntwo\r\n")
    files.write({"root": root, "path": "win.txt", "op": "edit", "old": "one\ntwo", "new": "1\n2"})
    assert win.read_bytes() == b"1\r\n2\r\n"

    got = files.write({"root": root, "path": "drafts/new.md", "op": "replace", "text": "c\n"})
    assert got["changed"] and new.read_text() == "c\n"
    assert not [p for p in new.parent.iterdir() if p.name.endswith(".tmp")]


def test_an_edit_forgives_line_numbers_spaces_and_indent_but_never_guesses(home):
    root = str(home / "Work" / "notes")
    script = home / "Work" / "notes" / "run.py"
    script.write_text(
        "def main():\n    total = 0\n    for x in items:  \n        total += x\n"
        "    return total\n\n\ndef other():\n    return 0\n\n\nclass A:\n        return 0\n"
    )

    def edit(old, new):
        return files.write({"root": root, "path": "run.py", "op": "edit", "old": old, "new": new})

    # Exact: the changed lines come back numbered, so the model need not read again.
    got = edit("total = 0", "total = 1")
    assert "matched" not in got and got["at_line"] == 2
    assert got["now"].splitlines()[:3] == [
        "1| def main():",
        "2|     total = 1",
        "3|     for x in items:  ",
    ]
    # Copied from read_file with its numbers.
    got = edit("5|     return total", "5|     return total * 2")
    assert got["matched"] == "without line numbers"
    assert "    return total * 2\n" in script.read_text()
    # The model drops the spaces at the end of a line.
    got = edit("    for x in items:\n        total += x", "    for x in items:\n        total -= x")
    assert got["matched"] == "ignoring spaces at line ends"
    assert "        total -= x\n" in script.read_text()
    # Wrong indent: the new lines take the file's.
    got = edit("for x in items:\n    total -= x", "for y in items:\n    total -= y")
    assert got["matched"] == "ignoring indent"
    assert "    for y in items:\n        total -= y\n" in script.read_text()
    # Twice when ignoring indent: refused, not guessed.
    with pytest.raises(files.FileError, match="found 2 times"):
        edit("\treturn 0", "return 9")
    # Not there at all: the nearest lines of the file are shown.
    with pytest.raises(files.FileError, match=r"nearest lines[\s\S]*1\| def main") as caught:
        edit("def mian():\n    pass", "x")
    assert "def main" in str(caught.value)


def test_prophet_writes_only_in_a_folder_the_owner_allowed_for_writing(
    live,  # noqa: F811
    tmp_path,
    home,
    database_url,
):
    project = str(home / "Work" / "notes")
    fake = FakeOllama(
        replies=[
            call("write_file", node="mac", path=project + "/todo.md", text="- ship\n"),
            call(
                "request_folder", node="mac", path="~/Work/notes", why="to keep a todo", write=True
            ),
            call("read_file", node="mac", path=project + "/a.txt", limit=1),
            call("write_file", node="mac", path=project + "/todo.md", text="- ship\n"),
            call("edit_file", node="mac", path=project + "/todo.md", old="ship", new="ship it"),
            call("make_folder", node="mac", path=project + "/archive"),
            call("write_file", node="mac", path=str(home / "Work" / "x.md"), text="no"),
            say("Done."),
            call("write_file", node="mac", path=project + "/todo.md", text="", replace=True),
            say("Gone."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))
    import psycopg

    with psycopg.connect(database_url) as conn:  # reading was allowed before
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status) SELECT id, %s, 'granted'"
            " FROM nodes WHERE name = 'mac'",
            (project,),
        )

    def done(run_id):
        return wait_until(
            lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
        )

    def asked():
        return [f for f in core.http.get("/api/folders").json() if f["status"] == "asked"]

    run_id = core.http.post("/api/messages", json={"text": "keep a todo in my notes"}).json()[
        "run_id"
    ]
    [card] = wait_until(asked)
    assert card["write"] is True and card["path"] == project
    assert core.http.post(f"/api/folders/{card['id']}", json={"action": "allow"}).is_success
    run = done(run_id)
    for name in ("make_folder", "write_file", "edit_file"):
        assert name in tool_names(fake.chats[0])
    spans = [s for s in run["spans"] if s["kind"] == "tool"]
    assert "no folder on mac is granted for writing" in spans[0]["error"]
    assert spans[1]["output"]["status"] == "granted"
    assert spans[2]["output"]["text"] == "1| line 1 of the notes file"
    assert spans[3]["output"]["created"] is True
    assert spans[4]["output"]["at_line"] == 1
    assert spans[5]["output"]["created"] is True
    assert "not in a folder granted for writing" in spans[6]["error"]
    assert (home / "Work" / "notes" / "todo.md").read_text() == "- ship it\n"
    assert (home / "Work" / "notes" / "archive").is_dir()
    assert not (home / "Work" / "x.md").exists()
    # One row for the folder: writing took the place of reading.
    [granted] = [f for f in core.http.get("/api/folders").json() if f["status"] == "granted"]
    assert granted["write"] is True

    r = core.http.post(f"/api/folders/{granted['id']}", json={"action": "read_only"})
    assert r.is_success
    run = done(core.http.post("/api/messages", json={"text": "empty it"}).json()["run_id"])
    assert "granted for writing" in [s for s in run["spans"] if s["kind"] == "tool"][0]["error"]
    assert (home / "Work" / "notes" / "todo.md").read_text() == "- ship it\n"


def test_a_granted_folder_covers_every_folder_under_it(
    live,  # noqa: F811
    tmp_path,
    home,
    database_url,
):
    notes = str(home / "Work" / "notes")
    work = str(home / "Work")
    fake = FakeOllama(
        replies=[
            call("request_folder", node="mac", path="~/Work/notes/docs", why="the plan"),
            say("Docs."),
            call("request_folder", node="mac", path="~/Work/notes", why="all notes"),
            say("Notes."),
            # Under a granted folder: no card, however deep.
            call("request_folder", node="mac", path="~/Work/notes/docs/", why="the plan again"),
            call("list_files", node="mac", path=notes + "/docs"),
            call("read_file", node="mac", path="~/Work/notes/docs/plan.md", limit=1),
            say("Read."),
            # A card already waiting for a folder above answers this one too.
            call("request_folder", node="mac", path="~/Work/notes", why="todo", write=True),
            say("Writing."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))

    def send(text):
        return core.http.post("/api/messages", json={"text": text}).json()["run_id"]

    def done(run_id):
        return wait_until(
            lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
        )

    def folders(status):
        return [f for f in core.http.get("/api/folders").json() if f["status"] == status]

    def allow_the_card(run_id):
        [card] = wait_until(lambda: folders("asked"))
        assert core.http.post(f"/api/folders/{card['id']}", json={"action": "allow"}).is_success
        return card, [s for s in done(run_id)["spans"] if s["kind"] == "tool"]

    card, spans = allow_the_card(send("read the plan in my docs"))
    assert card["path"] == notes + "/docs" and spans[0]["output"]["status"] == "granted"

    card, spans = allow_the_card(send("read all my notes"))
    assert card["path"] == notes and spans[0]["output"]["status"] == "granted"
    # The folder above covers the one under it: one row on the Nodes page.
    assert [f["path"] for f in folders("granted")] == [notes]

    spans = [s for s in done(send("the plan again"))["spans"] if s["kind"] == "tool"]
    assert spans[0]["output"]["status"] == "granted" and spans[0]["output"]["folder"] == notes
    assert not folders("asked")
    assert [f["path"] for f in spans[1]["output"]["files"]] == ["docs/plan.md"]
    assert spans[2]["output"]["text"] == "1| # Plan"

    import psycopg

    with psycopg.connect(database_url) as conn:  # asked for elsewhere, not answered yet
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status, why, write)"
            " SELECT id, %s, 'asked', 'all work', true FROM nodes WHERE name = 'mac'",
            (work,),
        )
    card, spans = allow_the_card(send("keep a todo in my notes"))
    assert card["path"] == work and card["why"] == "all work"
    assert spans[0]["output"]["status"] == "granted" and spans[0]["output"]["write"] is True
    # Writing in ~/Work covers reading ~/Work/notes.
    assert [(f["path"], f["write"]) for f in folders("granted")] == [(work, True)]


def test_a_child_folder_waiting_for_the_owner_goes_on_when_the_folder_above_is_allowed(
    live,  # noqa: F811
    tmp_path,
    home,
    database_url,
):
    notes = str(home / "Work" / "notes")
    fake = FakeOllama(
        replies=[
            call("request_folder", node="mac", path="~/Work/notes/docs", why="the plan"),
            say("Docs."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))
    run_id = core.http.post("/api/messages", json={"text": "read my plan"}).json()["run_id"]
    [child] = wait_until(
        lambda: [f for f in core.http.get("/api/folders").json() if f["status"] == "asked"]
    )
    import psycopg

    with psycopg.connect(database_url) as conn:  # the owner asked for more elsewhere
        parent = conn.execute(
            "INSERT INTO node_folders (node_id, path, status, why)"
            " SELECT id, %s, 'asked', 'all notes' FROM nodes WHERE name = 'mac' RETURNING id",
            (notes,),
        ).fetchone()[0]
    assert core.http.post(f"/api/folders/{parent}", json={"action": "allow"}).is_success
    run = wait_until(
        lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
    )
    [span] = [s for s in run["spans"] if s["kind"] == "tool"]
    assert span["output"]["status"] == "granted" and span["output"]["folder"] == child["path"]
    left = core.http.get("/api/folders").json()
    assert [(f["path"], f["status"]) for f in left] == [(notes, "granted")]


def test_a_grant_kept_in_another_spelling_still_covers_the_folders_under_it(
    live,  # noqa: F811
    tmp_path,
    home,
    database_url,
):
    """A grant made before the node spelled paths as the disk does: the node
    resolves it again (here a link stands for the other spelling)."""
    (home / "Notes").symlink_to(home / "Work" / "notes")
    fake = FakeOllama(
        replies=[
            call("request_folder", node="mac", path="~/Work/notes/docs", why="the plan"),
            call("read_file", node="mac", path="~/Work/notes/docs/plan.md", limit=1),
            say("Read."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))
    import psycopg

    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status) SELECT id, %s, 'granted'"
            " FROM nodes WHERE name = 'mac'",
            (str(home / "Notes"),),
        )
    run_id = core.http.post("/api/messages", json={"text": "read my plan"}).json()["run_id"]
    run = wait_until(
        lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
    )
    spans = [s for s in run["spans"] if s["kind"] == "tool"]
    assert spans[0]["output"]["status"] == "granted"
    assert spans[1]["output"]["text"] == "1| # Plan"
