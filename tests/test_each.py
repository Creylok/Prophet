"""A General task over many files: each read on its own by one form, counted by code."""

import json
import re

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_folders import home  # noqa: F401  (a fixture)
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)
from test_tasks import wait_task

from prophet import each

STAGES = ["contact", "price", "paid"]


def chat(n: int) -> str:
    """A made-up chat: every third pays, every third stops at the price."""
    stage = STAGES[n % 3]
    lines = [f"**10:0{n % 10} · Client {n}:** hello, do you print stickers?"]
    if stage in ("price", "paid"):
        lines.append(f"**10:1{n % 10} · Me:** 500 stickers cost {100 + n} GEL")
    if stage == "paid":
        lines.append(f"**10:2{n % 10} · Client {n}:** paid {100 + n} GEL, thank you")
    return "## 2026-10-12\n" + "\n".join(lines) + "\n"


FORM = {
    "row": "one chat with a client",
    "many": False,
    "fields": [
        {
            "name": "stage",
            "type": "choice",
            "options": STAGES,
            "ordered": True,
            "about": "the furthest stage",
            "quote": True,
        },
        {"name": "amount", "type": "number", "about": "the price"},
        {"name": "day", "type": "date", "about": "the day of the chat"},
    ],
}


def fill(prompt: str) -> str:
    """The model that reads one chat: right, except that it makes up chat 7's quote
    once and answers chat 11 with no JSON at all. As the spot check's judge it
    finds chat 1's row wrong."""
    if prompt.startswith(each.SPOT_MARK):
        if "Client 1:" in prompt:
            return '{"agree": false, "wrong": {"amount": "the file says 101 GEL, not paid"}}'
        return '{"agree": true}'
    text = prompt.split("The file ", 1)[1]
    n = int(re.search(r"Client (\d+)", text).group(1))
    if n == 11:
        return "I cannot read this chat."
    if "paid" in text and "thank you" in text:
        stage, quote = "paid", f"paid {100 + n} GEL, thank you"
    elif "cost" in text:
        stage, quote = "price", f"500 stickers cost {100 + n} GEL"
    else:
        stage, quote = "contact", "hello, do you print stickers?"
    if n == 7 and "Code checked your answer" not in prompt:
        quote = "we never said this"
    amount = 100 + n if stage != "contact" else None
    return json.dumps(
        {"stage": stage, "amount": amount, "day": "2026-10-12", "quotes": {"stage": quote}}
    )


def test_units_group_a_files_parts_and_need_enough_files():
    items = [
        {"id": "F1", "name": "mac:a.md lines 1-10", "chars": 5, "node": "mac", "file": "/a.md"},
        {"id": "F2", "name": "mac:a.md lines 11-20", "chars": 5, "node": "mac", "file": "/a.md"},
        {"id": "F3", "name": "mac:b.md", "chars": 7, "node": "mac", "file": "/b.md"},
        {
            "id": "F4",
            "name": "mac:c.png (picture)",
            "chars": 9,
            "node": "mac",
            "file": "/c.png",
            "picture": True,
        },
    ]
    found = each.units(items)
    assert [(u["id"], u["name"], u["chars"], len(u["parts"])) for u in found] == [
        ("E1", "mac:a.md", 10, 2),
        ("E2", "mac:b.md", 7, 1),
    ]
    assert each.eligible(items) is None  # two files are not many
    # A long goal's own parts do not stop it: task #86's goal listed its 98 chats.
    many = [
        {"id": f"F{n}", "name": f"mac:{n}.md", "chars": 5, "node": "mac", "file": f"/{n}.md"}
        for n in range(1, 31)
    ]
    goal_part = {"id": "G1", "name": "Funnel", "chars": 3370, "text": "x"}
    assert len(each.eligible([goal_part, *many])) == 30
    pasted = {"id": "T1", "name": "a pasted text", "chars": 10, "text": "x"}
    assert each.eligible([pasted, *many]) is None
    assert each.goal_text("a" * 5000) == "a" * 5000
    assert len(each.goal_text("a\n" * 9000)) < 2000
    assert each.parse_each('{"each": "one chat"}') == "one chat"
    assert each.parse_each('{"steps": [{"title": "a"}]}') is None
    assert each.pieces("a\nb\nc\nd", 3) == ["a\nb", "c\nd"]
    assert [u["id"] for u in each.sample([{"id": f"E{n}"} for n in range(1, 25)], 4)] == [
        "E1",
        "E7",
        "E13",
        "E19",
    ]


def test_a_task_over_many_chats_reads_each_by_a_form_and_counts_in_code(
    live,  # noqa: F811
    tmp_path,
    home,  # noqa: F811
    database_url,
    monkeypatch,
):
    from prophet import general, tasks

    monkeypatch.setattr(general, "step_budget", lambda num_ctx: 2000)  # not all in one step
    monkeypatch.setattr(tasks, "POLL", 0.05)
    folder = home / "Chats"
    folder.mkdir()
    for n in range(1, 34):
        (folder / f"+9955000{n:02d}.md").write_text(chat(n))
    fake = FakeOllama(
        combine=None,
        plans=[say('{"each": "one chat: how far it got and the price"}')],
        extract=fill,
        replies=[
            say("The form:\n" + json.dumps({**FORM, "fields": [{"name": "Bad Name"}]})),
            say(json.dumps(FORM)),
            call("count_rows", group_by=["stage"], funnel=True),
            call("count_rows", measure="sum", of="amount", where={"stage": "paid"}),
            say("Result: 32 chats; 21 reached a price, 10 paid (query #1), 1 365 GEL (query #2)."),
            call("show_rows", where={"stage": "paid"}, limit=2),
            say("Result\nConfirmed: the funnel (query #1).\nQuestions: none"),
            say("Report: 10 of 32 chats paid (query #1), 1 365 GEL in all (query #2)."),
        ],
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status) SELECT id, %s, 'granted'"
            " FROM nodes WHERE name = 'mac'",
            (str(folder),),
        )
    r = core.http.post(
        "/api/tasks",
        json={"goal": "Build the sales funnel over all chats", "files": [f"mac:{folder}"]},
    )
    task = wait_task(core.http, r.json()["task_id"], timeout=60)
    assert task["status"] == "done", task
    assert [(s["kind"], s["title"]) for s in task["steps"]] == [
        ("plan", "Plan"),
        ("plan", "Form"),
        ("check", "Read each of 33 files"),
        ("review", "Spot check"),
        ("check", "Count and answer"),
        ("review", "Review"),
        ("report", "Report"),
    ]
    assert task["steps"][2]["result"] == "Read 33 of 33 files."
    planner = fake.chats[0]["messages"][1]["content"]
    assert "The material is 33 separate files" in planner and '{"each"' in planner
    form_prompt = fake.chats[1]["messages"][1]["content"]
    assert "Here are 12 of the files, as a sample" in form_prompt
    assert "=== mac:+995500001.md ===" in form_prompt and "500 stickers cost" in form_prompt
    assert "lowercase latin" in fake.chats[2]["messages"][-1]["content"]  # refused, told why
    # Every file once, plus one redo for the made-up quote and one for no JSON.
    reads = [e for e in fake.extracts if each.EXTRACT_MARK in e["messages"][-1]["content"]]
    assert len(reads) == 35
    spots = [e for e in fake.extracts if each.SPOT_MARK in e["messages"][-1]["content"]]
    assert len(spots) == 20  # spread over the 32 files with rows
    assert task["steps"][3]["result"].startswith(
        "Spot check: a judge read 20 files again and agreed with the rows of 19 of them."
    )
    redo = next(
        e["messages"][-1]["content"]
        for e in reads
        if "Client 7:" in e["messages"][-1]["content"]
        and "Code checked your answer" in e["messages"][-1]["content"]
    )
    assert '"we never said this" is not in the file word for word' in redo
    # Code counted: 33 chats, chat 11 not read, 32 rows.
    counter = next(
        c for c in fake.chats if "Answer the goal from the rows" in c["messages"][1]["content"]
    )
    text = counter["messages"][1]["content"]
    assert "Files read: 33; rows: 32;" in text and "files that could not be read as rows: 1" in text
    names = {t["function"]["name"] for t in counter["tools"]}
    assert {"count_rows", "show_rows"} <= names and "read_material" not in names
    queries = core.http.get("/api/queries").json()
    funnel = [q for q in queries if q["tool"] == "count_rows"][-1]  # the first one
    detail = core.http.get(f"/api/queries/{funnel['id']}").json()
    # n % 3: 1 → price, 2 → paid, 0 → contact; chat 11 (paid) is not counted.
    stages = {r[0]: r[1:] for r in detail["rows"]}
    assert stages["contact"] == [11, 32, 100.0, 100.0]
    assert stages["price"] == [11, 21, 65.6, 65.6]
    assert stages["paid"] == [10, 10, 31.2, 47.6]
    check = core.http.post(f"/api/queries/{funnel['id']}/recheck").json()
    assert check["matched"] is True
    report = task["report"]
    assert report.startswith("Report: 10 of 32 chats paid")
    assert "each of 33 files was read on its own by one form; 32 rows" in report
    assert "1 files could not be read as rows" in report
    assert "mac:+995500011.md: the answer is not JSON" in report
    assert "agreed with the rows of 19 of them" in report
    assert "+995500001.md: amount: the file says 101 GEL" in report


def _chats_task(live, tmp_path, home, database_url, fake, files, named=False):  # noqa: F811
    folder = home / "Chats"
    folder.mkdir()
    for n in range(1, files + 1):
        (folder / f"+9955000{n:02d}.md").write_text(chat(n))
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    wait_until(lambda: connected(core))
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status) SELECT id, %s, 'granted'"
            " FROM nodes WHERE name = 'mac'",
            (str(folder),),
        )
    if named:  # the folder only in the goal's words, as a chat might start it
        body = {"goal": f"Build the sales funnel over all chats in {folder} (node mac)"}
    else:
        body = {"goal": "Build the sales funnel over all chats", "files": [f"mac:{folder}"]}
    r = core.http.post("/api/tasks", json=body)
    return core, r.json()["task_id"]


def _answer(core, question_id, text):
    """Answer once the run waits: the question shows a moment before that."""
    url = f"/api/questions/{question_id}/answer"
    assert wait_until(lambda: core.http.post(url, json={"text": text}).status_code == 200)


def test_the_owner_checks_the_form_before_many_files_are_read(
    live,  # noqa: F811
    tmp_path,
    home,  # noqa: F811
    database_url,
    monkeypatch,
):
    from prophet import general, tasks

    monkeypatch.setattr(general, "step_budget", lambda num_ctx: 2000)
    monkeypatch.setattr(tasks, "POLL", 0.05)
    more = {**FORM, "fields": [*FORM["fields"], {"name": "product", "type": "text"}]}
    fake = FakeOllama(
        combine=None,
        plans=[say('{"each": "one chat: how far it got"}')],
        extract=fill,
        replies=[
            say(json.dumps(FORM)),
            say(json.dumps(more)),  # the form after the owner's answer
            say("Result: the funnel (query #1)."),
            say("Result\nConfirmed.\nQuestions: none"),
            say("Report: the funnel."),
        ],
    )
    core, task_id = _chats_task(live, tmp_path, home, database_url, fake, 52, named=True)

    def question():
        found = core.http.get("/api/questions").json()
        return found[0] if found else None

    first = wait_until(question, timeout=30)
    text = first["question"]
    assert text.startswith(f"Task #{task_id}: before reading 52 files one by one")
    assert "- stage: one of: contact < price < paid" in text and 'Answer "ok"' in text
    example = text.split("Example: ", 1)[1].split("\n")[0]
    assert "+995500001.md" in example and '"stage": "price", "amount": 101' in example
    assert len(fake.extracts) == 1  # only the example so far
    _answer(core, first["id"], "add the product too")
    second = wait_until(lambda: (q := question()) and q["id"] != first["id"] and q, timeout=30)
    assert "- product: text" in second["question"]
    card_run = fake.chats[2]
    assert card_run["messages"][-1]["role"] == "tool"
    assert "add the product too" in card_run["messages"][-1]["content"]
    assert [t["function"]["name"] for t in card_run["tools"]] == ["ask_owner"]
    calls = len(fake.chats)
    _answer(core, second["id"], "ок")
    task = wait_task(core.http, task_id, timeout=60)
    assert task["status"] == "done", task
    assert fake.chats[calls]["messages"][1]["content"].startswith(
        "The owner's goal"
    )  # no card call
    assert task["steps"][2]["result"] == "Read 52 of 52 files."
    assert (task["kind"], task["kind_reason"]) == ("general", "files to read")
    # The first file was read twice (once per form), the others once; chat 7 and 11 redo.
    reads = [e for e in fake.extracts if each.EXTRACT_MARK in e["messages"][-1]["content"]]
    assert len(reads) == 52 + 1 + 2


def test_the_same_task_again_reads_only_the_files_that_changed(
    live,  # noqa: F811
    tmp_path,
    home,  # noqa: F811
    database_url,
    monkeypatch,
):
    from prophet import general, tasks

    monkeypatch.setattr(general, "step_budget", lambda num_ctx: 2000)
    monkeypatch.setattr(tasks, "POLL", 0.05)
    answer = [
        say("Result: the funnel (query #1)."),
        say("Result\nConfirmed.\nQuestions: none"),
        say("Report: the funnel."),
    ]
    fake = FakeOllama(
        combine=None,
        plans=[say('{"each": "one chat"}'), say('{"each": "one chat"}')],
        extract=fill,
        replies=[say(json.dumps(FORM)), *answer, *answer],
    )
    core, first = _chats_task(live, tmp_path, home, database_url, fake, 33)
    assert wait_task(core.http, first, timeout=60)["status"] == "done"
    (home / "Chats" / "+995500003.md").write_text(chat(3) + "**10:50 · Client 3:** thanks\n")
    reads_before = len(fake.extracts)
    folder = home / "Chats"
    r = core.http.post(
        "/api/tasks",
        json={"goal": "Build the sales funnel over all chats", "files": [f"mac:{folder}"]},
    )
    task = wait_task(core.http, r.json()["task_id"], timeout=60)
    assert task["status"] == "done", task
    assert task["steps"][1]["result"] == f"The form of task #{first} is used again."
    again = [
        e["messages"][-1]["content"]
        for e in fake.extracts[reads_before:]
        if each.EXTRACT_MARK in e["messages"][-1]["content"]
    ]
    # The changed chat 3, and chat 11 that could not be read the first time (and its redo).
    assert sorted(re.search(r"Client (\d+):", a).group(1) for a in again) == ["11", "11", "3"]
    assert "31 files had not changed since an earlier run" in task["report"]


def test_a_folder_named_in_the_goal_is_the_task_material():
    import asyncio
    from types import SimpleNamespace

    from prophet.tasks import TaskRunner

    class Folders:
        async def granted(self):
            return [
                {"node": "prophet", "path": "/root/whatsapp"},
                {"node": "mac", "path": "/Users/me/Work"},
                {"node": "gpu", "path": "/Users/me/Work"},
            ]

    def named(goal):
        return asyncio.run(TaskRunner.named_files(SimpleNamespace(folders=Folders()), goal))

    assert named("Воронка по всем 914 файлам в /root/whatsapp (нода prophet).") == [
        "prophet:/root/whatsapp"
    ]
    assert named("read prophet:/root/whatsapp/2026, then mac:/Users/me/Work/a.md") == [
        "prophet:/root/whatsapp/2026",
        "mac:/Users/me/Work/a.md",
    ]
    assert named("compare /Users/me/Work on both machines") is None  # two nodes: unclear
    assert named("count the calls of 12/10 in /root/other") is None  # not granted


def test_a_task_reads_only_the_lines_given_for_a_file():
    """Task #88: a chat's last 700 lines were the period, but all 13,148 were read."""
    import asyncio
    from types import SimpleNamespace

    from prophet import general
    from prophet.tasks import TaskError, TaskRunner
    from prophet.tools import ToolError

    class Folders:
        async def granted(self):
            return [{"node": "mac", "path": "/w"}]

        async def root_for(self, node, path):
            if node != "mac":
                raise ToolError(f"no folder on {node} is granted: ask the owner")
            return "/w", path

        async def listing(self, node, path):
            if path == "/w":
                return {"root": "/w", "files": [{"path": "a.md"}, {"path": "b.md"}]}
            return {"root": "/w", "files": [{"path": path[3:], "chars": 130_000, "lines": 13000}]}

    def files(given):
        return asyncio.run(TaskRunner._files(SimpleNamespace(folders=Folders()), given))

    def items(given):
        return asyncio.run(general.file_items(Folders(), files(given)))

    assert files(["mac:/w/c.md:12432-13148", "node:mac:/w/d.md", "mac:/w/e.md:12900-"]) == [
        {"node": "mac", "path": "/w/c.md", "root": "/w", "lines": [12432, 13148]},
        {"node": "mac", "path": "/w/d.md", "root": "/w"},
        {"node": "mac", "path": "/w/e.md", "root": "/w", "lines": [12900, None]},
    ]
    for bad in ["mac:/w/c.md:0-5", "mac:/w/c.md:9-5"]:
        with pytest.raises(TaskError, match="first ≤ last"):
            files([bad])
    with pytest.raises(TaskError, match="no node 'node'.*mac:/w"):
        files(["node:/w/c.md"])

    got, left = items(["mac:/w/c.md:12432-13148", "mac:/w/e.md:12900-"])
    assert left == []
    assert [(i["name"], i["from"], i["to"]) for i in got] == [
        ("mac:c.md lines 12432-13000", 12432, 13000),
        ("mac:e.md lines 12900-13000", 12900, 13000),
    ]
    assert got[0]["chars"] == 5690  # the share of the file, not all of it
    assert [u["name"] for u in each.units(got)] == ["mac:c.md", "mac:e.md"]

    got, left = items(["mac:/w/c.md:2000-6999"])  # more than one part's worth
    assert [(i["from"], i["to"]) for i in got] == [(n, n + 999) for n in range(2000, 7000, 1000)]

    got, left = items(["mac:/w/c.md:14000-", "mac:/w:1-5"])
    assert got == []
    assert left == [
        "mac:/w/c.md (has 13000 lines, none from line 14000)",
        "mac:/w (lines are for one file, not a folder)",
    ]


def test_a_folders_hidden_files_are_not_material():
    """Task #117: an almost empty folder failed on its .DS_Store, named "mac:.DS_Store"."""
    import asyncio

    from prophet import general

    class Folders:
        async def listing(self, node, path):
            if path == "/w/.env":
                return {"root": "/w", "files": [{"path": ".env", "chars": 10, "lines": 1}]}
            if path == "/w/bin":
                return {"root": "/w", "files": [{"path": "bin/a.out"}]}
            return {
                "root": "/w",
                "files": [{"path": ".DS_Store"}, {"path": ".git/config", "chars": 9, "lines": 1}],
            }

    def items(path):
        return asyncio.run(general.file_items(Folders(), [{"node": "mac", "path": path}]))

    assert items("/w") == ([], [])  # nothing to read, and nothing wrong
    got, left = items("/w/.env")  # a hidden file named on its own is read
    assert [i["name"] for i in got] == ["mac:.env"] and left == []
    assert items("/w/bin") == ([], ["mac:/w/bin/a.out (binary or too big)"])


def test_a_goal_that_names_a_development_task_is_one():
    from prophet import general

    for goal in [
        "Запусти задачу Development в папке mac:/w",
        "start a Development task in mac:/w",
        "task kind development: build it",
    ]:
        assert general.NAMED_DEVELOPMENT.search(goal), goal
    assert not general.NAMED_DEVELOPMENT.search("read the development plan in mac:/w")
