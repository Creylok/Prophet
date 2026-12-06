"""The General task kind: material in parts, steps that quote it, checks in code."""

import json

import pytest
from fake_ollama import FakeOllama, call, say
from test_tasks import restart, tool_names, use_limits, wait_for, wait_task

from prophet import general, tasks


def meeting(n: int, lines: int = 120) -> str:
    """A long made-up meeting whose lines can be quoted."""
    body = "\n".join(
        f"Speaker {k % 3}: in meeting {n} point {k} we agree to look at item {k * 7}."
        for k in range(1, lines + 1)
    )
    return f"Meeting {n}\n{body}"


LONG_GOAL = "Who argues the most and what was decided?\n\n" + "\n\n".join(
    meeting(n) for n in range(1, 4)
)


# ---- code only --------------------------------------------------------------


def test_a_short_goal_has_no_parts_and_is_shown_whole():
    assert general.inventory("Write a letter to the supplier") == []
    assert general.head("Write a letter to the supplier") == "Write a letter to the supplier"


def test_a_long_goal_is_cut_into_parts_on_paragraphs():
    items = general.inventory(LONG_GOAL)
    assert [i["id"] for i in items] == ["G1", "G2", "G3"]
    assert all(i["chars"] <= general.PART_CHARS for i in items)
    assert items[1]["name"] == "Meeting 2" and items[1]["text"].startswith("Meeting 2")
    # Nothing is lost or doubled.
    assert "\n\n".join(i["text"] for i in items) == LONG_GOAL.strip()
    shown = general.head(LONG_GOAL)
    assert len(shown) < 1500 and "as parts G1 to G3]" in shown


CONFIG = """# Only the database URL is required.
url = env.get('PROPHET_DATABASE_URL', '')
raise SystemExit("PROPHET_DATABASE_URL is not set")
"""


def test_a_plan_is_held_to_size_and_coverage_by_code():
    items = general.inventory(LONG_GOAL)
    size = max(i["chars"] for i in items)
    one = {"title": "All", "material": ["G1", "G2", "G3"]}
    with pytest.raises(general.PlanError, match="split it"):
        general.parse_plan(json.dumps({"steps": [one]}), items, size, 10)
    left = {"steps": [{"title": "A", "material": ["G1"]}, {"title": "B", "material": ["G2"]}]}
    with pytest.raises(general.PlanError, match="no step reads G3"):
        general.parse_plan(json.dumps(left), items, size, 10)
    twice = {
        "steps": [{"title": "A", "material": ["G1", "G3"]}, {"title": "B", "material": ["G1"]}]
    }
    with pytest.raises(general.PlanError, match="G1 is in step 1 and in step 2"):
        general.parse_plan(json.dumps(twice), items, size * 2, 10)
    with pytest.raises(general.PlanError, match="at most 1"):
        general.parse_plan(json.dumps({"steps": [one, one]}), items, size * 3, 1)
    # The owner chose the material: the planner may not skip a part.
    with pytest.raises(general.PlanError, match="no step reads G3: .*none may be skipped"):
        general.parse_plan(
            json.dumps({**left, "skip": [{"part": "g3", "why": "looks repetitive"}]}),
            items,
            size,
            10,
        )
    ok = general.parse_plan(
        json.dumps({"steps": [*left["steps"], {"title": "C", "material": ["G3"]}]}),
        items,
        size,
        10,
    )
    assert [s["material"] for s in ok["steps"]] == [["G1"], ["G2"], ["G3"]] and ok["skip"] == {}


def test_code_packs_the_material_by_size_when_the_plan_is_refused():
    items = general.inventory(LONG_GOAL)
    size = max(i["chars"] for i in items) * 2 + 2
    plan = general.split_plan(
        {"steps": [{"title": "Third", "instructions": "", "material": ["G3"], "skills": []}]},
        items,
        size,
    )
    assert [s["material"] for s in plan["steps"]] == [["G3"], ["G1", "G2"]]
    assert plan["steps"][0]["title"] == "Third"


def test_quotes_are_checked_against_the_material_word_for_word():
    items = general.inventory(LONG_GOAL)
    line = items[1]["text"].splitlines()[4]  # "Speaker 1: in meeting 2 point 4 …", line 5
    words = line.split(": ", 1)[1]
    good = f'Result: "{words}" (G2:5); also "{words.upper()}" (G2).'
    assert general.check_quotes(good, items, LONG_GOAL, []) == []
    # Spaces, dashes and case aside, the words must be there, in that part, near that line.
    spaced = words.replace(" we ", "   we\n")
    assert general.check_quotes(f'"{spaced}" (G2:6)', items, LONG_GOAL, []) == []
    assert "not G2:40" in general.check_quotes(f'"{words}" (G2:40)', items, LONG_GOAL, [])[0]
    assert "is in G2, not in G1" in general.check_quotes(f'"{words}" (G1)', items, LONG_GOAL, [])[0]
    assert "no such part" in general.check_quotes(f'"{words}" (G9:1)', items, LONG_GOAL, [])[0]
    made_up = '"in meeting 2 we decided to fire everyone" (G2:3)'
    assert "not in G2 word for word" in general.check_quotes(made_up, items, LONG_GOAL, [])[0]
    # An ellipsis joins pieces of one place; short quoted words are not evidence.
    head, tail = words.split(" to look ")
    assert general.check_quotes(f'"{head} … look {tail}" (G2:5)', items, LONG_GOAL, []) == []
    assert general.check_quotes('the "General" kind', items, LONG_GOAL, []) == []
    # A model is off by a few lines; far off is flagged (above: line 40 for 5).
    assert general.check_quotes(f'"{words}" (G2:12)', items, LONG_GOAL, []) == []
    # «» around a quote with straight quotes inside, as in code or chats.
    code = [{"id": "F1", "name": "mac:config.py", "chars": 99, "text": CONFIG}]
    said = '«raise SystemExit("PROPHET_DATABASE_URL is not set")» (F1:3)'
    assert general.check_quotes(said, code, "x", []) == []
    # Straight quotes inside straight quotes cut a quote into pieces: those prove
    # nothing either way; the text between two quoted bits is not a quote.
    cut = '"if not url: raise SystemExit("PROPHET_DATABASE_URL is not set")" (F1:3)'
    assert general.check_quotes(cut, code, "x", []) == []
    two = '"url = env.get(\'PROPHET_DATABASE_URL\', \'\')" (F1:2), then "a b" (F1:3) and "c d"'
    assert general.check_quotes(two, code, "x", []) == []
    # The text between two quotes holds their places, even when it starts on a comma.
    between = 'as `api` (F1:3"` , F1:4), the key is never shown: "y" in the form'
    assert general.quotes(between) == []
    # A backslash doubled the way JSON writes it is the same backslash.
    line = r"for (const m of text.matchAll(/query #(\d+)/gi))"
    js = [{"id": "F2", "name": "app.js", "chars": len(line), "text": line}]
    said = r'"for (const m of text.matchAll(/query #(\\d+)/gi))" (F2:1)'
    assert general.quotes(said) and general.check_quotes(said, js, "x", []) == []
    # A string code writes over several lines is quoted as one line (task #76).
    sql = 'x = 1\nawait conn.execute(\n    "INSERT INTO nodes (name) VALUES (%s)"\n'
    sql += '    f" ON CONFLICT (name) DO NOTHING",\n)'
    db = [{"id": "F3", "name": "nodes.py", "chars": len(sql), "text": sql}]
    one = '"INSERT INTO nodes (name) VALUES (%s) ON CONFLICT (name) DO NOTHING" (F3:3)'
    assert general.check_quotes(one, db, "x", []) == []
    assert "is at F3:3, not F3:40" in general.check_quotes(one.replace(":3", ":40"), db, "x", [])[0]
    # Task #78: one string in two kinds of quotes, a comment over several lines,
    # and lines of code given on one line with " / " between them.
    src = (
        "RULES = (\n    'example \"(query #12)\". Compute totals in the SQL itself '\n"
        '    "and shares with the compute tool."\n)\n'
        "            # Helpers and queries to a data source start at once (a source takes\n"
        "            # at most SQL_AT_ONCE of them); other tools run in order.\n"
        "@dataclass\nclass Context:\n    llm: LLMPool\n    run_id: int\n"
    )
    agent = [{"id": "F4", "name": "agent.py", "chars": len(src), "text": src}]
    for said in (
        '"Compute totals in the SQL itself and shares with the compute tool" (F4:2)',
        '"start at once (a source takes at most SQL_AT_ONCE of them)" (F4:5)',
        '"@dataclass class Context: llm: LLMPool / run_id: int" (F4:7)',
    ):
        assert general.check_quotes(said, agent, "x", []) == [], said
    made = '"@dataclass class Context: llm: LLMPool / db: object" (F4:7)'
    assert "not in F4" in general.check_quotes(made, agent, "x", [])[0]
    # Markdown marks do not count; a made-up quote still does.
    bold = '"**Only** the database URL is required" (F1:1)'
    assert general.check_quotes(bold, code, "x", []) == []
    made = general.check_quotes('"the token is required here" (F1:1)', code, "x", [])
    assert "not in F1" in made[0]
    # What a tool returned counts when the quote names no part.
    assert general.check_quotes('"the order 77 is confirmed today" (tool: mail)', [], "x", []) != []
    assert (
        general.check_quotes(
            '"the order 77 is confirmed today" (tool: mail)',
            [],
            "x",
            ['{"body": "the order 77 is confirmed today"}'],
        )
        == []
    )


def test_auto_picks_the_kind_in_code():
    assert general.choose("Summarise the meetings below", True)[0] == "general"
    assert general.choose("Сколько отказов было по дням за октябрь?", True) == (
        "analysis",
        "data sources and a question about numbers or periods",
    )
    assert general.choose("Сколько отказов было по дням?", False) == (
        "general",
        "no data sources in this project",
    )
    assert general.choose("x" * 5000 + " how many", True)[0] == "general"


def test_results_are_grouped_to_fit():
    assert general.batches(["a" * 40, "b" * 40, "c" * 40], 90) == [["a" * 40, "b" * 40], ["c" * 40]]


# ---- a General task end to end ---------------------------------------------------


def test_a_short_general_task_answers_in_one_step_and_checks_its_quotes(make_client):
    goal = "Here is the chat: Anna said we ship the release on Friday. What did Anna decide?"
    fake = FakeOllama(
        replies=[
            say('Result: Anna decided "we ship the release on Friday" (goal).'),
            say("Anna decided to ship on Friday."),
        ]
    )
    client = make_client(fake)
    r = client.post("/api/tasks", json={"goal": goal, "kind": "general"})
    task = wait_task(client, r.json()["task_id"])
    assert task["status"] == "done" and task["kind"] == "general"
    assert [s["kind"] for s in task["steps"]] == ["check", "report"]
    assert task["report"] == "Anna decided to ship on Friday."
    step = fake.chats[0]
    assert "word for word" in step["messages"][1]["content"]
    # No SQL tools and no role skills of Analysis; it may read material.
    names = tool_names(step)
    assert "read_material" in names and "get_query" not in names and "analyze" not in names
    assert "## checker-analyst" not in step["messages"][0]["content"]
    assert fake.chats[1]["tools"] == []


def test_an_interrupted_general_task_resumes_at_its_report(make_client):
    goal = "Here is the chat: Anna said we ship the release on Friday. What did Anna decide?"
    fake = FakeOllama(
        replies=[say('Result: Anna decided "we ship the release on Friday" (goal).'), "hang"]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": goal, "kind": "general"}).json()["task_id"]
    wait_for(lambda: len(fake.chats) == 2)  # the report is being written
    after = FakeOllama(replies=[say("Anna decided to ship on Friday.")])
    client = restart(make_client, client, after)
    assert client.get(f"/api/tasks/{task_id}").json()["status"] == "interrupted"
    assert client.post(f"/api/tasks/{task_id}/resume").json() == {"ok": True}
    task = wait_task(client, task_id)
    assert task["status"] == "done" and task["report"] == "Anna decided to ship on Friday."
    assert len(after.chats) == 1 and after.chats[0]["tools"] == []  # only the report


def test_a_made_up_quote_sends_the_step_back_once_and_stays_flagged(make_client):
    goal = "Here is the chat: Anna said we ship the release on Friday. What did Anna decide?"
    fake = FakeOllama(
        replies=[
            say('Result: Anna said "we cancel the release for good" (goal).'),
            say('Result: Anna said "we cancel the release for good" (goal) again.'),
            say("Anna cancelled the release."),
        ]
    )
    client = make_client(fake)
    task = wait_task(
        client, client.post("/api/tasks", json={"goal": goal, "kind": "general"}).json()["task_id"]
    )
    redo = fake.chats[1]["messages"][1]["content"]
    assert "Code checked your result's quotes" in redo and "we cancel the release" in redo
    assert "word for word" in fake.chats[2]["messages"][1]["content"]  # the report is told
    assert "Checked in code: these quotes are not in the material" in task["report"]


def test_a_long_general_task_plans_reads_its_parts_combines_and_reports(make_client, monkeypatch):
    use_limits(monkeypatch, parallel_checks=1)  # steps one by one, so the replies are in order
    items = general.inventory(LONG_GOAL)
    plan = {
        "steps": [
            {"title": "First two", "instructions": "who argues", "material": ["G1", "G2"]},
            {"title": "Third", "instructions": "who argues", "material": ["G3"]},
        ]
    }
    q1 = items[0]["text"].splitlines()[3].split(": ", 1)[1]
    fake = FakeOllama(
        combine=None,
        replies=[
            say(
                "Too big:\n"
                + json.dumps({"steps": [{"title": "All", "material": ["G1", "G2", "G3"]}]})
            ),
            say(json.dumps(plan)),
            call("read_material", part="G1"),
            call("read_material", part="G3"),  # not this step's part: refused
            say(f'Result: speaker 2 leads: "{q1}" (G1:4).'),
            call("read_material", part="G3"),
            say("Result: nothing new in meeting 3."),
            say("Result: speaker 2 leads (G1:4).\n" + "and more " * 800 + "THE LAST SECTION"),
            say("Result\nConfirmed: speaker 2 leads.\nQuestions: none"),
            say("Report: speaker 2 argues the most."),
        ],
    )
    monkeypatch.setattr(
        general, "step_budget", lambda num_ctx: items[0]["chars"] + items[1]["chars"] + 2
    )
    # The combined answer is cut to what the readers' context holds, not to a
    # fixed 6000 characters (task #78 lost its last sections).
    monkeypatch.setattr(tasks, "ANSWER_SHARE", 1.0)
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": LONG_GOAL, "kind": "general"}).json()[
        "task_id"
    ]
    task = wait_task(client, task_id)
    assert task["status"] == "done", task
    assert [s["kind"] for s in task["steps"]] == [
        "plan",
        "check",
        "check",
        "combine",
        "review",
        "report",
    ]
    planner = fake.chats[0]["messages"][1]["content"]
    assert "G2: Meeting 2" in planner and "Meeting 2\nSpeaker" not in planner
    assert "step 1 reads" in fake.chats[1]["messages"][-1]["content"]  # refused, told why
    run = client.get(f"/api/runs/{task['steps'][1]['run_id']}").json()
    reads = [s for s in run["spans"] if s["kind"] == "tool"]
    assert reads[0]["output"]["text"].startswith("1| Who argues the most")
    assert "belongs to another step" in reads[1]["error"]
    # G2 was never read: code says so to the reviewer and under the report.
    review = next(c for c in fake.chats if "You are the reviewer" in c["messages"][1]["content"])
    text = review["messages"][1]["content"]
    assert "not looked at: G2 (Meeting 2)" in text, text[text.find("Checks done") :][:600]
    assert "read_material" in tool_names(review) and "get_query" not in tool_names(review)
    assert "Not looked at: G2 (Meeting 2)" in task["report"]
    assert task["report"].startswith("Report: speaker 2 argues the most.")
    last = "THE LAST SECTION"
    assert last in text and last in fake.chats[-1]["messages"][1]["content"]


def test_material_beyond_the_step_limit_needs_a_search_or_stops(make_client, monkeypatch):
    use_limits(monkeypatch, general_steps=1)
    monkeypatch.setattr(general, "step_budget", lambda num_ctx: 13000)
    steps = say(json.dumps({"steps": [{"title": "All", "material": ["G1", "G2", "G3"]}]}))
    fake = FakeOllama(replies=[steps, steps])
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": LONG_GOAL, "kind": "general"}).json()[
        "task_id"
    ]
    task = wait_task(client, task_id)
    assert task["status"] == "failed" and "needs about 3 steps" in task["error"]
    assert "did not narrow it with a search" in task["error"]
    planner = fake.chats[0]["messages"][1]["content"]
    assert "narrow the material first" in planner and "without a search the task stops" in planner
    assert "answer with a search" in fake.chats[1]["messages"][-1]["content"]


def test_a_search_that_finds_nothing_cannot_narrow_it_either(make_client, monkeypatch):
    use_limits(monkeypatch, general_steps=1)
    monkeypatch.setattr(general, "step_budget", lambda num_ctx: 13000)
    fake = FakeOllama(replies=[say('{"search": ["budget overrun"]}')])
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": LONG_GOAL, "kind": "general"}).json()[
        "task_id"
    ]
    task = wait_task(client, task_id)
    assert task["status"] == "failed", task
    assert (
        'the search for "budget overrun" cannot narrow the material: nothing was found'
        in (task["error"])
    )


def test_the_plan_may_search_and_reads_only_the_parts_found(make_client, monkeypatch):
    use_limits(monkeypatch, general_steps=1, parallel_checks=1)
    monkeypatch.setattr(general, "step_budget", lambda num_ctx: 13000)
    items = general.inventory(LONG_GOAL)
    line = items[1]["text"].splitlines()[5]  # "Speaker 2: in meeting 2 point 5 …"
    fake = FakeOllama(
        combine=None,
        plans=[
            say('{"search": ["IN MEETING 2 POINT 5", "never said"]}'),
            say(json.dumps({"steps": [{"title": "Meeting 2", "material": ["G2"]}]})),
        ],
        replies=[
            call("read_material", part="G2"),
            say(f'Result: "{line.split(": ", 1)[1]}" (G2:6).'),
            say("Result: point 5 of meeting 2 (G2:6)."),
            say("Result\nConfirmed.\nQuestions: none"),
            say("Report: point 5 of meeting 2."),
        ],
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": LONG_GOAL, "kind": "general"}).json()[
        "task_id"
    ]
    task = wait_task(client, task_id)
    assert task["status"] == "done", task
    planners = [c for c in fake.chats if "Make a plan" in c["messages"][1]["content"]]
    again = planners[-1]["messages"][1]["content"]
    # Asked again over the parts found, with their lines; no second search.
    assert "- G2: Meeting 2 (7566 characters); the search found lines 6" in again
    assert "G1:" not in again and "G3:" not in again and "narrow the material" not in again
    step = next(c for c in fake.chats if "Your step 1 of 1" in c["messages"][1]["content"])
    assert "the search found lines 6" in step["messages"][1]["content"]
    assert task["steps"][1]["material"] == ["G2"]
    assert (
        'The plan searched for "IN MEETING 2 POINT 5", "never said" and kept 1 parts with a '
        "line found; left out 2 parts with none: Who argues the most and what was decided?, "
        "Meeting 3." in task["report"]
    )
    assert "Not looked at" not in task["report"]  # the parts left out are not "unread"


def test_a_search_is_read_from_the_planner_answer():
    assert general.parse_search('{"steps": [{"title": "a"}]}') is None
    assert general.parse_search("no json") is None
    assert general.parse_search('{"search": "launch date"}') == ["launch date"]
    assert general.parse_search('{"search": ["a b", "a b", " x y "]}') == ["a b", "x y"]
    for bad in ['{"search": []}', '{"search": ["a", "b", "c", "d"]}', '{"search": ["x"]}']:
        with pytest.raises(general.PlanError):
            general.parse_search(bad)


def test_auto_and_a_long_analysis_goal(make_client):
    client = make_client(FakeOllama(replies=[say("Result: done."), say("Done.")]))
    r = client.post("/api/tasks", json={"goal": "Summarise what we decided", "kind": "auto"})
    task = wait_task(client, r.json()["task_id"])
    assert task["kind"] == "general" and task["kind_reason"] == "no data sources in this project"
    r = client.post("/api/tasks", json={"goal": "x" * 5000})
    assert r.status_code == 422 and "General" in r.json()["detail"]


def test_a_task_without_a_kind_takes_its_projects_default(make_client):
    fake = FakeOllama(replies=[say("Result: done."), say("Done.")])
    client = make_client(fake)
    project = client.post("/api/projects", json={"name": "Notes"}).json()["project_id"]
    assert client.get(f"/api/projects/{project}").json()["default_kind"] == "analysis"
    bad = client.put(f"/api/projects/{project}", json={"default_kind": "photos"})
    assert bad.status_code == 422
    client.put(f"/api/projects/{project}", json={"default_kind": "general"})
    assert client.get("/api/projects").json()[0]["default_kind"] == "general"
    r = client.post("/api/tasks", json={"goal": "Summarise what we decided", "project_id": project})
    task = wait_task(client, r.json()["task_id"])
    assert task["kind"] == "general" and task["kind_reason"] is None
    kinds = client.get("/api/task-kinds").json()
    assert [k["kind"] for k in kinds["kinds"]] == ["analysis", "general", "swarm", "development"]
    assert "Auto" not in kinds


def test_without_a_project_a_task_is_analysis_as_before():
    import asyncio

    from prophet.tasks import TaskRunner

    assert asyncio.run(TaskRunner.default_kind(object(), None)) == "analysis"
