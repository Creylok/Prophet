"""Skills: method in the prompt, from general to specific; versioned; never a permission."""

import asyncio
import json

from fake_ollama import FakeOllama, call, say
from test_projects import project
from test_tasks import tool_names, wait_task

from prophet import skills


def skill_id(client, name):
    return next(s["id"] for s in client.get("/api/skills").json() if s["name"] == name)


def read_skill(name):
    # `call` takes the tool's name as its own first argument, so build this one by hand.
    message = call("read_skill")
    message["tool_calls"][0]["function"]["arguments"] = {"name": name}
    return message


def plan(*steps):
    return say(json.dumps({"checks": list(steps)}))


def a_field(client):
    """A field the owner adds under analyst, two levels deep: telephony-analyst > acme-analyst."""
    telephony = client.post(
        "/api/skills",
        json={
            "name": "telephony-analyst",
            "axis": "domain",
            "parent_id": skill_id(client, "analyst"),
            "summary": "Telephony data (CDR): calls and legs, carriers.",
            "body": "Count refusals per leg.",
        },
    )
    acme = client.post(
        "/api/skills",
        json={
            "name": "acme-analyst",
            "axis": "domain",
            "parent_id": telephony.json()["id"],
            "summary": "The acme analysis: our limits apart.",
            "body": "Keep our own limits apart from carrier refusals.",
        },
    )
    assert telephony.is_success and acme.is_success


def run_task(client, fake, project_id=None, goal="Find early signs of CID degradation"):
    body = {"goal": goal, "project_id": project_id}
    return wait_task(client, client.post("/api/tasks", json=body).json()["task_id"])


def test_the_first_skills_are_a_tree_roles_and_a_tool(make_client):
    client = make_client(FakeOllama())
    listed = {s["name"]: s for s in client.get("/api/skills").json()}
    # General method only: a field's skills are the owner's own.
    assert [n for n, s in listed.items() if s["axis"] == "domain"] == ["analyst"]
    assert {n: s["role"] for n, s in listed.items() if s["axis"] == "role"} == {
        "planner-analyst": "plan",
        "checker-analyst": "check",
        "reviewer-analyst": "review",
        "report-writer-analyst": "report",
    }
    assert {s["task_kind"] for s in listed.values() if s["axis"] == "role"} == {"analysis"}
    assert listed["clickhouse-sql"]["source_kind"] == "clickhouse"
    assert listed["clickhouse-sql"]["reference"]  # long help, read on demand
    assert all(s["version"] == 1 and s["enabled"] for s in listed.values())


def test_a_step_gets_the_branch_the_plan_chose_and_its_role(make_client):
    fake = FakeOllama(
        replies=[
            plan(
                {
                    "title": "Refusals",
                    "instructions": "per leg",
                    "after": [],
                    "skill": "acme-analyst",
                }
            ),
            say("Result: refusals by leg (query #1)."),
            say("Result: holds."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    a_field(client)
    task = run_task(client, fake)
    assert task["status"] == "done"

    planner = fake.chats[0]["messages"]
    assert "- acme-analyst:" in planner[1]["content"]  # the planner sees the catalog
    assert "(adds to telephony-analyst)" in planner[1]["content"]
    assert "## planner-analyst" in planner[0]["content"]

    check = fake.chats[1]["messages"][0]["content"]
    # General first, then the more specific ones, then the step's role.
    order = [check.index(f"## {n}\n") for n in ("analyst", "telephony-analyst", "acme-analyst")]
    assert order == sorted(order) and "## checker-analyst" in check
    assert (
        "## reviewer-analyst" not in check and "## clickhouse-sql" not in check
    )  # no ClickHouse source
    assert tool_names(fake.chats[1]) >= {"read_skill"}  # skills change the text, not the tools

    steps = task["steps"]
    assert [s["name"] for s in steps[1]["skills"]] == [
        "analyst",
        "telephony-analyst",
        "acme-analyst",
        "checker-analyst",
    ]
    # The review and the report work in the same field as the checks.
    review = fake.chats[2]["messages"][0]["content"]
    report = fake.chats[3]["messages"][0]["content"]
    assert "## acme-analyst" in review and "## reviewer-analyst" in review
    assert "## report-writer-analyst" in report and "read_skill" not in report  # it has no tools


def test_a_project_s_own_skill_is_used_when_the_plan_names_none(make_client):
    fake = FakeOllama(
        replies=[plan({"title": "Limits", "instructions": "567 by day", "after": []})]
        + [say("Result: ok."), say("Result: ok."), say("Report.")]
    )
    client = make_client(fake)
    a_field(client)
    project_id = project(client)
    acme = skill_id(client, "acme-analyst")
    assert client.put(f"/api/projects/{project_id}/skills", json={"skill_ids": [acme]}).is_success
    assert client.get(f"/api/projects/{project_id}").json()["skill_ids"] == [acme]

    task = run_task(client, fake, project_id)
    assert task["status"] == "done"
    assert "## acme-analyst" in fake.chats[0]["messages"][0]["content"]  # the planner too
    assert (
        'the project\'s skills "acme-analyst" are used' in fake.chats[0]["messages"][1]["content"]
    )
    assert "## acme-analyst" in fake.chats[1]["messages"][0]["content"]

    # A skill that is not a domain skill cannot be a project's.
    planner = skill_id(client, "planner-analyst")
    got = client.put(f"/api/projects/{project_id}/skills", json={"skill_ids": [planner]})
    assert got.status_code == 422
    assert client.put(f"/api/projects/{project_id}/skills", json={"skill_ids": []}).is_success
    assert client.get(f"/api/projects/{project_id}").json()["skill_ids"] == []


def test_a_project_s_own_skill_stays_in_the_project(make_client):
    fake = FakeOllama(
        replies=[
            plan({"title": "A", "instructions": "x", "after": [], "skill": "northwind-analyst"}),
            say("Result: ok."),
            say("Result: ok."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    a_field(client)
    northwind = project(client, name="Northwind")
    other = project(client, name="Other")
    parent = skill_id(client, "telephony-analyst")
    made = client.post(
        "/api/skills",
        json={
            "name": "northwind-analyst",
            "axis": "domain",
            "parent_id": parent,
            "project_id": northwind,
            "summary": "Northwind CDR",
            "body": "Northwind method.",
        },
    )
    assert made.is_success
    got = client.put(f"/api/projects/{other}/skills", json={"skill_ids": [made.json()["id"]]})
    assert got.status_code == 422

    task = run_task(client, fake, other)
    assert task["status"] == "done"
    assert "northwind-analyst" not in fake.chats[0]["messages"][1]["content"]  # not in the catalog
    assert "Northwind method." not in fake.chats[1]["messages"][0]["content"]  # nor in a step


def test_an_edit_is_a_new_version_and_an_old_one_can_come_back(make_client):
    client = make_client(FakeOllama())
    sid = skill_id(client, "reviewer-analyst")
    first = next(s for s in client.get("/api/skills").json() if s["id"] == sid)

    assert client.put(f"/api/skills/{sid}", json={"enabled": False}).json() == {"version": 1}
    got = client.put(f"/api/skills/{sid}", json={"body": "Check coverage.", "note": "shorter"})
    assert got.json() == {"version": 2}
    now = next(s for s in client.get("/api/skills").json() if s["id"] == sid)
    assert (now["body"], now["version"], now["versions"], now["enabled"]) == (
        "Check coverage.",
        2,
        2,
        False,
    )
    versions = client.get(f"/api/skills/{sid}/versions").json()
    assert [(v["version"], v["note"]) for v in versions] == [(2, "shorter"), (1, "")]

    assert client.put(f"/api/skills/{sid}/version", json={"version": 1}).is_success
    back = next(s for s in client.get("/api/skills").json() if s["id"] == sid)
    assert back["body"] == first["body"] and back["version"] == 1
    assert client.put(f"/api/skills/{sid}/version", json={"version": 9}).status_code == 404


def test_the_tree_is_checked(make_client):
    client = make_client(FakeOllama())
    a_field(client)
    analyst, acme = skill_id(client, "analyst"), skill_id(client, "acme-analyst")
    new = {"axis": "domain", "summary": "s", "body": "b"}
    # Five levels are too deep: a step gets at most four.
    deeper = client.post("/api/skills", json={**new, "name": "deeper", "parent_id": acme})
    assert deeper.is_success
    deep = client.post(
        "/api/skills", json={**new, "name": "deepest", "parent_id": deeper.json()["id"]}
    )
    assert deep.status_code == 422 and deep.json()["detail"] == "tree_too_deep"
    assert client.delete(f"/api/skills/{deeper.json()['id']}").is_success
    loop = client.put(f"/api/skills/{analyst}", json={"parent_id": acme})
    assert loop.json()["detail"] == "parent_makes_a_loop"
    role = {"name": "r", "axis": "role", "role": "check", "parent_id": analyst}
    assert client.post("/api/skills", json={**new, **role}).status_code == 422
    assert client.post("/api/skills", json={**new, "name": "x", "axis": "role"}).status_code == 422
    assert client.post("/api/skills", json={**new, "name": "analyst"}).status_code == 409
    assert client.delete(f"/api/skills/{analyst}").status_code == 409  # it has children
    assert client.delete(f"/api/skills/{acme}").is_success
    assert client.delete(f"/api/skills/{acme}").status_code == 404


def test_a_tool_skill_comes_with_a_source_of_its_kind_and_its_reference_opens(make_client):
    fake = FakeOllama(
        replies=[
            plan({"title": "Count", "instructions": "x", "after": []}),
            read_skill("clickhouse-sql"),
            read_skill("nope"),
            say("Result: ok."),
            say("Result: ok."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    source = {
        "name": "cdr",
        "kind": "clickhouse",
        "url": "http://127.0.0.1:8123",
        "username": "ro",
    }
    assert client.post("/api/sources", json=source).is_success
    task = run_task(client, fake)
    assert task["status"] == "done"
    check = fake.chats[1]["messages"]
    assert "## clickhouse-sql" in check[0]["content"]
    assert "open it with read_skill when needed: clickhouse-sql" in check[0]["content"]
    opened = json.loads(fake.chats[2]["messages"][-1]["content"])
    assert opened["name"] == "clickhouse-sql" and "argMax" in opened["reference"]
    assert "no skill" in fake.chats[3]["messages"][-1]["content"]


def test_a_step_that_needs_two_fields_gets_both_branches(make_client):
    # "What do failed calls cost us by carrier": calls and money in one step.
    fake = FakeOllama(
        replies=[
            plan(
                {
                    "title": "Cost of failed calls",
                    "instructions": "per carrier",
                    "after": [],
                    "skills": ["acme-analyst", "finance-analyst", "telephony-analyst"],
                }
            ),
            say("Result: ok."),
            say("Result: ok."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    a_field(client)
    analyst = skill_id(client, "analyst")
    made = client.post(
        "/api/skills",
        json={
            "name": "finance-analyst",
            "axis": "domain",
            "parent_id": analyst,
            "summary": "Money",
            "body": "Margin per minute.",
        },
    )
    assert made.is_success
    task = run_task(client, fake)
    assert task["status"] == "done"
    check = fake.chats[1]["messages"][0]["content"]
    # Both branches, at most two: the shared "analyst" once, the third name dropped.
    assert check.count("## analyst\n") == 1
    assert "## acme-analyst" in check and "Margin per minute." in check
    assert [(s["name"], s.get("leaf", False)) for s in task["steps"][1]["skills"][:4]] == [
        ("analyst", False),
        ("telephony-analyst", False),
        ("acme-analyst", True),
        ("finance-analyst", True),
    ]
    assert "Margin per minute." in fake.chats[2]["messages"][0]["content"]  # the reviewer too

    # A project's own skills: up to two, each a domain skill, none twice.
    project_id = project(client)
    acme = skill_id(client, "acme-analyst")
    both = [acme, made.json()["id"]]
    assert client.put(f"/api/projects/{project_id}/skills", json={"skill_ids": both}).is_success
    assert client.get(f"/api/projects/{project_id}").json()["skill_ids"] == both
    pinned = {s["name"]: s["pinned_by"] for s in client.get("/api/skills").json()}
    assert pinned["finance-analyst"] == ["acme"]
    twice = client.put(f"/api/projects/{project_id}/skills", json={"skill_ids": [acme, acme]})
    assert twice.status_code == 422
    three = client.put(f"/api/projects/{project_id}/skills", json={"skill_ids": [*both, analyst]})
    assert three.status_code == 422


def test_standard_skills_are_added_by_name_and_never_overwrite(make_client):
    client = make_client(FakeOllama())
    shipped = {s["name"]: s for s in skills.standard()}
    assert "game-player" not in shipped and len(shipped) == 23
    assert all(len(s["body"]) <= skills.BODY_LIMIT for s in shipped.values())
    # Universal: nothing about one company, one field or one machine.
    text = " ".join(s["body"] + s["summary"] for s in shipped.values()).lower()
    for word in ("acme", "telephony", "cdr", "carrier", "acme", "globex"):
        assert word not in text, word

    sid = skill_id(client, "reviewer-analyst")
    client.put(f"/api/skills/{sid}", json={"body": "My own review rules."})
    listed = {s["name"]: s["present"] for s in client.get("/api/skills/standard").json()}
    assert listed["reviewer-analyst"] and not listed["researcher"]

    got = client.post("/api/skills/standard").json()
    assert "reviewer-analyst" in got["kept"] and "analyst" in got["kept"]
    assert {"researcher", "conversation-review", "reader-general", "postgres-sql"} <= set(
        got["added"]
    )
    now = {s["name"]: s for s in client.get("/api/skills").json()}
    assert now["reviewer-analyst"]["body"] == "My own review rules."  # the owner's edit stays
    assert now["conversation-review"]["parent_id"] == now["researcher"]["id"]
    assert (
        now["reader-general"]["task_kind"] == "general" and now["reader-general"]["role"] == "check"
    )
    assert now["postgres-sql"]["source_kind"] == "postgres"
    assert client.post("/api/skills/standard").json()["added"] == []

    # 1.2.12+: Development steps (kind check) get developer and debugger, other kinds do not.
    assert now["developer"]["task_kind"] == now["debugger"]["task_kind"] == "development"

    async def step_skills(task_kind):
        async with client.app.state.tasks.db.connection() as conn:
            got = await skills.for_step(conn, "check", None, task_kind=task_kind)
        return {s["name"] for s in got}

    assert {"developer", "debugger"} <= asyncio.run(step_skills("development"))
    assert not {"developer", "debugger"} & asyncio.run(step_skills("analysis"))

    # A task kind is only for role skills.
    bad = client.put(f"/api/skills/{now['researcher']['id']}", json={"task_kind": "general"})
    assert bad.status_code == 422


def test_a_task_gets_the_step_skills_of_its_own_kind(make_client):
    goal = "Here is the chat: Anna said we ship the release on Friday. What did Anna decide?"
    fake = FakeOllama(
        replies=[
            say('Result: Anna decided "we ship the release on Friday" (goal).'),
            say("Anna decided to ship on Friday."),
        ]
    )
    client = make_client(fake)
    client.post("/api/skills/standard")
    task = wait_task(
        client, client.post("/api/tasks", json={"goal": goal, "kind": "general"}).json()["task_id"]
    )
    assert task["status"] == "done"
    step, report = (c["messages"][0]["content"] for c in fake.chats)
    assert "## reader-general" in step and "## checker-analyst" not in step
    assert "## report-writer-general" in report and "## report-writer-analyst" not in report


def test_dropped_skill_files_are_added_and_new_until_opened(make_client, monkeypatch):
    from prophet import app as core

    monkeypatch.setattr(core, "SKILLS_POLL", 0.05)
    client = make_client(FakeOllama())
    assert client.get("/api/unread").json()["skills"] == []
    analyst = skill_id(client, "analyst")
    files = [
        # Prophet's own format, a child of a skill that is here already.
        {
            "path": "pack/finance-analyst.md",
            "text": "---\nname: finance-analyst\naxis: domain\nparent: analyst\n"
            "summary: Money questions.\n---\n- Count in cents.\n",
        },
        # A child of a skill that comes in the same drop, in a file read before its parent.
        {
            "path": "pack/a-tax.md",
            "text": "---\nname: tax-analyst\nparent: finance-analyst\nsummary: Taxes.\n---\nRules.",
        },
        # An Agent Skill: SKILL.md named after its folder, its other text files are reference.
        {
            "path": "pack/PDF Reader/SKILL.md",
            "text": "---\r\ndescription: >\r\n  Read PDF files\r\n  page by page.\r\n"
            "license: MIT\r\nmetadata:\r\n  owner: someone\r\n---\r\n# PDF\r\nRead each page.",
        },
        {"path": "pack/PDF Reader/docs/forms.md", "text": "How forms work."},
        # Not skills: no header; a header without a summary; a name that is taken.
        {"path": "pack/README.md", "text": "My skills."},
        {"path": "pack/notes.md", "text": "---\ntitle: Notes\n---\nText."},
        {"path": "pack/analyst.md", "text": "---\nsummary: Mine.\n---\nMy own analyst."},
        {"path": "pack/big.md", "text": "---\nsummary: Big.\n---\n" + "x" * 4001},
    ]
    with client.stream("GET", "/api/skills/events") as events:
        got = client.post("/api/skills/import", json={"files": files}).json()
        lines = events.iter_lines()
        assert next(line for line in lines if line.startswith("event:")) == "event: change"

    assert sorted(a["name"] for a in got["added"]) == [
        "finance-analyst",
        "pdf-reader",
        "tax-analyst",
    ]
    skipped = {s["path"]: s["reason"] for s in got["skipped"]}
    assert skipped == {
        "pack/README.md": "not_a_skill_file",
        "pack/notes.md": "no_summary",
        "pack/analyst.md": "skill_exists",
        "pack/big.md": "method_too_long",
    }
    now = {s["name"]: s for s in client.get("/api/skills").json()}
    assert now["finance-analyst"]["parent_id"] == analyst
    assert now["tax-analyst"]["parent_id"] == now["finance-analyst"]["id"]
    assert now["analyst"]["body"] != "My own analyst."  # never overwritten
    pdf = now["pdf-reader"]
    assert pdf["summary"] == "Read PDF files page by page."
    assert pdf["body"] == "# PDF\nRead each page."
    assert pdf["reference"] == "## docs/forms.md\n\nHow forms work."

    # New until the owner opens it; or all at once.
    new = client.get("/api/unread").json()["skills"]
    assert new == sorted(a["id"] for a in got["added"])
    assert client.post(f"/api/skills/{pdf['id']}/seen").is_success
    assert pdf["id"] not in client.get("/api/unread").json()["skills"]
    assert client.post("/api/skills/seen").is_success
    assert client.get("/api/unread").json()["skills"] == []
    assert client.post("/api/skills/99999/seen").status_code == 404

    # A skill with a bad kind is listed and the rest still go in.
    bad = [
        {"path": "r.md", "text": "---\nname: r\naxis: role\nsummary: R.\n---\nRules."},
        {"path": "ok.md", "text": "---\nname: ok-skill\nsummary: Fine.\n---\nRules."},
    ]
    got = client.post("/api/skills/import", json={"files": bad}).json()
    assert [a["name"] for a in got["added"]] == ["ok-skill"]
    assert got["skipped"] == [
        {"path": "r.md", "name": "r", "reason": "a_role_skill_names_its_role"}
    ]
