"""Projects: their own chat, memory and tasks; Prophet starts tasks in them."""

import json

import psycopg
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_tasks import wait_task

PLAN = json.dumps({"checks": [{"title": "Limits", "instructions": "567 by day"}]})


def project(client, name="acme", description="CID degradation", notes="CID is the ani column."):
    project_id = client.post(
        "/api/projects", json={"name": name, "description": description}
    ).json()["project_id"]
    assert client.put(f"/api/projects/{project_id}", json={"notes": notes}).json() == {"ok": True}
    return project_id


def test_projects_are_created_named_once_and_edited(make_client):
    client = make_client(FakeOllama())
    project_id = project(client)
    assert client.post("/api/projects", json={"name": "ACME "}).status_code == 409
    assert client.put(f"/api/projects/{project_id}", json={"description": "CID"}).is_success
    got = client.get(f"/api/projects/{project_id}").json()
    assert (got["name"], got["description"], got["notes"]) == (
        "acme",
        "CID",
        "CID is the ani column.",
    )
    listed = client.get("/api/projects").json()
    assert listed[0]["name"] == "acme" and listed[0]["tasks"] == 0
    assert client.get("/api/projects/999").status_code == 404
    assert client.put("/api/projects/999", json={"notes": "x"}).status_code == 404


def test_a_project_has_its_own_chat_and_memory(make_client):
    fake = FakeOllama(replies=[say("In acme CID is ani."), say("A general answer.")])
    client = make_client(fake)
    project_id = project(client)
    client.put("/api/settings/notes", json={"notes": "Answer briefly."})

    run_id = client.post(
        "/api/messages", json={"text": "What is CID?", "project_id": project_id}
    ).json()["run_id"]
    wait_status(client, run_id)
    system = fake.chats[0]["messages"][0]["content"]
    assert "Answer briefly." in system  # the general notes
    assert 'project "acme"' in system and "CID is the ani column." in system  # the project's memory

    wait_status(client, client.post("/api/messages", json={"text": "Hi"}).json()["run_id"])
    main_system = fake.chats[1]["messages"][0]["content"]
    assert "CID is the ani column." not in main_system  # the main chat only lists projects
    assert "- acme — CID degradation" in main_system

    in_project = client.get("/api/messages", params={"project_id": project_id}).json()
    assert [m["content"] for m in in_project] == ["What is CID?", "In acme CID is ani."]
    assert [m["content"] for m in client.get("/api/messages").json()] == ["Hi", "A general answer."]
    # The main chat's history does not include the project's chat.
    assert [m["content"] for m in fake.chats[1]["messages"][1:]] == ["Hi"]
    assert client.post("/api/messages", json={"text": "x", "project_id": 999}).status_code == 404


def test_the_main_chat_starts_a_task_in_a_project(make_client):
    fake = FakeOllama(
        replies=[
            call("start_task", goal="Find the early signs of CID degradation", project="ACME"),
            say("Started a task in the project acme."),
            say("Result: 567 grows (query #1)."),
            say("Result: no errors."),
            say("Report: 567 grows."),
        ],
        plans=[say(PLAN)],  # the planner may call while the chat is still answering
    )
    client = make_client(fake)
    project_id = project(client)
    run_id = client.post("/api/messages", json={"text": "acme: find signs"}).json()["run_id"]
    wait_status(client, run_id)
    task = client.get("/api/tasks").json()[0]
    assert task["project_id"] == project_id and task["project"] == "acme"
    task = wait_task(client, task["id"])
    assert task["status"] == "done"
    # Every run of the task has the project's memory.
    for chat in fake.chats[2:]:
        assert "CID is the ani column." in chat["messages"][0]["content"]
    # The report is in the project's chat; the main chat gets a pointer.
    in_project = client.get("/api/messages", params={"project_id": project_id}).json()
    assert in_project[0]["task"]["id"] == task["id"]  # the task's card is in its project
    assert in_project[-1]["content"].startswith(f"Report on task #{task['id']}:")
    main = client.get("/api/messages").json()
    assert not any(m["task"] for m in main)
    pointer = f'Task #{task["id"]} in the project "acme" is done: '
    assert main[-1]["content"] == pointer + "the report is in the project's chat."
    assert client.get("/api/tasks", params={"project_id": project_id}).json()[0]["id"] == task["id"]


def test_a_project_chat_starts_tasks_in_its_project_and_unknown_names_are_refused(make_client):
    fake = FakeOllama(
        replies=[
            call("start_task", goal="Compare carriers by 503", project="no such"),
            call("start_task", goal="Compare carriers by 503"),
            say("Started."),
        ],
        plans=["hang"],  # the task's planner may call before the chat's last step
    )
    client = make_client(fake)
    # Two slots: a planner that takes the only one first would leave the chat's
    # last call waiting behind the hanging planner (CI 05.11 and 08.11).
    [node] = client.get("/api/llm-nodes").json()
    assert client.put(
        f"/api/llm-nodes/{node['id']}", json={"num_ctx": node["num_ctx"], "max_parallel": 2}
    ).is_success
    project_id = project(client)
    run_id = client.post(
        "/api/messages", json={"text": "compare carriers", "project_id": project_id}
    ).json()["run_id"]
    run = wait_status(client, run_id)
    errors = [s["error"] for s in run["spans"] if s["name"] == "start_task" and s["error"]]
    assert errors == ['no project "no such"; there are: acme']
    assert client.get("/api/tasks").json()[0]["project_id"] == project_id


def test_a_question_in_a_project_is_answered_in_its_chat(make_client):
    fake = FakeOllama(
        replies=[
            call("ask_owner", question="Does 567 go to a carrier?"),
            say("An answer in the main chat."),
            say("Understood: it does not."),
        ]
    )
    client = make_client(fake)
    project_id = project(client)
    run_id = client.post(
        "/api/messages", json={"text": "what is 567", "project_id": project_id}
    ).json()["run_id"]
    wait_status(client, run_id, ("waiting",))
    question = client.get("/api/questions").json()[0]
    assert question["project"] == "acme"
    in_project = client.get("/api/messages", params={"project_id": project_id}).json()
    assert in_project[-1]["content"].startswith('Question #1 (project "acme", run #')

    # A message in the main chat is not an answer to the project's question.
    other = client.post("/api/messages", json={"text": "hi"}).json()
    assert "run_id" in other
    wait_status(client, other["run_id"])
    reply = client.post("/api/messages", json={"text": "no", "project_id": project_id}).json()
    assert reply["control"].startswith("Answer to question #1 received")
    assert wait_status(client, run_id)["status"] == "done"
    in_project = client.get("/api/messages", params={"project_id": project_id}).json()
    assert [m["content"] for m in in_project[-2:]] == [
        "Answer to question #1: no",
        "Understood: it does not.",
    ]


def test_a_proposal_from_a_project_goes_into_its_memory(make_client):
    fake = FakeOllama(
        replies=[
            call("propose_note", text="567 fires before sending."),
            say("Proposed."),
            call("project_notes", project="acme"),
            say("Looked."),
        ]
    )
    client = make_client(fake)
    project_id = project(client)
    client.put("/api/settings/notes", json={"notes": "General."})
    wait_status(
        client,
        client.post("/api/messages", json={"text": "x", "project_id": project_id}).json()["run_id"],
    )
    proposal = client.get("/api/note-proposals").json()[0]
    assert proposal["project"] == "acme"
    client.post(f"/api/note-proposals/{proposal['id']}/accept")
    assert client.get(f"/api/projects/{project_id}").json()["notes"] == (
        "CID is the ani column.\n567 fires before sending."
    )
    assert client.get("/api/settings").json()["notes"] == "General."
    # The main chat opens a project's memory by name.
    run = wait_status(client, client.post("/api/messages", json={"text": "y"}).json()["run_id"])
    output = [s for s in run["spans"] if s["name"] == "project_notes"][0]["output"]
    assert output["notes"].endswith("567 fires before sending.")


def test_a_task_shows_in_its_project_chat_from_the_start(make_client):
    fake = FakeOllama(replies=[say(PLAN), say("It was cancelled.")], plans=["gate"])
    client = make_client(fake)
    project_id = project(client)
    goal = "Find what predicts a bad CID day"
    task_id = client.post("/api/tasks", json={"goal": goal, "project_id": project_id}).json()[
        "task_id"
    ]
    (card,) = client.get("/api/messages", params={"project_id": project_id}).json()
    assert card["channel"] == "task" and card["content"] == f"Task #{task_id} started: {goal}"
    live = card["task"]
    assert (live["id"], live["status"], live["goal"], live["steps"]) == (
        task_id,
        "running",
        goal,
        0,
    )
    # The card follows the task: a cancel shows on it, no new message is needed.
    assert client.post(f"/api/tasks/{task_id}/cancel").is_success
    msgs = client.get("/api/messages", params={"project_id": project_id}).json()
    assert len(msgs) == 1 and msgs[0]["task"]["status"] == "cancelled"
    assert client.get("/api/messages").json() == []
    fake.gate.set()  # the planner's call ends and frees the model
    # Prophet in the project's chat knows the task was started there.
    run_id = client.post(
        "/api/messages", json={"text": "How is it going?", "project_id": project_id}
    ).json()["run_id"]
    wait_status(client, run_id)
    history = [m["content"] for m in fake.chats[-1]["messages"][1:]]
    assert history == [f"Task #{task_id} started: {goal}", "How is it going?"]


def test_the_chat_knows_its_tasks_as_they_are_now(make_client):
    fake = FakeOllama(replies=[say("Task #1 is running.")], plans=["gate"])
    client = make_client(fake)
    project_id = project(client)
    task_id = client.post(
        "/api/tasks", json={"goal": "Count legs by day", "project_id": project_id}
    ).json()["task_id"]
    assert client.post(f"/api/tasks/{task_id}/cancel").is_success
    fake.gate.set()
    fake.replies.insert(0, say(PLAN))  # the planner's call, released by the gate
    run_id = client.post(
        "/api/messages", json={"text": "How is the task?", "project_id": project_id}
    ).json()["run_id"]
    wait_status(client, run_id)
    # The planner's call may come after the chat's: take the chat's own call.
    [chat] = [c for c in fake.chats if "How is the task?" in json.dumps(c["messages"])]
    system = chat["messages"][0]["content"]
    assert "The tasks of this chat right now" in system
    # The cancel may land before or after the plan's steps are saved: 0 of 0 or 0 of 1.
    assert f"- #{task_id} cancelled, steps done 0 of " in system and "Count legs by day" in system


def test_the_owner_orders_projects_and_new_ones_go_last(make_client):
    client = make_client(FakeOllama())
    a, b, c = (project(client, name) for name in ("a", "b", "c"))
    names = lambda: [p["name"] for p in client.get("/api/projects").json()]  # noqa: E731
    assert names() == ["a", "b", "c"]
    assert client.put("/api/projects/order", json={"project_ids": [c, a, b]}).json() == {"ok": True}
    client.put(f"/api/projects/{a}", json={"notes": "changed"})  # a change keeps the order
    assert names() == ["c", "a", "b"]
    # Projects left out (made on another device meanwhile) stay after the listed ones.
    project(client, "d")
    assert client.put("/api/projects/order", json={"project_ids": [b, a]}).is_success
    assert names() == ["b", "a", "c", "d"]
    assert client.put("/api/projects/order", json={"project_ids": [a, a]}).status_code == 422


def test_the_owner_deletes_a_project_and_its_history_stays(make_client):
    fake = FakeOllama(replies=[say("In acme CID is ani.")])
    client = make_client(fake)
    project_id = project(client)
    other = project(client, "other")
    run_id = client.post(
        "/api/messages", json={"text": "What is CID?", "project_id": project_id}
    ).json()["run_id"]
    wait_status(client, run_id)
    client.post("/api/facts", json={"text": "CID is ani.", "project_id": project_id})
    agent = client.post("/api/agents", json={"name": "Watcher", "project_id": project_id})
    agent_id = agent.json()["id"]

    # An agent keeps its project: the owner deletes or moves it first.
    refused = client.delete(f"/api/projects/{project_id}")
    assert (refused.status_code, refused.json()["detail"]) == (409, "project_has_agents")
    assert client.put(f"/api/agents/{agent_id}", json={"project_id": other}).is_success

    assert client.delete(f"/api/projects/{project_id}").json() == {"ok": True}
    assert client.get(f"/api/projects/{project_id}").status_code == 404
    assert [p["name"] for p in client.get("/api/projects").json()] == ["other"]
    assert client.delete(f"/api/projects/{project_id}").status_code == 404
    # Its facts are gone, its run and trace stay without a project.
    assert "CID is ani." not in [f["text"] for f in client.get("/api/facts").json()["facts"]]
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "done"
    late = client.post("/api/messages", json={"text": "x", "project_id": project_id})
    assert late.status_code == 404


def test_the_owner_deletes_a_project_and_keeps_its_memory_everywhere(make_client, database_url):
    client = make_client(FakeOllama())
    project_id = project(client, notes="CID is the ani column.")
    assert client.put("/api/settings/notes", json={"notes": "Answer briefly."}).is_success
    fact = client.post("/api/facts", json={"text": "CID is ani.", "project_id": project_id})
    fact_id = fact.json()["id"]
    with psycopg.connect(database_url, autocommit=True) as conn:
        node = conn.execute(
            "INSERT INTO nodes (name, token_hash) VALUES ('mac', 'x') RETURNING id"
        ).fetchone()[0]
        folder = conn.execute(
            "INSERT INTO node_folders (node_id, path, status, memory, memory_project)"
            " VALUES (%s, '/docs', 'granted', true, %s) RETURNING id",
            (node, project_id),
        ).fetchone()[0]
        # "CID" is a thing in Everywhere already; "ani" only in the project.
        everywhere = conn.execute(
            "INSERT INTO memory_entities (project_id, name, aliases)"
            " VALUES (NULL, 'CID', '{caller id}') RETURNING id"
        ).fetchone()[0]
        cid, ani = (
            conn.execute(
                "INSERT INTO memory_entities (project_id, name, aliases)"
                " VALUES (%s, %s, %s) RETURNING id",
                (project_id, name, aliases),
            ).fetchone()[0]
            for name, aliases in (("cid", ["number shown"]), ("ani", []))
        )
        conn.execute(
            "INSERT INTO memory_links (fact_id, subject_id, relation, object_id)"
            " VALUES (%s, %s, 'is', %s)",
            (fact_id, cid, ani),
        )
        conn.execute(
            "INSERT INTO memory_mentions (fact_id, entity_id) VALUES (%s, %s), (%s, %s)",
            (fact_id, cid, fact_id, ani),
        )

    assert client.delete(f"/api/projects/{project_id}?memory=other").status_code == 422
    assert client.delete(f"/api/projects/{project_id}?memory=keep").json() == {"ok": True}
    assert client.get(f"/api/projects/{project_id}").status_code == 404
    facts = {f["text"]: f for f in client.get("/api/facts").json()["facts"]}
    assert facts["CID is ani."]["project_id"] is None
    with psycopg.connect(database_url, autocommit=True) as conn:
        notes = conn.execute("SELECT value FROM settings WHERE key = 'notes'").fetchone()[0]
        assert notes == "Answer briefly.\n\nFrom the project acme:\nCID is the ani column."
        things = conn.execute(
            "SELECT id, project_id, name, aliases FROM memory_entities ORDER BY id"
        ).fetchall()
        assert things == [
            (everywhere, None, "CID", ["caller id", "number shown"]),
            (ani, None, "ani", []),
        ]
        link = conn.execute("SELECT subject_id, object_id FROM memory_links").fetchone()
        assert link == (everywhere, ani)
        mentions = conn.execute("SELECT entity_id FROM memory_mentions ORDER BY 1").fetchall()
        assert mentions == [(everywhere,), (ani,)]
        assert conn.execute(
            "SELECT memory, memory_project FROM node_folders WHERE id = %s", (folder,)
        ).fetchone() == (True, None)


def test_project_notes_that_do_not_fit_the_general_notes_keep_the_project(make_client):
    client = make_client(FakeOllama())
    project_id = project(client, notes="n" * 2000)
    assert client.put("/api/settings/notes", json={"notes": "g" * 2000}).is_success
    refused = client.delete(f"/api/projects/{project_id}?memory=keep")
    assert (refused.status_code, refused.json()["detail"]) == (409, "notes_do_not_fit")
    assert client.get(f"/api/projects/{project_id}").is_success
    assert client.delete(f"/api/projects/{project_id}?memory=delete").json() == {"ok": True}


def test_a_project_with_work_that_can_go_on_is_not_deleted(make_client, database_url):
    # A waiting or paused run and an interrupted task go on later; without
    # their project they would go on in Prophet's main chat.
    client = make_client(FakeOllama(replies=[say("Done.")]))
    project_id = project(client)
    run_id = client.post("/api/messages", json={"text": "Hi", "project_id": project_id}).json()[
        "run_id"
    ]
    wait_status(client, run_id)
    with psycopg.connect(database_url, autocommit=True) as conn:
        for status in ("waiting", "paused"):
            conn.execute("UPDATE runs SET status = %s WHERE id = %s", (status, run_id))
            refused = client.delete(f"/api/projects/{project_id}")
            assert (refused.status_code, refused.json()["detail"]) == (409, "project_is_working")
        conn.execute("UPDATE runs SET status = 'done' WHERE id = %s", (run_id,))
        conn.execute(
            "INSERT INTO tasks (goal, status, conversation_id, project_id)"
            " SELECT 'x', 'interrupted', conversation_id, id FROM projects WHERE id = %s",
            (project_id,),
        )
    refused = client.delete(f"/api/projects/{project_id}")
    assert (refused.status_code, refused.json()["detail"]) == (409, "project_is_working")


def test_the_main_chat_moves_a_task_to_a_project_only_when_the_owner_names_it(
    make_client, monkeypatch
):
    # Task #86: a WhatsApp funnel asked in the main chat landed in Production.
    fake = FakeOllama(
        replies=[
            call("start_task", goal="Build the sales funnel over the chats", project="acme"),
            call("start_task", goal="Build the sales funnel over the chats"),
            say("Task #1 is running."),
        ]
    )
    client = make_client(fake)

    async def no_work(task_id, resuming=False):
        pass

    monkeypatch.setattr(client.app.state.tasks, "_drive", no_work)
    project(client)
    run_id = client.post("/api/messages", json={"text": "build the funnel"}).json()["run_id"]
    run = wait_status(client, run_id)
    errors = [s["error"] for s in run["spans"] if s["name"] == "start_task" and s["error"]]
    assert errors and 'the owner did not name the project "acme"' in errors[0]
    assert client.get("/api/tasks").json()[0]["project_id"] is None
