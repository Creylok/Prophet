"""What the owner has not seen yet: new answers in chats, finished tasks, goal news."""

import psycopg
from fake_ollama import FakeOllama, say
from test_agent import wait_status
from test_projects import project


def test_a_chat_has_unread_answers_until_the_owner_sees_them(make_client):
    client = make_client(FakeOllama(replies=[say("Hello."), say("In the project.")]))
    project_id = project(client)
    assert client.get("/api/unread").json() == {
        "chats": {},
        "tasks": [],
        "goals": [],
        "skills": [],
        "plugins": [],
        "needs": 0,
        "nodes_outdated": [],
    }

    wait_status(client, client.post("/api/messages", json={"text": "hi"}).json()["run_id"])
    run = client.post("/api/messages", json={"text": "hi", "project_id": project_id}).json()
    wait_status(client, run["run_id"])
    assert client.get("/api/unread").json()["chats"] == {"0": 1, str(project_id): 1}

    # Seeing the general chat up to its last message leaves the project's unread.
    last = client.get("/api/messages").json()[-1]["id"]
    assert client.post("/api/chat-seen", json={"message_id": last}).is_success
    assert client.get("/api/unread").json()["chats"] == {str(project_id): 1}
    # Seeing an older message never takes it back.
    assert client.post("/api/chat-seen", json={"message_id": 0}).is_success
    assert client.get("/api/unread").json()["chats"] == {str(project_id): 1}
    assert (
        client.post("/api/chat-seen", json={"project_id": 999, "message_id": 1}).status_code == 404
    )


def test_a_finished_task_and_a_goal_with_news_are_new_until_opened(make_client, database_url):
    client = make_client(FakeOllama())
    project_id = project(client)
    with psycopg.connect(database_url, autocommit=True) as conn:
        chat = conn.execute(
            "SELECT conversation_id FROM projects WHERE id = %s", (project_id,)
        ).fetchone()[0]
        running, done, shown = (
            conn.execute(
                "INSERT INTO tasks (goal, status, conversation_id, finished_at)"
                " VALUES ('g', %s, %s, %s) RETURNING id",
                (status, chat, None if status == "running" else "now()"),
            ).fetchone()[0]
            for status in ("running", "done", "failed")
        )
        # The result of the third task came to the project's chat.
        message = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, channel, task_id)"
            " VALUES (%s, 'assistant', 'Report', 'prophet', %s) RETURNING id",
            (chat, shown),
        ).fetchone()[0]
        goal = conn.execute(
            "INSERT INTO goals (project_id, goal, search_from, search_to, holdout_from,"
            " holdout_to, status, conversation_id)"
            " VALUES (%s, 'why', '2026-10-01', '2026-10-10', '2026-10-11', '2026-10-20',"
            " 'active', %s) RETURNING id",
            (project_id, chat),
        ).fetchone()[0]
    news = client.get("/api/unread").json()
    assert news["tasks"] == [done, shown] and news["goals"] == []

    assert client.post(f"/api/tasks/{done}/seen").is_success
    client.post("/api/chat-seen", json={"project_id": project_id, "message_id": message})
    news = client.get("/api/unread").json()
    assert news["tasks"] == [] and news["chats"] == {}
    assert running not in news["tasks"]

    # A goal is new once something is decided after the owner last opened it.
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("UPDATE goals SET closed_at = now(), status = 'closed' WHERE id = %s", (goal,))
    assert client.get("/api/unread").json()["goals"] == [goal]
    assert client.post(f"/api/goals/{goal}/seen").is_success
    assert client.get("/api/unread").json()["goals"] == []
    assert client.post("/api/goals/999/seen").status_code == 404
    assert client.post("/api/nodes/1/seen").status_code == 404
