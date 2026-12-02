"""Prophet asks the owner mid-run, and suggests facts for the owner's notes."""

import json

from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_channels import telegram_client, wait_until  # noqa: F401 (fixture)
from test_tasks import wait_task

from prophet.limits import LIMITS

MAX_QUESTIONS = LIMITS["questions_per_run"].default

ASKS = ("waiting", "done", "failed", "cancelled", "paused")


def test_a_run_asks_the_owner_waits_and_goes_on_with_the_answer(make_client):
    fake = FakeOllama(
        replies=[
            call("ask_owner", question="Is 567 our limit or a carrier refusal?"),
            say("Since 567 is our limit, the carrier is not cutting calls."),
        ]
    )
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "why do calls not go through"}).json()[
        "run_id"
    ]
    run = wait_status(client, run_id, ASKS)
    assert run["status"] == "waiting"
    open_ = client.get("/api/questions").json()
    assert len(open_) == 1 and open_[0]["question"].startswith("Is 567")
    # The question is in the owner's chat.
    chat = client.get("/api/messages").json()
    assert chat[-1]["content"].startswith(f"Question #{open_[0]['id']} (run #{run_id}): Is 567")

    answered = client.post(
        f"/api/questions/{open_[0]['id']}/answer", json={"text": "our limit"}
    ).json()
    assert answered == {"ok": True}
    run = wait_status(client, run_id)
    assert run["status"] == "done"
    # The model got the answer as the tool's result.
    result = json.loads(fake.chats[1]["messages"][-1]["content"])
    assert result["answer"] == "our limit"
    # The question and the answer are both in the trace.
    asks = [s for s in run["spans"] if s["name"] == "ask_owner"]
    assert asks[0]["output"]["status"] == "waiting for the owner"
    assert asks[1]["output"]["answer"] == "our limit"
    contents = [m["content"] for m in client.get("/api/messages").json()]
    assert f"Answer to question #{open_[0]['id']}: our limit" in contents
    assert contents[-1].startswith("Since 567")
    # A closed question cannot be answered twice.
    again = client.post(f"/api/questions/{open_[0]['id']}/answer", json={"text": "no"})
    assert again.status_code == 409


def test_a_message_answers_the_only_open_question(make_client):
    fake = FakeOllama(
        replies=[call("ask_owner", question="Which cluster?"), say("Looking at acme.")]
    )
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "check the cluster"}).json()["run_id"]
    wait_status(client, run_id, ASKS)
    reply = client.post("/api/messages", json={"text": "acme"}).json()
    assert reply["control"].startswith("Answer to question #1 received")
    assert wait_status(client, run_id)["status"] == "done"
    assert json.loads(fake.chats[1]["messages"][-1]["content"])["answer"] == "acme"


def test_a_question_offers_options_and_a_number_picks_one(make_client):
    fake = FakeOllama(
        replies=[
            call("ask_owner", question="Which file?", options=["final.xlsx", " v2.csv ", "both"]),
            say("Using v2.csv."),
        ]
    )
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "make the report"}).json()["run_id"]
    wait_status(client, run_id, ASKS)
    question = client.get("/api/questions").json()[0]
    assert question["options"] == ["final.xlsx", "v2.csv", "both"]
    # The chat (and so Telegram) shows the options numbered under the question.
    chat = client.get("/api/messages").json()
    assert chat[-1]["content"].endswith("Which file?\n1. final.xlsx\n2. v2.csv\n3. both")
    client.post(f"/api/questions/{question['id']}/answer", json={"text": "2"})
    assert wait_status(client, run_id)["status"] == "done"
    assert json.loads(fake.chats[1]["messages"][-1]["content"])["answer"] == "v2.csv"


def test_bad_options_go_back_to_the_model(make_client):
    fake = FakeOllama(
        replies=[
            call("ask_owner", question="Which?", options=["only one"]),
            call("ask_owner", question="Which?", options=[str(i) for i in range(7)]),
            say("I will assume the first."),
        ]
    )
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    assert wait_status(client, run_id)["status"] == "done"
    errors = [json.loads(fake.chats[i]["messages"][-1]["content"])["error"] for i in (1, 2)]
    assert errors == [
        "give at least two options, or none",
        "more than 6 options: keep the main ones",
    ]
    assert client.get("/api/questions?status=all").json() == []


def test_the_chat_message_says_which_question_it_answers(make_client):
    fake = FakeOllama(
        replies=[
            call("ask_owner", question="Which cluster?"),
            say("Noted, still waiting."),
            say("Looking at acme."),
        ]
    )
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "check the cluster"}).json()["run_id"]
    wait_status(client, run_id, ASKS)
    question_id = client.get("/api/questions").json()[0]["id"]
    # 0: the owner pressed Esc, so this message is not the answer.
    other = client.post("/api/messages", json={"text": "hello", "question_id": 0}).json()
    assert "run_id" in other
    assert client.get("/api/questions").json()[0]["id"] == question_id
    wait_status(client, other["run_id"])
    reply = client.post("/api/messages", json={"text": "acme", "question_id": question_id})
    assert reply.json()["control"].startswith(f"Answer to question #{question_id} received")
    assert wait_status(client, run_id)["status"] == "done"
    closed = client.post("/api/messages", json={"text": "again", "question_id": question_id})
    assert closed.status_code == 409


def test_cancelling_a_waiting_run_closes_its_question(make_client):
    client = make_client(FakeOllama(replies=[call("ask_owner", question="What is CID?")]))
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    wait_status(client, run_id, ASKS)
    assert (
        client.post("/api/messages", json={"text": "cancel"})
        .json()["control"]
        .endswith("cancelled.")
    )
    assert client.get("/api/questions").json() == []
    assert client.get("/api/questions?status=all").json()[0]["status"] == "cancelled"


def test_a_run_cannot_keep_asking(make_client):
    from prophet.questions import ASK_OWNER

    replies = []
    for i in range(MAX_QUESTIONS + 1):
        replies.append(call(ASK_OWNER, question=f"question {i}?"))
    fake = FakeOllama(replies=[*replies, say("Decided myself.")])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    for i in range(MAX_QUESTIONS):
        wait_status(client, run_id, ASKS)
        question = client.get("/api/questions").json()[0]
        client.post(f"/api/questions/{question['id']}/answer", json={"text": f"answer {i}"})
    run = wait_status(client, run_id)
    assert run["status"] == "done"
    errors = [s["error"] for s in run["spans"] if s["name"] == ASK_OWNER and s["error"]]
    assert len(errors) == 1 and "decide yourself" in errors[0]


def test_a_task_step_waits_for_the_owner(make_client):
    plan = json.dumps({"checks": [{"title": "Limits", "instructions": "567"}]})
    fake = FakeOllama(
        replies=[
            say(plan),
            call("ask_owner", question="Does 567 go to a carrier?"),
            say("Result: 567 is our limit (query #1)."),
            say("Result: no errors. Questions for the owner: none."),
            say("Report."),
        ]
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    wait_until(lambda: client.get("/api/questions").json() != [])
    question = client.get("/api/questions").json()[0]
    assert question["task_id"] == task_id and question["task_step"] == "Limits"
    # The question is saved a moment before the run is marked as waiting.
    wait_until(
        lambda: client.get(f"/api/tasks/{task_id}").json()["steps"][1]["run_status"] == "waiting"
    )
    assert client.get(f"/api/tasks/{task_id}").json()["status"] == "running"
    client.post(f"/api/questions/{question['id']}/answer", json={"text": "no, before sending"})
    task = wait_task(client, task_id)
    assert task["status"] == "done"
    assert task["steps"][1]["result"].startswith("Result: 567 is our limit")
    # The reviewer and the report do not ask: they have no ask_owner.
    names = [{t["function"]["name"] for t in c.get("tools") or []} for c in fake.chats]
    assert "ask_owner" in names[1] and "ask_owner" not in names[3] and names[4] == set()


def test_a_note_proposal_changes_the_notes_only_when_accepted(make_client):
    fake = FakeOllama(
        replies=[
            call("propose_note", text="567 and 555 fire before sending to a carrier."),
            say("Proposed a note."),
            call("propose_note", text="This is not needed."),
            say("One more."),
        ]
    )
    client = make_client(fake)
    client.put("/api/settings/notes", json={"notes": "CID is the ani column."})
    wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    wait_status(client, client.post("/api/messages", json={"text": "y"}).json()["run_id"])
    assert client.get("/api/settings").json()["notes"] == "CID is the ani column."  # not yet

    first, second = sorted(client.get("/api/note-proposals").json(), key=lambda p: p["id"])
    assert client.post(f"/api/note-proposals/{first['id']}/accept").json()["status"] == "accepted"
    assert client.post(f"/api/note-proposals/{second['id']}/reject").json()["status"] == "rejected"
    assert client.get("/api/settings").json()["notes"] == (
        "CID is the ani column.\n567 and 555 fire before sending to a carrier."
    )
    assert client.get("/api/note-proposals").json() == []
    assert client.post(f"/api/note-proposals/{first['id']}/accept").status_code == 409


def test_a_proposal_cannot_overflow_the_notes(make_client):
    fake = FakeOllama(replies=[call("propose_note", text="one more fact"), say("ok")])
    client = make_client(fake)
    client.put("/api/settings/notes", json={"notes": "x" * 3999})
    wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    proposal = client.get("/api/note-proposals").json()[0]
    response = client.post(f"/api/note-proposals/{proposal['id']}/accept")
    assert response.status_code == 409 and "4000" in response.json()["detail"]
    assert client.get("/api/note-proposals").json()[0]["status"] == "proposed"


def test_telegram_gets_the_question_and_a_reply_answers_it(telegram_client):  # noqa: F811
    fake = FakeOllama(
        replies=[call("ask_owner", question="Which cluster to check?"), say("Looking at acme.")]
    )
    client, tg = telegram_client(fake)
    tg.message("check the cluster")
    wait_until(lambda: any(t.startswith("Question #1") for t in tg.texts()))
    question = next(t for t in tg.texts() if t.startswith("Question #1"))
    assert "Reply to this message" in question
    tg.message("acme", reply_to=question)
    wait_until(lambda: "Looking at acme." in tg.texts())
    assert "Answer to question #1 received, continuing." in tg.texts()
