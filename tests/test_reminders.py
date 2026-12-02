"""Reminders at a time of day (Prophet_v2#271)."""

from datetime import datetime, timedelta

from fake_ollama import FakeOllama, call, say
from psycopg import connect
from test_agent import wait_status

from prophet import reminders


def _setup(make_client):
    fake = FakeOllama()
    client = make_client(fake)
    loop = client.app.state.reminders
    client.portal.call(loop.shutdown)  # the test ticks it itself
    told = []

    async def notify(text, **extra):
        told.append((text, extra))

    loop.notify = notify
    return fake, client, loop, told


def _at(database_url, fact_id, moment):
    with connect(database_url) as conn:
        conn.execute("UPDATE memory_facts SET remind_at = %s WHERE id = %s", (moment, fact_id))


def test_a_reminder_from_a_chat_fires_at_its_minute_once(make_client, database_url):
    fake, client, loop, told = _setup(make_client)
    soon = (datetime.now() + timedelta(hours=2)).replace(second=0, microsecond=0)
    fake.replies += [
        call(
            "remember",
            text="Call Anna about the contract.",
            remind_on=soon.date().isoformat(),
            remind_time=soon.strftime("%H:%M"),
        ),
        say("I will remind you."),
    ]
    run = wait_status(
        client, client.post("/api/messages", json={"text": "remind me"}).json()["run_id"]
    )
    assert run["status"] == "done"
    result = run["spans"][1]["output"]
    assert result["reminds"] == f"{soon.date().isoformat()} at {soon:%H:%M} (the owner's time)"
    fact_id = result["fact_id"]
    [fact] = [f for f in client.get("/api/facts").json()["facts"] if f["id"] == fact_id]
    assert fact["remind_time"] == soon.strftime("%H:%M") and fact["due"] is False

    client.portal.call(loop.tick)
    assert told == []  # not yet, though its day may be today
    _at(database_url, fact_id, datetime.now().astimezone() - timedelta(seconds=5))
    assert client.portal.call(loop.tick) == [fact_id]
    assert client.portal.call(loop.tick) == []  # told once
    ((text, extra),) = told
    assert text == f"Reminder from memory (fact #{fact_id}): Call Anna about the contract."
    keys = [b["callback_data"] for b in extra["reply_markup"]["inline_keyboard"][0]]
    assert keys == [f"rm:done:{fact_id}", f"rm:later:{fact_id}"]
    needs = [n for n in client.get("/api/needs-you").json()["items"] if n["kind"] == "reminder"]
    assert [n["id"] for n in needs] == [fact_id]


def test_in_an_hour_moves_it_and_done_ends_it(make_client, database_url):
    _, client, loop, told = _setup(make_client)
    fact_id = client.post(
        "/api/facts", json={"text": "Water the plants.", "project_id": None, "remind_time": "23:59"}
    ).json()["id"]
    _at(database_url, fact_id, datetime.now().astimezone() - timedelta(seconds=5))
    assert client.portal.call(loop.tick) == [fact_id]

    db = client.app.state.runner.db
    said = client.portal.call(reminders.answer, db, f"rm:later:{fact_id}")
    expected = (datetime.now().astimezone() + timedelta(hours=1)).strftime("%H:%M")
    assert said == f"I will remind you again at {expected}."
    [fact] = [f for f in client.get("/api/facts").json()["facts"] if f["id"] == fact_id]
    assert fact["due"] is False and fact["remind_time"] == expected
    assert not [n for n in client.get("/api/needs-you").json()["items"] if n["kind"] == "reminder"]
    _at(database_url, fact_id, datetime.now().astimezone() - timedelta(seconds=5))
    assert client.portal.call(loop.tick) == [fact_id]  # told again after the hour

    assert client.portal.call(reminders.answer, db, f"rm:done:{fact_id}") == "Done."
    assert client.portal.call(reminders.answer, db, f"rm:done:{fact_id}") == (
        "That reminder is already done."
    )
    [fact] = [f for f in client.get("/api/facts").json()["facts"] if f["id"] == fact_id]
    assert fact["remind_on"] is None and fact["remind_time"] is None


def test_a_time_already_past_is_refused(make_client):
    _, client, _, _ = _setup(make_client)
    yesterday = (datetime.now() - timedelta(days=1)).date().isoformat()
    past = {"text": "Too late.", "project_id": None, "remind_on": yesterday, "remind_time": "10:00"}
    answer = client.post("/api/facts", json=past)
    assert answer.status_code == 422 and "passed" in answer.json()["detail"]
    odd = {"text": "Odd.", "project_id": None, "remind_time": "25:00"}
    assert client.post("/api/facts", json=odd).status_code == 422
    # A time with no day is today, or tomorrow once it has passed: never refused.
    early = {"text": "Early.", "project_id": None, "remind_time": "00:00"}
    assert client.post("/api/facts", json=early).is_success
