"""Schedules: an agent starts a case on its own, or checks first without the model."""

import time as clock
from datetime import UTC, datetime, time

import psycopg
import pytest
from fake_ollama import FakeOllama, say
from test_agents import node_with_tools
from test_cases import agent, fake_node_calls
from test_projects import project

import prophet.cases
import prophet.schedules
from prophet.schedules import ScheduleError, check, next_time


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)
    monkeypatch.setattr(prophet.schedules, "TICK", 3600.0)  # the tests tick themselves


def at(text):
    return datetime.fromisoformat(text).astimezone(UTC)


def test_next_time_for_each_kind_of_schedule():
    def nxt(after, **s):
        return next_time({"tz": "UTC", **s}, at(after)).isoformat()

    assert nxt("2026-10-30T10:00:00+00:00", every="minutes", minutes=15) == (
        "2026-10-30T10:15:00+00:00"
    )
    day = {"every": "day", "at": time(9, 0)}
    assert nxt("2026-10-30T08:59:00+00:00", **day) == "2026-10-30T09:00:00+00:00"
    assert nxt("2026-10-30T09:00:00+00:00", **day) == "2026-10-31T09:00:00+00:00"
    week = {"every": "week", "at": time(9, 0), "weekday": 0}  # Mondays; 30.10.2026 is a Friday
    assert nxt("2026-10-30T12:00:00+00:00", **week) == "2026-11-02T09:00:00+00:00"
    assert nxt("2026-11-02T08:00:00+00:00", **week) == "2026-11-02T09:00:00+00:00"
    last = {"every": "month", "at": time(18, 0), "monthday": -1}
    assert nxt("2026-10-30T12:00:00+00:00", **last) == "2026-10-31T18:00:00+00:00"
    assert nxt("2026-10-31T18:00:00+00:00", **last) == "2026-11-30T18:00:00+00:00"
    assert nxt("2027-02-01T00:00:00+00:00", **last) == "2027-02-28T18:00:00+00:00"
    first = {"every": "month", "at": time(9, 0), "monthday": 1}
    assert nxt("2026-12-05T00:00:00+00:00", **first) == "2027-01-01T09:00:00+00:00"
    # Local time of day: 09:00 in Moscow is 06:00 UTC.
    moscow = next_time({"tz": "Europe/Moscow", **day}, at("2026-10-30T07:00:00+00:00"))
    assert moscow.isoformat() == "2026-10-31T06:00:00+00:00"


def test_wrong_schedules_are_refused():
    good = {"name": "Monthly", "every": "month", "at": "09:00", "monthday": 1, "action": "case"}
    assert check(good)["at"] == time(9, 0)
    for change, code in [
        ({"name": " "}, "empty_name"),
        ({"every": "year"}, "bad_every"),
        ({"tz": "Mars/Base"}, "bad_tz"),
        ({"at": "25:00"}, "bad_at"),
        ({"monthday": 29}, "bad_monthday"),
        ({"every": "week"}, "bad_weekday"),
        ({"every": "minutes", "minutes": 1}, "bad_minutes"),
        ({"action": "act"}, "bad_action"),
        ({"action": "check"}, "check_without_tool"),
    ]:
        with pytest.raises(ScheduleError) as err:
            check({**good, **change})
        assert err.value.code == code


def due_now(database_url, schedule_id):
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "UPDATE agent_schedules SET next_at = now() - interval '1 minute' WHERE id = %s",
            (schedule_id,),
        )


def tick(client):
    return client.portal.call(client.app.state.scheduler.tick)


def wait_idle(client, agent_id, timeout=5):
    deadline = clock.monotonic() + timeout
    while clock.monotonic() < deadline:
        cases = client.get(f"/api/agents/{agent_id}").json()["cases"]
        if cases and all(c["status"] != "running" for c in cases):
            return cases
        clock.sleep(0.02)
    raise AssertionError("a case is still running")


def test_a_due_schedule_starts_a_case_and_tells_telegram(make_client, database_url):
    fake = FakeOllama(replies=[say("Result: the month is closed.")])
    client = make_client(fake)
    told = []

    async def notify(text):
        told.append(text)

    client.app.state.cases.notify = notify
    agent_id = agent(client, project(client))
    assert client.put(
        f"/api/agents/{agent_id}/stages", json={"stages": [{"name": "Close"}]}
    ).is_success
    body = {"name": "Month end", "every": "month", "at": "09:00", "monthday": -1}
    body |= {"action": "case", "tz": "Europe/Moscow", "telegram": True}
    schedule_id = client.post(f"/api/agents/{agent_id}/schedules", json=body).json()["id"]
    listed = client.get(f"/api/agents/{agent_id}").json()["schedules"]
    assert listed[0]["at"] == "09:00" and listed[0]["next_at"]

    assert tick(client) == []  # not due yet
    due_now(database_url, schedule_id)
    assert tick(client) == [schedule_id]
    cases = wait_idle(client, agent_id)
    assert cases[0]["started_by"] == "schedule" and cases[0]["status"] == "done"
    assert "Month end" in cases[0]["note"]
    assert len(told) == 1 and "the month is closed" in told[0]
    s = client.get(f"/api/agents/{agent_id}").json()["schedules"][0]
    assert s["last_status"] == f"case #{cases[0]['id']} started"
    assert datetime.fromisoformat(s["next_at"]) > datetime.now(UTC)

    # Run now does the same, and a second one while a case runs is skipped.
    assert client.post(f"/api/schedules/{schedule_id}/run").json()["status"].startswith("case #")
    assert client.post(f"/api/schedules/{schedule_id}/run").json()["status"] == (
        "skipped: case_running"
    )
    wait_idle(client, agent_id)
    assert client.delete(f"/api/schedules/{schedule_id}").is_success
    assert client.delete(f"/api/schedules/{schedule_id}").status_code == 404


def test_a_missed_time_catches_up_once_or_is_skipped(make_client, database_url):
    client = make_client(FakeOllama(replies=[say("Result: ok.")]))
    agent_id = agent(client, project(client))
    assert client.put(
        f"/api/agents/{agent_id}/stages", json={"stages": [{"name": "Look"}]}
    ).is_success
    body = {"every": "day", "at": "09:00", "action": "case"}
    keep = client.post(f"/api/agents/{agent_id}/schedules", json={**body, "name": "Keep"}).json()[
        "id"
    ]
    skip = client.post(
        f"/api/agents/{agent_id}/schedules", json={**body, "name": "Skip", "catch_up": False}
    ).json()["id"]
    due_now(database_url, keep)
    due_now(database_url, skip)

    scheduler = client.app.state.scheduler
    client.portal.call(scheduler.shutdown)
    client.portal.call(scheduler.start)  # as after a restart: its first tick is at once
    cases = wait_idle(client, agent_id)
    assert len(cases) == 1 and "Keep" in cases[0]["note"]
    deadline = clock.monotonic() + 5
    while True:
        by_id = {s["id"]: s for s in client.get(f"/api/agents/{agent_id}").json()["schedules"]}
        if by_id[keep]["last_status"] or clock.monotonic() > deadline:
            break
        clock.sleep(0.02)
    assert by_id[skip]["last_status"] == "skipped: missed while the core was down"
    assert by_id[keep]["last_status"] == f"case #{cases[0]['id']} started"
    assert tick(client) == []  # it fired once


def test_a_check_runs_without_the_model_and_starts_a_case_only_on_news(make_client, database_url):
    fake = FakeOllama(replies=[say("Result: handled.")] * 3)
    client = make_client(fake)
    node_id = node_with_tools(client, database_url)
    calls = fake_node_calls(client, database_url)  # pool_read answers {"clusters": 3}
    agent_id = agent(client, project(client), tools=[(node_id, "pool_read", "on")])
    assert client.put(
        f"/api/agents/{agent_id}/stages", json={"stages": [{"name": "Handle"}]}
    ).is_success

    def add(**change):
        body = {"name": "Watch the pool", "every": "minutes", "minutes": 30, "action": "check"}
        body |= {"check_node_id": node_id, "check_tool": "pool_read"}
        return client.post(f"/api/agents/{agent_id}/schedules", json=body | change)

    assert add(check_tool="mail_send").json() == {"detail": "check_tool_acts"}
    assert add(check_tool="nope").json() == {"detail": "no_such_tool"}
    schedule_id = add(check_arguments={"min": 1}).json()["id"]

    def run():
        return client.post(f"/api/schedules/{schedule_id}/run").json()["status"]

    first = run()
    assert first.startswith("case #")
    assert calls == [("mac", "pool_read", {"min": 1})]
    cases = wait_idle(client, agent_id)
    assert '{"clusters": 3}' in cases[0]["note"]
    assert len(fake.chats) == 1  # the check itself used no model

    assert run() == "checked: no change"
    assert len(client.get(f"/api/agents/{agent_id}").json()["cases"]) == 1

    async def empty(node, tool, arguments, timeout=None):
        return []

    client.app.state.hub.call = empty
    assert run() == "checked: nothing"

    # Every check is in the trace, in a run of its own.
    with psycopg.connect(database_url) as conn:
        spans = conn.execute(
            "SELECT s.name, s.input, r.model, r.status FROM trace_spans s"
            " JOIN runs r ON r.id = s.run_id WHERE s.name = 'mac__pool_read' ORDER BY s.id"
        ).fetchall()
    assert len(spans) == 3
    assert spans[0][1] == {"arguments": {"min": 1}}
    assert {(s[2], s[3]) for s in spans} == {("(no model)", "done")}

    # A tool the owner asks about, or turns off, is no longer checked.
    client.put(
        f"/api/agents/{agent_id}/tools",
        json={"node_id": node_id, "tool": "pool_read", "mode": "ask"},
    )
    assert run() == "skipped: its tool cannot be used now"
    assert add().json() == {"detail": "check_tool_not_on"}
