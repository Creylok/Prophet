"""The owner's time zone, and the "now" every model is told (prophet/clock.py)."""

import asyncio
import json
import re
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_agents import node_with_tools
from test_builder import TOOLS, ask_for_agent, draft
from test_projects import project

from prophet import clock, memory

TBILISI = ZoneInfo("Asia/Tbilisi")


def test_the_now_line_names_the_day_the_time_and_the_zone():
    at = datetime(2026, 11, 13, 22, 10, tzinfo=UTC)  # 02:10 on Saturday in Tbilisi
    line = clock.now_line(TBILISI, at)
    assert "Saturday 14.11.2026 02:10 (Asia/Tbilisi, UTC+04:00)" in line
    assert clock.now_line(ZoneInfo("UTC"), at).startswith("Now: Friday 13.11.2026 22:10 (UTC)")
    assert clock.stamp(at, TBILISI) == "14.11 02:10"


def test_a_zone_must_be_a_real_one():
    assert clock.parse(" Europe/Berlin ").key == "Europe/Berlin"
    for bad in ("", "Mars/Olympus", "../etc", None, 4):
        with pytest.raises(clock.ZoneError):
            clock.parse(bad)


def test_a_day_in_memory_search_is_the_owners_day():
    # 02:10 in Tbilisi is still Friday in UTC: "today" is Saturday for the owner.
    at = datetime(2026, 11, 13, 22, 10, tzinfo=UTC)
    start, end = memory.between("today", "today", now=at, tz=TBILISI)
    assert start == datetime(2026, 11, 14, tzinfo=TBILISI)
    assert end == datetime(2026, 11, 15, tzinfo=TBILISI)


def test_the_owner_sets_the_zone_and_every_model_is_told(make_client):
    fake = FakeOllama(replies=[call("current_time"), say("It is 02:10.")])
    client = make_client(fake)
    assert "time_zone" not in client.get("/api/settings").json()
    assert client.put("/api/settings/time-zone", json={"zone": "Mars/Olympus"}).status_code == 422
    put = client.put("/api/settings/time-zone", json={"zone": "Asia/Tbilisi"})
    assert put.json() == {"zone": "Asia/Tbilisi"}
    assert client.get("/api/settings").json()["time_zone"] == "Asia/Tbilisi"

    wait_status(
        client, client.post("/api/messages", json={"text": "what time is it"}).json()["run_id"]
    )
    system = fake.chats[0]["messages"][0]["content"]
    # The last line of the prompt, so everything before it stays the same between calls.
    last = system.rsplit("\n\n", 1)[1]
    assert re.match(r"Now: \w+day \d\d\.\d\d\.\d{4} \d\d:\d\d \(Asia/Tbilisi, UTC\+04:00\)", last)
    told = json.loads(fake.chats[1]["messages"][-1]["content"])
    assert told["time_zone"] == "Asia/Tbilisi, UTC+04:00"
    assert told["local"].endswith("+04:00") and told["utc"].endswith("+00:00")


def test_a_drafted_schedule_runs_in_the_owners_zone(make_client, database_url):
    no_zone = [{"name": "Mornings", "every": "day", "at": "09:00", "action": "case"}]
    fake = FakeOllama(
        replies=[
            call("draft_agent", request="Every morning at 9 send the pool summary."),
            say(draft(schedules=no_zone)),  # the Agent builder
            say("Drafted."),
        ]
    )
    client = make_client(fake)
    node_with_tools(client, database_url, TOOLS)
    client.app.state.hub.call = lambda node, tool, args: asyncio.sleep(0, {})
    project_id = project(client, name="Pool")
    client.put("/api/settings/time-zone", json={"zone": "Asia/Tbilisi"})
    assert ask_for_agent(client, project_id)["status"] == "done"
    assert "Asia/Tbilisi" in fake.chats[1]["messages"][0]["content"]  # the builder's prompt
    (proposal,) = client.get("/api/agent-proposals").json()
    assert proposal["draft"]["schedules"][0]["tz"] == "Asia/Tbilisi"
