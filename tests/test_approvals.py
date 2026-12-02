"""The owner's approval of an agent's calls to tools in "ask" mode."""

import base64
import time

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_agents import node_with_tools
from test_cases import agent, fake_node_calls, wait_case
from test_projects import project

import prophet.approvals
import prophet.cases


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)
    monkeypatch.setattr(prophet.approvals, "POLL", 0.05)


def live_atlas(client, database_url, mode="ask"):
    """A live agent with one stage that must send a mail; mail_send in this mode."""
    node_id = node_with_tools(client, database_url)
    calls = fake_node_calls(client, database_url)
    agent_id = agent(client, project(client), "live", [(node_id, "mail_send", mode)])
    stages = [{"name": "Order", "done_tool": "mac/mail_send"}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success
    return agent_id, calls


def start(client, agent_id):
    return client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]


def waiting(client, count=1, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = client.get("/api/approvals").json()
        if len(found) >= count:
            return found
        time.sleep(0.02)
    raise AssertionError("no approval is waiting")


def test_a_call_waits_for_the_owner_and_runs_once_approved(make_client, database_url):
    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Result: sent.")])
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    assert (approval["agent"], approval["node"], approval["tool"]) == ("Atlas", "mac", "mail_send")
    assert approval["arguments"] == {"to": "vendor"}
    assert calls == []  # nothing sent while it waits

    assert client.post(f"/api/approvals/{approval['id']}", json={"decision": "approve"}).json() == {
        "status": "approved"
    }
    case = wait_case(client, case_id)
    assert case["status"] == "done"
    assert calls == [("mac", "mail_send", {"to": "vendor"})]
    assert client.get("/api/approvals").json() == []
    # Decided once: a second decision is refused.
    again = client.post(f"/api/approvals/{approval['id']}", json={"decision": "deny"})
    assert again.status_code == 409
    bad = client.post(f"/api/approvals/{approval['id']}", json={"decision": "maybe"})
    assert bad.status_code == 422
    with psycopg.connect(database_url) as conn:
        asked = conn.execute(
            "SELECT content FROM messages WHERE channel = 'agent' AND content LIKE '%asks to run%'"
        ).fetchone()[0]
    assert "Atlas asks to run mac/mail_send" in asked


def test_a_denied_or_unanswered_call_is_not_made(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("mac__mail_send", to="vendor"),
            say("Blocked: the owner refused the order."),
            call("mac__mail_send", to="vendor"),
            say("Blocked: no approval came."),
        ]
    )
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "deny"})
    case = wait_case(client, case_id)
    assert case["status"] == "failed" and "refused" in case["error"]
    assert "denied" in fake.chats[1]["messages"][-1]["content"]

    # Nobody answers in time: it fails closed.
    case_id = start(client, agent_id)
    [approval] = waiting(client)
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("UPDATE approvals SET expires_at = now() WHERE id = %s", (approval["id"],))
    case = wait_case(client, case_id)
    assert case["status"] == "failed"
    assert "no approval in time" in fake.chats[3]["messages"][-1]["content"]
    assert calls == []
    late = client.post(f"/api/approvals/{approval['id']}", json={"decision": "approve"})
    assert late.status_code == 409


def test_always_allows_the_tool_for_the_agent_from_then_on(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("mac__mail_send", to="vendor"),
            say("Result: sent."),
            call("mac__mail_send", to="vendor"),
            say("Result: sent again."),
        ]
    )
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "always"})
    assert wait_case(client, case_id)["status"] == "done"
    tools = {t["name"]: t for t in client.get(f"/api/agents/{agent_id}").json()["tools"]}
    assert tools["mail_send"]["mode"] == "on"

    assert wait_case(client, start(client, agent_id))["status"] == "done"  # no approval asked
    assert len(calls) == 2


def test_shadow_mode_asks_nothing_and_a_restart_cancels_waiting_calls(make_client, database_url):
    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Result: would send.")])
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)
    client.put(f"/api/agents/{agent_id}", json={"mode": "shadow"})
    assert wait_case(client, start(client, agent_id))["status"] == "done"
    assert calls == [] and client.get("/api/approvals").json() == []

    with psycopg.connect(database_url, autocommit=True) as conn:
        run_id = conn.execute("SELECT max(id) FROM runs").fetchone()[0]
        node_id = conn.execute("SELECT id FROM nodes").fetchone()[0]
        conn.execute(
            "INSERT INTO approvals (run_id, agent_id, node_id, tool, arguments, status, expires_at)"
            " VALUES (%s, %s, %s, 'mail_send', '{}', 'waiting', now() + interval '1 hour')",
            (run_id, agent_id, node_id),
        )
    assert len(client.get("/api/approvals").json()) == 1
    client.portal.call(client.app.state.approvals.recover)
    assert client.get("/api/approvals").json() == []


def test_live_shows_an_agent_asleep_at_work_and_waiting_for_the_owner(make_client, database_url):
    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Result: sent.")])
    client = make_client(fake)
    agent_id, _ = live_atlas(client, database_url)
    body = {"name": "Month end", "every": "month", "at": "09:00", "monthday": -1, "action": "case"}
    assert client.post(f"/api/agents/{agent_id}/schedules", json=body).is_success

    def atlas():
        [a] = [a for a in client.get("/api/live").json()["agents"] if a["id"] == agent_id]
        return a

    asleep = atlas()
    assert asleep["case"] is None and asleep["approvals"] == []
    assert asleep["next"]["name"] == "Month end" and asleep["mode"] == "live"

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    now = atlas()
    assert now["case"]["id"] == case_id and now["case"]["stage"] == 1
    assert now["case"]["stages"] == 1 and now["case"]["stage_name"] == "Order"
    assert [(a["id"], a["node"], a["tool"]) for a in now["approvals"]] == [
        (approval["id"], "mac", "mail_send")
    ]
    [run] = [r for r in client.get("/api/live").json()["runs"] if r["agent_id"] == agent_id]
    assert (run["case_id"], run["stage_name"]) == (case_id, "Order")

    client.post(f"/api/approvals/{approval['id']}", json={"decision": "approve"})
    wait_case(client, case_id)
    assert atlas()["case"] is None and atlas()["approvals"] == []


def test_the_owner_changes_the_call_or_denies_it_with_a_note(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("mac__mail_send", to="vendr"),
            say("Result: sent."),
            call("mac__mail_send", to="vendor"),
            say("Blocked: the owner wants the order next week."),
        ]
    )
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    url = f"/api/approvals/{approval['id']}"
    # A change is checked against the tool's schema; deny takes none.
    assert client.post(url, json={"decision": "approve", "arguments": {"to": 5}}).status_code == 422
    assert client.post(url, json={"decision": "deny", "arguments": {"to": "x"}}).status_code == 422
    body = {"decision": "approve", "arguments": {"to": "vendor"}, "note": "fixed the name"}
    assert client.post(url, json=body).json() == {"status": "approved"}
    assert wait_case(client, case_id)["status"] == "done"
    assert calls == [("mac", "mail_send", {"to": "vendor"})]  # the owner's arguments
    told = fake.chats[1]["messages"][-1]["content"]
    assert "changed the arguments" in told and "fixed the name" in told
    with psycopg.connect(database_url) as conn:
        edited, note = conn.execute(
            "SELECT edited, note FROM approvals WHERE id = %s", (approval["id"],)
        ).fetchone()
    assert edited == {"to": "vendor"} and note == "fixed the name"

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "deny", "note": "next week"})
    assert wait_case(client, case_id)["status"] == "failed"
    told = fake.chats[3]["messages"][-1]["content"]
    assert "denied" in told and "next week" in told
    assert len(calls) == 1


def test_a_waiting_call_outlives_a_restart_of_the_core(make_client, database_url):
    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Result: sent.")])
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)
    case_id = start(client, agent_id)
    [approval] = waiting(client)
    with psycopg.connect(database_url) as conn:
        run_status = conn.execute(
            "SELECT status FROM runs WHERE id = %s", (approval["run_id"],)
        ).fetchone()[0]
    assert run_status == "waiting"  # nothing holds the run while it waits

    # The core stops and starts again: nothing of the case is in memory any more.
    state = client.app.state
    client.portal.call(state.cases.shutdown)
    client.portal.call(state.runner.shutdown)
    client.portal.call(state.runner.recover)
    client.portal.call(state.cases.recover)
    client.portal.call(state.approvals.recover)
    assert [a["id"] for a in client.get("/api/approvals").json()] == [approval["id"]]

    client.post(f"/api/approvals/{approval['id']}", json={"decision": "approve"})
    case = wait_case(client, case_id)
    assert case["status"] == "done"
    assert calls == [("mac", "mail_send", {"to": "vendor"})]


def test_two_acting_calls_in_one_answer_wait_one_at_a_time(make_client, database_url):
    both = call("mac__mail_send", to="a")
    both["tool_calls"].append({"function": {"name": "mac__mail_send", "arguments": {"to": "b"}}})
    fake = FakeOllama(replies=[both, say("Result: sent to a.")])
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url, mode="ask")
    case_id = start(client, agent_id)
    [approval] = waiting(client)
    assert approval["arguments"] == {"to": "a"}
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "approve"})
    assert wait_case(client, case_id)["status"] == "done"
    assert calls == [("mac", "mail_send", {"to": "a"})]
    told = [m["content"] for m in fake.chats[1]["messages"] if m["role"] == "tool"]
    assert any("Call it again once that is decided" in t for t in told)


def test_the_card_shows_the_files_a_call_would_attach_and_opens_them(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("mac__mail_send", to="vendor", attachments=["invoice.pdf", "gone.pdf"]),
            say("Blocked: the owner denied it."),
        ]
    )
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)
    schema = {
        "type": "object",
        "properties": {"to": {"type": "string"}, "attachments": {"type": "array"}},
    }
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "UPDATE node_tools SET parameters = %s WHERE name = 'mail_send'",
            (psycopg.types.json.Jsonb(schema),),
        )
    pdf = b"%PDF-1.4 the invoice"
    asked = []

    async def node_call(node, tool, arguments, timeout=None):
        asked.append((tool, arguments))
        if tool != "mcp_attachment":
            calls.append((node, tool, arguments))
            return {"sent": True}
        name = arguments["name"]
        if arguments.get("stat"):
            if name == "gone.pdf":
                return {"name": name, "folder": "/Users/me/Invoices", "exists": False}
            return {
                "name": name,
                "folder": "/Users/me/Invoices",
                "exists": True,
                "size": len(pdf),
                "modified": 1764050400,
            }
        return {"name": name, "size": len(pdf), "offset": 0, "data": base64.b64encode(pdf).decode()}

    client.app.state.hub.call = node_call
    start(client, agent_id)
    [approval] = waiting(client)
    assert ("mcp_attachment", {"tool": "mail_send", "name": "invoice.pdf", "stat": True}) in asked
    preview = approval["preview"]
    assert "Attachments (in mac:/Users/me/Invoices):" in preview
    assert "- invoice.pdf: 20 B, " in preview
    assert "- gone.pdf: NOT FOUND, the call would fail" in preview

    got = client.get(f"/api/approvals/{approval['id']}/attachments/0")
    assert got.status_code == 200 and got.content == pdf
    assert got.headers["content-type"] == "application/pdf"
    assert got.headers["content-disposition"].startswith("inline; filename*=UTF-8''invoice.pdf")
    assert client.get(f"/api/approvals/{approval['id']}/attachments/2").status_code == 404
    assert client.get("/api/approvals/999/attachments/0").status_code == 404
    assert calls == []  # looking sends nothing
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "deny"})
