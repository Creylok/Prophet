"""The node's preview of an "ask" call, shown on the owner's card and traced."""

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_approvals import live_atlas, start, waiting
from test_cases import wait_case

import prophet.approvals
import prophet.cases


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)
    monkeypatch.setattr(prophet.approvals, "POLL", 0.05)


def add_preview(database_url, enabled=True, acts=False):
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO node_tools (node_id, name, description, parameters, enabled, acts)"
            " SELECT node_id, 'mail_send_preview', '', parameters, %s, %s"
            " FROM node_tools WHERE name = 'mail_send'",
            (enabled, acts),
        )


def answer_previews(client, calls, answer):
    """Node calls as in test_cases, but the preview tool answers with `answer`."""
    plain = client.app.state.hub.call

    async def node_call(node, tool, arguments, timeout=None):
        if tool.endswith("_preview"):
            calls.append((node, tool, arguments))
            if isinstance(answer, Exception):
                raise answer
            return answer
        return await plain(node, tool, arguments, timeout=timeout)

    client.app.state.hub.call = node_call


def spans(database_url):
    with psycopg.connect(database_url) as conn:
        return conn.execute(
            "SELECT name, input, output, error FROM trace_spans WHERE kind = 'tool' ORDER BY id"
        ).fetchall()


def test_the_card_shows_the_nodes_preview_and_the_trace_keeps_it(make_client, database_url):
    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Result: sent.")])
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)
    add_preview(database_url)
    answer_previews(client, calls, {"summary": "Send to vendor: 1 line.", "lines": 1})

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    assert approval["preview"] == "Send to vendor: 1 line."
    assert calls == [("mac", "mail_send_preview", {"to": "vendor"})]  # nothing sent yet
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "approve"})
    assert wait_case(client, case_id)["status"] == "done"
    assert calls[-1] == ("mac", "mail_send", {"to": "vendor"})

    preview = spans(database_url)[0]
    assert preview[0] == "mac__mail_send_preview"
    assert preview[1] == {"arguments": {"to": "vendor"}}
    assert preview[2]["summary"] == "Send to vendor: 1 line."
    with psycopg.connect(database_url) as conn:
        asked = conn.execute(
            "SELECT content FROM messages WHERE content LIKE '%asks to run%'"
        ).fetchone()[0]
    assert asked.endswith("\nSend to vendor: 1 line.")


def test_a_failed_preview_says_so_and_the_owner_still_decides(make_client, database_url):
    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Blocked: denied.")])
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)
    add_preview(database_url)
    answer_previews(client, calls, RuntimeError("portal down"))

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    assert approval["preview"] == "Preview failed: portal down"
    assert spans(database_url)[0][3] == "portal down"
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "deny"})
    wait_case(client, case_id)
    assert all(tool != "mail_send" for _, tool, _ in calls)


@pytest.mark.parametrize("enabled, acts", [(False, False), (True, True)])
def test_no_preview_unless_the_owner_enabled_a_reading_one(
    make_client, database_url, enabled, acts
):
    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Blocked: denied.")])
    client = make_client(fake)
    agent_id, calls = live_atlas(client, database_url)
    add_preview(database_url, enabled=enabled, acts=acts)
    answer_previews(client, calls, {"summary": "never"})

    case_id = start(client, agent_id)
    [approval] = waiting(client)
    assert approval["preview"] is None
    assert calls == []
    client.post(f"/api/approvals/{approval['id']}", json={"decision": "deny"})
    wait_case(client, case_id)
