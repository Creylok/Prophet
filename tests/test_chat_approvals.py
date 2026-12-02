"""The owner's chat calls an acting node tool: always behind the approval card (Prophet_v2#256)."""

import psycopg
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_agents import node_with_tools
from test_approvals import quick, waiting  # noqa: F401 (quick: a fixture)
from test_cases import fake_node_calls


def chat(client, text="send the order to the vendor"):
    return client.post("/api/messages", json={"text": text}).json()["run_id"]


def test_a_chat_call_waits_for_the_card_and_runs_once_approved(make_client, database_url):
    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Sent to the vendor.")])
    client = make_client(fake)
    node_with_tools(client, database_url)
    calls = fake_node_calls(client, database_url)

    run_id = chat(client)
    [approval] = waiting(client)
    assert (approval["agent"], approval["agent_id"], approval["project_id"]) == (
        "Prophet",
        None,
        None,
    )
    assert (approval["node"], approval["tool"], approval["arguments"]) == (
        "mac",
        "mail_send",
        {"to": "vendor"},
    )
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "waiting"
    assert calls == []
    # A chat asks every time: there is no agent to allow the tool for.
    always = client.post(f"/api/approvals/{approval['id']}", json={"decision": "always"})
    assert always.status_code == 422 and always.json()["detail"] == "always_needs_an_agent"

    edited = {"decision": "approve", "arguments": {"to": "vendor-2"}}
    assert client.post(f"/api/approvals/{approval['id']}", json=edited).json() == {
        "status": "approved"
    }
    run = wait_status(client, run_id)
    assert run["status"] == "done"
    assert calls == [("mac", "mail_send", {"to": "vendor-2"})]
    told = fake.chats[1]["messages"][-1]["content"]
    assert "changed the arguments" in told and "clusters" in told
    assert client.get("/api/messages").json()[-1]["content"] == "Sent to the vendor."


def test_a_denied_or_unanswered_chat_call_is_not_made(make_client, database_url):
    fake = FakeOllama(
        replies=[
            call("mac__mail_send", to="vendor"),
            say("Not sent: you said wait for Monday."),
            call("mac__mail_send", to="vendor"),
            say("Not sent: no approval came."),
        ]
    )
    client = make_client(fake)
    node_with_tools(client, database_url)
    calls = fake_node_calls(client, database_url)

    run_id = chat(client)
    [approval] = waiting(client)
    denied = {"decision": "deny", "note": "wait for Monday"}
    assert client.post(f"/api/approvals/{approval['id']}", json=denied).json()["status"] == "denied"
    assert wait_status(client, run_id)["status"] == "done"
    told = fake.chats[1]["messages"][-1]["content"]
    assert "denied" in told and "wait for Monday" in told

    run_id = chat(client)
    [approval] = waiting(client)
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("UPDATE approvals SET expires_at = now() WHERE id = %s", (approval["id"],))
    assert wait_status(client, run_id)["status"] == "done"
    assert "no approval in time" in fake.chats[3]["messages"][-1]["content"]
    assert calls == []
