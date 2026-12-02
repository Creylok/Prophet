"""One agent wakes another: a done case starts the linked agent's case."""

import time

import pytest
from fake_ollama import FakeOllama, say
from test_cases import wait_case
from test_projects import project

import prophet.cases


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prophet.cases, "POLL", 0.02)


def make_agent(client, project_id, name, mode="live"):
    agent_id = client.post("/api/agents", json={"name": name, "project_id": project_id}).json()[
        "id"
    ]
    client.put(f"/api/agents/{agent_id}", json={"mode": mode})
    stages = [{"name": f"{name} works", "instructions": "Do it."}]
    assert client.put(f"/api/agents/{agent_id}/stages", json={"stages": stages}).is_success
    return agent_id


def cases_of(client, agent_id):
    return client.get(f"/api/agents/{agent_id}").json()["cases"]


def wait_for(check, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if found := check():
            return found
        time.sleep(0.02)
    raise AssertionError("never happened")


def test_a_done_case_wakes_the_linked_agent_with_its_result(make_client):
    fake = FakeOllama(replies=[say("Result: 42 numbers are free."), say("Result: noted.")])
    client = make_client(fake)
    project_id = project(client, name="Pool")
    a, b = make_agent(client, project_id, "Counter"), make_agent(client, project_id, "Reporter")
    link = client.post(f"/api/agents/{a}/links", json={"to_agent_id": b}).json()["id"]
    assert client.post(f"/api/agents/{a}/links", json={"to_agent_id": b}).status_code == 409
    links = client.get(f"/api/agents/{b}").json()["links"]
    assert links["woken_by"][0]["from_agent"] == "Counter" and links["woken_by"][0]["rounds"] == 5

    first = client.post(f"/api/agents/{a}/cases", json={}).json()["id"]
    wait_case(client, first)
    (woken,) = wait_for(lambda: cases_of(client, b))
    woken = wait_case(client, woken["id"])
    assert woken["status"] == "done" and woken["started_by"] == "agent"
    assert "42 numbers are free" in woken["note"]
    assert "42 numbers are free" in fake.chats[1]["messages"][-1]["content"]  # B's stage saw it

    # A link switched off wakes nobody.
    assert client.put(f"/api/agent-links/{link}", json={"enabled": False}).is_success
    fake.replies.append(say("Result: again."))
    wait_case(client, client.post(f"/api/agents/{a}/cases", json={}).json()["id"])
    time.sleep(0.2)
    assert len(cases_of(client, b)) == 1
    assert client.delete(f"/api/agent-links/{link}").is_success
    assert client.delete(f"/api/agent-links/{link}").status_code == 404


def test_a_chain_may_come_back_but_stops_at_the_links_limit(make_client):
    fake = FakeOllama(replies=[say(f"Result: pass {n}.") for n in range(1, 4)])
    client = make_client(fake)
    project_id = project(client, name="Pool")
    a, b = make_agent(client, project_id, "Ping"), make_agent(client, project_id, "Pong")
    client.post(f"/api/agents/{a}/links", json={"to_agent_id": b, "rounds": 2})
    client.post(f"/api/agents/{b}/links", json={"to_agent_id": a, "rounds": 2})
    assert client.post(
        f"/api/agents/{a}/links", json={"to_agent_id": b, "rounds": -1}
    ).status_code in (
        409,
        422,
    )

    client.post(f"/api/agents/{a}/cases", json={})
    # Ping (chain 0) → Pong (1) → Ping (2); Pong would be the third wake: stopped.
    wait_for(lambda: len(cases_of(client, a)) == 2 and cases_of(client, a)[0]["status"] == "done")

    def stopped():
        chat = client.get(f"/api/messages?project_id={project_id}").json()
        return any("did not wake Pong" in m["content"] for m in chat)

    wait_for(stopped)
    assert len(cases_of(client, b)) == 1 and len(fake.chats) == 3


def test_a_case_woken_by_a_shadow_case_is_in_shadow_mode(make_client):
    fake = FakeOllama(replies=[say("Result: would send."), say("Result: ok.")])
    client = make_client(fake)
    project_id = project(client, name="Pool")
    a = make_agent(client, project_id, "Trial", mode="shadow")
    b = make_agent(client, project_id, "Real", mode="live")
    client.post(f"/api/agents/{a}/links", json={"to_agent_id": b, "rounds": 0})
    client.post(f"/api/agents/{a}/cases", json={})
    (woken,) = wait_for(lambda: cases_of(client, b))
    assert woken["shadow"] is True
