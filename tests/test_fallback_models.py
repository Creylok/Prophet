"""A model choice may name a second model, used when no server has the first (Prophet_v2#255)."""

from fake_ollama import FakeOllama, say
from test_agent import wait_status
from test_cases import agent, wait_case
from test_projects import project

from prophet.llm.pool import chain


def test_a_chain_is_its_models_in_order_once_each():
    assert chain(" qwen3.8:27b , claude-sonnet-5-5,qwen3.8:27b ") == [
        "qwen3.8:27b",
        "claude-sonnet-5-5",
    ]
    assert chain("qwen:27b") == ["qwen:27b"]


def test_the_chat_answers_with_the_next_model_and_says_so(make_client):
    fake = FakeOllama(models=("spare:7b",), replies=[say("From the spare.")])
    client = make_client(fake, model="qwen:27b,  spare:7b")
    run = wait_status(client, client.post("/api/messages", json={"text": "hi"}).json()["run_id"])
    assert run["status"] == "done"
    assert [c["model"] for c in fake.chats] == ["spare:7b"]
    (span,) = run["spans"]
    assert span["model"] == "spare:7b" and span["name"] == "spare:7b"
    assert span["input"]["fallback"][0]["model"] == "qwen:27b"
    assert "no available node has model qwen:27b" in span["input"]["fallback"][0]["why"]
    answer = client.get("/api/messages").json()[-1]
    assert answer["content"] == "From the spare."
    assert answer["fallback"]["used"] == "spare:7b"
    assert [s["model"] for s in answer["fallback"]["skipped"]] == ["qwen:27b"]
    # The question has no note; an answer from the first model has none either.
    assert client.get("/api/messages").json()[-2]["fallback"] is None


def test_the_first_model_answers_when_a_server_has_it(make_client):
    fake = FakeOllama(models=("qwen:27b", "spare:7b"), replies=[say("From the first.")])
    client = make_client(fake, model="qwen:27b, spare:7b")
    run = wait_status(client, client.post("/api/messages", json={"text": "hi"}).json()["run_id"])
    assert [c["model"] for c in fake.chats] == ["qwen:27b"]
    assert "fallback" not in run["spans"][0]["input"]
    assert client.get("/api/messages").json()[-1]["fallback"] is None


def test_with_no_model_of_the_chain_on_a_server_the_run_fails_naming_each(make_client):
    client = make_client(FakeOllama(models=("other:7b",)), model="qwen:27b, spare:7b")
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "failed"
    assert "qwen:27b: no available node" in run["error"]
    assert "spare:7b: no available node" in run["error"]


def test_choices_keep_a_chain_tidy(make_client):
    client = make_client(FakeOllama())
    saved = client.put("/api/settings/models", json={"chat": " a:1b ,b:2b, a:1b"}).json()
    assert saved["models"]["chat"] == "a:1b, b:2b"
    project_id = project(client)
    agent_id = agent(client, project_id)
    changed = client.put(f"/api/agents/{agent_id}", json={"model": "x:1b,y:2b"}).json()
    assert changed["model"] == "x:1b, y:2b"


def test_an_agent_stage_falls_back_and_waits_when_every_model_is_offline(make_client):
    fake = FakeOllama(models=("qwen:27b",), replies=[say("Result: done.")])
    client = make_client(fake)
    project_id = project(client)
    agent_id = agent(client, project_id, "live")
    stages = {"stages": [{"name": "Count"}]}
    assert client.put(f"/api/agents/{agent_id}/stages", json=stages).is_success
    assert client.put(f"/api/agents/{agent_id}", json={"model": "gone:9b, qwen:27b"}).is_success
    case = client.post(f"/api/agents/{agent_id}/cases", json={}).json()["id"]
    assert wait_case(client, case)["status"] == "done"
    assert [c["model"] for c in fake.chats] == ["qwen:27b"]

    # No server has either model: the stage's run tries again after each of
    # the (longer) offline waits before the case fails.
    assert client.put(f"/api/agents/{agent_id}", json={"model": "gone:9b, lost:1b"}).is_success
    case = client.post(f"/api/agents/{agent_id}/cases", json={}).json()
    assert wait_case(client, case["id"])["status"] == "failed"
    runs = client.get("/api/runs").json()
    run = client.get(f"/api/runs/{runs[0]['id']}").json()
    failed = [s for s in run["spans"] if s["error"]]
    assert len(failed) == 4  # the first call and one after each of the 3 offline waits
