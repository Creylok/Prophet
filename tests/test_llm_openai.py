"""Model servers with the OpenAI-compatible API (llama.cpp's llama-server, vLLM)."""

import json

from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet.llm.pool import from_openai, to_openai


def test_messages_get_call_ids_and_string_arguments_and_come_back_as_objects():
    messages = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "a", "arguments": {"n": 1}}},
                {"function": {"name": "b", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_name": "a", "content": "1"},
        {"role": "tool", "tool_name": "b", "content": "2"},
    ]
    out = to_openai(messages)
    calls = out[1]["tool_calls"]
    assert [c["id"] for c in calls] == ["call_1", "call_2"]
    assert calls[0]["function"]["arguments"] == '{"n": 1}' and calls[0]["type"] == "function"
    assert [m["tool_call_id"] for m in out[2:]] == ["call_1", "call_2"]
    assert all("tool_name" not in m for m in out)
    assert messages[2]["tool_name"] == "a"  # the run's own messages are not changed
    back = from_openai(
        {
            "content": None,
            "tool_calls": [{"id": "x", "function": {"name": "a", "arguments": '{"n": 2}'}}],
        }
    )
    assert back == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "a", "arguments": {"n": 2}}}],
    }


def test_the_agent_works_through_an_openai_compatible_server(make_client, database_url):
    import psycopg

    fake = FakeOllama(models=("qwen3-32b",), replies=[call("current_time"), say("It is late.")])
    client = make_client(fake, model=None, nodes=())
    node = {
        "name": "llama",
        "kind": "openai",
        "base_url": "http://llama:8080/v1",
        "num_ctx": 32768,
        "api_key": "sk-test-key",
    }
    assert client.post("/api/llm-nodes", json=node).is_success
    [listed] = client.get("/api/llm-nodes").json()
    assert listed["kind"] == "openai" and listed["base_url"] == "http://llama:8080"
    assert listed["models"] == ["qwen3-32b"] and listed["has_key"] is True
    assert "sk-test" not in json.dumps(listed)
    with psycopg.connect(database_url) as conn:
        stored = conn.execute("SELECT secret FROM llm_nodes").fetchone()[0]
    assert b"sk-test" not in bytes(stored)  # the key is stored encrypted
    assert client.put("/api/settings/model", json={"model": "qwen3-32b"}).is_success

    run = wait_status(client, client.post("/api/messages", json={"text": "time?"}).json()["run_id"])
    assert run["status"] == "done"
    assert client.get("/api/messages").json()[-1]["content"] == "It is late."
    first, second = fake.chats
    assert first["api"] == "openai" and "options" not in first  # the server sets its context
    assert first["tools"] and first["model"] == "qwen3-32b"
    tool = second["messages"][-1]
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call_1"
    assert second["messages"][-2]["tool_calls"][0]["id"] == "call_1"
    assert fake.headers[-1]["authorization"] == "Bearer sk-test-key"


def test_an_ollama_server_takes_no_key_and_no_path(make_client):
    client = make_client(FakeOllama(), nodes=())
    bad = {"name": "o", "base_url": "http://o:11434", "api_key": "k"}
    assert client.post("/api/llm-nodes", json=bad).status_code == 422
    path = {"name": "o", "base_url": "http://o:11434/v1"}
    assert client.post("/api/llm-nodes", json=path).status_code == 422
    assert client.post("/api/llm-nodes", json={**path, "base_url": "http://o:11434"}).is_success
    assert client.get("/api/llm-nodes").json()[0]["kind"] == "ollama"
