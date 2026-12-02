"""The Anthropic API (Claude) as a model server, and a model per role."""

import json

from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_tasks import PLAN, wait_task

from prophet.llm.pool import from_anthropic, to_anthropic

CLAUDE = {
    "name": "claude",
    "kind": "anthropic",
    "base_url": "https://api.anthropic.com",
    "num_ctx": 65536,
    "api_key": "sk-ant-test-key",
}


def test_messages_become_an_anthropic_request_and_the_reply_comes_back():
    thinking = [{"type": "thinking", "thinking": "", "signature": "s1"}]
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "",
            "_thinking": thinking,
            "tool_calls": [
                {"id": "toolu_a", "function": {"name": "a", "arguments": {"n": 1}}},
                {"function": {"name": "b", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_name": "a", "content": "1"},
        {"role": "tool", "tool_name": "b", "content": ""},
        {"role": "system", "content": "3 steps left"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "c"}}]},
    ]
    tools = [{"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}}]
    body = to_anthropic(messages, tools)
    assert body["system"] == "rules"
    assert body["tools"] == [{"name": "a", "description": "", "input_schema": {"type": "object"}}]
    user, assistant, results, last, end = body["messages"]
    assert user == {"role": "user", "content": [{"type": "text", "text": "x"}]}
    assert assistant["content"][0] == thinking[0]  # sent back unchanged
    uses = [b for b in assistant["content"] if b["type"] == "tool_use"]
    assert [u["id"] for u in uses] == ["toolu_a", "toolu_p2"]
    assert uses[0]["input"] == {"n": 1} and uses[1]["input"] == {}
    first, second, note = results["content"]
    assert first == {"type": "tool_result", "tool_use_id": "toolu_a", "content": "1"}
    assert second["tool_use_id"] == "toolu_p2" and second["content"] == "(empty)"
    assert note["type"] == "text" and "3 steps left" in note["text"]
    # A call whose result is not in the history still gets one; the last turn is the user's.
    assert last["role"] == "assistant" and end["role"] == "user"
    assert end["content"][0]["content"] == "(not kept)"
    assert "_thinking" not in json.dumps(body)

    back = from_anthropic(
        {
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s2"},
                {"type": "text", "text": "Looking."},
                {"type": "tool_use", "id": "toolu_x", "name": "a", "input": {"n": 2}},
            ]
        }
    )
    assert back == {
        "role": "assistant",
        "content": "Looking.",
        "tool_calls": [{"id": "toolu_x", "function": {"name": "a", "arguments": {"n": 2}}}],
        "_thinking": [{"type": "thinking", "thinking": "", "signature": "s2"}],
    }


def test_the_agent_works_through_the_anthropic_api(make_client, database_url):
    import psycopg

    fake = FakeOllama(
        models=("claude-opus-5-5",), replies=[call("current_time"), say("It is late.")]
    )
    client = make_client(fake, model=None, nodes=())
    assert client.post("/api/llm-nodes", json={**CLAUDE, "api_key": None}).status_code == 422
    odd = client.post("/api/llm-nodes", json={**CLAUDE, "api_key": "sk-ant-x\u2028y"})
    assert odd.status_code == 422 and odd.json()["detail"] == "key_has_odd_characters"
    # Spaces and line breaks around a pasted key are dropped.
    pasted = {**CLAUDE, "api_key": " sk-ant-test-key\u2028\n"}
    assert client.post("/api/llm-nodes", json=pasted).is_success
    [listed] = client.get("/api/llm-nodes").json()
    assert listed["kind"] == "anthropic" and listed["models"] == ["claude-opus-5-5"]
    assert "sk-ant" not in json.dumps(listed)
    with psycopg.connect(database_url) as conn:
        stored = conn.execute("SELECT secret FROM llm_nodes").fetchone()[0]
    assert b"sk-ant" not in bytes(stored)
    assert client.put("/api/settings/model", json={"model": "claude-opus-5-5"}).is_success

    run = wait_status(client, client.post("/api/messages", json={"text": "time?"}).json()["run_id"])
    assert run["status"] == "done"
    assert client.get("/api/messages").json()[-1]["content"] == "It is late."
    first, second = fake.chats
    assert first["api"] == "anthropic" and first["model"] == "claude-opus-5-5"
    assert first["thinking"]["type"] == "adaptive" and first["fallbacks"] == "default"
    assert first["thinking"]["block_binding"]["prefix_mismatch_behavior"] == "drop_block"
    assert first["system"] and first["tools"] and "temperature" not in first
    sent = second["messages"]
    assert sent[-2]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig1"}
    assert sent[-1]["content"][0]["tool_use_id"] == "toolu_srv1_0"  # Claude's own call id
    headers = fake.headers[-1]
    assert headers["x-api-key"] == "sk-ant-test-key" and headers["anthropic-version"]
    assert "thinking-binding-controls" in headers["anthropic-beta"]
    with psycopg.connect(database_url) as conn:
        tokens = conn.execute(
            "SELECT tokens_in FROM trace_spans WHERE kind = 'llm' ORDER BY id LIMIT 1"
        ).fetchone()[0]
    assert tokens == 10  # input, cache reads and cache writes together


def test_a_declined_request_fails_the_run_with_the_reason(make_client):
    fake = FakeOllama(models=("claude-opus-5-5",), replies=["refusal"] * 4)
    client = make_client(fake, model=None, nodes=())
    assert client.post("/api/llm-nodes", json=CLAUDE).is_success
    assert client.put("/api/settings/model", json={"model": "claude-opus-5-5"}).is_success
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "failed" and "declined" in run["error"] and "cyber" in run["error"]


def test_each_role_takes_its_model_and_a_project_overrides_settings(make_client):
    fake = FakeOllama(
        models=("qwen:27b", "claude-opus-5-5"),
        combine=None,
        replies=[
            say("Here is the plan:\n" + PLAN),
            say("Result one (query #1)."),
            say("Result two (query #2)."),
            say("Result: one (query #1) and two (query #2)."),
            say("Result: an error in step 1, no control group."),
            say("Report: done."),
            say("Hello from the project."),
        ],
    )
    client = make_client(fake)
    roles = client.get("/api/settings/models").json()
    assert roles["models"] == {} and set(roles["roles"]) >= {"plan", "check", "review", "report"}
    bad = client.put("/api/settings/models", json={"cook": "x"})
    assert bad.status_code == 422
    picked = {"plan": "claude-opus-5-5", "combine": "claude-opus-5-5", "report": "", "chat": " "}
    picked["review"] = "claude-opus-5-5"
    saved = client.put("/api/settings/models", json=picked).json()["models"]
    assert saved == {
        "plan": "claude-opus-5-5",
        "combine": "claude-opus-5-5",
        "review": "claude-opus-5-5",
    }

    task_id = client.post("/api/tasks", json={"goal": "Why was Tuesday bad?"}).json()["task_id"]
    assert wait_task(client, task_id)["status"] == "done"
    used = [c["model"] for c in fake.chats]
    opus, qwen = "claude-opus-5-5", "qwen:27b"
    assert used == [opus, qwen, qwen, opus, opus, qwen]  # plan, 2 checks, combine, review, report

    project = client.post("/api/projects", json={"name": "Production"}).json()["project_id"]
    own = {"default": "claude-opus-5-5", "check": "qwen:27b"}
    assert client.put(f"/api/projects/{project}/models", json=own).json()["models"] == own
    assert client.get(f"/api/projects/{project}").json()["models"] == own
    assert client.put("/api/projects/999/models", json={}).status_code == 404
    run = client.post("/api/messages", json={"text": "hi", "project_id": project}).json()
    assert wait_status(client, run["run_id"])["status"] == "done"
    assert fake.chats[-1]["model"] == "claude-opus-5-5"  # the project's default, for its chat


def test_a_server_is_edited_in_place_and_its_key_replaced(make_client, database_url):
    # The owner had to delete and re-add a Claude server to change its key,
    # then choose its model again everywhere: the edit keeps the same server.
    import psycopg

    fake = FakeOllama(models=("claude-opus-5-5",), replies=[say("One."), say("Two.")])
    client = make_client(fake, model=None, nodes=())
    assert client.post("/api/llm-nodes", json=CLAUDE).is_success
    assert client.put("/api/settings/model", json={"model": "claude-opus-5-5"}).is_success
    [node] = client.get("/api/llm-nodes").json()
    wait_status(client, client.post("/api/messages", json={"text": "a"}).json()["run_id"])
    assert fake.headers[-1]["x-api-key"] == "sk-ant-test-key"

    sizes = {"num_ctx": 32768, "max_parallel": 3}
    url = f"/api/llm-nodes/{node['id']}"
    # Removing the only key of a Claude server is refused; an empty key keeps it.
    refused = client.put(url, json={**sizes, "drop_key": True})
    assert refused.status_code == 422 and refused.json()["detail"] == "anthropic_needs_a_key"
    edit = {**sizes, "name": "claude-2", "base_url": "https://api.anthropic.com/v1/", "api_key": ""}
    assert client.put(url, json=edit).is_success
    [kept] = client.get("/api/llm-nodes").json()
    assert (kept["id"], kept["name"], kept["base_url"]) == (
        node["id"],
        "claude-2",
        CLAUDE["base_url"],
    )
    assert (kept["num_ctx"], kept["max_parallel"], kept["has_key"]) == (32768, 3, True)

    assert client.put(url, json={**sizes, "api_key": " sk-ant-new-key\n"}).is_success
    assert "sk-ant" not in json.dumps(client.get("/api/llm-nodes").json())
    with psycopg.connect(database_url) as conn:
        assert b"sk-ant" not in bytes(conn.execute("SELECT secret FROM llm_nodes").fetchone()[0])
    run = wait_status(client, client.post("/api/messages", json={"text": "b"}).json()["run_id"])
    assert run["status"] == "done"  # the chosen model still answers, with the new key
    assert fake.headers[-1]["x-api-key"] == "sk-ant-new-key"

    odd = client.put(url, json={**sizes, "api_key": "sk-ant-x y"})
    assert odd.status_code == 422 and odd.json()["detail"] == "key_has_odd_characters"
    # Moved to Ollama, the server drops its key.
    ollama = {**sizes, "kind": "ollama", "base_url": "http://gpu:11434"}
    assert client.put(url, json=ollama).is_success
    [moved] = client.get("/api/llm-nodes").json()
    assert (moved["kind"], moved["has_key"]) == ("ollama", False)
    back = client.put(url, json={**sizes, "kind": "anthropic", "base_url": CLAUDE["base_url"]})
    assert back.status_code == 422  # Claude again needs a key
    assert client.post("/api/llm-nodes", json={**CLAUDE, "name": "other"}).is_success
    taken = client.put(url, json={**sizes, "name": "other"})
    assert taken.status_code == 409 and taken.json()["detail"] == "name_taken"
    assert client.put("/api/llm-nodes/999", json=sizes).status_code == 404
