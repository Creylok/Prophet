"""The Live page's data: what each agent is doing now, and the state of the nodes."""

import time

from fake_ollama import FakeOllama, call, say
from test_agent import wait_for_chats, wait_status


def test_live_shows_the_agent_thinking_on_its_node(make_client):
    fake = FakeOllama(replies=["gate", say("done")])
    fake.loaded = [{"name": "qwen:27b", "size_vram": 21_000_000_000, "expires_at": "x"}]
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "What is 567?"}).json()["run_id"]
    wait_for_chats(fake, 1)

    live = client.get("/api/live").json()
    run = next(r for r in live["runs"] if r["id"] == run_id)
    assert run["status"] == "running" and run["question"] == "What is 567?"
    assert run["activity"]["kind"] == "llm"
    assert run["activity"]["name"] == "qwen:27b" and run["activity"]["node"] == "gpu"
    gpu = live["models"][0]
    assert gpu["name"] == "gpu" and gpu["healthy"] and gpu["busy"] == 1
    assert gpu["loaded"] == [{"name": "qwen:27b", "vram": 21_000_000_000}]
    assert "current_time" in live["core_tools"]
    assert live["nodes"] == [] and live["tasks"] == []

    fake.gate.set()
    wait_status(client, run_id)
    live = client.get("/api/live").json()
    # A finished run stays for a few seconds, with nothing in progress.
    run = next(r for r in live["runs"] if r["id"] == run_id)
    assert run["status"] == "done" and run["activity"] is None
    assert live["models"][0]["busy"] == 0


def test_live_reports_a_down_model_server_and_unknown_loaded_models(make_client):
    fake = FakeOllama()
    fake.loaded = None
    client = make_client(fake, nodes=(("gpu", "http://gpu:11434"), ("old", "http://old:11434")))
    fake.down.add("old")
    models = {m["name"]: m for m in client.get("/api/live").json()["models"]}
    assert models["gpu"]["healthy"] and models["gpu"]["loaded"] is None
    assert not models["old"]["healthy"] and "ConnectError" in models["old"]["error"]


def test_loaded_models_are_cached_briefly(make_client):
    fake = FakeOllama()
    client = make_client(fake)
    assert client.get("/api/live").json()["models"][0]["loaded"] == []
    fake.loaded = [{"name": "qwen:27b", "size_vram": 1}]
    assert client.get("/api/live").json()["models"][0]["loaded"] == []  # still cached
    # /api/llm-nodes does not ask for loaded models at all.
    assert "loaded" not in client.get("/api/llm-nodes").json()[0]


def test_an_openai_compatible_server_tells_what_it_holds_if_it_can(make_client, monkeypatch):
    monkeypatch.setattr("prophet.llm.pool.LOADED_TTL", 0.0)
    fake = FakeOllama(models=("qwen:27b", "whisper-1"))
    fake.loaded = ["whisper-1"]  # speaches lists its loaded models by id, no sizes
    fake.no_ps.add("llama")
    client = make_client(fake, nodes=())
    for name, url in (("speaches", "http://speech:8000"), ("llama", "http://llama:8080")):
        server = {"name": name, "base_url": url, "kind": "openai"}
        assert client.post("/api/llm-nodes", json=server).is_success
    models = {m["name"]: m for m in client.get("/api/live").json()["models"]}
    assert models["speaches"]["loaded"] == [{"name": "whisper-1", "vram": 0}]
    assert models["speaches"]["kind"] == "openai"
    # A server without /api/ps: unknown, and not asked again on every refresh.
    assert models["llama"]["loaded"] is None and models["llama"]["healthy"]
    client.get("/api/live")
    assert fake.ps_asked.count("llama") == 1 and fake.ps_asked.count("speech") == 2


def test_live_shows_since_when_a_task_runs(make_client):
    fake = FakeOllama(replies=["gate"])
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    wait_for_chats(fake, 1)
    [task] = client.get("/api/live").json()["tasks"]
    assert task["id"] == task_id and task["created_at"] and task["finished_at"] is None
    client.post(f"/api/tasks/{task_id}/cancel")
    fake.gate.set()


def test_a_model_server_shows_its_speed_and_load(make_client):
    client = make_client(FakeOllama(replies=[say("done")]))
    wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    u = client.get("/api/llm-nodes").json()[0]["usage"]
    # 5 tokens written in 50 ms, as the server reported it.
    assert u["calls"] == 1 and u["tokens_per_s"] == 100.0 and u["speed_exact"]
    assert 0 <= u["load"] <= 1 and u["window_min"] == 10
    assert client.get("/api/live").json()["models"][0]["usage"]["tokens_per_s"] == 100.0


def test_a_task_s_judge_and_finishing_runs_show_under_the_task(make_client):
    # Runs that are no step of the task (the step judge here) belong to it by its
    # conversation; on their own they looked like chat runs and broke the graph.
    from test_tasks import FAIL, wait_task

    fake = FakeOllama(
        judges=[FAIL],
        replies=[
            say('{"checks": [{"title": "Refusal codes", "instructions": "share of 603"}]}'),
            say("Result: 603 share is 12% (query #1)."),
            say("Result: 603 share is 9% (query #1)."),
            say("Result: 603 is 9%."),
            say("Report: 9%."),
        ],
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Why calls are refused"}).json()["task_id"]
    assert wait_task(client, task_id)["status"] == "done"

    live = client.get("/api/live").json()  # finished runs stay for 15 s
    runs = live["runs"]
    # The task's card draws one segment per step.
    [task] = live["tasks"]
    assert task["steps"] == task["steps_done"] >= 3
    assert runs and all(r["task_id"] == task_id for r in runs)
    assert sum(1 for r in runs if r["kind"] == "judge" and r["step"] is None) == 2


def test_the_live_page_gets_its_data_with_each_change(make_client, monkeypatch):
    import json

    from prophet import app as core

    monkeypatch.setattr(core, "LIVE_POLL", 0.05)
    fake = FakeOllama(replies=["gate", say("done")])
    client = make_client(fake)
    with client.stream("GET", "/api/live/events") as events:
        assert events.headers["content-type"].startswith("text/event-stream")
        lines = events.iter_lines()
        data = lambda: json.loads(next(line for line in lines if line.startswith("data:"))[5:])  # noqa: E731
        # The first event is the page as it is, then one for each change.
        assert data()["runs"] == []
        run_id = client.post("/api/messages", json={"text": "What is 567?"}).json()["run_id"]
        while not (now := data())["runs"] or not now["runs"][0]["activity"]:
            pass
        assert now["runs"][0]["id"] == run_id and now["runs"][0]["activity"]["kind"] == "llm"
        fake.gate.set()
        while data()["runs"][0]["status"] != "done":
            pass


def _in_line(client, run_id, place):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        activity = client.get(f"/api/runs/{run_id}").json()["activity"] or {}
        if (activity.get("line") or {}).get("place") == place:
            return activity
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} is not {place} in line: {activity}")


def test_a_question_waiting_for_a_model_slot_shows_its_place_in_line(make_client):
    # One slot: the first question holds it, the next two wait in line for it.
    fake = FakeOllama(replies=["gate", say("one"), say("two")])
    client = make_client(fake)
    first = client.post("/api/messages", json={"text": "First"}).json()["run_id"]
    wait_for_chats(fake, 1)
    a = client.post("/api/projects", json={"name": "a"}).json()["project_id"]
    b = client.post("/api/projects", json={"name": "b"}).json()["project_id"]
    second = client.post("/api/messages", json={"text": "Second", "project_id": a}).json()["run_id"]
    _in_line(client, second, 1)
    third = client.post("/api/messages", json={"text": "Third", "project_id": b}).json()["run_id"]
    activity = _in_line(client, third, 2)
    assert activity["kind"] == "llm" and activity["name"] == "qwen:27b" and activity["node"] is None
    assert activity["line"]["node"] == "gpu" and activity["line"]["slots"] == 1
    assert activity["line"]["since"]
    live = {r["id"]: r for r in client.get("/api/live").json()["runs"]}
    assert live[second]["activity"]["line"]["place"] == 1
    assert client.get(f"/api/runs/{first}").json()["activity"] == {
        "kind": "llm",
        "name": "qwen:27b",
        "node": "gpu",
        "since": client.get(f"/api/runs/{first}").json()["activity"]["since"],
    }

    # A question that gives up leaves the line; the one behind it moves up.
    assert client.post(f"/api/runs/{second}/cancel").status_code == 200
    _in_line(client, third, 1)

    fake.gate.set()
    assert wait_status(client, first)["status"] == "done"
    done = wait_status(client, third)
    assert done["status"] == "done" and done["activity"] is None


def test_live_counts_the_failed_steps_of_an_agent(make_client):
    # A tool call that fails is traced with its error: Live marks the agent's card.
    fake = FakeOllama(replies=[call("no_such_tool"), call("no_such_tool"), "gate", say("done")])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    wait_for_chats(fake, 3)
    run = next(r for r in client.get("/api/live").json()["runs"] if r["id"] == run_id)
    assert run["status"] == "running" and run["errors"] == 2
    assert run["last_error"].startswith("no_such_tool: ")
    fake.gate.set()
    wait_status(client, run_id)


def test_live_shows_no_errors_for_a_clean_run(make_client):
    fake = FakeOllama(replies=["gate", say("done")])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    wait_for_chats(fake, 1)
    run = next(r for r in client.get("/api/live").json()["runs"] if r["id"] == run_id)
    assert run["errors"] == 0 and run["last_error"] is None
    fake.gate.set()
    wait_status(client, run_id)
