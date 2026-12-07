import asyncio
import re
import time

from fake_ollama import FakeOllama, call, say


def wait_status(client, run_id, statuses=("done", "failed", "cancelled", "paused"), timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in statuses:
            return run
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} stuck in {run['status']}")


def test_answers_and_traces_a_tool_call(make_client):
    fake = FakeOllama(replies=[call("current_time"), say("It is morning.")])
    client = make_client(fake)

    run_id = client.post("/api/messages", json={"text": "What time is it?"}).json()["run_id"]
    run = wait_status(client, run_id)

    assert run["status"] == "done"
    kinds = [(s["kind"], s["name"]) for s in run["spans"]]
    assert kinds == [("llm", "qwen:27b"), ("tool", "current_time"), ("llm", "qwen:27b")]
    first = run["spans"][0]
    assert first["node"] == "gpu" and first["tokens_in"] == 10 and first["tokens_out"] == 5
    assert first["input"]["messages"][-1] == {"role": "user", "content": "What time is it?"}
    assert "utc" in run["spans"][1]["output"]

    messages = client.get("/api/messages").json()
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "What time is it?"),
        ("assistant", "It is morning."),
    ]
    # The tool result went back to the model as a tool message.
    assert fake.chats[1]["messages"][-1]["role"] == "tool"
    options = fake.chats[0]["options"]
    # The answer gets what the prompt leaves of the context, at most three quarters.
    assert options["num_ctx"] == 16384 and 4096 < options["num_predict"] <= 12288


def test_history_is_shared_between_messages(make_client):
    fake = FakeOllama(replies=[say("Hi!"), say("You said hi.")])
    client = make_client(fake)
    wait_status(client, client.post("/api/messages", json={"text": "Hi"}).json()["run_id"])
    wait_status(
        client, client.post("/api/messages", json={"text": "What did I say?"}).json()["run_id"]
    )
    contents = [m["content"] for m in fake.chats[1]["messages"]]
    # An earlier message of the owner carries when it was written; the new one does not.
    assert re.fullmatch(r"\[\d\d\.\d\d \d\d:\d\d\] Hi", contents[1])
    assert contents[2:] == ["Hi!", "What did I say?"]


def test_bad_tool_arguments_are_reported_to_the_model(make_client):
    fake = FakeOllama(replies=[call("current_time", tz="Moscow"), call("rm_rf"), say("OK.")])
    client = make_client(fake)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    errors = [s["error"] for s in run["spans"] if s["kind"] == "tool"]
    assert "unknown arguments" in errors[0]
    assert "no tool" in errors[1]
    assert run["status"] == "done"


def test_step_limit_still_gives_the_owner_what_was_found(make_client):
    from prophet.agent import MAX_STEPS

    fake = FakeOllama(replies=[call("current_time")] * MAX_STEPS + [say("Found only part.")])
    client = make_client(fake)
    # One generation only: no legacy, the run ends at the limit.
    assert client.put("/api/settings/limits", json={"check_generations": 1}).is_success
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "failed" and "limit" in run["error"]
    # The last call has no tools and tells the model why.
    assert (
        fake.chats[-1]["tools"] == []
        and "Work is stopped" in fake.chats[-1]["messages"][-1]["content"]
        and fake.chats[-1]["messages"][-1]["role"] == "user"
    )
    assert run["spans"][-1]["kind"] == "llm" and run["spans"][-1]["step"] == MAX_STEPS + 1
    # Three steps before the end the model is told to wrap up.
    warned = [
        i for i, c in enumerate(fake.chats) if "steps are left" in c["messages"][-1]["content"]
    ]
    assert warned == [MAX_STEPS - 3]
    # The answer is kept, so the next question starts from it.
    messages = client.get("/api/messages").json()
    assert messages[-1]["role"] == "assistant" and messages[-1]["content"] == "Found only part."


def test_a_chat_answer_out_of_steps_goes_on_in_a_new_generation(make_client):
    fake = FakeOllama(
        replies=[call("current_time")] * 2
        + [say("Legacy: " + "the time was read twice, nothing else is left. " * 6)]
        + [call("current_time"), say("Done in generation two.")]
    )
    client = make_client(fake)
    assert client.put(
        "/api/settings/limits", json={"chat_steps": 2, "check_generations": 2}
    ).is_success
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"
    legacy = fake.chats[2]
    assert legacy["tools"] == [] and "step budget has run out" in legacy["messages"][-1]["content"]
    # The new generation sees the question with the legacy, not the old tool calls.
    fresh = fake.chats[3]["messages"]
    assert fresh[-1]["role"] == "user" and "generation 2" in fresh[-1]["content"]
    assert not any(m["role"] == "tool" for m in fresh)
    messages = client.get("/api/messages").json()
    assert messages[-1]["content"] == "Done in generation two."


def test_a_legacy_after_work_on_files_asks_for_files_and_the_last_error(make_client):
    from prophet.agent import LEGACY_WORK, _written_work

    assert "Files:" in LEGACY_WORK and "failed" in LEGACY_WORK
    lines = _written_work(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "write_file",
                            "arguments": {"node": "mac", "path": "/w/a.py"},
                        }
                    },
                    {
                        "function": {
                            "name": "run_command",
                            "arguments": {"node": "mac", "path": "/w", "command": "python3 a.py"},
                        }
                    },
                ],
            },
            {"role": "tool", "tool_name": "write_file", "content": "{}"},
            {
                "role": "tool",
                "tool_name": "run_command",
                "content": '{"exit_code": 1, "output": "NameError: x"}',
            },
        ]
    )
    assert lines == [
        "Files written:",
        "- mac:/w/a.py",
        "Last commands:",
        "- mac:/w$ python3 a.py\n  exit 1: NameError: x",
    ]


def test_a_changed_file_starts_the_failure_count_again():
    """Task #120: edit, run the same check, fail; three rounds of that is work,
    not a stuck run. The same failing call with nothing changed still stops."""
    import json

    from prophet.agent import _count_failures

    check = {"function": {"name": "run_command", "arguments": {"command": "python3 t.py"}}}
    edit = {"function": {"name": "edit_file", "arguments": {"path": "/w/a.py"}}}
    failed = {
        "role": "tool",
        "tool_name": "run_command",
        "content": json.dumps({"exit_code": 1, "output": "AssertionError"}),
    }

    def edited(changed):
        return {
            "role": "tool",
            "tool_name": "edit_file",
            "content": json.dumps({"changed": changed}),
        }

    failures: dict[str, int] = {}
    for _ in range(5):
        assert _count_failures([edit, check], [edited(True), failed], failures) is None
    failures = {}
    assert _count_failures([check], [failed], failures) is None
    assert _count_failures([edit, check], [edited(False), failed], failures) is None
    assert _count_failures([check], [failed], failures).startswith("run_command")


def test_the_same_failing_call_three_times_stops_the_run(make_client):
    bad = call("current_time", tz="Moscow")  # refused the same way each time
    fake = FakeOllama(replies=[bad, bad, bad, say("Stuck on the time zone.")])
    client = make_client(fake)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "failed" and run["error"].startswith("stuck: current_time")
    last = fake.chats[-1]
    assert last["tools"] == [] and "failed 3 times" in last["messages"][-1]["content"]
    assert len(fake.chats) == 4


def test_a_call_failing_differently_is_progress_not_a_loop(make_client):
    fake = FakeOllama(
        replies=[
            call("current_time", tz="Moscow"),
            call("current_time", tz="Paris"),
            call("current_time", tz="Rome"),
            say("Gave up on time zones."),
        ]
    )
    client = make_client(fake)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"


def test_go_on_after_the_steps_ran_out(make_client):
    fake = FakeOllama(
        replies=[call("current_time"), say("Out of steps: only part.")]
        + [say("Legacy: " + "the time was read once, the rest is still to do. " * 6)]
        + [say("Finished now.")]
    )
    client = make_client(fake)
    assert client.put(
        "/api/settings/limits", json={"chat_steps": 1, "check_generations": 1}
    ).is_success
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    assert wait_status(client, run_id)["status"] == "failed"
    reply = client.post("/api/messages", json={"text": "продолжай"}).json()
    assert reply == {"control": f"Continuing run #{run_id} with fresh steps."}
    run = wait_status(client, run_id, statuses=("done", "failed"))
    assert run["status"] == "done" and run["error"] is None
    assert "the owner asked to go on" in fake.chats[2]["messages"][-1]["content"]
    messages = client.get("/api/messages").json()
    assert [m["content"] for m in messages[-2:]] == ["Out of steps: only part.", "Finished now."]
    # Nothing else to go on with.
    assert client.post("/api/messages", json={"text": "продолжай"}).json() == {
        "control": "No run is paused."
    }


def test_owner_notes_go_into_the_system_prompt(make_client):
    fake = FakeOllama(replies=[say("Yes.")])
    client = make_client(fake)
    notes = "acme is cluster_name in telephony.v_cdr_enriched"
    assert client.put("/api/settings/notes", json={"notes": notes}).is_success
    assert client.get("/api/settings").json()["notes"] == notes
    wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    system = fake.chats[0]["messages"][0]
    assert system["role"] == "system"
    assert system["content"].rsplit("\n\nNow: ", 1)[0].endswith(notes)
    assert client.put("/api/settings/notes", json={"notes": "x" * 4001}).status_code == 422
    # A Development run's prompt leaves the notes out: they are noise for code.
    code = asyncio.run(client.app.state.runner.system_prompt(None, code=True))
    assert notes not in code and "working on code" in code


def test_no_model_selected(make_client):
    client = make_client(FakeOllama(), model=None)
    response = client.post("/api/messages", json={"text": "x"})
    assert response.status_code == 409 and "no model chosen" in response.json()["detail"]


def test_fails_over_to_another_node(make_client):
    fake = FakeOllama(replies=[say("from the spare node")])
    fake.down.add("gpu")
    client = make_client(fake, nodes=(("gpu", "http://gpu:11434"), ("spare", "http://spare:11434")))
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done" and run["spans"][0]["node"] == "spare"
    nodes = {n["name"]: n for n in client.get("/api/llm-nodes").json()}
    assert not nodes["gpu"]["healthy"] and nodes["spare"]["healthy"]


def test_fails_when_no_node_has_the_model(make_client):
    client = make_client(FakeOllama(models=["other:7b"]))
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "failed" and "no available node" in run["error"]
    assert run["spans"][0]["error"]


def test_a_switched_off_model_or_server_is_never_used(make_client):
    # The owner switches a model or a whole server off in Models: no call goes there.
    fake = FakeOllama(models=["qwen:27b", "qwen:14b"], replies=[say("from spare"), say("back")])
    client = make_client(fake, nodes=(("gpu", "http://gpu:11434"), ("spare", "http://spare:11434")))
    nodes = {n["name"]: n for n in client.get("/api/llm-nodes").json()}
    gpu, spare = nodes["gpu"]["id"], nodes["spare"]["id"]
    off = {"enabled": False, "model": "qwen:27b"}
    assert client.put(f"/api/llm-nodes/{gpu}/switch", json=off).is_success
    assert client.put(f"/api/llm-nodes/{gpu}/switch", json=off).is_success  # twice is once
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done" and run["spans"][0]["node"] == "spare"

    # The usual list leaves it out (Settings' model choices); the Models page shows it off.
    [g] = [n for n in client.get("/api/llm-nodes").json() if n["name"] == "gpu"]
    assert g["models"] == ["qwen:14b"] and "off_models" not in g
    listed = {n["name"]: n for n in client.get("/api/llm-nodes?all=true").json()}
    assert listed["gpu"]["off_models"] == ["qwen:27b"] and listed["gpu"]["enabled"]

    # The other server off as a whole: the model is nowhere to be used.
    assert client.put(f"/api/llm-nodes/{spare}/switch", json={"enabled": False}).is_success
    assert [n["name"] for n in client.get("/api/llm-nodes").json()] == ["gpu"]
    listed = {n["name"]: n for n in client.get("/api/llm-nodes?all=true").json()}
    assert not listed["spare"]["enabled"] and not listed["spare"]["healthy"]
    run = wait_status(client, client.post("/api/messages", json={"text": "y"}).json()["run_id"])
    assert run["status"] == "failed" and "switched off" in run["error"]

    # Back on: used again.
    on = {"enabled": True, "model": "qwen:27b"}
    assert client.put(f"/api/llm-nodes/{gpu}/switch", json=on).is_success
    run = wait_status(client, client.post("/api/messages", json={"text": "z"}).json()["run_id"])
    assert run["status"] == "done" and run["spans"][-1]["node"] == "gpu"
    assert client.put("/api/llm-nodes/999/switch", json=on).status_code == 404


def test_cancel_aborts_the_model_call(make_client):
    fake = FakeOllama(replies=["hang"])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    deadline = time.monotonic() + 5
    while not fake.chats and time.monotonic() < deadline:
        time.sleep(0.02)
    assert client.post(f"/api/runs/{run_id}/cancel").status_code == 200
    run = wait_status(client, run_id, statuses=("cancelled",))
    assert run["finished_at"] is not None
    assert client.post(f"/api/runs/{run_id}/resume").status_code == 409


def wait_for_chats(fake, n):
    deadline = time.monotonic() + 5
    while len(fake.chats) < n and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(fake.chats) >= n


def test_stop_pauses_after_the_current_step_and_resume_continues(make_client):
    fake = FakeOllama(replies=["gate", call("current_time"), say("done")])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    wait_for_chats(fake, 1)

    # Stop arrives while the model is thinking: the step still finishes.
    assert client.post(f"/api/runs/{run_id}/stop").status_code == 200
    fake.gate.set()
    run = wait_status(client, run_id)
    assert run["status"] == "paused"
    assert [s["kind"] for s in run["spans"]] == ["llm", "tool"]
    assert len(fake.chats) == 1

    assert client.post(f"/api/runs/{run_id}/resume").status_code == 200
    run = wait_status(client, run_id, statuses=("done", "failed"))
    assert run["status"] == "done"
    # The resumed call carries the tool result from before the pause.
    assert fake.chats[1]["messages"][-1]["role"] == "tool"
    assert [m["role"] for m in client.get("/api/messages").json()] == ["user", "assistant"]


def test_restart_pauses_running_runs(make_client, database_url):
    import psycopg

    fake = FakeOllama(replies=["hang"])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    wait_for_chats(fake, 1)
    client.__exit__(None, None, None)  # shutdown leaves the run marked running
    with psycopg.connect(database_url) as conn:
        status = conn.execute("SELECT status FROM runs WHERE id = %s", (run_id,)).fetchone()[0]
    assert status == "running"
    restarted = make_client(FakeOllama(), nodes=())
    assert restarted.get(f"/api/runs/{run_id}").json()["status"] == "paused"


def test_a_model_timeout_is_tried_again_with_a_smaller_context(make_client):
    fake = FakeOllama(replies=["timeout", say("done")])
    client = make_client(fake)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"
    assert "ReadTimeout" in run["spans"][0]["error"] and not run["spans"][1]["error"]
    assert len(fake.chats) == 2


def test_a_model_that_keeps_timing_out_fails_the_run_with_a_traced_error(make_client):
    client = make_client(FakeOllama(replies=["timeout"] * 3))
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "failed" and "ReadTimeout" in run["error"]
    assert [bool(s["error"]) for s in run["spans"]] == [True, True, True]


def test_calls_one_at_a_time_take_turns_on_equally_free_nodes(make_client):
    fake = FakeOllama(replies=[say("one"), say("two")])
    client = make_client(fake, nodes=(("gpu", "http://gpu:11434"), ("spare", "http://spare:11434")))
    nodes = []
    for text in ("a", "b"):
        run_id = client.post("/api/messages", json={"text": text}).json()["run_id"]
        run = wait_status(client, run_id)
        assert run["status"] == "done"
        nodes.append(run["spans"][0]["node"])
    assert sorted(nodes) == ["gpu", "spare"]


def test_a_model_server_context_and_parallel_can_be_changed(make_client):
    # The owner wants to set the context per server without re-adding it.
    fake = FakeOllama(replies=[say("Hi!")])
    client = make_client(fake)
    [node] = client.get("/api/llm-nodes").json()
    edit = {"num_ctx": 32768, "max_parallel": 2}
    assert client.put(f"/api/llm-nodes/{node['id']}", json=edit).is_success
    [node] = client.get("/api/llm-nodes").json()
    assert (node["num_ctx"], node["max_parallel"]) == (32768, 2)
    wait_status(client, client.post("/api/messages", json={"text": "Hi"}).json()["run_id"])
    assert fake.chats[0]["options"]["num_ctx"] == 32768  # next call
    assert 16384 < fake.chats[0]["options"]["num_predict"] <= 24576
    assert (
        client.put(f"/api/llm-nodes/{node['id']}", json={**edit, "num_ctx": 100}).status_code == 422
    )
    assert client.put("/api/llm-nodes/999", json=edit).status_code == 404


def test_a_run_shows_a_call_still_running_when_a_parallel_one_ends(make_client):
    # Run #523: six of seven queries ended, the seventh still ran, and the
    # live view said "between steps".
    import threading

    from prophet.tools import Tool

    both = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "wait", "arguments": {"slow": False}}},
            {"function": {"name": "wait", "arguments": {"slow": True}}},
        ],
    }
    fake = FakeOllama(replies=[both, say("done")])
    client = make_client(fake)
    quick_done, release = threading.Event(), threading.Event()

    async def wait(args, ctx):
        import asyncio

        if args["slow"]:
            await asyncio.to_thread(release.wait, 10)
        else:
            await asyncio.sleep(0.2)  # the slow call has started by now
            quick_done.set()
        return {"ok": True}

    async def source(project_id=None):
        params = {"type": "object", "properties": {"slow": {"type": "boolean"}}}
        return [Tool("wait", "wait", params, wait, concurrent=True)]

    client.app.state.runner.tool_source = source
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    assert quick_done.wait(10)
    time.sleep(0.3)  # the quick call has ended and saved its span
    [live] = [r for r in client.get("/api/live").json()["runs"] if r["id"] == run_id]
    assert live["activity"] and live["activity"]["kind"] == "tool"
    release.set()
    assert wait_status(client, run_id)["status"] == "done"
    assert client.app.state.runner._in_flight == {}


def test_a_trace_gives_new_calls_and_the_traces_page_hears_of_changes(make_client, monkeypatch):
    from prophet import app as core

    monkeypatch.setattr(core, "RUNS_POLL", 0.05)
    fake = FakeOllama(replies=[call("current_time"), say("It is morning.")])
    client = make_client(fake)

    with client.stream("GET", "/api/runs/events") as events:
        assert events.headers["content-type"].startswith("text/event-stream")
        run_id = client.post("/api/messages", json={"text": "What time is it?"}).json()["run_id"]
        lines = events.iter_lines()
        assert next(line for line in lines if line.startswith("event:")) == "event: change"

    spans = wait_status(client, run_id)["spans"]
    later = client.get(f"/api/runs/{run_id}?after={spans[0]['id']}").json()
    assert [s["id"] for s in later["spans"]] == [s["id"] for s in spans[1:]]
    assert client.get(f"/api/runs/{run_id}?after={spans[-1]['id']}").json()["spans"] == []


def test_the_chat_knows_what_prophet_is_and_how_memory_is_set_up(make_client):
    """A question about Prophet's abilities is answered from what it is, not from its tool
    list (trace #1579 denied search by meaning and agents with schedules)."""
    fake = FakeOllama(replies=[say("Yes."), say("Yes.")], models=("qwen:27b", "bge-m3"))
    client = make_client(fake)
    wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    system = fake.chats[0]["messages"][0]["content"]
    assert "What Prophet is" in system and "draft_agent" in system and "schedule" in system
    assert "Search by meaning is off now" in system
    assert "proposing facts: off" in system and "Auto memory: off" in system

    assert client.put("/api/settings/embed", json={"model": "bge-m3"}).is_success
    assert client.put("/api/settings/memory-propose", json={"on": True}).is_success
    wait_status(client, client.post("/api/messages", json={"text": "y"}).json()["run_id"])
    chats = [c for c in fake.chats if c["messages"][0]["role"] == "system"]
    system = chats[-1]["messages"][0]["content"]
    assert "Search by meaning is on (Embeddings model bge-m3)" in system
    assert "proposing facts: on." in system


def test_tasks_do_not_get_the_chats_self_description(make_client):
    client = make_client(FakeOllama())
    runner = client.app.state.runner
    task = asyncio.run(runner.system_prompt(None))
    chat = asyncio.run(runner.system_prompt(None, chat=True))
    assert "What Prophet is" not in task and "What Prophet is" in chat


def _program_tools(client, exit_code=0):
    from prophet.tools import Tool

    async def write(args, ctx):
        return {"path": args["path"], "created": True}

    async def run(args, ctx):
        return {"exit_code": exit_code, "output": "ok" if exit_code == 0 else "SyntaxError"}

    async def source(project_id=None):
        params = {"type": "object", "properties": {"path": {"type": "string"}}}
        cmd = {"type": "object", "properties": {"command": {"type": "string"}}}
        return [Tool("write_file", "write", params, write), Tool("run_command", "run", cmd, run)]

    client.app.state.runner.tool_source = source


def test_an_answer_after_a_program_written_and_never_run_goes_back_once(make_client):
    fake = FakeOllama(
        replies=[
            call("write_file", path="/w/rename.py"),
            say("The script is ready."),
            call("run_command", command="python3 /w/rename.py --dry-run"),
            say("Ran it: it works."),
        ]
    )
    client = make_client(fake)
    _program_tools(client)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"
    sent_back = fake.chats[2]["messages"][-1]
    assert (
        sent_back["role"] == "user" and "/w/rename.py and have not run it" in sent_back["content"]
    )
    assert client.get("/api/messages").json()[-1]["content"] == "Ran it: it works."


def test_a_program_run_after_its_last_change_or_a_text_file_is_not_sent_back(make_client):
    from prophet.agent import _not_run

    def tool(name, content):
        return {"role": "tool", "tool_name": name, "content": content}

    def calls(*names):
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": n, "arguments": {"path": p}}} for n, p in names],
        }

    wrote = tool("write_file", '{"path": "/w/a.py"}')
    ran = tool("run_command", '{"exit_code": 0, "output": ""}')
    failed = tool("run_command", '{"exit_code": 1, "output": "boom"}')
    assert _not_run([calls(("write_file", "/w/a.py")), wrote]) == "/w/a.py"
    assert _not_run([calls(("write_file", "/w/a.py"), ("run_command", "/w")), wrote, ran]) is None
    assert _not_run([calls(("write_file", "/w/a.py"), ("run_command", "/w")), wrote, failed])
    notes = tool("write_file", '{"path": "/w/notes.md"}')
    assert _not_run([calls(("write_file", "/w/notes.md")), notes]) is None
    shadow = tool("write_file", '{"shadow": true, "would_create": "/w/a.py"}')
    assert _not_run([calls(("write_file", "/w/a.py")), shadow]) is None


def test_the_plan_stays_in_view_and_goes_into_a_new_generation(make_client):
    items = [
        {"text": "write rename.py", "status": "done"},
        {"text": "run it on 3 photos", "status": "doing"},
    ]
    fake = FakeOllama(
        replies=[
            call("plan", items=items),
            call("current_time"),
            say("Legacy: " + "the script is written, the test run is still to do. " * 6),
            say("All renamed."),
        ]
    )
    client = make_client(fake)
    assert client.put(
        "/api/settings/limits", json={"chat_steps": 2, "check_generations": 2}
    ).is_success
    run_id = client.post("/api/messages", json={"text": "rename my photos"}).json()["run_id"]
    run = wait_status(client, run_id)
    assert run["status"] == "done"
    assert "1 of 2 done" in run["spans"][1]["output"]["note"]
    listed = "1. [done] write rename.py\n2. [doing] run it on 3 photos"
    # The next call sees it as the plan tool's result: the instructions stay the
    # same from call to call, so the model server reuses the prompt it read.
    assert fake.chats[1]["messages"][0]["content"] == fake.chats[0]["messages"][0]["content"]
    assert listed not in fake.chats[1]["messages"][0]["content"]
    assert "write rename.py" in fake.chats[1]["messages"][-1]["content"]
    # A new generation shows it at the end of its instructions.
    assert listed in fake.chats[3]["messages"][0]["content"]
    assert "generation 2" in fake.chats[3]["messages"][-1]["content"]


def test_a_bad_plan_is_refused_with_how_to_write_it(make_client):
    fake = FakeOllama(
        replies=[
            call("plan", items=[{"text": "x", "status": "maybe"}]),
            call("plan", items=[]),
            say("OK."),
        ]
    )
    client = make_client(fake)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    errors = [s["error"] for s in run["spans"] if s["kind"] == "tool"]
    assert "status: one of todo, doing, done" in errors[0]
    assert "1 to 12" in errors[1]


def test_a_call_cut_by_the_answer_limit_is_told_so(make_client):
    """1.2.12: start_task's arguments cut at 1024 tokens came as null, and
    "arguments must be an object" alone made the model send it again."""
    cut = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "start_task", "arguments": None}}],
    }
    fake = FakeOllama(replies=[cut, say("ok")])
    fake.done_reasons = ["length"]
    client = make_client(fake)
    wait_status(
        client, client.post("/api/messages", json={"text": "make it a task"}).json()["run_id"]
    )
    told = fake.chats[1]["messages"][-1]
    assert told["role"] == "tool" and "hit its length limit" in told["content"]
