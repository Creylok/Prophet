"""Long runs are shrunk to fit the model's context; empty answers are not answers."""

import json

from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet import context
from prophet.tools import Tool


def result(query_id, rows=200):
    view = {
        "query_id": query_id,
        "row_count": rows,
        "columns": ["ani", "calls"],
        "rows": [[16070000000 + i, i] for i in range(25)],
    }
    return {"role": "tool", "tool_name": "mac__clickhouse_query", "content": json.dumps(view)}


def sql_call(text):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "mac__clickhouse_query", "arguments": {"sql": text}}}],
    }


SQL = "WITH base AS (SELECT ani, toDate(in_callstart_time) AS d " + "x" * 2000 + ") SELECT 1"


def long_run():
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "old question " * 200},
        {"role": "assistant", "content": "old answer " * 200},
        {"role": "user", "content": "Find early signs of CID degradation"},
    ]
    for i in range(1, 9):
        messages += [sql_call(SQL), result(i)]
    return messages


def test_short_messages_are_left_alone():
    messages = long_run()[:4]
    assert context.fit(messages, 10**6) is messages


def test_a_long_run_is_shrunk_oldest_first_and_keeps_the_question():
    messages = long_run()
    before = json.dumps(messages)
    out = context.fit(messages, 12000)
    assert context.size(out) <= 12000
    assert json.dumps(messages) == before  # the run's own messages are untouched
    assert out[0]["content"] == "rules"
    assert out[1]["content"] == "Find early signs of CID degradation"  # earlier chat dropped
    stubs = [json.loads(m["content"]) for m in out if m["role"] == "tool"]
    # Old results keep their query number and a few rows; the last two stay whole.
    assert stubs[0]["query_id"] == 1 and len(stubs[0]["rows"]) == 3 and "#1" in stubs[0]["note"]
    assert len(stubs[-1]["rows"]) == 25 and len(stubs[-2]["rows"]) == 25
    assert len(out) == len(messages) - 2


def test_the_run_s_question_is_kept_when_the_run_adds_user_turns():
    # Task #26: a step asked for its result again ("Tools are no longer
    # available...") lost its own prompt, the goal, and answered another one.
    messages = long_run()[:1] + long_run()[3:] + [{"role": "user", "content": "Write the result."}]
    lost = context.fit(messages, 6000)
    assert all(m["content"] != "Find early signs of CID degradation" for m in lost)
    kept = context.fit(messages, 6000, question=1)
    assert kept[1]["content"] == "Find early signs of CID degradation"
    assert kept[-1]["content"] == "Write the result." and context.size(kept) <= 6000
    # A question that is not a user message is ignored.
    assert context.fit(messages, 6000, question=2) == lost


def test_a_tool_result_is_not_left_without_its_call():
    messages = long_run()
    messages[1:3] = [sql_call(SQL), result(99)]  # earlier: a call and its result
    out = context.fit(messages, 12000)
    assert out[1]["content"] == "Find early signs of CID degradation"


def test_when_results_are_not_enough_old_sql_is_cut_too():
    out = context.fit(long_run(), 6000)
    sqls = [m["tool_calls"][0]["function"]["arguments"]["sql"] for m in out if m.get("tool_calls")]
    # Hidden whole, not cut: a cut prefix ending in an ellipsis was copied back as SQL.
    assert all(s.startswith("[hidden to save space") and "SELECT" not in s for s in sqls[:-1])
    assert sqls[-1] == SQL


def test_the_model_gets_a_shrunk_copy_and_the_run_keeps_everything(make_client, monkeypatch):
    monkeypatch.setattr(context, "SHARE", 0.05)  # a tiny window: 8192 * 0.05 * 2.5 chars
    big = "y" * 3000
    fake = FakeOllama(
        replies=[call("echo", text=big), call("echo", text=big), call("echo", text=big), say("ok")]
    )
    client = make_client(fake)

    async def echo(args, ctx):
        return {"text": args["text"]}

    async def source(project_id=None):
        params = {"type": "object", "properties": {"text": {"type": "string"}}}
        return [Tool("echo", "echo", params, echo)]

    client.app.state.runner.tool_source = source
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"
    last = fake.chats[-1]["messages"]
    assert context.size(last) < context.size(run_messages(client, run["id"]))
    assert any("shortened" in m["content"] for m in last if m["role"] == "tool")
    assert last[0]["role"] == "system" and last[1]["content"] == "x"


def run_messages(client, run_id):
    db = client.app.state.runner.db

    async def get():
        async with db.connection() as conn:
            row = await (
                await conn.execute("SELECT state FROM runs WHERE id = %s", (run_id,))
            ).fetchone()
        return row["state"]["messages"]

    return client.portal.call(get)


def test_an_empty_answer_gets_one_more_chance(make_client):
    fake = FakeOllama(replies=[say(""), say("Done.")])
    client = make_client(fake)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"
    assert "empty" in fake.chats[1]["messages"][-1]["content"]
    assert client.get("/api/messages").json()[-1]["content"] == "Done."


def test_after_an_empty_answer_on_a_full_context_the_history_is_halved(make_client, monkeypatch):
    monkeypatch.setattr(context, "SHARE", 0.4)  # about 8000 characters of history
    big = "y" * 3000
    fake = FakeOllama(replies=[call("echo", text=big)] * 3 + [say(""), say("Done.")])
    client = make_client(fake)

    async def echo(args, ctx):
        return {"text": args["text"]}

    async def source(project_id=None):
        params = {"type": "object", "properties": {"text": {"type": "string"}}}
        return [Tool("echo", "echo", params, echo)]

    client.app.state.runner.tool_source = source
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"
    empty, again = fake.chats[-2]["messages"], fake.chats[-1]["messages"]
    # The model thought itself out of room: the next call leaves it more.
    assert context.size(again) < context.size(empty) * 0.75
    assert again[-1]["role"] == "user" and "empty" in again[-1]["content"]


def test_two_empty_answers_end_the_run_with_what_was_found(make_client):
    fake = FakeOllama(replies=[say(""), say("  "), say("Found only part.")])
    client = make_client(fake)
    assert client.put("/api/settings/limits", json={"check_generations": 1}).is_success
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "failed" and "no complete answer" in run["error"]
    assert fake.chats[-1]["tools"] == []
    assert client.get("/api/messages").json()[-1]["content"] == "Found only part."


def test_the_ratio_follows_what_the_model_counted():
    sent = [{"role": "user", "content": "x" * 3000}]
    assert context.measured(sent, None, 16384, 2.0) == 2.0
    assert 2.5 < context.measured(sent, 1000, 16384, 2.0) < 3.1
    assert context.measured(sent, 16384, 16384, 2.0) == 1.4  # the prompt was cut
    assert context.measured(sent, 1, 16384, 2.0) == 4.0


def test_a_cut_off_answer_is_asked_again(make_client):
    cut = {"role": "assistant", "content": "503 is the most specif"}
    fake = FakeOllama(replies=[cut, say("In short: 503 does not lead.")])
    fake.done_reasons = ["length"]
    client = make_client(fake)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"
    assert "cut off" in fake.chats[1]["messages"][-1]["content"]
    assert client.get("/api/messages").json()[-1]["content"] == "In short: 503 does not lead."
    # The rewrite has no tools: it cannot ask the owner about the cut (task #76).
    assert fake.chats[0].get("tools") and not fake.chats[1].get("tools")


def test_a_cut_answer_while_writing_files_keeps_the_tools(make_client):
    """Task #114: the fix step thought until its answer was cut, and the call
    after it had no tools, so it only described the edit it never made."""
    cut = {"role": "assistant", "content": "Let me think about the middle snake"}
    fake = FakeOllama(
        replies=[
            call("write_file", node="mac", path="/w/d.py", text="x"),
            cut,
            say("Done."),
        ]
    )
    fake.done_reasons = ["stop", "length"]
    client = make_client(fake)
    run = wait_status(client, client.post("/api/messages", json={"text": "x"}).json()["run_id"])
    assert run["status"] == "done"
    said = fake.chats[2]["messages"][-1]["content"]
    assert "one small change at a time with edit_file" in said
    assert "edit_file" in {t["function"]["name"] for t in fake.chats[2]["tools"]}


def test_a_command_output_is_cut_to_its_share_keeping_more_of_the_end():
    output = "start\n" + "x" * 50_000 + "\nTraceback: NameError"
    tool = {
        "role": "tool",
        "tool_name": "run_command",
        "content": json.dumps({"exit_code": 1, "output": output}),
    }
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, tool]
    sent = context.fit(messages, 72_000)
    data = json.loads(sent[-1]["content"])
    assert data["exit_code"] == 1
    assert data["output"].startswith("start") and data["output"].endswith("NameError")
    assert "characters not shown" in data["output"]
    assert len(data["output"]) < 0.08 * 72_000 + 300
    # Only the copy sent is cut; the run keeps the whole output.
    assert json.loads(messages[-1]["content"])["output"] == output


def test_other_tool_results_and_short_outputs_are_left_alone():
    long_sql = {"role": "tool", "tool_name": "query", "content": json.dumps({"output": "y" * 9000})}
    short = {"role": "tool", "tool_name": "run_command", "content": json.dumps({"output": "ok"})}
    messages = [{"role": "user", "content": "q"}, long_sql, short]
    assert context.fit(messages, 72_000) is messages


def _prefix(a: list[dict], b: list[dict]) -> int:
    """How many messages two calls share from the start."""
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def test_a_long_run_cuts_rarely_and_in_big_steps_so_the_prompt_is_reused():
    """Once over its room, a run's calls grow one prompt for a while instead of
    stubbing one more old result on every step (llama.cpp re-read 27k tokens a step)."""
    messages = long_run()
    limit = context.size(messages) * 3 // 4
    window = context.Window()
    sent = [window.fit(messages, limit, question=3)]
    for i in range(9, 30):
        messages += [sql_call(SQL), result(i)]
        sent.append(window.fit(messages, limit, question=3))
    assert all(context.size(s) <= limit for s in sent)
    changed = [i for i in range(1, len(sent)) if _prefix(sent[i - 1], sent[i]) < len(sent[i - 1])]
    # A cut now and then, each far enough to leave room for several more steps.
    assert 1 <= len(changed) <= len(sent) // 3
    assert window.cuts == len(changed) + 1
    # Between cuts each call starts with the whole previous call.
    for i in range(1, len(sent)):
        if i not in changed:
            assert sent[i][: len(sent[i - 1])] == sent[i - 1]
    # The plain fit cuts just enough, so its prompt changes on almost every call.
    plain = [context.fit(messages[: 4 + 2 * n], limit, question=3) for n in range(8, 30)]
    slid = [i for i in range(1, len(plain)) if _prefix(plain[i - 1], plain[i]) < len(plain[i - 1])]
    assert len(slid) > 2 * len(changed)


def test_the_window_keeps_the_question_the_last_results_and_short_runs_whole():
    messages = long_run()
    window = context.Window()
    assert window.fit(messages, 10**6, question=3) is messages
    assert window.cuts == 0
    out = window.fit(messages, 12000, question=3)
    assert out[0]["content"] == "rules"
    assert out[1]["content"] == "Find early signs of CID degradation"
    assert out[-1] == messages[-1] and out[-3] == messages[-3]  # the last two results
    assert "shortened to save space" in out[3]["content"]
    assert context.HIDDEN.split(":")[0] in json.dumps(out[2])


def test_a_long_command_output_is_cut_the_same_way_whatever_the_measured_room():
    output = "line\n" * 20000
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "build it"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_command"}}]},
        {"role": "tool", "tool_name": "run_command", "content": json.dumps({"output": output})},
    ]
    window = context.Window()
    first = window.fit(messages, 70_000, question=1, outputs=72_000)
    second = window.fit(messages, 66_000, question=1, outputs=72_000)
    assert first == second
