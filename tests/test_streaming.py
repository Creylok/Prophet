"""A chat's answer is shown while the model writes it (Prophet_v2#277)."""

import json

from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet.llm.pool import _join_anthropic, _join_openai

ANSWER = "The report is ready: three carriers lost routes this week, and one came back."


def events(client, run_id) -> list[tuple[str, dict]]:
    out, kind = [], None
    with client.stream("GET", f"/api/runs/{run_id}/text") as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                out.append((kind, json.loads(line[6:])))
                if kind == "end":
                    break
    return out


def test_the_chat_answer_comes_in_pieces_and_then_as_the_saved_message(make_client):
    fake = FakeOllama(replies=[call("current_time"), say(ANSWER)])
    fake.stream_delay = 0.05
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "how is it going?"}).json()["run_id"]
    got = events(client, run_id)
    texts = [d["text"] for k, d in got if k == "text"]
    assert len(texts) >= 2, got  # it grew piece by piece
    assert all(ANSWER.startswith(t) for t in texts) and texts[-1] != texts[0]
    assert got[-1][0] == "end"
    assert wait_status(client, run_id)["status"] == "done"
    assert client.get("/api/messages").json()[-1]["content"] == ANSWER
    assert fake.streamed == 2  # the call with the tool call came as a stream too
    # A run that has ended says so at once.
    assert events(client, run_id) == [("end", {})]


def test_streamed_tool_calls_and_usage_are_put_together():
    openai = _join_openai(
        [
            {"choices": [{"delta": {"content": "Look"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"name": "f", "arguments": '{"a"'}}
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]}}
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
        ]
    )
    assert openai["choices"][0]["message"] == {
        "role": "assistant",
        "content": "Look",
        "tool_calls": [{"function": {"name": "f", "arguments": '{"a": 1}'}}],
    }
    assert openai["choices"][0]["finish_reason"] == "tool_calls"
    assert openai["usage"]["completion_tokens"] == 2
    claude = _join_anthropic(
        [
            {"type": "message_start", "message": {"model": "m", "usage": {"input_tokens": 9}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "hm"},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "s"},
            },
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "t", "name": "f", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"a": '},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": "1}"},
            },
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 4},
            },
        ]
    )
    assert claude["content"] == [
        {"type": "thinking", "thinking": "hm", "signature": "s"},
        {"type": "tool_use", "id": "t", "name": "f", "input": {"a": 1}},
    ]
    assert claude["stop_reason"] == "tool_use"
    assert claude["usage"] == {"input_tokens": 9, "output_tokens": 4}


def test_one_local_answer_takes_at_most_three_quarters_of_the_context():
    """#19: a runaway answer stops and comes back cut, instead of a 10-minute wait;
    a long good one (task #114: 43,600 tokens of 64k) still fits."""
    from prophet.llm.pool import STREAM_TIMEOUT, output_max

    assert output_max(65536) == 49152 > 43600
    assert output_max(16384) == 12288 and output_max(1024) == 1024
    assert STREAM_TIMEOUT.read < 600


def test_a_local_answer_stops_where_the_context_runs_out():
    """1.2.5, task #114: a long prompt leaves less than three quarters for the answer."""
    from prophet.llm.pool import output_max, prompt_tokens

    assert output_max(65536, 30_000) == 65536 - 30_000 - 512
    assert output_max(65536, 500) == 49152  # a short prompt: three quarters
    assert output_max(16384, 50_000) == 1024  # never less than this
    picture = [{"role": "user", "content": "look", "images": ["A" * 100_000]}]
    assert 1000 < prompt_tokens(picture) < 2000  # a picture counts as PICTURE_TOKENS
    assert prompt_tokens([{"role": "user", "content": "x" * 2000}]) > 1000
    # 1.2.12: a picture's data as it rides to a server (base64) is not text: a
    # chat with one picture got only 1024 tokens to answer, and start_task was cut.
    sent = [{"role": "user", "content": "look", "_image_data": [{"data": "A" * 400_000}]}]
    assert 1000 < prompt_tokens(sent) < 2000
    assert output_max(131072, prompt_tokens(sent)) > 90_000
