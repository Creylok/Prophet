"""A scripted Ollama for tests, served through httpx.MockTransport."""

import asyncio
import hashlib
import json
import re
import threading

import httpx

COMBINE_MARK = "You combine these results into one answer"
JUDGE_MARK = "You check ONE step of a data analysis task"
EXTRACT_MARK = "Fill the form for this one file"
SPOT_MARK = "Check one row against its file"
PASS = '{"answers": {"Q1": "yes", "Q2": "yes", "Q3": "yes"}, "problems": [], "verdict": "pass"}'


class FakeOllama:
    """Each /api/chat call takes the next scripted reply.

    A reply is a message dict, "hang" to block until the request is
    cancelled, or "gate" to wait for `gate` to be set and then use the
    next reply. `down` hosts refuse connections. `plans` are the replies to
    a task's planner, taken apart from the others, for tests where a chat
    and the task it starts call the model at the same time.

    A task's combine step is answered with `combine` and kept in
    `combines`, apart from `chats` and the scripted replies, so tests about
    other steps need not script it. `combine=None` scripts it like any step.
    The step judge after each check is answered the same way: with the next
    of `judges` while there are any, then with a pass; its calls are kept in
    `judged`. `judge=None` scripts it like any step.
    A General task's call that fills its form for one file, or checks one
    row against its file, is answered by `extract(prompt)` when it is given,
    and kept in `extracts`.
    """

    def __init__(
        self,
        models=("qwen:27b",),
        replies=(),
        plans=(),
        combine="Result: the steps' results, combined.",
        judge=PASS,
        judges=(),
        extract=None,
    ):
        self.models = list(models)
        self.replies = list(replies)
        self.plans = list(plans)
        self.combine = combine
        self.combines: list[dict] = []
        self.judge = judge
        self.judges = list(judges)
        self.judged: list[dict] = []
        self.extract = extract
        self.extracts: list[dict] = []
        self.down: set[str] = set()
        self.chats: list[dict] = []
        self.gate = threading.Event()
        self.streamed = 0  # chat calls asked as a stream
        self.stream_delay = 0.0  # seconds between the pieces of a streamed reply
        self.done_reasons: list[str] = []  # for the next replies; "stop" after them
        self.loaded: list[dict] | None = []  # what /api/ps reports; None answers 500
        self.no_ps: set[str] = (
            set()
        )  # hosts without /api/ps (404), like most OpenAI-compatible servers
        self.ps_asked: list[str] = []  # the hosts /api/ps was asked of
        self.headers: list[dict] = []  # of the OpenAI-compatible calls, to check the key
        self.embeds: list[dict] = []  # /api/embed and /v1/embeddings calls
        self.heard = "Привет, Пророк."  # what /v1/audio/transcriptions hears in any sound
        self.transcribed: list[bytes] = []  # the multipart bodies sent there
        self.meaning: dict[str, int] = {}  # word -> one of the 16 dimensions, for "same meaning"
        self.blind: set[str] = set()  # models /api/show says cannot see pictures

    def vector(self, text: str) -> list[float]:
        """A bag of words in 16 dimensions: words that share a dimension mean the same."""
        v = [0.0] * 16
        for word in re.findall(r"\w+", text.lower()):
            dim = self.meaning.get(word)
            if dim is None:
                dim = int(hashlib.md5(word.encode()).hexdigest(), 16) % 16
            v[dim] += 1.0
        return v if any(v) else [1.0] + [0.0] * 15

    def _judged(self, body: dict) -> dict | None:
        """The step judge's reply when this call is the judge's, else None."""
        if self.judge is None or JUDGE_MARK not in json.dumps(body.get("messages", [])):
            return None
        self.judged.append(body)
        return say(self.judges.pop(0) if self.judges else self.judge)

    async def handler(self, request: httpx.Request) -> httpx.Response:
        """A streamed chat call (`"stream": true`) gets the same reply as a
        whole one, cut into the server's own stream: Ollama's lines of JSON,
        the OpenAI-compatible or the Anthropic Server-Sent Events."""
        response = await self._handle(request)
        if request.method != "POST" or response.status_code != 200:
            return response
        try:
            asked = json.loads(request.content)
        except ValueError:
            return response
        if not (isinstance(asked, dict) and asked.get("stream")):
            return response
        self.streamed += 1
        whole = json.loads(response.content)
        path = request.url.path
        if path == "/api/chat":
            lines = _ollama_stream(whole)
        elif path == "/v1/chat/completions":
            lines = _openai_stream(whole)
        elif path == "/v1/messages":
            lines = _anthropic_stream(whole)
        else:
            return response
        if not self.stream_delay:
            return httpx.Response(200, content="".join(lines).encode())

        async def slowly():
            for line in lines:
                await asyncio.sleep(self.stream_delay)
                yield line.encode()

        return httpx.Response(200, content=slowly())

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host in self.down:
            raise httpx.ConnectError("refused", request=request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.models]})
        if request.url.path == "/api/show":
            model = json.loads(request.content)["model"]
            caps = ["completion", "tools"] + ([] if model in self.blind else ["vision"])
            return httpx.Response(200, json={"capabilities": caps})
        if request.url.path == "/api/ps":
            self.ps_asked.append(request.url.host)
            if request.url.host in self.no_ps:
                return httpx.Response(404)
            if self.loaded is None:
                return httpx.Response(500)
            return httpx.Response(200, json={"models": self.loaded})
        if request.url.path == "/v1/audio/transcriptions":
            self.transcribed.append(request.read())
            return httpx.Response(200, json={"text": f" {self.heard} "})
        if request.url.path in ("/api/embed", "/v1/embeddings"):
            body = json.loads(request.content)
            self.embeds.append({"host": request.url.host, "path": request.url.path, **body})
            vectors = [self.vector(t) for t in body["input"]]
            if request.url.path == "/v1/embeddings":
                data = [{"index": i, "embedding": v} for i, v in enumerate(vectors)]
                return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 7}})
            return httpx.Response(200, json={"embeddings": vectors, "prompt_eval_count": 7})
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            if self.combine is not None and COMBINE_MARK in json.dumps(body["messages"][1:2]):
                self.combines.append(body)
                return httpx.Response(
                    200,
                    json={
                        "message": say(self.combine),
                        "prompt_eval_count": 10,
                        "eval_count": 5,
                        "eval_duration": 50_000_000,
                        "done_reason": "stop",
                    },
                )
            judged = self._judged(body)
            prompt = body["messages"][-1]["content"] if body.get("messages") else ""
            marked = EXTRACT_MARK in str(prompt) or SPOT_MARK in str(prompt)
            if judged is None and self.extract is not None and marked:
                self.extracts.append(body)
                judged = say(self.extract(prompt))
            if judged is not None:
                return httpx.Response(
                    200,
                    json={
                        "message": judged,
                        "prompt_eval_count": 10,
                        "eval_count": 5,
                        "eval_duration": 50_000_000,
                        "done_reason": "stop",
                    },
                )
            self.chats.append({"host": request.url.host, **body})
            planner = self.plans and "Make a plan" in json.dumps(body["messages"])
            reply = (self.plans if planner else self.replies).pop(0)
            if reply == "timeout":
                raise httpx.ReadTimeout("slow", request=request)
            if reply == "hang":
                await asyncio.sleep(3600)
            if reply == "gate":
                await asyncio.to_thread(self.gate.wait, 10)
                reply = self.replies.pop(0)
            reason = self.done_reasons.pop(0) if self.done_reasons else "stop"
            return httpx.Response(
                200,
                json={
                    "message": reply,
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                    "eval_duration": 50_000_000,  # ns: 5 tokens in 50 ms = 100 tokens/s
                    "done_reason": reason,
                },
            )
        if request.url.path == "/v1/models":  # the OpenAI-compatible API (llama.cpp)
            self.headers.append(dict(request.headers))
            return httpx.Response(200, json={"data": [{"id": m} for m in self.models]})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            self.headers.append(dict(request.headers))
            reply = self._judged(body)
            if reply is None:
                self.chats.append({"host": request.url.host, "api": "openai", **body})
                reply = self.replies.pop(0)
            reason = self.done_reasons.pop(0) if self.done_reasons else "stop"
            message = {"role": "assistant", "content": reply.get("content") or None}
            if reply.get("tool_calls"):
                message["tool_calls"] = [
                    {
                        "id": f"srv_{i}",
                        "type": "function",
                        "function": {
                            "name": c["function"]["name"],
                            "arguments": json.dumps(c["function"]["arguments"]),
                        },
                    }
                    for i, c in enumerate(reply["tool_calls"])
                ]
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": message, "finish_reason": reason}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        if request.url.path == "/v1/messages":  # the Anthropic API
            body = json.loads(request.content)
            self.headers.append(dict(request.headers))
            reply = self._judged(body)
            if reply is None:
                self.chats.append({"host": request.url.host, "api": "anthropic", **body})
                reply = self.replies.pop(0)
            if reply == "refusal":
                return httpx.Response(
                    200,
                    json={
                        "content": [],
                        "stop_reason": "refusal",
                        "stop_details": {"type": "refusal", "category": "cyber"},
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                )
            n = len(self.chats)
            content = [{"type": "thinking", "thinking": "", "signature": f"sig{n}"}]
            if reply.get("content"):
                content.append({"type": "text", "text": reply["content"]})
            for i, c in enumerate(reply.get("tool_calls") or []):
                content.append(
                    {
                        "type": "tool_use",
                        "id": f"toolu_srv{n}_{i}",
                        "name": c["function"]["name"],
                        "input": c["function"]["arguments"],
                    }
                )
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "content": content,
                    "stop_reason": "tool_use" if reply.get("tool_calls") else "end_turn",
                    "usage": {
                        "input_tokens": 4,
                        "cache_read_input_tokens": 5,
                        "cache_creation_input_tokens": 1,
                        "output_tokens": 5,
                    },
                },
            )
        return httpx.Response(404)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


def _pieces(text: str) -> list[str]:
    """A text in a few pieces, as a model writes it."""
    return [text[i : i + 7] for i in range(0, len(text), 7)] if text else []


def _ollama_stream(whole: dict) -> list[str]:
    message = whole.get("message") or {}
    out = [
        json.dumps({"message": {"role": "assistant", "content": p}, "done": False}) + "\n"
        for p in _pieces(message.get("content") or "")
    ]
    last = {k: v for k, v in whole.items() if k != "message"}
    rest = {k: v for k, v in message.items() if k != "content"}
    out.append(json.dumps({**last, "message": {**rest, "content": ""}, "done": True}) + "\n")
    return out


def _sse(data: dict, event: str | None = None) -> str:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data)}\n\n"


def _openai_stream(whole: dict) -> list[str]:
    choice = whole["choices"][0]
    message = choice.get("message") or {}
    out = [
        _sse({"choices": [{"delta": {"content": p}}]})
        for p in _pieces(message.get("content") or "")
    ]
    for i, c in enumerate(message.get("tool_calls") or []):
        args = c["function"]["arguments"]
        half = len(args) // 2
        first = {
            "index": i,
            "id": c.get("id"),
            "function": {"name": c["function"]["name"], "arguments": args[:half]},
        }
        out.append(_sse({"choices": [{"delta": {"tool_calls": [first]}}]}))
        out.append(
            _sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": i, "function": {"arguments": args[half:]}}]
                            }
                        }
                    ]
                }
            )
        )
    out.append(_sse({"choices": [{"delta": {}, "finish_reason": choice.get("finish_reason")}]}))
    out.append(_sse({"choices": [], "usage": whole.get("usage")}))
    return [*out, "data: [DONE]\n\n"]


def _anthropic_stream(whole: dict) -> list[str]:
    usage = whole.get("usage") or {}
    start = {k: v for k, v in whole.items() if k not in ("content", "stop_reason", "usage")}
    out = [
        _sse(
            {
                "type": "message_start",
                "message": {**start, "content": [], "usage": {**usage, "output_tokens": 1}},
            },
            "message_start",
        )
    ]
    for i, b in enumerate(whole.get("content") or []):
        kind = b["type"]
        empty = {
            "thinking": {"type": "thinking", "thinking": ""},
            "text": {"type": "text", "text": ""},
        }.get(kind)
        if kind == "tool_use":
            empty = {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}
        out.append(
            _sse(
                {"type": "content_block_start", "index": i, "content_block": empty},
                "content_block_start",
            )
        )
        if kind == "text":
            for p in _pieces(b["text"]):
                out.append(
                    _sse(
                        {
                            "type": "content_block_delta",
                            "index": i,
                            "delta": {"type": "text_delta", "text": p},
                        },
                        "content_block_delta",
                    )
                )
        elif kind == "thinking":
            out.append(
                _sse(
                    {
                        "type": "content_block_delta",
                        "index": i,
                        "delta": {"type": "signature_delta", "signature": b.get("signature", "")},
                    },
                    "content_block_delta",
                )
            )
        elif kind == "tool_use":
            raw = json.dumps(b["input"])
            for part in (raw[: len(raw) // 2], raw[len(raw) // 2 :]):
                out.append(
                    _sse(
                        {
                            "type": "content_block_delta",
                            "index": i,
                            "delta": {"type": "input_json_delta", "partial_json": part},
                        },
                        "content_block_delta",
                    )
                )
        out.append(_sse({"type": "content_block_stop", "index": i}, "content_block_stop"))
    delta = {"stop_reason": whole.get("stop_reason")}
    if whole.get("stop_details"):
        delta["stop_details"] = whole["stop_details"]
    out.append(
        _sse(
            {
                "type": "message_delta",
                "delta": delta,
                "usage": {"output_tokens": usage.get("output_tokens", 0)},
            },
            "message_delta",
        )
    )
    out.append(_sse({"type": "message_stop"}, "message_stop"))
    return out


def say(text):
    return {"role": "assistant", "content": text}


def call(name, **arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }
