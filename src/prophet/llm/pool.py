"""A pool of model servers: Ollama, a server with the OpenAI-compatible API,
or the Anthropic API (Claude).

Each node serves some models and can run `max_parallel` requests at once.
A request goes to a healthy node that has the model and a free slot. If a
node cannot be reached, it is marked down for a while and the request
moves to the next node.

The agent keeps its messages in Ollama's shape (tool call arguments as
objects, tool results without call ids). An "openai" node (llama.cpp's
llama-server, vLLM, LM Studio) gets them converted, and its reply is
converted back, so the rest of the core never sees the difference. Such a
server sets its context size itself (llama-server -c), so the node's
num_ctx must match it; llama-server needs --jinja for tool calls.

An "anthropic" node is the Claude API. Its num_ctx is not the model's window
(1M tokens) but how much of it Prophet may fill, which is what a call costs.
Claude thinks before it answers; the thinking blocks come back with the
reply, ride along in the run's messages under "_thinking" and go back
unchanged on the next call. When Prophet has shortened the history, the API
drops the blocks it can no longer check instead of refusing the call.

Pictures ride on a message under "_image_data": [{"media_type", "data"}]
(base64, put there just before the call by `prophet/images.py`). Ollama gets
them as the message's "images", an OpenAI-compatible server as image_url
parts, the Anthropic API as image blocks. Whether a model can see them is
asked of Ollama (/api/show capabilities); the other servers are assumed to.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from prophet import spend
from prophet.vault import VaultError

DOWN_FOR = 30.0  # seconds a node is skipped after a connection failure
MODELS_TTL = 60.0  # seconds a node's model list is cached
LOADED_TTL = 5.0  # seconds a node's loaded models (/api/ps) are cached, for Live
NO_PS_TTL = 600.0  # seconds before an OpenAI-compatible server without /api/ps is asked again
TIMEOUT = httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=5.0)
# A local model's answer always comes as a stream (#19): a call waits at most
# STALL seconds for the next piece (the first one after reading the prompt), not
# 600 for the whole answer, and an answer that keeps going stops at three
# quarters of the context (thinking included): it comes back cut, and the run
# asks for a shorter one (agent.CUT_ANSWER). Task #114: two 10-minute calls in
# a row gave nothing, and a good one took 43,600 tokens (8 min) of a 64k context.
STALL = 300.0
STREAM_TIMEOUT = httpx.Timeout(connect=5.0, read=STALL, write=30.0, pool=5.0)
# The answer also stops where the context runs out (1.2.5, task #114): a long
# prompt and three quarters of the context for the answer do not both fit, and
# a server that shifts the context would drop the prompt's start mid-answer.
# The prompt's tokens are guessed from its characters, on the high side for
# text (Russian, code) and nearer the truth for the tools' English schemas.
OUTPUT_SHARE = 0.75
TEXT_CHARS_PER_TOKEN = 2.0
SCHEMA_CHARS_PER_TOKEN = 4.0
PICTURE_TOKENS = 1500  # what one picture is guessed to take of a prompt
OUTPUT_MARGIN = 512


def prompt_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    """A guess of a prompt's tokens; Claude's thinking left out, a picture as
    PICTURE_TOKENS (its base64 counted as text made a chat with one picture
    look past any context, so its answers got only 1024 tokens: start_task
    cut mid-JSON three times)."""
    skip = ("images", "_thinking", "_image_data")
    text = [{k: v for k, v in m.items() if k not in skip} for m in messages]
    chars = len(json.dumps(text, ensure_ascii=False))
    pictures = sum(len(m.get("_image_data") or m.get("images") or []) for m in messages)
    return int(
        chars / TEXT_CHARS_PER_TOKEN
        + pictures * PICTURE_TOKENS
        + len(json.dumps(tools or [])) / SCHEMA_CHARS_PER_TOKEN
    )


def output_max(num_ctx: int, prompt: int = 0) -> int:
    """Tokens one answer of a local model may take: three quarters of the
    context, and no more than the prompt (`prompt` tokens) leaves."""
    left = num_ctx - prompt - OUTPUT_MARGIN
    return max(1024, min(int(num_ctx * OUTPUT_SHARE), left))


ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_BETAS = "thinking-binding-controls-2026-08-01,server-side-fallback-2026-07-01"
ANTHROPIC_MAX_TOKENS = 16000  # one answer, thinking included
ANTHROPIC_EFFORT = "high"
# Models that may hand a refused request to another Claude model on the server.
ANTHROPIC_FALLBACK = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")
# Message keys no server gets as they are: Claude's thinking (the Anthropic API
# only), where a message's pictures are, and their data (turned into each
# server's own form).
PRIVATE_KEYS = ("_thinking", "_images", "_image_data")


def chain(model: str) -> list[str]:
    """The models of a choice in order: "qwen3.8:27b, claude-sonnet-5-5" is
    the first, then the second when no server has the first."""
    out: list[str] = []
    for name in model.split(","):
        name = name.strip()
        if name and name not in out:
            out.append(name)
    return out or [model]


class LLMError(Exception):
    """The model call failed in a way the caller should see."""


class NoNodeAvailable(LLMError):
    pass


@dataclass
class Node:
    id: int
    name: str
    base_url: str
    num_ctx: int
    max_parallel: int
    kind: str = "ollama"
    secret: bytes | None = None
    enabled: bool = True
    off_models: list[str] = field(default_factory=list)  # switched off by the owner
    prices: dict = field(default_factory=dict)  # model -> {"in", "out"} dollars per Mtok


@dataclass
class ChatResult:
    message: dict
    node: str
    model: str
    tokens_in: int | None
    tokens_out: int | None
    done_reason: str | None = None  # "length": the reply was cut by the context window
    gen_ms: int | None = None  # time spent writing the answer, as the server reports it
    # Models of the chain passed over because no server had them: [(model, why)].
    skipped: list[tuple[str, str]] = field(default_factory=list)
    cost: float | None = None  # dollars, for a paid model (`prophet/spend.py`)


@dataclass
class TranscribeResult:
    text: str
    node: str
    model: str


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    node: str
    model: str
    tokens_in: int | None


@dataclass
class _NodeState:
    slots: asyncio.Semaphore
    max_parallel: int
    busy: int = 0
    used_at: float = -1e9  # when it last took a call, to share calls on equal load
    down_until: float = 0.0
    models: set[str] = field(default_factory=set)
    models_at: float = -1e9
    last_error: str | None = None
    loaded: list[dict] | None = None
    loaded_at: float = -1e9
    vision: dict[str, bool] = field(default_factory=dict)  # model -> sees pictures (Ollama)
    # Calls waiting for a free slot, first in line first (the semaphore wakes
    # them in this order); each a ticket {"node", "place", "slots", "since"}.
    line: list[dict] = field(default_factory=list)


def _ms(value, scale: float = 1.0) -> int | None:
    """A reported duration in whole milliseconds; None when it is missing or odd."""
    if type(value) not in (int, float) or value <= 0:
        return None
    return max(1, round(value * scale))


def _same_model(a: str, b: str) -> bool:
    def norm(m: str) -> str:
        return m if ":" in m else f"{m}:latest"

    return norm(a) == norm(b)


def to_openai(messages: list[dict]) -> list[dict]:
    """Ollama-shaped messages for an OpenAI-compatible server.

    Each tool call gets an id and string arguments; each tool result takes
    the id of the call it answers, in order.
    """
    out, pending, n = [], [], 0
    for m in messages:
        pictures = m.get("_image_data") or []
        m = {k: v for k, v in m.items() if k != "tool_name" and k not in PRIVATE_KEYS}
        if pictures and m.get("role") == "user":
            m["content"] = [
                {"type": "text", "text": m.get("content") or ""},
                *(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{p['media_type']};base64,{p['data']}"},
                    }
                    for p in pictures
                ),
            ]
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function") or {}
                args = fn.get("arguments", {})
                n += 1
                calls.append(
                    {
                        "id": c.get("id") or f"call_{n}",
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": args
                            if isinstance(args, str)
                            else json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
            pending = [c["id"] for c in calls]
            m = {**m, "content": m.get("content") or "", "tool_calls": calls}
        elif m.get("role") == "tool":
            m["tool_call_id"] = pending.pop(0) if pending else f"call_{n}"
        out.append(m)
    return out


def from_openai(message: dict) -> dict:
    """An OpenAI-compatible reply in Ollama's shape: arguments as objects."""
    out = {"role": "assistant", "content": message.get("content") or ""}
    calls = []
    for c in message.get("tool_calls") or []:
        fn = c.get("function") or {}
        args = fn.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass  # left as text: the agent reports bad arguments to the model
        calls.append({"function": {"name": fn.get("name", ""), "arguments": args}})
    if calls:
        out["tool_calls"] = calls
    return out


def _plain(messages: list[dict]) -> list[dict]:
    """Messages for Ollama: pictures as "images", no keys of the other servers."""
    out = []
    for m in messages:
        plain = {k: v for k, v in m.items() if k not in PRIVATE_KEYS}
        if m.get("_image_data"):
            plain["images"] = [p["data"] for p in m["_image_data"]]
        out.append(plain)
    return out


def to_anthropic(messages: list[dict], tools: list[dict]) -> dict:
    """Ollama-shaped messages and tool schemas as an Anthropic request body.

    The leading system messages become `system`; a later one (a warning the
    run adds) is passed as a user note. Each tool call gets an id, unless
    it came from Claude with one; each tool result answers the call before
    it, in order. Turns of one role in a row are joined.
    """
    system, out, pending, n = [], [], [], 0

    def add(role: str, blocks: list[dict]) -> None:
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    def unanswered() -> None:
        # A call whose result was dropped from the history still needs one.
        while pending:
            add(
                "user",
                [{"type": "tool_result", "tool_use_id": pending.pop(0), "content": "(not kept)"}],
            )

    for m in messages:
        role, text = m.get("role"), m.get("content") or ""
        if role != "tool":
            unanswered()
        if role == "system":
            if out:
                add("user", [{"type": "text", "text": f"(Note from Prophet) {text}"}])
            elif text:
                system.append(text)
        elif role == "assistant":
            blocks = [b for b in m.get("_thinking") or [] if isinstance(b, dict)]
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {"text": args}
                n += 1
                call_id = c.get("id") or f"toolu_p{n}"
                pending.append(call_id)
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": fn.get("name", ""),
                        "input": args if isinstance(args, dict) else {},
                    }
                )
            if not any(b["type"] in ("text", "tool_use") for b in blocks):
                blocks.append({"type": "text", "text": "(no answer)"})
            add("assistant", blocks)
        elif role == "tool" and pending:
            add(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": pending.pop(0),
                        "content": text or "(empty)",
                    }
                ],
            )
        else:
            blocks = [{"type": "text", "text": text or "(empty)"}]
            for p in m.get("_image_data") or []:
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": p["media_type"],
                            "data": p["data"],
                        },
                    }
                )
            add("user", blocks)
    unanswered()
    if not out or out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(the conversation)"}]})
    if out[-1]["role"] != "user":
        out.append({"role": "user", "content": [{"type": "text", "text": "Go on."}]})
    body = {"messages": out}
    if system:
        body["system"] = "\n\n".join(system)
    if tools:
        body["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters")
                or {"type": "object", "properties": {}},
            }
            for t in tools
        ]
    return body


def from_anthropic(body: dict) -> dict:
    """An Anthropic reply in Ollama's shape, with its thinking blocks kept aside."""
    text, calls, thinking = [], [], []
    for b in body.get("content") or []:
        kind = b.get("type")
        if kind == "text":
            text.append(b.get("text") or "")
        elif kind == "tool_use":
            calls.append(
                {
                    "id": b.get("id"),
                    "function": {"name": b.get("name", ""), "arguments": b.get("input") or {}},
                }
            )
        elif kind in ("thinking", "redacted_thinking"):
            thinking.append(b)
    out = {"role": "assistant", "content": "".join(text)}
    if calls:
        out["tool_calls"] = calls
    if thinking:
        out["_thinking"] = thinking
    return out


class _Got:
    """A finished reply: a whole one, or one put together from a stream."""

    def __init__(self, status_code: int, body: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self) -> dict:
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


def _quiet(text: str) -> None:
    """A streamed answer nobody watches."""


def _join_ollama(lines: list[dict]) -> dict:
    """Ollama's streamed chunks as one non-streamed reply."""
    content, thinking, calls = [], [], []
    last: dict = {}
    for chunk in lines:
        if chunk.get("error"):
            raise LLMError(str(chunk["error"])[:300])
        m = chunk.get("message") or {}
        content.append(m.get("content") or "")
        thinking.append(m.get("thinking") or "")
        calls.extend(m.get("tool_calls") or [])
        last = chunk
    message = {"role": "assistant", "content": "".join(content)}
    if any(thinking):
        message["thinking"] = "".join(thinking)
    if calls:
        message["tool_calls"] = calls
    return {**{k: v for k, v in last.items() if k != "message"}, "message": message}


def _join_openai(chunks: list[dict]) -> dict:
    """An OpenAI-compatible server's streamed chunks as one non-streamed reply."""
    content, calls = [], {}
    reason, usage, timings = None, None, None
    for chunk in chunks:
        if chunk.get("error"):
            raise LLMError(str(chunk["error"])[:300])
        usage = chunk.get("usage") or usage
        timings = chunk.get("timings") or timings
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            for c in delta.get("tool_calls") or []:
                slot = calls.setdefault(c.get("index", len(calls)), {"name": "", "arguments": ""})
                fn = c.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            reason = choice.get("finish_reason") or reason
    message = {"role": "assistant", "content": "".join(content)}
    if calls:
        message["tool_calls"] = [{"function": calls[i]} for i in sorted(calls)]
    out = {"choices": [{"message": message, "finish_reason": reason}], "usage": usage}
    if timings:
        out["timings"] = timings
    return out


def _join_anthropic(events: list[dict]) -> dict:
    """The Anthropic API's stream events as one non-streamed reply."""
    body: dict = {"content": []}
    blocks: dict[int, dict] = {}
    parts: dict[int, str] = {}
    for e in events:
        kind = e.get("type")
        if kind == "error":
            raise LLMError(str((e.get("error") or {}).get("message") or e)[:300])
        if kind == "message_start":
            body = {**(e.get("message") or {}), "content": []}
        elif kind == "content_block_start":
            blocks[e["index"]] = dict(e.get("content_block") or {})
        elif kind == "content_block_delta":
            b, d = blocks.setdefault(e["index"], {}), e.get("delta") or {}
            if d.get("type") == "text_delta":
                b["text"] = (b.get("text") or "") + d.get("text", "")
            elif d.get("type") == "thinking_delta":
                b["thinking"] = (b.get("thinking") or "") + d.get("thinking", "")
            elif d.get("type") == "signature_delta":
                b["signature"] = d.get("signature", "")
            elif d.get("type") == "input_json_delta":
                parts[e["index"]] = parts.get(e["index"], "") + d.get("partial_json", "")
        elif kind == "message_delta":
            body.update(e.get("delta") or {})
            body["usage"] = {**(body.get("usage") or {}), **(e.get("usage") or {})}
    for i in sorted(blocks):
        b = blocks[i]
        if b.get("type") == "tool_use" and i in parts:
            try:
                b["input"] = json.loads(parts[i]) if parts[i] else {}
            except ValueError:
                b["input"] = parts[i]  # left as text: the agent reports bad arguments
        body["content"].append(b)
    return body


def _shown(kind: str, chunk: dict) -> str:
    """The answer text one streamed chunk adds (no thinking, no tool calls)."""
    if kind == "anthropic":
        d = chunk.get("delta") or {}
        return d.get("text", "") if chunk.get("type") == "content_block_delta" else ""
    if kind == "openai":
        return "".join(
            (c.get("delta") or {}).get("content") or "" for c in chunk.get("choices") or []
        )
    return (chunk.get("message") or {}).get("content") or ""


class LLMPool:
    def __init__(self, db, transport: httpx.AsyncBaseTransport | None = None, vault=None):
        self._db = db
        self._vault = vault  # decrypts an openai node's API key
        self._http = httpx.AsyncClient(timeout=TIMEOUT, transport=transport)
        self._state: dict[int, _NodeState] = {}
        self.spend: spend.Guard | None = None  # the monthly limit on paid models

    async def close(self) -> None:
        await self._http.aclose()

    async def nodes(self, include_off: bool = False) -> list[Node]:
        """The model servers that are switched on (all of them with `include_off`)."""
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT id, name, base_url, num_ctx, max_parallel, kind, secret,"
                    " enabled, off_models, prices FROM llm_nodes WHERE enabled OR %s ORDER BY id",
                    (include_off,),
                )
            ).fetchall()
        return [Node(**row) for row in rows]

    async def usable_models(self, node: Node) -> set[str]:
        """The models the node serves, less those the owner switched off."""
        return {m for m in await self.models_of(node) if m not in node.off_models}

    async def _serves(self, node: Node, model: str) -> bool:
        return any(_same_model(model, m) for m in await self.usable_models(node))

    async def _up(self, model: str) -> bool:
        """Whether a healthy server that is on serves `model` now."""
        for node in await self.nodes():
            if time.monotonic() >= self._state_of(node).down_until and await self._serves(
                node, model
            ):
                return True
        return False

    async def first_up(self, model: str) -> str:
        """The model of a chain that a call would go to now: the first one a
        healthy server has, else the first."""
        names = chain(model)
        for name in names:
            if await self._up(name):
                return name
        return names[0]

    async def capacity(self, model: str) -> int:
        """How many calls to `model` the healthy nodes can run at once."""
        model = await self.first_up(model)
        total = 0
        for node in await self.nodes():
            state = self._state_of(node)
            if time.monotonic() < state.down_until:
                continue
            if await self._serves(node, model):
                total += node.max_parallel
        return total

    async def context_size(self, model: str | None = None) -> int:
        """The smallest context of the enabled nodes that serve `model` (of all
        enabled nodes without one, or when none is known to serve it), so a
        prompt fits whichever of them takes the call."""
        nodes = await self.nodes()
        if model is not None:
            model = await self.first_up(model)
            serving = [n for n in nodes if await self._serves(n, model)]
            nodes = serving or nodes
        sizes = [n.num_ctx for n in nodes]
        return min(sizes) if sizes else 8192

    def forget(self, node_id: int) -> None:
        """Drop what is known of a server (its models, being down, its last
        error) after the owner edits it; calls already running finish."""
        state = self._state.get(node_id)
        if state is not None:
            state.models_at = state.loaded_at = -1e9
            state.down_until, state.last_error = 0.0, None
            state.vision.clear()

    def _state_of(self, node: Node) -> _NodeState:
        state = self._state.get(node.id)
        if state is None or state.max_parallel != node.max_parallel:
            state = _NodeState(asyncio.Semaphore(node.max_parallel), node.max_parallel)
            self._state[node.id] = state
        return state

    @staticmethod
    def _join_line(node: Node, state: _NodeState) -> dict | None:
        """A ticket in the node's line when all its slots are taken, else None."""
        if not state.slots.locked():
            return None
        ticket = {
            "node": node.name,
            "place": len(state.line) + 1,
            "slots": node.max_parallel,
            "since": datetime.now(UTC).isoformat(),
        }
        state.line.append(ticket)
        return ticket

    @staticmethod
    def _leave_line(state: _NodeState, ticket: dict | None) -> None:
        """Take a ticket out of the line (its call got a slot or gave up);
        the calls behind it move up."""
        if ticket is None or not any(t is ticket for t in state.line):
            return
        state.line = [t for t in state.line if t is not ticket]
        for place, t in enumerate(state.line, 1):
            t["place"] = place

    def _mark_down(self, state: _NodeState, error: str) -> None:
        state.down_until = time.monotonic() + DOWN_FOR
        state.last_error = error

    def _headers(self, node: Node) -> dict:
        if node.kind == "anthropic":
            key = self._vault.decrypt(node.secret) if node.secret and self._vault else ""
            return {
                "x-api-key": key,
                "anthropic-version": ANTHROPIC_VERSION,
                "anthropic-beta": ANTHROPIC_BETAS,
            }
        if node.secret is None or self._vault is None:
            return {}
        return {"Authorization": f"Bearer {self._vault.decrypt(node.secret)}"}

    async def models_of(self, node: Node) -> set[str]:
        state = self._state_of(node)
        if time.monotonic() - state.models_at < MODELS_TTL:
            return state.models
        try:
            if node.kind in ("openai", "anthropic"):
                response = await self._http.get(
                    f"{node.base_url}/v1/models",
                    params={"limit": 1000} if node.kind == "anthropic" else None,
                    headers=self._headers(node),
                    timeout=5.0,
                )
                response.raise_for_status()
                state.models = {m["id"] for m in response.json().get("data", [])}
            else:
                response = await self._http.get(f"{node.base_url}/api/tags", timeout=5.0)
                response.raise_for_status()
                state.models = {m["name"] for m in response.json().get("models", [])}
            state.last_error = None
        except (httpx.HTTPError, ValueError, KeyError, VaultError) as exc:
            self._mark_down(state, f"{type(exc).__name__}: {exc}")
            state.models = set()
        state.models_at = time.monotonic()
        return state.models

    async def loaded_of(self, node: Node) -> list[dict] | None:
        """The models the node holds in memory now and their VRAM, or None if unknown.

        Read from Ollama's /api/ps, so nothing has to be installed on the node.
        An OpenAI-compatible server is asked the same: some answer it (speaches
        lists its loaded models there by id, without sizes); one that does not
        is not asked again for a while. A failure here does not mark the node
        down: chat calls decide that.
        """
        state = self._state_of(node)
        if node.kind not in ("ollama", "openai"):
            return None  # the Anthropic API holds nothing of the owner's
        ttl = LOADED_TTL if node.kind == "ollama" or state.loaded is not None else NO_PS_TTL
        if time.monotonic() - state.loaded_at < ttl:
            return state.loaded
        try:
            response = await self._http.get(f"{node.base_url}/api/ps", timeout=3.0)
            response.raise_for_status()
            state.loaded = [
                {"name": m, "vram": 0}
                if isinstance(m, str)
                else {"name": m["name"], "vram": int(m.get("size_vram") or 0)}
                for m in response.json().get("models", [])
            ]
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            state.loaded = None
        state.loaded_at = time.monotonic()
        return state.loaded

    async def sees_images(self, model: str) -> bool:
        """Whether `model` can look at pictures: Ollama says so in /api/show
        ("vision"); an OpenAI-compatible server and the Anthropic API are
        taken to. With several servers, every Ollama one that has it must."""
        model = await self.first_up(model)
        nodes = [n for n in await self.nodes() if await self._serves(n, model)]
        for node in nodes:
            if node.kind != "ollama":
                continue
            state = self._state_of(node)
            if model not in state.vision:
                try:
                    response = await self._http.post(
                        f"{node.base_url}/api/show", json={"model": model}, timeout=10.0
                    )
                    response.raise_for_status()
                    caps = response.json().get("capabilities")
                except (httpx.HTTPError, ValueError, AttributeError):
                    return False  # not known now: asked again on the next call
                state.vision[model] = isinstance(caps, list) and "vision" in caps
            if not state.vision[model]:
                return False
        return bool(nodes)

    async def _switched_off(self, model: str) -> bool:
        """Whether `model` is there only on servers or under names the owner switched off."""
        for node in await self.nodes(include_off=True):
            if any(_same_model(model, m) for m in node.off_models):
                return True
            if not node.enabled and any(_same_model(model, m) for m in self._state_of(node).models):
                return True
        return False

    async def load(self) -> list[dict]:
        """How busy each switched-on server is, without asking any of them
        (the core's /metrics, read every few seconds)."""
        out = []
        for node in await self.nodes():
            state = self._state_of(node)
            out.append(
                {
                    "name": node.name,
                    "healthy": time.monotonic() >= state.down_until,
                    "busy": state.busy,
                    "slots": node.max_parallel,
                }
            )
        return out

    async def status(self, loaded: bool = False, include_off: bool = False) -> list[dict]:
        """The servers that are on and the models they may be used for; with
        `include_off` also the switched-off servers, and each server's
        switched-off models under "off_models"."""
        out = []
        for node in await self.nodes(include_off):
            state = self._state_of(node)
            # A switched-off server is not asked: it shows what it last listed.
            listed = await self.models_of(node) if node.enabled else state.models
            models = {m for m in listed if m not in node.off_models}
            out.append(
                {
                    "id": node.id,
                    "name": node.name,
                    "enabled": node.enabled,
                    "kind": node.kind,
                    "has_key": node.secret is not None,
                    "base_url": node.base_url,
                    "num_ctx": node.num_ctx,
                    "max_parallel": node.max_parallel,
                    "healthy": node.enabled and time.monotonic() >= state.down_until,
                    "busy": state.busy,
                    "models": sorted(models),
                    "error": state.last_error if node.enabled else None,
                    # What each model costs here: the owner's price, else the
                    # known price of a Claude model; free models are left out.
                    "prices": {
                        m: {"in": p[0], "out": p[1], "own": m in node.prices}
                        for m in sorted(models | set(node.prices))
                        if (p := spend.price(node.prices, node.kind, m)) is not None
                    },
                }
            )
            if include_off:
                out[-1]["off_models"] = sorted(node.off_models)
            if loaded and node.enabled:
                out[-1]["loaded"] = await self.loaded_of(node)
        return out

    async def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        on_node=None,
        on_wait=None,
        on_text=None,
    ) -> ChatResult:
        """One chat call to the first model of the chain (`chain`) that a
        server has; the next one is tried only when no server answers for the
        current one (switched off, not served, unreachable), never after a bad
        answer. The result names the model that answered and those skipped.
        With `on_text` the answer is streamed and `on_text(text so far)` is
        called as it grows (a chat shows it while it is written)."""
        names = chain(model)
        skipped: list[tuple[str, str]] = []
        for i, name in enumerate(names):
            try:
                result = await self._chat_one(name, messages, tools, on_node, on_wait, on_text)
            except NoNodeAvailable as exc:
                skipped.append((name, str(exc)))
                if i == len(names) - 1:
                    if len(names) == 1:
                        raise
                    raise NoNodeAvailable("; ".join(f"{m}: {why}" for m, why in skipped)) from exc
                continue
            result.skipped = skipped
            return result
        raise NoNodeAvailable(f"no model in {model}")  # not reached: chain() is never empty

    async def _chat_one(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        on_node=None,
        on_wait=None,
        on_text=None,
    ) -> ChatResult:
        """One chat call to one model; `on_node(name)` is told which node took it, for Live.

        When all the node's slots are taken, the call waits in its line and
        `on_wait(ticket)` gets its ticket ({"node", "place", "slots", "since"}),
        kept up to date as the calls ahead leave, until `on_node` is called."""
        candidates = []
        for node in await self.nodes():
            state = self._state_of(node)
            if time.monotonic() < state.down_until:
                continue
            if await self._serves(node, model):
                candidates.append((node, state))
        if not candidates:
            if await self._switched_off(model):
                raise NoNodeAvailable(f"model {model} is switched off in Omniscient → Models")
            raise NoNodeAvailable(f"no available node has model {model}")
        # Past the monthly limit a paid model is skipped as if no server had it.
        blocked = await self.spend.blocked() if self.spend is not None else None
        if blocked:
            candidates = [
                (n, st) for n, st in candidates if spend.price(n.prices, n.kind, model) is None
            ]
            if not candidates:
                raise NoNodeAvailable(blocked)
        # Least busy first; on equal load the one that waited longest, so
        # one call at a time still goes round all the nodes.
        candidates.sort(key=lambda pair: (pair[1].busy / pair[0].max_parallel, pair[1].used_at))

        last_error = None
        for node, state in candidates:
            ticket = self._join_line(node, state)
            if ticket is not None and on_wait is not None:
                on_wait(ticket)
            try:
                async with state.slots:
                    self._leave_line(state, ticket)
                    state.busy += 1
                    state.used_at = time.monotonic()
                    if on_node is not None:
                        on_node(node.name)
                    try:
                        if node.kind == "anthropic":
                            body = {
                                "model": model,
                                "max_tokens": ANTHROPIC_MAX_TOKENS,
                                **to_anthropic(messages, tools),
                                "thinking": {
                                    "type": "adaptive",
                                    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
                                },
                                "output_config": {"effort": ANTHROPIC_EFFORT},
                                "cache_control": {"type": "ephemeral"},
                            }
                            if model.startswith(ANTHROPIC_FALLBACK):
                                body["fallbacks"] = "default"
                            response = await self._send(
                                node,
                                f"{node.base_url}/v1/messages",
                                body,
                                on_text,
                                self._headers(node),
                            )
                        elif node.kind == "openai":
                            body = {
                                "model": model,
                                "messages": to_openai(messages),
                                "stream": False,
                                "max_tokens": output_max(
                                    node.num_ctx, prompt_tokens(messages, tools)
                                ),
                            }
                            if tools:
                                body["tools"] = tools
                            response = await self._send(
                                node,
                                f"{node.base_url}/v1/chat/completions",
                                body,
                                on_text,
                                self._headers(node),
                            )
                        else:
                            response = await self._send(
                                node,
                                f"{node.base_url}/api/chat",
                                {
                                    "model": model,
                                    "messages": _plain(messages),
                                    "tools": tools,
                                    "stream": False,
                                    "options": {
                                        "num_ctx": node.num_ctx,
                                        "num_predict": output_max(
                                            node.num_ctx, prompt_tokens(messages, tools)
                                        ),
                                    },
                                },
                                on_text,
                            )
                    finally:
                        state.busy -= 1
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                self._mark_down(state, f"{type(exc).__name__}: {exc}")
                last_error = exc
                continue
            except httpx.HTTPError as exc:  # e.g. the model took longer than the read timeout
                raise LLMError(f"{node.name}: {type(exc).__name__}: {exc}") from exc
            except VaultError as exc:
                raise LLMError(f"{node.name}: {exc}") from exc
            finally:
                self._leave_line(state, ticket)  # cancelled while it waited
            if response.status_code != 200:
                raise LLMError(f"{node.name}: HTTP {response.status_code}: {response.text[:300]}")
            try:
                body = response.json()
            except ValueError as exc:
                raise LLMError(f"{node.name}: the reply is not JSON") from exc
            if node.kind == "anthropic":
                if body.get("stop_reason") == "refusal":
                    why = (body.get("stop_details") or {}).get("category") or "no reason given"
                    raise LLMError(f"{node.name}: the model declined the request ({why})")
                usage = body.get("usage") or {}
                counted = [
                    usage.get(k)
                    for k in (
                        "input_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    )
                ]
                reason = body.get("stop_reason")
                cut = reason in ("max_tokens", "model_context_window_exceeded")
                plain, read, wrote = (c if type(c) is int else 0 for c in counted)
                return await self._paid(
                    node,
                    model,
                    ChatResult(
                        message=from_anthropic(body),
                        node=node.name,
                        model=body.get("model") or model,
                        tokens_in=sum(c for c in counted if type(c) is int) or None,
                        tokens_out=usage.get("output_tokens"),
                        done_reason="length" if cut else reason,
                    ),
                    plain,
                    read,
                    wrote,
                )
            if node.kind == "openai":
                try:
                    choice = body["choices"][0]
                except (KeyError, IndexError, TypeError) as exc:
                    raise LLMError(f"{node.name}: the reply has no choices") from exc
                usage = body.get("usage") or {}
                reason = choice.get("finish_reason")
                return await self._paid(
                    node,
                    model,
                    ChatResult(
                        message=from_openai(choice.get("message") or {}),
                        node=node.name,
                        model=model,
                        tokens_in=usage.get("prompt_tokens"),
                        tokens_out=usage.get("completion_tokens"),
                        done_reason="length" if reason == "length" else reason,
                        gen_ms=_ms((body.get("timings") or {}).get("predicted_ms")),  # llama.cpp
                    ),
                )
            return await self._paid(
                node,
                model,
                ChatResult(
                    message=body.get("message", {}),
                    node=node.name,
                    model=model,
                    tokens_in=body.get("prompt_eval_count"),
                    tokens_out=body.get("eval_count"),
                    done_reason=body.get("done_reason"),
                    gen_ms=_ms(body.get("eval_duration"), 1e-6),  # nanoseconds
                ),
            )
        raise NoNodeAvailable(f"no node answered: {last_error}")

    async def _send(self, node: Node, url: str, body: dict, on_text, headers=None) -> _Got:
        """POST one chat call. With `on_text` the reply is streamed: `on_text`
        gets the answer's text so far as it grows, and the chunks are put
        together into the same reply a whole call gives."""
        if on_text is None and node.kind != "anthropic":
            on_text = _quiet  # local models always stream: a stall shows sooner
        if on_text is None:
            r = await self._http.post(url, json=body, headers=headers)
            try:
                return _Got(r.status_code, r.json() if r.status_code == 200 else None, r.text)
            except ValueError:
                return _Got(r.status_code, None, r.text)
        body = {**body, "stream": True}
        if node.kind == "openai":
            body["stream_options"] = {"include_usage": True}
        chunks: list[dict] = []
        shown = ""
        timeout = STREAM_TIMEOUT if node.kind != "anthropic" else TIMEOUT
        async with self._http.stream("POST", url, json=body, headers=headers, timeout=timeout) as r:
            if r.status_code != 200:
                return _Got(r.status_code, None, (await r.aread()).decode(errors="replace"))
            async for line in r.aiter_lines():
                line = line.strip()
                if node.kind != "ollama":  # Server-Sent Events
                    if not line.startswith("data:"):
                        continue
                    line = line[5:].strip()
                    if line == "[DONE]":
                        break
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError:
                    continue
                chunks.append(chunk)
                more = _shown(node.kind, chunk)
                if more:
                    shown += more
                    on_text(shown)
        join = {"anthropic": _join_anthropic, "openai": _join_openai}.get(node.kind, _join_ollama)
        return _Got(200, join(chunks))

    async def _paid(
        self, node: Node, model: str, result: ChatResult, plain=None, read=0, wrote=0
    ) -> ChatResult:
        """The call's cost when the model is paid here; the limit counts it."""
        p = spend.price(node.prices, node.kind, model)
        if p is None:
            return result
        uncached = plain if plain is not None else result.tokens_in
        result.cost = spend.cost(p, uncached, result.tokens_out, read, wrote)
        if self.spend is not None:
            await self.spend.spent_now(result.cost)
        return result

    async def embed(self, model: str, texts: list[str]) -> EmbedResult:
        """Vectors for `texts`, one each, from a server that has `model`.

        Ollama answers on /api/embed, an OpenAI-compatible server on
        /v1/embeddings (llama-server needs --embedding). The Anthropic API
        has no embeddings. Only the named model is used, never another one:
        vectors of different models cannot be compared.
        """
        candidates = []
        for node in await self.nodes():
            state = self._state_of(node)
            if node.kind == "anthropic" or time.monotonic() < state.down_until:
                continue
            if await self._serves(node, model):
                candidates.append((node, state))
        if not candidates:
            if await self._switched_off(model):
                raise NoNodeAvailable(f"model {model} is switched off in Omniscient → Models")
            raise NoNodeAvailable(f"no available node has model {model}")
        candidates.sort(key=lambda pair: (pair[1].busy / pair[0].max_parallel, pair[1].used_at))
        last_error = None
        for node, state in candidates:
            ticket = self._join_line(node, state)  # counts in the places of chats behind it
            try:
                async with state.slots:
                    self._leave_line(state, ticket)
                    state.busy += 1
                    state.used_at = time.monotonic()
                    try:
                        if node.kind == "openai":
                            response = await self._http.post(
                                f"{node.base_url}/v1/embeddings",
                                json={"model": model, "input": texts},
                                headers=self._headers(node),
                            )
                        else:
                            response = await self._http.post(
                                f"{node.base_url}/api/embed",
                                json={"model": model, "input": texts},
                            )
                    finally:
                        state.busy -= 1
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                self._mark_down(state, f"{type(exc).__name__}: {exc}")
                last_error = exc
                continue
            except httpx.HTTPError as exc:
                raise LLMError(f"{node.name}: {type(exc).__name__}: {exc}") from exc
            except VaultError as exc:
                raise LLMError(f"{node.name}: {exc}") from exc
            finally:
                self._leave_line(state, ticket)
            if response.status_code != 200:
                raise LLMError(f"{node.name}: HTTP {response.status_code}: {response.text[:300]}")
            try:
                body = response.json()
                if node.kind == "openai":
                    data = sorted(body["data"], key=lambda d: d.get("index", 0))
                    vectors = [d["embedding"] for d in data]
                    tokens = (body.get("usage") or {}).get("prompt_tokens")
                else:
                    vectors = body["embeddings"]
                    tokens = body.get("prompt_eval_count")
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise LLMError(f"{node.name}: the reply has no embeddings") from exc
            ok = (
                isinstance(vectors, list)
                and len(vectors) == len(texts)
                and all(isinstance(v, list) and v for v in vectors)
                and len({len(v) for v in vectors}) == 1
                and all(type(x) in (int, float) for v in vectors for x in v)
            )
            if not ok:
                raise LLMError(f"{node.name}: the embeddings do not match the texts")
            return EmbedResult(vectors, node.name, model, tokens if type(tokens) is int else None)
        raise NoNodeAvailable(f"no node answered: {last_error}")

    async def transcribe(self, model: str, audio: bytes, name: str, mime: str) -> TranscribeResult:
        """The words spoken in `audio`, from a server that has `model`.

        Only an OpenAI-compatible server answers it, on
        /v1/audio/transcriptions (speaches, whisper.cpp's server, vLLM, the
        OpenAI or Groq API); Ollama and the Anthropic API have no speech to
        text. The language is the server's guess.
        """
        candidates = []
        for node in await self.nodes():
            state = self._state_of(node)
            if node.kind != "openai" or time.monotonic() < state.down_until:
                continue
            if await self._serves(node, model):
                candidates.append((node, state))
        if not candidates:
            if await self._switched_off(model):
                raise NoNodeAvailable(f"model {model} is switched off in Omniscient → Models")
            raise NoNodeAvailable(
                f"no OpenAI-compatible model server has {model}: add one in Models"
            )
        candidates.sort(key=lambda pair: (pair[1].busy / pair[0].max_parallel, pair[1].used_at))
        last_error = None
        for node, state in candidates:
            ticket = self._join_line(node, state)
            try:
                async with state.slots:
                    self._leave_line(state, ticket)
                    state.busy += 1
                    state.used_at = time.monotonic()
                    try:
                        response = await self._http.post(
                            f"{node.base_url}/v1/audio/transcriptions",
                            data={"model": model, "response_format": "json"},
                            files={"file": (name, audio, mime)},
                            headers=self._headers(node),
                        )
                    finally:
                        state.busy -= 1
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                self._mark_down(state, f"{type(exc).__name__}: {exc}")
                last_error = exc
                continue
            except httpx.HTTPError as exc:
                raise LLMError(f"{node.name}: {type(exc).__name__}: {exc}") from exc
            except VaultError as exc:
                raise LLMError(f"{node.name}: {exc}") from exc
            finally:
                self._leave_line(state, ticket)
            if response.status_code != 200:
                raise LLMError(f"{node.name}: HTTP {response.status_code}: {response.text[:300]}")
            try:
                body = response.json()
                text = body["text"]
            except (ValueError, KeyError, TypeError) as exc:
                raise LLMError(f"{node.name}: the reply has no text") from exc
            if not isinstance(text, str):
                raise LLMError(f"{node.name}: the reply has no text")
            return TranscribeResult(text.strip(), node.name, model)
        raise NoNodeAvailable(f"no node answered: {last_error}")
