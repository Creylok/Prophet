"""Fit a run's messages into the model's context window.

Ollama does not refuse a prompt longer than `num_ctx`: it silently drops
the beginning, which holds the system prompt and the owner's question. A
long run (many SQL queries) then ends with an empty or aimless answer.

So before each model call the messages are shrunk, oldest first, until
their estimated size fits. The full messages stay in the run's state and
in the trace; only the copy sent to the model is shorter.

Order of shrinking:
1. earlier conversation, before the current question, is dropped;
2. tool results except the last KEEP_RESULTS are cut to a short stub
   (a SQL result keeps its query number, columns and first rows);
3. long arguments of earlier tool calls (SQL text) are replaced by a note;
   a cut-off prefix would be copied back by the model as if it were SQL;
4. the last tool results are cut too.
The system prompt and the current question are never touched: the run
names its question, so user turns it adds later never take its place.

Before all that, every shell command's output is cut to a share of the room
(OUTPUT_SHARE), keeping more of its end, where errors are: one long pip
install or traceback no longer pushes the run's files and plans out of the
context. Only the copy sent is cut; the run keeps the whole output, and so
does the trace.
"""

import copy
import json

CHARS_PER_TOKEN = 2.0  # a first guess for Russian text and SQL; runs measure their own
SHARE = 0.55  # of num_ctx for messages; the rest is tool schemas and the answer
KEEP_RESULTS = 2
STUB_ROWS = 3
ARG_CHARS = 200
# A shell command's output takes at most this share of the room in a call,
# a third from its start and the rest from its end.
OUTPUT_SHARE = 0.08
OUTPUT_MIN = 1500
OUTPUT_TOOLS = ("run_command",)
OUTPUT_CUT = (
    "\n[... {n} characters not shown, to keep room: run the command again narrowed "
    "(grep, tail -n 50, head), or write its output to a file and search that ...]\n"
)
HIDDEN = "[hidden to save space: {n} characters; full text: get_query by the query number]"


def budget(num_ctx: int, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    return int(num_ctx * SHARE * chars_per_token)


def measured(sent: list[dict], tokens_in: int | None, num_ctx: int, old: float) -> float:
    """Characters per token, from what the model actually counted for the last prompt.

    The count includes the tool schemas, so the ratio errs on the small, safe side.
    A count at the window's size means Ollama cut the prompt: the guess was too
    big, so it shrinks.
    """
    if not tokens_in:
        return old
    if tokens_in >= num_ctx * 0.95:
        return max(1.2, old * 0.7)
    return min(4.0, max(1.2, size(sent) / tokens_in))


def size(messages: list[dict]) -> int:
    """Characters of the messages; Claude's thinking blocks are not read as text."""
    return sum(
        len(json.dumps({k: v for k, v in m.items() if k != "_thinking"}, ensure_ascii=False))
        for m in messages
    )


def _stub(content: str) -> str:
    try:
        data = json.loads(content)
    except ValueError:
        data = None
    if isinstance(data, dict) and "query_id" in data:
        rows = data.get("rows") or []
        short = {
            "query_id": data["query_id"],
            "row_count": data.get("row_count"),
            "columns": data.get("columns"),
            "rows": rows[:STUB_ROWS],
            "note": f"shortened to save space; full result: query #{data['query_id']}",
        }
        return json.dumps(short, ensure_ascii=False)
    if len(content) <= 300:
        return content
    return content[:300] + " …[shortened to save space]"


def _short_args(message: dict) -> dict:
    out = dict(message)
    calls = []
    for call in message.get("tool_calls") or []:
        call = copy.deepcopy(call)
        args = call.get("function", {}).get("arguments")
        if isinstance(args, dict):
            for key, value in args.items():
                if isinstance(value, str) and len(value) > ARG_CHARS:
                    args[key] = HIDDEN.format(n=len(value))
        calls.append(call)
    if calls:
        out["tool_calls"] = calls
    return out


def _short_output(content: str, most: int) -> str:
    """A command result whose output is cut to `most` characters, start and end."""
    try:
        data = json.loads(content)
    except ValueError:
        return content
    output = data.get("output") if isinstance(data, dict) else None
    if not isinstance(output, str) or len(output) <= most:
        return content
    head = most // 3
    tail = most - head
    data["output"] = output[:head] + OUTPUT_CUT.format(n=len(output) - head - tail) + output[-tail:]
    return json.dumps(data, ensure_ascii=False)


def short_outputs(messages: list[dict], limit: int) -> list[dict]:
    """`messages`, with every shell command's output cut to its share of `limit`."""
    most = max(OUTPUT_MIN, int(limit * OUTPUT_SHARE))
    out = None
    for i, m in enumerate(messages):
        if m.get("role") != "tool" or m.get("tool_name") not in OUTPUT_TOOLS:
            continue
        content = m.get("content")
        if not isinstance(content, str) or len(content) <= most:
            continue
        short = _short_output(content, most)
        if short != content:
            out = out if out is not None else list(messages)
            out[i] = {**m, "content": short}
    return messages if out is None else out


def fit(messages: list[dict], limit: int, question: int | None = None) -> list[dict]:
    """A copy of `messages` whose size is at most `limit`, if it can be done.

    `question` is the index of the run's question (a task step's prompt).
    Without it, the last user message is taken; but a run adds user turns of
    its own later (asking for the result, a nudge after an empty answer),
    and taking one of those as the question would drop the real one.
    """
    messages = short_outputs(messages, limit)
    if size(messages) <= limit:
        return messages
    if question is None or not (
        0 <= question < len(messages) and messages[question]["role"] == "user"
    ):
        question = max(i for i, m in enumerate(messages) if m["role"] == "user")
    head = [messages[0]] if messages[0]["role"] == "system" else []
    earlier = messages[len(head) : question]
    current = [dict(m) for m in messages[question:]]

    # 1. Earlier conversation goes first, oldest first; a tool result never
    # stays without the call it answers.
    while earlier and size(head + earlier + current) > limit:
        earlier.pop(0)
        while earlier and earlier[0]["role"] == "tool":
            earlier.pop(0)
    out = head + earlier + current
    if size(out) <= limit:
        return out

    tools = [i for i, m in enumerate(current) if m["role"] == "tool"]
    old_tools, last_tools = tools[:-KEEP_RESULTS], tools[-KEEP_RESULTS:]
    calls = [i for i, m in enumerate(current) if m.get("tool_calls")]

    # 2. Older tool results become stubs, oldest first.
    for i in old_tools:
        current[i]["content"] = _stub(current[i]["content"])
        if size(head + earlier + current) <= limit:
            return head + earlier + current
    # 3. Long arguments of all but the last tool call are cut.
    for i in calls[:-1]:
        current[i] = _short_args(current[i])
        if size(head + earlier + current) <= limit:
            return head + earlier + current
    # 4. Then the last results too.
    for i in last_tools:
        current[i]["content"] = _stub(current[i]["content"])
    return head + earlier + current


# A run's calls keep what they send the same from call to call, so the model
# server reads only the new end of the prompt: llama.cpp, Ollama and vLLM keep
# the last prompt's tokens and reuse its longest common start, and Claude's
# prompt cache charges about a tenth for a cached start. `fit` alone cuts just
# enough on every call, so once a run is over its room each new step stubs one
# more old result and the prompt changes near its start: a 27k-token prompt
# was read again in full on every step (28 s), to write 300 tokens.
COMPACT_TO = 0.6  # a cut brings the history down to this share of the room


class Window:
    """What a run's calls send, kept the same from call to call.

    Messages before `mark` are cut (earlier conversation dropped, tool
    results stubbed, long call arguments replaced by a note); messages from
    `mark` on are sent whole. The mark moves only when the history no longer
    fits, and then far, so the history is at most COMPACT_TO of the room
    after a cut: the next calls grow the same prompt without changing it,
    until the next cut. Only the last KEEP_RESULTS tool results are never
    behind the mark; when even that does not fit, `fit`'s last steps apply.

    A run makes one Window per generation (`reset` after a hand-off, whose
    messages are new). `cuts` counts how often the mark moved.
    """

    def __init__(self) -> None:
        self.mark = 0
        self.cuts = 0

    def reset(self) -> None:
        self.mark = 0

    def fit(
        self,
        messages: list[dict],
        limit: int,
        question: int | None = None,
        outputs: int | None = None,
    ) -> list[dict]:
        """A copy of `messages` of at most `limit` characters, if it can be done.

        `outputs`: the room a shell command's output is cut to a share of; a
        steady number (not the measured `limit`), so a long output is cut the
        same way on every call.
        """
        messages = short_outputs(messages, outputs or limit)
        if self.mark == 0 and size(messages) <= limit:
            return messages
        if question is None or not (
            0 <= question < len(messages) and messages[question]["role"] == "user"
        ):
            question = max(i for i, m in enumerate(messages) if m["role"] == "user")
        start = 1 if messages[0]["role"] == "system" else 0
        tools = [i for i in range(question, len(messages)) if messages[i]["role"] == "tool"]
        # The mark never passes the last KEEP_RESULTS results.
        top = tools[-KEEP_RESULTS] if len(tools) >= KEEP_RESULTS else len(messages)
        top = max(top, question)
        mark = min(max(self.mark, start), top)

        whole = [_size(m) for m in messages]
        cut = [0 if i < question else _size(_cut(m)) for i, m in enumerate(messages)]
        if sum(cut[:mark]) + sum(whole[mark:]) > limit:
            # Move the mark far, not just enough: the next calls then add to
            # the same prompt for a while instead of changing it each time.
            target = int(limit * COMPACT_TO)
            total = sum(cut[:mark]) + sum(whole[mark:])
            while mark < top and total > target:
                total += cut[mark] - whole[mark]
                mark += 1
            if mark != self.mark:
                self.cuts += 1
        self.mark = mark
        out, asked = _apply(messages, start, question, mark)
        if size(out) <= limit:
            return out
        # Even with all but the last results cut it does not fit: `fit`'s
        # last steps, on every call while it lasts.
        return fit(out, limit, asked)


def _size(message: dict) -> int:
    return size([message])


def _cut(message: dict) -> dict:
    """A message of the current question's run as it is sent behind the mark."""
    if message["role"] == "tool":
        return {**message, "content": _stub(message["content"])}
    if message.get("tool_calls"):
        return _short_args(message)
    return message


def _apply(messages: list[dict], start: int, question: int, mark: int) -> tuple[list[dict], int]:
    """The messages with those before `mark` cut, and where the question is in them."""
    head = messages[:start]
    # Earlier conversation behind the mark is dropped; a tool result never
    # stays without the call it answers.
    earlier = messages[max(start, min(mark, question)) : question]
    while earlier and earlier[0]["role"] == "tool":
        earlier = earlier[1:]
    current = [_cut(m) if i < mark else m for i, m in enumerate(messages) if i >= question]
    return head + earlier + current, len(head) + len(earlier)
