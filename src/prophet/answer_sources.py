"""Where a chat answer comes from (Prophet_v2#284).

When a chat run ends, code reads what the run's tools really returned (the
trace) and keeps, with the run, the pieces the answer draws on: facts, chat
messages and other texts from memory, files, saved queries, web pages, earlier
tasks. The model's own words are never the source of truth: a piece is listed
only when a tool returned it and it shares words with the answer, and every
query the run saved is listed. Quotes in the answer are checked word for word
against the tool results and the owner's own messages, as General checks its
quotes (`general.quotes`, `general._holds`).

The chat shows "Sources · N" beside 👍/👎 (folded); Telegram adds one line.
"""

from __future__ import annotations

import json
import re

from psycopg.types.json import Jsonb

from prophet import general

MAX_ITEMS = 12  # sources kept for one answer
PEEK_CHARS = 420  # the piece of a source shown when its chip is opened
MIN_SHARED = 3  # words a piece must share with the answer to count as its source
QUOTE_CHARS = 160

# Tools that only act or report on Prophet itself: never a source.
NOT_SOURCES = {
    "current_time",
    "list_llm_nodes",
    "remember",
    "forget_fact",
    "propose_note",
    "ask_owner",
    "request_folder",
    "open_tools",
    "make_folder",
    "write_file",
    "edit_file",
    "start_task",
    "draft_agent",
    "look_at",
    "read_skill",
}

_WORD = re.compile(r"[^\W_]{5,}")
# Long words that say nothing about where an answer came from.
_STOP = {
    "about",
    "after",
    "again",
    "before",
    "being",
    "could",
    "every",
    "other",
    "there",
    "their",
    "these",
    "those",
    "where",
    "which",
    "while",
    "would",
    "should",
    "found",
    "owner",
    "prophet",
    "более",
    "будет",
    "всего",
    "можно",
    "может",
    "нужно",
    "потом",
    "после",
    "тогда",
    "только",
    "также",
    "чтобы",
    "этого",
    "который",
    "которые",
    "когда",
    "сейчас",
    "очень",
}
_SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
_HIT = re.compile(r"^\s+(\d+)[|-] ?(.*)$")
_NUMBERED = re.compile(r"^(\d+)\| ?(.*)$")
_FROM = re.compile(r"^(fact|task) #(\d+)")


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").casefold()) if w not in _STOP}


def _text(value) -> str:
    """A tool's output as text, to look for quotes in."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _parse(output):
    """A node tool's output may come as JSON in a string."""
    if isinstance(output, str) and output[:1] in "{[":
        try:
            return json.loads(output)
        except ValueError:
            return output
    return output


def _cut(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def peek(text: str, words: set[str], quotes: list[str]) -> tuple[str, list[int] | None, int]:
    """The piece of a text the answer draws on most: a found quote, or the
    sentence that shares most words with the answer and the one after it.
    (piece, [start, end] of what to mark in it, shared words)."""
    flat = " ".join((text or "").split())
    if not flat:
        return "", None, 0
    shared = len(words & _words(flat))
    low = flat.casefold()
    for q in quotes:
        at = low.find(" ".join(q.split()).casefold())
        if at >= 0:
            start = max(0, at - (PEEK_CHARS - len(q)) // 2)
            piece = flat[start : start + PEEK_CHARS]
            return piece, [at - start, min(len(piece), at - start + len(q))], max(shared, 99)
    sentences = [s for s in _SENTENCE.split(flat) if s.strip()]
    if not sentences:
        return "", None, shared
    scored = [len(words & _words(s)) for s in sentences]
    best = max(range(len(sentences)), key=lambda i: scored[i])
    first = sentences[best]
    piece = first
    if best + 1 < len(sentences) and len(piece) < PEEK_CHARS // 2:
        piece += " " + sentences[best + 1]
    if len(piece) > PEEK_CHARS:
        piece = piece[: PEEK_CHARS - 1] + "…"
    mark = [0, min(len(first), len(piece))] if scored[best] else None
    return piece, mark, shared


def _item(kind, label, detail, text, words, quotes, ref=None, always=False):
    piece, mark, shared = peek(text, words, quotes)
    if not always and shared < MIN_SHARED:
        return None
    return {
        "kind": kind,
        "label": label,
        "detail": detail,
        "peek": piece,
        "mark": mark,
        "ref": ref,
        "_score": shared,
    }


def _memory(found: dict, words, quotes) -> list[dict]:
    out = []
    for f in found.get("found") or []:
        source = str(f.get("from") or "memory")
        m = _FROM.match(source)
        # "2026-11-12T14:05+04:00" reads as "2026-11-12 14:05"; a file's section
        # says where in it, a chat's only repeats the chat.
        date = re.sub(r"T(\d\d:\d\d).*$", r" \1", str(f.get("date") or ""))
        section = f.get("section") if source.startswith("file ") else None
        detail = " · ".join(x for x in (date, section) if x)
        if m and m.group(1) == "fact":
            kind, label, ref = "fact", f"fact #{m.group(2)}", {"fact": int(m.group(2))}
        elif m:
            kind, label, ref = "task", f"task #{m.group(2)}", {"task": int(m.group(2))}
        elif source.startswith("file "):
            kind, label, ref = "file", source[5:], None
        elif " message #" in source:
            kind, label, ref = "message", source.split(" message #")[0].title(), None
        elif source.startswith("Prophet help: "):
            kind, label, ref = "help", source, None
        else:
            kind, label, ref = "memory", source[:1].upper() + source[1:], None
        item = _item(kind, _cut(label, 80), detail, f.get("text", ""), words, quotes, ref)
        if item:
            out.append(item)
    return out


def _read_file(output: dict, node, words, quotes) -> list[dict]:
    lines = [
        (int(m.group(1)), m.group(2)) for m in map(_NUMBERED.match, output["text"].split("\n")) if m
    ]
    path = str(output.get("path") or "")
    text = " ".join(t for _, t in lines)
    item = _item("file", path.rsplit("/", 1)[-1] or path, "", text, words, quotes)
    if item is None:
        return []
    best = max(lines, key=lambda n_t: len(words & _words(n_t[1])), default=(None, ""))
    item["detail"] = " · ".join(x for x in (f"line {best[0]}" if best[0] else "", node) if x)
    item["ref"] = {"file": path, "node": node, "line": best[0]}
    return [item]


def _search_files(output: dict, node, words, quotes) -> list[dict]:
    files: dict[str, list[tuple[int, str]]] = {}
    path = None
    for line in str(output.get("text") or "").split("\n"):
        hit = _HIT.match(line)
        if hit and path:
            files[path].append((int(hit.group(1)), hit.group(2)))
        elif line and not line.startswith(" "):
            path = line
            files.setdefault(path, [])
    out = []
    for path, lines in files.items():
        text = " ".join(t for _, t in lines)
        item = _item("file", path.rsplit("/", 1)[-1], "", text, words, quotes)
        if item:
            best = max(lines, key=lambda n_t: len(words & _words(n_t[1])))
            item["detail"] = " · ".join(x for x in (f"line {best[0]}", node) if x)
            item["ref"] = {"file": path, "node": node, "line": best[0]}
            out.append(item)
    return out


def _past(output: dict, words, quotes) -> list[dict]:
    out = []
    for t in output.get("tasks") or []:
        text = f"{t.get('goal', '')} {t.get('excerpt', '')}"
        item = _item(
            "task",
            f"task #{t['task_id']}",
            t.get("date") or "",
            text,
            words,
            quotes,
            {"task": t["task_id"]},
        )
        if item:
            out.append(item)
    return out


def _web(output, words, quotes) -> list[dict]:
    if not isinstance(output, dict):
        return []
    out = []
    if isinstance(output.get("url"), str) and output.get("text"):
        label = output.get("title") or output["url"]
        item = _item(
            "web",
            _cut(label, 80),
            _host(output["url"]),
            output["text"],
            words,
            quotes,
            {"url": output["url"]},
        )
        if item:
            out.append(item)
    for r in output.get("results") or []:
        if isinstance(r, dict) and isinstance(r.get("url"), str):
            text = f"{r.get('title', '')}. {r.get('snippet', '')}"
            item = _item(
                "web",
                _cut(r.get("title") or r["url"], 80),
                _host(r["url"]),
                text,
                words,
                quotes,
                {"url": r["url"]},
            )
            if item:
                out.append(item)
    return out


def _host(url: str) -> str:
    m = re.match(r"https?://(?:www\.)?([^/:?#]+)", url)
    return m.group(1) if m else ""


def _other(name: str, output, node, words, quotes) -> list[dict]:
    """A node tool with text output (mail, a plugin's server): one source."""
    text = (
        output.get("text")
        if isinstance(output, dict) and isinstance(output.get("text"), str)
        else _text(output)
    )
    item = _item("tool", name, node or "", text, words, quotes)
    return [item] if item else []


def collect(answer: str, spans: list[dict], queries: list[dict], asked: list[str]) -> dict:
    """The sources of an answer from its run's tool spans ({name, node, output})
    and saved queries ({id, source, tool, sql, row_count}); `asked` is what the
    owner wrote, which quotes may also come from.

    {"items": [...], "more": pieces looked at and not used, "missing": quotes
    not found, "looked": whether the run looked anything up}."""
    words = _words(answer)
    said = [q["quote"] for q in general.quotes(answer)]
    items: list[dict] = []
    looked_at = 0
    texts: list[str] = list(asked)
    for s in spans:
        name, output = s["name"], _parse(s.get("output"))
        if output is None or name in NOT_SOURCES:
            continue
        texts.append(_text(output))
        if name == "search_memory" and isinstance(output, dict):
            looked_at += len(output.get("found") or [])
            items += _memory(output, words, said)
        elif name == "read_file" and isinstance(output, dict) and "text" in output:
            looked_at += 1
            items += _read_file(output, s.get("node"), words, said)
        elif name == "search_files" and isinstance(output, dict):
            items += _search_files(output, s.get("node"), words, said)
        elif name == "search_past" and isinstance(output, dict):
            looked_at += len(output.get("tasks") or [])
            items += _past(output, words, said)
        elif isinstance(output, dict) and (
            "query_id" in output
            or any(
                isinstance(r, dict) and ("query_id" in r or "sql" in r)
                for r in output.get("results") or []
            )
        ):
            continue  # SQL: listed from the saved queries below
        elif (
            s.get("node") and isinstance(output, dict) and ("url" in output or "results" in output)
        ):
            looked_at += 1 + len(output.get("results") or [])
            items += _web(output, words, said)
        elif s.get("node"):
            looked_at += 1
            items += _other(name, output, s.get("node"), words, said)
    for q in queries:
        items.append(
            {
                "kind": "query",
                "label": f"query #{q['id']}",
                "detail": q.get("source") or q.get("tool") or "",
                "peek": _cut(q.get("sql") or "", PEEK_CHARS),
                "mark": None,
                "ref": {"query": q["id"]},
                "_score": 1000,
            }
        )
    # One chip per source, the best match first among those of a kind.
    seen, kept = set(), []
    for item in sorted(items, key=lambda i: -i["_score"]):
        key = (item["kind"], item["label"], item["detail"])
        if key in seen:
            continue
        seen.add(key)
        kept.append(item)
    order = {id(i): n for n, i in enumerate(items)}
    kept = sorted(kept[:MAX_ITEMS], key=lambda i: order[id(i)])
    for item in kept:
        item.pop("_score", None)
    looked = bool(kept) or looked_at > 0 or bool(queries)
    missing = []
    if looked:
        for q in said:
            fragments = [f for f in re.split(r"\s*(?:…|\.\.\.)\s*", q) if f.strip()]
            if not any(general._holds(fragments, t) for t in texts):
                missing.append(_cut(q, QUOTE_CHARS))
    return {
        "items": kept,
        "more": max(0, looked_at - sum(1 for i in kept if i["kind"] != "query")),
        "missing": missing,
        "looked": looked,
    }


async def keep(conn, run_id: int, answer: str) -> dict | None:
    """Work out an owner's chat answer's sources and keep them with its run."""
    run = await (await conn.execute("SELECT state FROM runs WHERE id = %s", (run_id,))).fetchone()
    if run is None or not (run["state"] or {}).get("chat"):
        return None
    spans = await (
        await conn.execute(
            "SELECT name, node, output FROM trace_spans"
            " WHERE run_id = %s AND kind = 'tool' AND error IS NULL ORDER BY id",
            (run_id,),
        )
    ).fetchall()
    queries = await (
        await conn.execute(
            "SELECT id, source, tool, sql, row_count FROM queries WHERE run_id = %s ORDER BY id",
            (run_id,),
        )
    ).fetchall()
    asked = [
        m.get("content") or ""
        for m in (run["state"].get("messages") or [])
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    found = collect(answer, spans, queries, asked)
    await conn.execute(
        "UPDATE runs SET state = jsonb_set(state, '{sources}', %s) WHERE id = %s",
        (Jsonb(found), run_id),
    )
    return found


def telegram_line(found: dict | None) -> str:
    """One line for the end of a Telegram answer: its sources, and quotes not found."""
    if not found or not found.get("looked"):
        return ""
    parts = []
    names = [f"{i['label']}" + (f" ({i['detail']})" if i["detail"] else "") for i in found["items"]]
    if names:
        parts.append("_Sources: " + "; ".join(names[:6]) + (" …" if len(names) > 6 else "") + "_")
    for q in found.get("missing") or []:
        parts.append(f"⚠️ Not found in the sources: «{q}»")
    return "\n".join(parts)
