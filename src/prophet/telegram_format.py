"""Prophet's Markdown answers as Telegram messages.

Telegram shows a small part of HTML (`b`, `i`, `s`, `code`, `pre`, `a`,
`blockquote`), so headings become bold lines, list markers become bullets,
and a Markdown table becomes a `pre` block with aligned columns, which reads
well in a monospace font on a phone. Every piece of text is escaped first:
the answer is data, never markup of its own.

`messages` cuts the result into parts Telegram accepts (4096 characters
after its own parsing; we keep under LIMIT) only between blocks, and splits
a block that is too long by itself into several of the same kind, so no
tag is ever cut. `document` makes one standalone HTML page of a whole
answer, for an answer too long to read as messages.
"""

import html
import re

LIMIT = 3900
FENCE = re.compile(r"^```\s*([\w+-]*)\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
NUMBERED = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
QUOTE = re.compile(r"^>\s?(.*)$")
RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
CODE = re.compile(r"`([^`\n]+)`")
LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__")
ITALIC = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")
STRIKE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")


def inline(text: str) -> str:
    """One line's Markdown as Telegram HTML; code spans keep their text as is."""
    out, last = [], 0
    for match in CODE.finditer(text):
        out.append(_marks(text[last : match.start()]))
        out.append(f"<code>{html.escape(match.group(1), quote=False)}</code>")
        last = match.end()
    out.append(_marks(text[last:]))
    return "".join(out)


def _marks(text: str) -> str:
    links: list[str] = []

    def keep(match: re.Match) -> str:
        url = html.escape(match.group(2), quote=True)
        links.append(f'<a href="{url}">{html.escape(match.group(1), quote=False)}</a>')
        return f"\0{len(links) - 1}\0"

    text = LINK.sub(keep, text)
    text = html.escape(text, quote=False)
    text = BOLD.sub(lambda m: f"<b>{m.group(1) or m.group(2)}</b>", text)
    text = ITALIC.sub(lambda m: f"<i>{m.group(1)}</i>", text)
    text = STRIKE.sub(lambda m: f"<s>{m.group(1)}</s>", text)
    return re.sub(r"\0(\d+)\0", lambda m: links[int(m.group(1))], text)


def _cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip().replace("**", "").replace("`", "") for c in re.split(r"(?<!\\)\|", line)]


def table_text(rows: list[list[str]]) -> str:
    """A table as aligned plain text: columns padded, a rule under the header."""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    sizes = [max(len(r[i]) for r in rows) for i in range(width)]
    lines = ["  ".join(c.ljust(sizes[i]) for i, c in enumerate(r)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * s for s in sizes))
    return "\n".join(lines)


def blocks(text: str) -> list[tuple[str, str]]:
    """The answer as (kind, content) blocks: "pre" content is plain text, the
    rest is Telegram HTML already."""
    out: list[tuple[str, str]] = []
    lines = (text or "").replace("\r\n", "\n").split("\n")
    para: list[str] = []

    def flush() -> None:
        if para:
            out.append(("text", "\n".join(para)))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        fence = FENCE.match(line.strip())
        if fence:
            flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            out.append(("pre", "\n".join(code)))
            i += 1
            continue
        if TABLE_ROW.match(line) and i + 1 < len(lines) and TABLE_RULE.match(lines[i + 1]):
            flush()
            rows = [_cells(line)]
            i += 2
            while i < len(lines) and TABLE_ROW.match(lines[i]):
                rows.append(_cells(lines[i]))
                i += 1
            out.append(("pre", table_text(rows)))
            continue
        if not line.strip():
            flush()
        elif heading := HEADING.match(line):
            flush()
            out.append(("text", f"<b>{inline(heading.group(2).replace('**', ''))}</b>"))
        elif RULE.match(line):
            flush()
        elif quote := QUOTE.match(line):
            flush()
            quoted = [quote.group(1)]
            while i + 1 < len(lines) and (q := QUOTE.match(lines[i + 1])):
                quoted.append(q.group(1))
                i += 1
            out.append(("text", "<blockquote>" + "\n".join(map(inline, quoted)) + "</blockquote>"))
        elif bullet := BULLET.match(line):
            depth = len(bullet.group(1).expandtabs(4)) // 2
            para.append("  " * depth + "• " + inline(bullet.group(2)))
        elif numbered := NUMBERED.match(line):
            depth = len(numbered.group(1).expandtabs(4)) // 2
            para.append("  " * depth + f"{numbered.group(2)}. " + inline(numbered.group(3)))
        else:
            para.append(inline(line))
        i += 1
    flush()
    return out


def _render(kind: str, content: str) -> str:
    if kind == "pre":
        return f"<pre>{html.escape(content, quote=False)}</pre>"
    return content


def _pieces(kind: str, content: str, limit: int) -> list[str]:
    """One block as rendered pieces each under `limit`, cut between lines."""
    whole = _render(kind, content)
    if len(whole) <= limit:
        return [whole]
    pieces, part = [], []
    for line in content.split("\n"):
        while len(_render(kind, line)) > limit:  # one huge line: cut it
            cut = limit // 2 if kind == "pre" else limit - 20
            if kind == "text":  # never cut inside a tag or an entity
                at = max(line.rfind(" ", 0, cut), cut // 2)
                while "<" in line[:at] and line[:at].rfind("<") > line[:at].rfind(">"):
                    at = line[:at].rfind("<")
                cut = at or cut
            if part:
                pieces.append(_render(kind, "\n".join(part)))
                part = []
            pieces.append(_render(kind, line[:cut]))
            line = line[cut:]
        if part and len(_render(kind, "\n".join([*part, line]))) > limit:
            pieces.append(_render(kind, "\n".join(part)))
            part = []
        part.append(line)
    if part:
        pieces.append(_render(kind, "\n".join(part)))
    return pieces


def messages(text: str, limit: int = LIMIT, prefix: str = "") -> list[str]:
    """The answer as Telegram HTML messages, each under `limit` characters.
    `prefix` (HTML) starts every message."""
    room = limit - len(prefix)
    out, current = [], ""
    for kind, content in blocks(text):
        for piece in _pieces(kind, content, room):
            joined = f"{current}\n\n{piece}" if current else piece
            if len(joined) > room and current:
                out.append(prefix + current)
                current = piece
            else:
                current = joined
    if current or not out:
        out.append(prefix + (current or "(empty answer)"))
    return out


def document(text: str, title: str) -> str:
    """A whole answer as one HTML page that opens well on a phone."""
    body = []
    for kind, content in blocks(text):
        if kind == "pre":
            body.append(_render(kind, content))
        else:
            body.append("<p>" + content.replace("\n", "<br>") + "</p>")
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>"
        "body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:0 auto;padding:1rem;"
        "color:#18181b;background:#fff}"
        "pre{overflow-x:auto;background:#f4f4f5;padding:.75rem;border-radius:.5rem;"
        "font-size:13px}"
        "code{background:#f4f4f5;padding:0 .2em;border-radius:.25rem}"
        "blockquote{border-left:3px solid #d4d4d8;margin:0;padding-left:.75rem;color:#52525b}"
        "a{color:#2563eb}"
        "@media (prefers-color-scheme:dark){body{background:#18181b;color:#e4e4e7}"
        "pre,code{background:#27272a}blockquote{color:#a1a1aa}}"
        f"</style></head><body><h1 style='font-size:1.25rem'>{html.escape(title)}</h1>"
        + "\n".join(body)
        + "</body></html>"
    )
