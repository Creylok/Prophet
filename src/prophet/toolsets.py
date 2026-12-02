"""Fewer tools in each call of the owner's chat (Prophet_v2#280).

A chat that offers every tool (Prophet's own, every source, every allowed node
tool) confuses a small local model. While a chat has more than NARROW_OVER
tools, the code offers a fixed core and only the groups the conversation
needs: those whose words are in the owner's recent messages, whose tools this
chat used lately or in this run, plus `open_tools`, which lists the closed
groups so the model can open one by name. No model decides what is offered;
it only asks to open a group, and the next call of the run has it.

Groups: files (folders, pictures, commands, sending files), data (sources and
evidence), agents (the Agent builder), models (servers of models), and one
group per MCP server of each node. Everything else is the core.

A node's MCP server names its own words: a tool description may end with a line
"Words: свет, ламп, подсветк, light" (stems, comma-separated, any language), and
those words open that server's group too.
"""

import re

from prophet.tools import Tool, ToolError

NARROW_OVER = 30  # a chat with this many tools or fewer gets them all
RECENT_TEXTS = 3  # the owner's last messages whose words open groups
LATELY_RUNS = 3  # a group a chat used in its last few runs stays open...
LATELY_HOURS = 24  # ...and so does one it used in the last day
WORDS_LINE = re.compile(r"^\s*words:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
OPEN = "open_tools"

FILES = (
    "request_folder",
    "list_files",
    "search_files",
    "read_file",
    "look_at",
    "run_command",
    "make_folder",
    "write_file",
    "edit_file",
    "send_file",
)
DATA = ("analyze", "get_query", "describe_source")
AGENTS = ("draft_agent",)
MODELS = ("list_llm_nodes",)

# Word stems, in English and Russian, that open a group (matched at word starts).
# They err on the side of opening: a group too many costs less than a missing tool.
WORDS = {
    "files": "file folder director document pdf docx xlsx xls csv txt picture photo image"
    " screenshot scan attach command script terminal shell bash send upload download"
    " файл папк каталог документ картин фото изображ скрин скан вложен команд скрипт"
    " терминал запуст отправ пришли скача загруз",
    "data": "sql query queries source table data databas count sum total average report"
    " number how_many statistic metric trend period week month year compare evidence"
    " запрос источник таблиц данн баз сколько посчит сумм средн итог отчёт отчет цифр"
    " числ статист метрик тренд период недел месяц год сравн",
    "agents": "agent schedul automat every daily weekly monthly hourly routine"
    " агент расписан автомат каждый каждое каждую каждые ежедн еженед ежемес регулярн",
    "models": "model node server gpu ollama llama модел нод сервер видеокарт",
    # Node servers: the server's own name and its tools' words open it, and these.
    "web": "web internet site page url http search google news browse"
    " интернет сайт страниц ссылк поиск найди загугли новост",
    "mail": "mail email e-mail letter inbox smtp imap почт письм ящик",
    "telegram": "telegram channel телеграм канал",
}


def _stems(text: str) -> list[str]:
    """Stems split by spaces; "_" joins the words of one stem ("how_many")."""
    return [w.replace("_", " ") for w in text.split() if w]


def _hit(text: str, stems: list[str]) -> bool:
    return any(re.search(rf"(?<![\w]){re.escape(s)}", text) for s in stems)


def group_of(tool: Tool) -> str | None:
    """The group a tool is in; None for the core."""
    if tool.source is not None or tool.name in DATA:
        return "data"
    if tool.name in FILES:
        return "files"
    if tool.name in AGENTS:
        return "agents"
    if tool.name in MODELS:
        return "models"
    if tool.node is not None:
        return f"{tool.node}: {tool.server or 'tools'}"
    return None


def _about(group: str, tools: list[Tool]) -> str:
    if group == "files":
        return "files and folders on machines: list, search, read, write, pictures, commands"
    if group == "data":
        sources = sorted({t.source for t in tools if t.source})
        named = f" ({', '.join(sources)})" if sources else ""
        return f"SQL on data sources{named}, saved queries, analysis"
    if group == "agents":
        return "draft an autonomous agent"
    if group == "models":
        return "the model servers"
    return "node tools: " + ", ".join(sorted(t.remote or t.name for t in tools))[:300]


def _words(group: str, tools: list[Tool]) -> list[str]:
    if group in WORDS:
        return _stems(WORDS[group])
    node, _, server = group.partition(": ")
    stems = [node, server] if server != "tools" else [node]
    for t in tools:  # a tool's own words: web_search -> web, search
        stems += [w for w in re.split(r"[_\W]+", (t.remote or t.name).lower()) if len(w) >= 4]
        stems += described(t.description)
    for key in ("web", "mail", "telegram"):
        if key in server or any(key in (t.remote or "") for t in tools):
            stems += _stems(WORDS[key])
    return [s.lower() for s in stems if s]


def described(description: str) -> list[str]:
    """The words a server gives its tool on a "Words:" line of its description."""
    out = []
    for line in WORDS_LINE.findall(description or ""):
        out += [w.strip().lower() for w in line.split(",") if len(w.strip()) >= 3]
    return out


def owner_text(messages: list[dict]) -> str:
    """The owner's last few messages in the run, lower case."""
    said = [m.get("content") or "" for m in messages if m.get("role") == "user"]
    return "\n".join(str(t) for t in said[-RECENT_TEXTS:]).lower()


def called(messages: list[dict]) -> tuple[set[str], set[str]]:
    """Tools this run called, and the groups it opened with open_tools."""
    names, opened = set(), set()
    for m in messages:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            names.add(fn.get("name") or "")
            if fn.get("name") == OPEN and isinstance(fn.get("arguments"), dict):
                opened.add(str(fn["arguments"].get("group") or ""))
    return names, opened


def narrow(tools: dict[str, Tool], text: str, used: set[str], opened: set[str]) -> dict[str, Tool]:
    """The tools one chat call offers: all of them when they are few; else the
    core, the groups the owner's words, the tools used and open_tools opened,
    and open_tools for the rest."""
    if len(tools) <= NARROW_OVER:
        return tools
    groups: dict[str, list[Tool]] = {}
    for t in tools.values():
        g = group_of(t)
        if g is not None:
            groups.setdefault(g, []).append(t)
    shown = set(opened)
    for g, members in groups.items():
        if any(t.name in used for t in members) or _hit(text, _words(g, members)):
            shown.add(g)
    out = {n: t for n, t in tools.items() if group_of(t) in (None, *shown)}
    closed = {g: m for g, m in groups.items() if g not in shown}
    if closed:
        out[OPEN] = open_tool({g: _about(g, m) for g, m in closed.items()})
    return out


def open_tool(closed: dict[str, str]) -> Tool:
    """open_tools: the model asks for a closed group; the next call has its tools."""
    listed = "; ".join(f'"{g}": {about}' for g, about in sorted(closed.items()))

    async def run(args: dict, ctx) -> dict:
        group = args.get("group")
        if group not in closed:
            raise ToolError(f"no closed group {group!r}: one of {sorted(closed)}")
        return {"opened": group, "note": "its tools are offered from your next step"}

    return Tool(
        OPEN,
        "Some tools are put away to keep this list short. Open a group when the owner's"
        f" request needs it; its tools come on your next step. Closed groups: {listed}.",
        {
            "type": "object",
            "properties": {"group": {"type": "string", "enum": sorted(closed)}},
            "required": ["group"],
        },
        run,
    )
