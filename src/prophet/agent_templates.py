"""Agent templates for an empty Agents page (Prophet_v2#279).

A template is a description for the Agent builder, the same text the owner
would type under "From description": Prophet drafts the agent from it in the
project's chat, with the tools the owner's nodes really have, and nothing is
made until the owner presses Create. A template names the node tools it needs
by the name a catalog server gives them (`mcp_catalog`), so the page can say
which are missing or switched off and point to the MCP form on Nodes.

Templates are universal: nothing here is about one company or one field.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Need:
    tool: str  # the tool's own name; on a node it is `<server>_<tool>`
    catalog: str | None  # the catalog server that has it (Nodes → Add MCP server)
    label: str


@dataclass(frozen=True)
class Template:
    id: str
    title: str
    about: str
    request: str  # what the Agent builder is asked
    needs: tuple[Need, ...] = field(default_factory=tuple)
    read_files: bool = False  # it reads granted folders (Edit agent → Read files)


WEB_READ = Need("web_read", "web", "Web: web_read")
WEB_SEARCH = Need("web_search", "web", "Web: web_search")
MAIL_SEARCH = Need("mail_search", "mail", "Mail: mail_search")

TEMPLATES = (
    Template(
        "morning",
        "Morning summary",
        "Every morning: today's reminders, what changed in memory yesterday, tasks that"
        " ended or failed, and what waits for you.",
        "Every day at 8:00, write me a short morning summary: the facts whose reminders"
        " are due today, what was added to memory in the last day, the tasks that ended or"
        " failed since yesterday and anything that waits for my decision. Use only Prophet's"
        " own tools (memory, tasks); keep it under 15 lines, most important first.",
    ),
    Template(
        "mail",
        "Mail digest",
        "Twice a day: new mail from the senders you allow, sorted into what needs an"
        " answer and what is only for reading.",
        "Twice a day, at 9:00 and 16:00, look for new mail since the last run with"
        " mail_search and write me a digest: first the letters that need my answer (who,"
        " what they want, by when), then the rest in one line each. Never send mail.",
        (MAIL_SEARCH,),
    ),
    Template(
        "page",
        "Watch a web page",
        "Every few hours: reads a page you name and tells you only when its content"
        " changed, and what changed.",
        "Every 3 hours read the web page I name with web_read (ask me which page) and"
        " compare it with what you read last time (keep a short summary of it in your"
        " result). Tell me only when something that matters changed, and what; say nothing"
        " when it is the same.",
        (WEB_READ,),
    ),
    Template(
        "news",
        "News on a topic",
        "Every morning: searches the web for a topic you name and gives the new findings"
        " with their links.",
        "Every morning at 7:30 search the web with web_search for news on the topic I name"
        " (ask me which topic and in which language), read the two or three most relevant"
        " pages with web_read and give me five short points with a link each. Leave out"
        " what you already reported before.",
        (WEB_SEARCH, WEB_READ),
    ),
    Template(
        "folder",
        "New files in a folder",
        "Every hour: looks at a folder you granted and describes the files that are new"
        " there since last time.",
        "Every hour list the folder I name on my machine (ask me which one; I grant it on"
        " a card) and compare with the files you saw last time. For each new or changed"
        " file read it and tell me in two lines what it is. Say nothing when nothing is new.",
        read_files=True,
    ),
    Template(
        "weekly",
        "Weekly report from a source",
        "Every Monday: a short report on last week from one of your data sources, with"
        " the numbers checked by queries.",
        "Every Monday at 9:00 make a short report on the last full week from the data"
        " source of this project (ask me which numbers matter): the main totals, the change"
        " against the week before, and anything unusual, each number from a query. Start it"
        " as a task, so the numbers are checked.",
    ),
)


def _have(tools: list[dict], need: Need) -> str:
    """ "on", "off" (a node has it, not allowed) or "missing"."""
    found = [t for t in tools if t["name"] == need.tool or t["name"].endswith(f"_{need.tool}")]
    if any(t["enabled"] for t in found):
        return "on"
    return "off" if found else "missing"


async def listing(conn) -> list[dict]:
    """The templates, each with its needs and whether the nodes have them."""
    tools = await (await conn.execute("SELECT name, enabled FROM node_tools")).fetchall()
    out = []
    for t in TEMPLATES:
        needs = [
            {"tool": n.tool, "catalog": n.catalog, "label": n.label, "state": _have(tools, n)}
            for n in t.needs
        ]
        out.append(
            {
                "id": t.id,
                "title": t.title,
                "about": t.about,
                "request": t.request,
                "read_files": t.read_files,
                "needs": needs,
                "ready": all(n["state"] == "on" for n in needs),
            }
        )
    return out
