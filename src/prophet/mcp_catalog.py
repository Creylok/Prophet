"""MCP servers the owner adds to a node from the Nodes page (Prophet_v2#272).

The catalog is fixed here: each entry runs one server of the universal
prophet-mcp repository at a pinned tag, with the settings it reads from its
environment. The owner picks a server, fills its settings and presses Add;
the core passes them to the node, which writes its own config.json and
restarts. A secret goes through the core in transit only: it is never kept
in the database, written to a log or shown back (a set secret reads "set").

This is one of the cases where the core tells a node to install code (rule 6
in CLAUDE.md): only the owner's button asks for it, never a model or an
agent, and only for a server in this catalog at its pinned tag. A server with
any other command stays a hand edit of the node's config.json.
"""

import re
from dataclasses import dataclass, field

REPO = "https://github.com/Creylok/prophet-mcp"
TAG = "v0.6.1"
DOCS = f"{REPO}/blob/{TAG}"

# A server's name in the node's config: its tools are called `<name>_<tool>`.
NAME = re.compile(r"^[a-z][a-z0-9_]{0,23}$")
CAPABILITY = "node_mcp_set"  # the node's call behind the form
MAX_VALUE = 4000  # characters in one setting


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    hint: str = ""
    required: bool = False
    secret: bool = False


@dataclass(frozen=True)
class Server:
    id: str
    title: str
    about: str
    entry: str  # the script of prophet-mcp that runs it
    docs: str
    settings: tuple[Setting, ...] = field(default_factory=tuple)
    # At least one of these settings must be set (a search engine for web).
    one_of: tuple[str, ...] = ()

    def command(self) -> dict:
        return {"command": "uvx", "args": ["--from", f"git+{REPO}@{TAG}", self.entry]}

    def public(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "about": self.about,
            "docs": self.docs,
            "version": TAG,
            "one_of": list(self.one_of),
            "settings": [s.__dict__ for s in self.settings],
        }


CATALOG = {
    s.id: s
    for s in (
        Server(
            id="web",
            title="Web: search and pages",
            about="web_search finds pages, web_read reads a page or a PDF as text."
            " Both only read: mark them Reads on this page.",
            entry="prophet-mcp-web",
            docs=f"{REPO}#web-search-and-pages",
            one_of=("WEB_SEARXNG_URL", "BRAVE_API_KEY"),
            settings=(
                Setting(
                    "WEB_SEARXNG_URL",
                    "SearXNG address",
                    "Your own SearXNG with JSON on, such as http://127.0.0.1:8888. Free.",
                ),
                Setting(
                    "BRAVE_API_KEY",
                    "Brave Search API key",
                    "From brave.com/search/api. Paid per search, with a monthly free credit.",
                    secret=True,
                ),
                Setting(
                    "WEB_READ_FROM",
                    "Read pages from",
                    '"any" (default) or "search": only pages a search found.',
                ),
                Setting(
                    "WEB_ALLOWED_DOMAINS",
                    "Only these sites",
                    "Comma separated, such as example.com, docs.example.org. Empty: any.",
                ),
                Setting("WEB_BLOCKED_DOMAINS", "Never these sites", "Comma separated."),
                Setting(
                    "WEB_MONTHLY_LIMIT",
                    "Paid searches a month",
                    "A cap on Brave searches. Empty: no cap.",
                ),
                Setting("WEB_LANGUAGE", "Language", "Such as en or ru. Empty: any."),
            ),
        ),
        Server(
            id="mail",
            title="Mail: send and read",
            about="mail_send sends one mail with files from the shared folder, only to"
            " allowed addresses (keep it Acts, so each mail waits for your card)."
            " mail_search and mail_save_attachments read mail from allowed senders.",
            entry="prophet-mcp-mail",
            docs=f"{DOCS}/src/prophet_mcp/mail.py",
            settings=(
                Setting("MAIL_SMTP_HOST", "SMTP server", "Such as smtp.gmail.com.", True),
                Setting("MAIL_SMTP_PORT", "SMTP port", "465 (SSL, default) or 587 (STARTTLS)."),
                Setting("MAIL_USERNAME", "User name", "Usually your address.", True),
                Setting(
                    "MAIL_PASSWORD",
                    "Password",
                    "An app password, not the account's own password.",
                    True,
                    True,
                ),
                Setting(
                    "MAIL_ALLOWED_TO",
                    "May send to",
                    'Addresses, or "@domain" for a whole domain, comma separated.',
                    True,
                ),
                Setting("MAIL_FROM", "From address", "Empty: the user name."),
                Setting("MAIL_FROM_NAME", "From name"),
                Setting(
                    "MAIL_IMAP_HOST", "IMAP server", "For reading mail, such as imap.gmail.com."
                ),
                Setting("MAIL_FOLDER", "Folder to read", "Default INBOX."),
                Setting(
                    "MAIL_ALLOWED_FROM",
                    "Read mail from",
                    'Addresses, or "@domain", comma separated. Other mail is never read.',
                ),
            ),
        ),
        Server(
            id="telegram",
            title="Telegram bot in your chats",
            about="A bot that posts and reads in channels and groups you name: send and"
            " edit (acts), messages, replies and stats (read).",
            entry="prophet-mcp-telegram",
            docs=f"{DOCS}/src/prophet_mcp/telegram.py",
            settings=(
                Setting(
                    "TG_BOT_TOKEN",
                    "Bot token",
                    "From @BotFather. Add the bot to the chats as an admin.",
                    True,
                    True,
                ),
                Setting(
                    "TG_CHATS",
                    "Chats",
                    "name=chat, comma separated: news=@my_channel, team=-1001234567890.",
                    True,
                ),
                Setting("TG_MAX_PER_DAY", "Messages a day per chat", "Default 20."),
                Setting("TG_POLL_SECONDS", "Check for news every (s)", "Default 60."),
                Setting("TG_KEEP_DAYS", "Keep collected messages (days)", "Default 90."),
            ),
        ),
    )
}


def catalog() -> list[dict]:
    return [s.public() for s in CATALOG.values()]


def message(server_id: str, name: str, values: dict, have: list[str] | None = None) -> dict:
    """The node's `node_mcp_set` arguments for a catalog server.

    `values` are the owner's settings: a string sets one, "" clears it, None
    (or no key) keeps what the node has. `have` are the keys the node has now
    for that server (from its hello), to check the required ones.
    """
    server = CATALOG.get(server_id)
    if server is None:
        raise CatalogError("unknown_server")
    if not isinstance(name, str) or not NAME.match(name):
        raise CatalogError("bad_name")
    known = {s.key: s for s in server.settings}
    env: dict[str, str | None] = {}
    for key, value in (values or {}).items():
        if key not in known:
            raise CatalogError(f"unknown_setting:{key}")
        if value is None:
            continue
        if not isinstance(value, str) or len(value) > MAX_VALUE or "\n" in value.strip():
            raise CatalogError(f"bad_value:{key}")
        env[key] = value.strip()
    after = {k for k in (have or []) if k in known}
    after |= {k for k, v in env.items() if v}
    after -= {k for k, v in env.items() if not v}
    missing = [s.key for s in server.settings if s.required and s.key not in after]
    if missing:
        raise CatalogError(f"missing:{missing[0]}")
    if server.one_of and not after & set(server.one_of):
        raise CatalogError(f"missing:{server.one_of[0]}")
    return {"name": name, "spec": {**server.command(), "catalog": server.id}, "env": env}
