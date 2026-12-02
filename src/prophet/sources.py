"""Data sources: databases the agents query, defined by the owner in Omniscient.

A source (ClickHouse, PostgreSQL or MS SQL Server) has a name, an address, a user and a password,
and the node that runs its queries. A source of kind "files" is a folder on its
node, granted for reading, whose CSV, Excel, Parquet and JSON files the node
reads as tables with DuckDB (`node/src/prophet_node/filesql.py`); it has no
user and no password. The owner enters the password once; it
is stored encrypted (`prophet/vault.py`) and never shown again. For each
call the core sends the connection to the node over the node's WebSocket,
and the node runs the query (`node/src/prophet_node/daemon.py`, `source_query`), so
heavy SQL never runs on the core's machine.

Each enabled source whose node is online is one tool for the model,
`query_<name>`: the model chooses the source and writes the SQL; it never
sees or chooses the connection. Every result is kept as evidence. A source
linked to projects is a tool only in their runs (and the main chat), so a
project's tasks never look for its data in another project's database.
"""

from psycopg.types.json import Jsonb

from prophet import query_templates, source_lessons
from prophet.nodes import CALL_TIMEOUT
from prophet.profile import Profiler, describe_tool
from prophet.tools import Tool, ToolError
from prophet.vault import Vault, VaultError
from prophet_node import clickhouse, filesql, mssql, postgres

KINDS = ("clickhouse", "postgres", "mssql", "files")
NO_PASSWORD = ("files",)
CAPABILITY = "source_query"
DESCRIPTIONS = {
    "clickhouse": clickhouse.DESCRIPTION,
    "postgres": postgres.DESCRIPTION,
    "mssql": mssql.DESCRIPTION,
    "files": filesql.DESCRIPTION,
}
SETTINGS = ("max_execution_time", "max_result_rows", "max_result_bytes")
# The node gives a query its max_execution_time plus 30 s; the core waits a
# minute longer, so a slow query ends with the database's own error.
NODE_WAIT_EXTRA = 60


def wait_for(settings: dict) -> float:
    """How long the core waits for a query to a source with these settings."""
    limit = settings.get("max_execution_time")
    if type(limit) is not int or limit <= 0:
        return CALL_TIMEOUT
    return max(CALL_TIMEOUT, float(limit + NODE_WAIT_EXTRA))


_FIELDS = ("description", "node_id", "url", "username", "enabled", "settings")


def tool_name(source: str) -> str:
    return f"query_{source}"


def usable(source: dict, project_id: int | None) -> bool:
    """May a run in this project (None: the main chat) query this source?"""
    return project_id is None or not source["projects"] or project_id in source["projects"]


class Sources:
    def __init__(self, db, hub, vault: Vault):
        self.db = db
        self.hub = hub
        self.vault = vault
        self.folders = None  # prophet.folders.Folders, set by the app: grants for files
        self.profiler = Profiler(db, self.run)

    async def all(self) -> list[dict]:
        """Every source, without its password."""
        async with self.db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT s.id, s.name, s.kind, s.description, s.node_id, n.name AS node,"
                    " s.url, s.username, s.secret IS NOT NULL AS has_password, s.settings,"
                    " s.enabled, s.created_at, s.updated_at,"
                    " coalesce((SELECT array_agg(ps.project_id ORDER BY ps.project_id)"
                    "  FROM project_sources ps WHERE ps.source_id = s.id), '{}') AS projects"
                    " FROM sources s LEFT JOIN nodes n ON n.id = s.node_id ORDER BY s.name"
                )
            ).fetchall()

    async def create(self, body: dict) -> int:
        secret = self.vault.encrypt(body["password"]) if body.get("password") else None
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "INSERT INTO sources (name, kind, description, node_id, url, username,"
                    " secret, settings) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                    (
                        body["name"],
                        body["kind"],
                        body.get("description", ""),
                        body.get("node_id"),
                        body["url"],
                        body["username"],
                        secret,
                        Jsonb(body.get("settings") or {}),
                    ),
                )
            ).fetchone()
        return row["id"]

    async def update(self, source_id: int, body: dict) -> bool:
        """Change the given fields; a password, if given, replaces the stored one."""
        given = {k: k in body and (body[k] is not None or k == "node_id") for k in _FIELDS}
        secret = self.vault.encrypt(body["password"]) if body.get("password") else None
        settings = Jsonb(body.get("settings") or {})
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "UPDATE sources SET"
                " description = CASE WHEN %s THEN %s ELSE description END,"
                " node_id = CASE WHEN %s THEN %s ELSE node_id END,"
                " url = CASE WHEN %s THEN %s ELSE url END,"
                " username = CASE WHEN %s THEN %s ELSE username END,"
                " enabled = CASE WHEN %s THEN %s ELSE enabled END,"
                " settings = CASE WHEN %s THEN %s ELSE settings END,"
                " secret = coalesce(%s, secret), updated_at = now()"
                " WHERE id = %s",
                (
                    given["description"],
                    body.get("description"),
                    given["node_id"],
                    body.get("node_id"),
                    given["url"],
                    body.get("url"),
                    given["username"],
                    body.get("username"),
                    given["enabled"],
                    body.get("enabled"),
                    given["settings"],
                    settings,
                    secret,
                    source_id,
                ),
            )
        return cur.rowcount == 1

    async def delete(self, source_id: int) -> bool:
        async with self.db.connection() as conn:
            cur = await conn.execute("DELETE FROM sources WHERE id = %s", (source_id,))
        return cur.rowcount == 1

    async def _source(self, *, name: str | None = None, source_id: int | None = None):
        async with self.db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT s.*, n.name AS node, n.info FROM sources s"
                    " LEFT JOIN nodes n ON n.id = s.node_id"
                    " WHERE s.name = %s OR s.id = %s",
                    (name, source_id),
                )
            ).fetchone()

    async def run(self, name: str, sql: str, *, check_enabled: bool = True) -> object:
        """Run SQL on a source through its node; the node's answer is a sql_result."""
        source = await self._source(name=name)
        if source is None:
            raise ToolError(f"no source {name}")
        if check_enabled and not source["enabled"]:
            raise ToolError(f"source {name} is disabled")
        if source["node"] is None:
            raise ToolError(f"source {name} has no node to run its queries")
        capabilities = (source["info"] or {}).get("capabilities") or []
        if CAPABILITY not in capabilities or (
            source["kind"] != "clickhouse" and f"source:{source['kind']}" not in capabilities
        ):
            raise ToolError(
                f"node {source['node']} cannot run {source['kind']} queries: update prophet-node"
            )
        settings = {k: v for k, v in (source["settings"] or {}).items() if k in SETTINGS}
        if source["kind"] == "files":
            if self.folders is None:
                raise ToolError("files sources are not set up")
            # Checked on every call: a grant the owner takes back closes the source.
            root, real = await self.folders.root_for(source["node"], source["url"])
            connection = {"kind": "files", "url": real, "root": root, **settings}
        else:
            if source["secret"] is None:
                raise ToolError(f"source {name} has no password")
            try:
                password = self.vault.decrypt(source["secret"])
            except VaultError as exc:
                raise ToolError(str(exc)) from None
            connection = {
                "kind": source["kind"],
                "url": source["url"],
                "user": source["username"],
                "password": password,
                **settings,
            }
        return await self.hub.call(
            source["node"],
            CAPABILITY,
            {"connection": connection, "sql": sql},
            timeout=wait_for(settings),
        )

    async def test(self, source_id: int) -> dict | None:
        """Can the node reach the source, as a read-only user? Never raises."""
        source = await self._source(source_id=source_id)
        if source is None:
            return None
        try:
            out = await self.run(source["name"], "SELECT 1", check_enabled=False)
        except ToolError as exc:
            return {"ok": False, "error": str(exc)}
        ok = isinstance(out, dict) and out.get("kind") == "sql_result"
        return {"ok": ok, "error": None if ok else "the node gave no query result"}

    async def agent_tools(self, project_id: int | None = None) -> list[Tool]:
        """One tool per enabled source whose node is online and that the run may use,
        and describe_source for all of them."""
        online = self.hub.online()
        tools = []
        described = []
        async with self.db.connection() as conn:
            lessons = await source_lessons.shown(conn)
            templates: dict[int, list[dict]] = {}
            for t in await query_templates.listed(conn):
                templates.setdefault(t["source_id"], []).append(t)
        for s in await self.all():
            ready = s["has_password"] or s["kind"] in NO_PASSWORD
            if not s["enabled"] or s["node"] not in online or not ready:
                continue
            if not usable(s, project_id):
                continue

            async def run(args, ctx, name=s["name"]):
                return await self.run(name, args["sql"])

            about = f" It holds: {s['description']}." if s["description"] else ""
            tools.append(
                Tool(
                    name=tool_name(s["name"]),
                    description=f"[source {s['name']}]{about} {DESCRIPTIONS[s['kind']]}"
                    + source_lessons.describe(lessons.get(s["id"], [])),
                    parameters=clickhouse.PARAMETERS,
                    run=run,
                    node=s["node"],
                    remote=tool_name(s["name"]),
                    source=s["name"],
                )
            )
            if templates.get(s["id"]):
                tools.append(self._template_tool(s, templates[s["id"]]))
            described.append({"name": s["name"], "kind": s["kind"], "node": s["node"]})
        if described:
            tools.append(describe_tool(self.profiler, described))
        return tools

    def _template_tool(self, s: dict, templates: list[dict]) -> Tool:
        """The source's query templates as one tool: the model names a template and
        its values, the code writes the SQL (`prophet/query_templates.py`)."""
        by_name = {t["name"]: t for t in templates}

        async def render(args, kind=s["kind"]):
            template = by_name.get(args.get("template"))
            if template is None:
                raise ToolError(
                    f"no template {args.get('template')!r}; there are {sorted(by_name)}"
                )
            return query_templates.render(kind, template, args.get("values"))

        async def run(args, ctx, name=s["name"]):
            return await self.run(name, args["sql"])

        return Tool(
            name=query_templates.tool_name(s["name"]),
            description=query_templates.describe(s["name"], templates),
            parameters=query_templates.TOOL_PARAMETERS,
            run=run,
            node=s["node"],
            remote=tool_name(s["name"]),
            source=s["name"],
            render=render,
        )

    async def run_template(self, source: str, name: str, values: dict | None = None) -> object:
        """Run a template from code (no model): the same checks, the same node."""
        async with self.db.connection() as conn:
            template = await query_templates.get(conn, source=source, name=name)
        if template is None:
            raise ToolError(f"no template {name} on source {source}")
        return await self.run(source, query_templates.render(template["kind"], template, values))
