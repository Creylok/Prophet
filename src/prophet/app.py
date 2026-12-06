"""The Prophet core: HTTP API and the Omniscient web UI in one process."""

import asyncio
import base64
import hashlib
import json
import logging
import mimetypes
import subprocess
from contextlib import asynccontextmanager
from importlib import resources
from typing import Annotated, Literal
from urllib.parse import quote, urlsplit

import httpx
import psycopg
from fastapi import (
    APIRouter,
    Body,
    Cookie,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
)
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

import prophet_node
from prophet import (
    __version__,
    agent_templates,
    agents,
    builder,
    clients,
    clock,
    facts,
    general,
    github_token,
    hooks,
    limits,
    links,
    mcp_catalog,
    memory,
    memory_check,
    memory_files,
    models,
    needs,
    plugin_sources,
    plugins,
    query_templates,
    release,
    rows,
    schedules,
    skills,
    source_lessons,
    spend,
    telemetry,
    tidy,
    unread,
    usage,
)
from prophet.agent import MAIN_CONVERSATION, NOTES_LIMIT, AgentRunner, RunError
from prophet.analyze import ANALYZE
from prophet.approvals import ApprovalError, Approvals
from prophet.auth import COOKIE, SESSION_DAYS, Attempts, login, logout, session_valid
from prophet.cases import CaseError, CaseRunner
from prophet.client_api import router as client_router
from prophet.client_ops import ClientOps
from prophet.commands import NAME as RUN_COMMAND
from prophet.commands import CommandError, Commands
from prophet.commands import effective as command_mode
from prophet.commands import tool as command_tool
from prophet.compute import COMPUTE
from prophet.config import Settings
from prophet.db import make_pool
from prophet.evidence import recheck
from prophet.folders import TOOLS as FOLDER_TOOLS
from prophet.folders import WRITE_TOOLS as FOLDER_WRITE_TOOLS
from prophet.folders import FolderError, Folders
from prophet.folders import tools as folder_tools
from prophet.goals import GoalError, GoalRunner
from prophet.goals import decide_proposal as decide_goal_proposal
from prophet.images import Images, is_image, look_tool
from prophet.lessons import LessonError, Lessons, rate, unrate
from prophet.lessons import fixes as lesson_fixes
from prophet.llm.pool import LLMPool, chain
from prophet.mcp_server import Endpoint as MCPEndpoint
from prophet.mcp_server import build as build_mcp
from prophet.memory import SEARCH_MEMORY, Indexer
from prophet.migrate import current_version, latest_version
from prophet.node_install import script as node_install_script
from prophet.node_install import wheel as node_wheel_bytes
from prophet.node_install import wheel_name as node_wheel_name
from prophet.nodes import UPDATE_CAPABILITY, NodeHub, join, new_join_code
from prophet.past import SEARCH_PAST
from prophet.projects import NOTES_LIMIT as PROJECT_NOTES_LIMIT
from prophet.projects import PROJECT_NOTES, ProjectError
from prophet.projects import delete as projects_delete
from prophet.projects import find as projects_find
from prophet.questions import ASK, PROPOSE_NOTE, decide_proposal
from prophet.reminders import Reminders
from prophet.schedules import Scheduler
from prophet.sources import Sources
from prophet.sources import tool_name as source_tool_name
from prophet.speech import MAX_BYTES as SPEECH_MAX
from prophet.speech import Speech, SpeechError
from prophet.speech import model as speech_model
from prophet.speech import set_model as set_speech_model
from prophet.tasks import (
    DELEGATE,
    GET_QUERY,
    TaskError,
    TaskRunner,
    delegate_tool,
    start_task_tool,
)
from prophet.telegram import SEND_FILE, TelegramGateway, send_file_tool
from prophet.telegram import is_private_key as telegram_private
from prophet.tools import BUILTIN, PLAN, ToolError
from prophet.vault import Vault


class LoginBody(BaseModel):
    password: str = Field(max_length=1000)


class FileRef(BaseModel):
    node: str = Field(min_length=1, max_length=64)
    path: str = Field(min_length=1, max_length=1000)


class RatingBody(BaseModel):
    good: bool
    note: str = Field(default="", max_length=2000)


class SourceLessonBody(BaseModel):
    rule: str = Field(max_length=1000)


class QueryTemplateBody(BaseModel):
    name: str = Field(max_length=63)
    description: str = Field(default="", max_length=1000)
    sql: str = Field(max_length=query_templates.MAX_SQL)
    params: list[dict] = Field(default_factory=list)


class TemplateMark(BaseModel):
    checked: bool


class TemplateTry(BaseModel):
    values: dict = Field(default_factory=dict)


class CorrectionBody(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class MessageBody(BaseModel):
    text: str = Field(default="", max_length=20000)
    project_id: int | None = None
    # The question this message answers (the owner chose it in the chat), or 0:
    # not an answer even if one question is open. None: the only open one, if any.
    question_id: int | None = None
    files: list[FileRef] = Field(default_factory=list, max_length=10)  # from /api/uploads


class ProjectBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=1000)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=1000)
    notes: str | None = Field(default=None, max_length=PROJECT_NOTES_LIMIT)
    default_kind: str | None = Field(default=None, pattern=r"^(auto|analysis|general)$")


class ProjectSources(BaseModel):
    source_ids: list[int] = Field(max_length=50)


class ProjectOrder(BaseModel):
    project_ids: list[int] = Field(max_length=500)


class ProjectSkills(BaseModel):
    skill_ids: list[int] = Field(max_length=skills.BRANCHES_MAX)


UPLOADS_PATH = "~/Prophet/Uploads"  # where files attached in Omniscient go, on the files node
UPLOADS_WHY = "Files the owner attaches in Omniscient's chats"
UPLOAD_MAX = 50 * 2**20  # bytes of one attached file (as a node takes whole files)
PLUGIN_BODY_MAX = 4 * 2**20  # bytes each way between Omniscient and a plugin on its node
TEMPLATE_TRY_ROWS = 50  # rows of a template the owner tries, shown on the Sources page
RUNS_POLL = 1.0  # seconds between looks at the database for the Traces page
SKILLS_POLL = 2.0  # the same for the Skills page
QUERIES_POLL = 2.0  # the same for the Queries page
LIVE_POLL = 1.0  # the same for the Live page, which shows each call as it starts
NODES_POLL = 2.0  # the same for the Nodes and Agents pages
MEMORY_POLL = 10.0  # how often Soul's page asks whether memory's things and links changed
TEXT_POLL = 0.25  # seconds between looks at a chat answer being written
RUNS_KEEPALIVE = 15.0  # seconds of quiet before a comment line keeps the connection open

# What a background memory run does (Traces and Live name it by this); NULL for
# any other run. Its conversation is the hidden memory conversation.
BACKGROUND_SQL = (
    "CASE WHEN r.conversation_id = (SELECT (value #>> '{}')::bigint"
    " FROM settings WHERE key = 'memory_conversation') THEN CASE"
    " WHEN r.state ? 'facts' THEN 'Memory update'"
    " WHEN r.state ? 'links' THEN 'Memory links'"
    " WHEN r.state ? 'tidy' THEN 'Memory tidy'"
    " WHEN r.state ? 'check' THEN 'Memory check'"
    " WHEN r.state ? 'folder' THEN 'Memory files'"
    " WHEN r.state ? 'speech' THEN 'Speech to text'"
    " ELSE 'Embeddings' END END"
)
SKILL_NAME = r"^[a-z0-9][a-z0-9-]{0,47}$"


class SkillBody(BaseModel):
    name: str = Field(pattern=SKILL_NAME)
    axis: str = Field(pattern=r"^(domain|role|tool)$")
    parent_id: int | None = None
    role: str | None = Field(default=None, pattern=r"^(plan|check|helper|review|report)$")
    source_kind: str | None = Field(default=None, pattern=r"^(clickhouse|postgres|mssql|files)$")
    task_kind: str | None = Field(default=None, pattern=r"^(analysis|general)$")
    project_id: int | None = None
    enabled: bool = True
    summary: str = Field(min_length=1, max_length=skills.SUMMARY_LIMIT)
    body: str = Field(min_length=1, max_length=skills.BODY_LIMIT)
    reference: str = Field(default="", max_length=skills.REFERENCE_LIMIT)


class SkillPatch(BaseModel):
    parent_id: int | None = None
    task_kind: str | None = Field(default=None, pattern=r"^(analysis|general)$")
    project_id: int | None = None
    enabled: bool | None = None
    summary: str | None = Field(default=None, min_length=1, max_length=skills.SUMMARY_LIMIT)
    body: str | None = Field(default=None, min_length=1, max_length=skills.BODY_LIMIT)
    reference: str | None = Field(default=None, max_length=skills.REFERENCE_LIMIT)
    note: str | None = Field(default=None, max_length=300)


class SkillVersion(BaseModel):
    version: int = Field(ge=1)


class SkillFile(BaseModel):
    path: str = Field(min_length=1, max_length=500)
    text: str = Field(max_length=200_000)


class SkillFiles(BaseModel):
    files: list[SkillFile] = Field(min_length=1, max_length=skills.IMPORT_FILES_MAX)


class AgentBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    project_id: int
    description: str = Field(default="", max_length=4000)


class AgentPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    project_id: int | None = None
    description: str | None = Field(default=None, max_length=4000)
    mode: str | None = Field(default=None, pattern="^(off|shadow|live)$")
    read_files: bool | None = None
    write_files: bool | None = None
    commands: str | None = Field(default=None, pattern="^(off|ask|on)$")
    show_stages: bool | None = None
    model: str | None = Field(default=None, max_length=200)  # "": as Settings


class AgentToolBody(BaseModel):
    node_id: int
    tool: str = Field(min_length=1, max_length=64)
    mode: str = Field(pattern="^(off|on|ask)$")


class AgentToolsBody(BaseModel):
    node_id: int
    tools: list[str] = Field(max_length=1000)
    mode: str = Field(pattern="^(off|on|ask)$")


class StageBody(BaseModel):
    name: str = Field(max_length=80)
    instructions: str = Field(default="", max_length=8000)
    tools: list[str] = Field(default=[], max_length=100)
    done_tool: str | None = Field(default=None, max_length=200)
    kind: str = Field(default="work", pattern="^(work|wait|task)$")
    wait_tool: str | None = Field(default=None, max_length=200)
    wait_args: dict = Field(default={})
    wait_minutes: int | None = None
    wait_hours: int | None = None
    loop_to: int | None = None
    loop_when: str | None = Field(default=None, max_length=200)
    loop_rounds: int | None = None
    model: str | None = Field(default=None, max_length=200)  # None or "": the agent's


class LinkBody(BaseModel):
    to_agent_id: int
    rounds: int | None = None


class LinkPatch(BaseModel):
    rounds: int | None = None
    enabled: bool | None = None


class StagesBody(BaseModel):
    stages: list[StageBody] = Field(max_length=20)


class ChatSeenBody(BaseModel):
    project_id: int | None = None
    message_id: int = Field(ge=0)


class DecisionBody(BaseModel):
    decision: str = Field(pattern="^(approve|deny|always)$")
    arguments: dict | None = None  # the owner's change to the call (not with deny)
    note: str | None = Field(default=None, max_length=2000)  # words for the agent


class CaseBody(BaseModel):
    note: str = Field(default="", max_length=2000)


class GoalBody(BaseModel):
    project_id: int
    goal: str = Field(min_length=10, max_length=4000)
    criterion: str = Field(default="", max_length=2000)
    search: str = Field(min_length=5, max_length=100)
    holdout: str = Field(min_length=5, max_length=100)


class HypothesisBody(BaseModel):
    statement: str = Field(min_length=10, max_length=1000)
    prediction: str = Field(default="", max_length=1000)
    check: dict | None = None  # a check over a query template (goals_check.py)


class GoalText(BaseModel):
    goal: str = Field(min_length=10, max_length=4000)
    criterion: str = Field(default="", max_length=2000)


class GoalStatus(BaseModel):
    status: str = Field(pattern=r"^(active|paused|closed)$")


class ProposalBody(BaseModel):
    decision: str = Field(pattern=r"^(applied|declined)$")


class AnswerBody(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class TaskBody(BaseModel):
    # A General task's goal may carry its material (pasted meetings, a text).
    goal: str = Field(min_length=10, max_length=200_000)
    project_id: int | None = None
    # Left out: the project's default kind (Analysis without a project).
    kind: str | None = Field(default=None, pattern=r"^(auto|analysis|general|swarm|development)$")
    # Files or folders on nodes ("mac:/Users/me/notes"), in folders the owner granted.
    files: list[Annotated[str, Field(max_length=1100)]] | None = Field(default=None, max_length=20)


class FolderDecision(BaseModel):
    action: str = Field(pattern=r"^(allow|deny|revoke|read_only)$")


class CommandDecision(BaseModel):
    decision: str = Field(pattern=r"^(approve|always|agent|auto|deny)$")
    note: str | None = None


class CommandsSwitch(BaseModel):
    on: bool


class MCPServerBody(BaseModel):
    server: str  # a catalog entry (prophet/mcp_catalog.py)
    # Each setting: a value sets it, "" clears it, null keeps the node's (a secret
    # the owner did not type again). Never stored or logged by the core.
    settings: dict[str, str | None] = {}


class CommandMode(BaseModel):
    mode: str  # off, safe, normal or wild


class NodeBody(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    # An OpenAI-compatible address may end in /v1; it is stored without it.
    base_url: str = Field(pattern=r"^https?://[^/\s]+(:\d+)?(/v1)?/?$")
    num_ctx: int = Field(default=16384, ge=2048, le=262144)
    max_parallel: int = Field(default=1, ge=1, le=8)
    kind: str = Field(default="ollama", pattern=r"^(ollama|openai|anthropic)$")
    api_key: str | None = Field(default=None, max_length=500)


class NodeEdit(BaseModel):
    """A model server's fields changed in place, so its id and every choice of
    its models stay. A field left out keeps its value; an empty or missing
    `api_key` keeps the stored key, `drop_key` removes it."""

    num_ctx: int = Field(ge=2048, le=262144)
    max_parallel: int = Field(ge=1, le=8)
    name: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$"
    )
    base_url: str | None = Field(default=None, pattern=r"^https?://[^/\s]+(:\d+)?(/v1)?/?$")
    kind: str | None = Field(default=None, pattern=r"^(ollama|openai|anthropic)$")
    api_key: str | None = Field(default=None, max_length=500)
    drop_key: bool = False


class NodePrice(BaseModel):
    """A model's price on a server, dollars per million tokens; both 0 makes it free,
    and `reset` goes back to the known price."""

    model: str = Field(min_length=1, max_length=200)
    price_in: float = Field(default=0, ge=0, le=10000)
    price_out: float = Field(default=0, ge=0, le=10000)
    reset: bool = False


class SpendLimitBody(BaseModel):
    monthly: float | None = Field(default=None, ge=0, le=1_000_000)  # dollars; None/0: no limit


class NodeSwitch(BaseModel):
    """Switch a model server on or off, or with `model` one of its models."""

    enabled: bool
    model: str | None = Field(default=None, min_length=1, max_length=200)


class ModelBody(BaseModel):
    model: str = Field(min_length=1, max_length=200)


class NotesBody(BaseModel):
    notes: str = Field(max_length=NOTES_LIMIT)


class TimeZoneBody(BaseModel):
    zone: str = Field(min_length=1, max_length=64)


class JoinCodeBody(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,30}$")


class JoinBody(BaseModel):
    code: str = Field(min_length=4, max_length=20)


class ClientKeyBody(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    scopes: list[str] = Field(max_length=10)


class ClientScopes(BaseModel):
    scopes: list[str] = Field(max_length=10)


class PluginFound(BaseModel):
    """What the owner's browser read at the address of a plugin added before sources."""

    manifest: dict
    script: str | None = Field(default=None, max_length=plugins.SCRIPT_BYTES)


class PluginSource(BaseModel):
    """A plugin's folder in a GitHub repository."""

    source: str = Field(min_length=1, max_length=500)


class PluginApprove(BaseModel):
    fingerprint: str = Field(min_length=1, max_length=100)


class PluginAdd(PluginSource, PluginApprove):
    """`fingerprint`: the version the owner looked at; `install_node`: the node that
    clones it from GitHub into ~/Prophet/Plugins and runs it."""

    install_node: str = Field(min_length=1, max_length=64)


class PluginCheckEvery(BaseModel):
    minutes: int = Field(strict=True)


class PluginEnabled(BaseModel):
    enabled: bool


class PluginSettings(BaseModel):
    values: dict


class TelegramFilesBody(BaseModel):
    node: str = Field(min_length=1, max_length=64)
    path: str = Field(default="", max_length=1000)


class TelegramTokenBody(BaseModel):
    token: str = Field(min_length=1, max_length=100)


class GithubTokenBody(BaseModel):
    token: str = Field(default="", max_length=300)  # empty: keep the stored one
    owner: str = Field(default="", max_length=39)  # empty: any other owner
    nodes: list[Annotated[str, Field(max_length=100)]] | None = Field(
        default=None, max_length=200
    )  # the machines that get it; None: keep (none for a new token)


class ToolSwitchBody(BaseModel):
    enabled: bool | None = None
    acts: bool | None = None  # sends, uploads or changes something (prophet/nodes.py)


class ToolsSwitchBody(ToolSwitchBody):
    tools: list[str] = Field(max_length=1000)  # names of the node's tools


class SourceSettings(BaseModel):
    max_execution_time: int = Field(default=120, ge=1, le=3600)
    max_result_rows: int = Field(default=10000, ge=1, le=10_000_000)
    max_result_bytes: int = Field(default=50_000_000, ge=1000, le=2_000_000_000)


SOURCE_URL = (
    r"^(https?://[^/\s@]+/?|postgres(ql)?://[^/\s@]+/[A-Za-z0-9_\-]+"
    r"|mssql://[^/\s@?]+(/[A-Za-z0-9_$\-]+)?/[A-Za-z0-9_\-]+(\?encryption=(off|request|require))?"
    r"|[/~][^\n\r\x00]{0,999})$"  # files: a folder on the node
)
SOURCE_SCHEMES = {
    "clickhouse": ("http://", "https://"),
    "postgres": ("postgres://", "postgresql://"),
    "mssql": ("mssql://",),
    "files": ("/", "~"),
}


def _url_fits(kind: str, url: str) -> bool:
    return url.startswith(SOURCE_SCHEMES.get(kind, ()))


class SourceBody(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,29}$")
    kind: str = Field(pattern=r"^(clickhouse|postgres|mssql|files)$")
    description: str = Field(default="", max_length=500)
    node_id: int | None = None
    url: str = Field(pattern=SOURCE_URL)
    username: str = Field(default="", max_length=100)  # none for files
    password: str = Field(default="", max_length=500)
    settings: SourceSettings = SourceSettings()


class SourcePatch(BaseModel):
    description: str | None = Field(default=None, max_length=500)
    node_id: int | None = None
    url: str | None = Field(default=None, pattern=SOURCE_URL)
    username: str | None = Field(default=None, min_length=1, max_length=100)
    password: str | None = Field(default=None, max_length=500)
    settings: SourceSettings | None = None
    enabled: bool | None = None


def _machine_of(base_url: str, nodes: list[dict]) -> str | None:
    """The node that runs a model server, matched by its address or host name."""
    host = (urlsplit(base_url).hostname or "").lower()
    if not host or host in ("localhost", "127.0.0.1", "::1"):
        return None
    for node in nodes:
        info = node.get("info") or {}
        names = {str(a).lower() for a in info.get("addresses") or []}
        hostname = str(info.get("hostname") or "").lower()
        if hostname:
            names |= {hostname, hostname.split(".")[0], hostname.removesuffix(".local")}
        if host in names:
            return node["name"]
    return None


SAFETY_HEADERS = [
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"same-origin"),
    (
        b"content-security-policy",
        b"frame-ancestors 'none'; object-src 'none'; base-uri 'self'; form-action 'self'",
    ),
]


class SafetyHeaders:
    """No page of Prophet's may be framed by another site, and the browser takes
    each answer as the type it says. Scripts are not limited: plugins are the
    owner's own code and may load what they need. Plain ASGI, so event streams
    pass through untouched."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def with_headers(message):
            if message["type"] == "http.response.start":
                have = {k.lower() for k, _ in message.get("headers", [])}
                extra = [(k, v) for k, v in SAFETY_HEADERS if k not in have]
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        await self.app(scope, receive, with_headers)


def create_app(
    settings: Settings,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    telegram_transport: httpx.AsyncBaseTransport | None = None,
    github_transport: httpx.AsyncBaseTransport | None = None,
):
    db = make_pool(settings.database_url, settings.db_pool)
    vault = Vault(settings.key_file)
    access_log = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, hooks.HideKeys) for f in access_log.filters):
        access_log.addFilter(hooks.HideKeys())
    llm = LLMPool(db, transport=llm_transport, vault=vault)
    hub = NodeHub(db, vault)
    plugin_reader = plugin_sources.Reader(db, vault, transport=github_transport)
    plugin_watcher = plugin_sources.Watcher(db, plugin_reader)
    sources = Sources(db, hub, vault)
    approvals = Approvals(db, hub)

    async def outside_tools(project_id: int | None = None, agent: dict | None = None):
        if agent is None:
            node_tools = await hub.agent_tools()
        else:
            async with db.connection() as conn:
                rows = await agents.run_tool_rows(
                    conn, agent["id"], hub.online(), shadow=agent["shadow"], only=agent.get("only")
                )
            node_tools = agents.with_shadow(hub.as_tools(rows), rows, agent["shadow"])
            node_tools = approvals.gate(node_tools, rows, agent)
        return [*node_tools, *await sources.agent_tools(project_id)]

    runner = AgentRunner(
        db,
        llm,
        tools=[
            *BUILTIN,
            COMPUTE,
            ANALYZE,
            GET_QUERY,
            SEARCH_PAST,
            SEARCH_MEMORY,
            ASK,
            PROPOSE_NOTE,
            PROJECT_NOTES,
            skills.READ_SKILL,
        ],
        tool_source=outside_tools,
    )
    approvals.runner = runner  # previews are traced in the agent's run; approved calls run there
    runner.approvals = approvals
    tasks = TaskRunner(db, runner)
    runner.builtin.append(start_task_tool(tasks))
    runner.builtin.append(delegate_tool(tasks))
    runner.opt_in.add(DELEGATE)  # only a task's checks get it
    folders = Folders(db, hub)
    tasks.folders = folders
    sources.folders = folders  # a files source must be in a folder granted for reading
    runner.builtin.append(general.read_material_tool(folders))
    runner.opt_in.add(general.READ)  # only a General task's steps get it
    for tool in rows.TOOLS:  # only a General task that read its files by a form
        runner.builtin.append(tool)
        runner.opt_in.add(tool.name)
    for tool in folder_tools(folders):  # only the owner's chats get them
        runner.builtin.append(tool)
        runner.opt_in.add(tool.name)
    commands = Commands(db, hub, folders)
    tasks.commands = commands  # a Development task's checks
    runner.builtin.append(command_tool(commands))  # chats, and agents that read files
    runner.opt_in.add(RUN_COMMAND)
    runner.images = Images(folders, llm)
    runner.builtin.append(look_tool(runner.images))  # with the file tools: opt-in like them
    runner.opt_in.add("look_at")
    runner.builtin.append(builder.draft_tool(runner, hub.online))  # only the owner's chats
    runner.opt_in.add(builder.NAME)
    for tool in facts.chat_tools():  # the owner's words: only the owner's chats
        runner.builtin.append(tool)
        runner.opt_in.add(tool.name)
    runner.opt_in.add(PLAN)  # chats and agents' stages: a task's steps have its plan
    runner.chat_also = (
        FOLDER_TOOLS + FOLDER_WRITE_TOOLS + (builder.NAME, facts.REMEMBER, facts.FORGET_FACT, PLAN)
    )
    runner.chat_notes.append(hub.acting_note)
    runner.acting_source = hub.acting_tools  # the owner's chat, each call behind the card
    goals = GoalRunner(db, tasks, sources)
    lessons = Lessons(db, runner, tasks)  # 👍/👎 and skill fixes from them (Prophet_v2#281)
    sql_lessons = source_lessons.SourceLessons(db, runner, tasks)  # lessons from SQL errors
    tasks.on_end.append(sql_lessons.task_ended)
    speech = Speech(db, llm)
    telegram = TelegramGateway(
        runner,
        db,
        vault,
        env_token=settings.telegram_token,
        env_owner_id=settings.telegram_owner_id,
        transport=telegram_transport,
        approvals=approvals,
        folders=folders,
        commands=commands,
        speech=speech,
    )
    runner.builtin.append(send_file_tool(telegram))  # only the owner's chats
    runner.opt_in.add(SEND_FILE)
    runner.chat_also = (*runner.chat_also, SEND_FILE)
    reminder_loop = Reminders(db, notify=telegram.send)  # reminders on time (Prophet_v2#271)
    goals.notify = telegram.send  # a goal's proposals and checks that no longer hold
    spend_guard = spend.Guard(db, notify=telegram.send)
    llm.spend = spend_guard  # the monthly limit on paid models (Prophet_v2#269)
    cases = CaseRunner(db, runner, notify=telegram.send, hub=hub)
    cases.tasks = tasks  # task stages start tasks
    scheduler = Scheduler(db, cases, runner, hub, notify=telegram.send)
    client_ops = ClientOps(db, runner, tasks, goals)
    indexer = Indexer(db, llm, MAIN_CONVERSATION, folders, notify=telegram.send)

    async def read_folders_again(node_id: int, name: str) -> None:
        async with db.connection() as conn:
            if await memory_files.node_back(conn, node_id):
                indexer.poke()

    hub.on_connect.append(read_folders_again)
    mcp = MCPEndpoint(build_mcp(client_ops, db), db)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with psycopg.connect(settings.database_url) as conn:
            have, want = current_version(conn), latest_version()
        if have != want:
            raise RuntimeError(
                f"database schema is at {have}, this release needs {want}: run `prophet migrate`"
            )
        await db.open(wait=True, timeout=10)
        await runner.recover()
        await tasks.recover()
        await goals.recover()
        await cases.recover()
        await approvals.recover()
        await commands.recover()
        await approvals.start()
        await scheduler.start()
        await indexer.start()
        await reminder_loop.start()
        await goals.start()  # the loop of checks by code over the open goal
        await plugin_watcher.start()
        await telegram.start()
        async with mcp.run():
            yield
        await plugin_watcher.shutdown()
        await reminder_loop.shutdown()
        await indexer.shutdown()
        await scheduler.shutdown()
        await approvals.shutdown()
        await telegram.close()
        await cases.shutdown()
        await goals.shutdown()
        await lessons.shutdown()
        await sql_lessons.shutdown()
        await tasks.shutdown()
        await runner.shutdown()
        await llm.close()
        await db.close()

    app = FastAPI(title="Prophet", version=__version__, lifespan=lifespan)

    app.add_middleware(SafetyHeaders)
    app.state.runner = runner
    app.state.indexer = indexer
    app.state.tasks = tasks
    app.state.goals = goals
    app.state.cases = cases
    app.state.approvals = approvals
    app.state.scheduler = scheduler
    app.state.telegram = telegram
    app.state.spend = spend_guard
    app.state.reminders = reminder_loop
    app.state.hub = hub

    @app.get("/health")
    async def health():
        try:
            async with db.connection(timeout=2) as conn:
                cur = await conn.execute(
                    "SELECT coalesce(max(version), 0) AS v FROM schema_migrations"
                )
                row = await cur.fetchone()
        except Exception:
            return JSONResponse({"status": "error", "database": "unreachable"}, status_code=503)
        return {"status": "ok", "version": __version__, "schema": row["v"]}

    page = resources.files("prophet.web").joinpath("index.html").read_text("utf-8")

    @app.get("/", response_class=HTMLResponse)
    async def omniscient():
        return page

    css = resources.files("prophet.web").joinpath("app.css").read_text("utf-8")

    @app.get("/static/app.css")
    async def omniscient_css():
        return Response(css, media_type="text/css", headers={"Cache-Control": "no-cache"})

    # Soul's page (the 3D memory graph), built by `make soul` with three.js bundled
    # in. Omniscient imports it only when the page opens; the ETag spares a reload
    # the half megabyte when it has not changed.
    soul = resources.files("prophet.web").joinpath("soul.js").read_bytes()
    soul_etag = f'"{hashlib.sha256(soul).hexdigest()[:16]}"'

    @app.get("/static/soul.js")
    async def omniscient_soul(request: Request):
        headers = {"Cache-Control": "no-cache", "ETag": soul_etag}
        if request.headers.get("if-none-match") == soul_etag:
            return Response(status_code=304, headers=headers)
        return Response(soul, media_type="text/javascript", headers=headers)

    # Fonts are a fixed list read at start-up, so the URL never becomes a file path.
    fonts_dir = resources.files("prophet.web").joinpath("fonts")
    fonts = {f.name: f.read_bytes() for f in fonts_dir.iterdir() if f.name.endswith(".woff2")}

    @app.get("/static/fonts/{name}")
    async def omniscient_font(name: str):
        if name not in fonts:
            raise HTTPException(404, "not_found")
        return Response(
            fonts[name],
            media_type="font/woff2",
            headers={"Cache-Control": "public, max-age=604800"},
        )

    # ---- sign-in ------------------------------------------------------------

    attempts = Attempts()
    app.state.attempts = attempts

    @app.post("/api/login")
    async def api_login(body: LoginBody, request: Request, response: Response):
        address = request.client.host if request.client else "?"
        wait = attempts.wait(address)
        if wait:
            raise HTTPException(429, "too_many_attempts", headers={"Retry-After": str(wait)})
        token = await login(db, body.password)
        if token is None:
            attempts.fail(address)
            await asyncio.sleep(1)  # slow down guessing
            raise HTTPException(401, "wrong_password")
        attempts.ok(address)
        https = (
            request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").lower() == "https"
        )
        response.set_cookie(
            COOKIE,
            token,
            max_age=SESSION_DAYS * 86400,
            httponly=True,
            samesite="strict",
            secure=https,  # over plain HTTP on the LAN a Secure cookie would never come back
        )
        return {"ok": True}

    # ---- machines (prophet-node) ----------------------------------------------

    @app.post("/node/join")
    async def node_join(body: JoinBody):
        joined = await join(db, body.code)
        if joined is None:
            await asyncio.sleep(1)  # slow down guessing
            raise HTTPException(401, "bad_or_expired_code")
        # For private MCP server repositories on GitHub (github_token.py).
        tokens = await github_token.read_all(db, vault, node=joined["name"])
        return {**joined, **github_token.for_nodes(tokens)}

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics(request: Request):
        """Every machine's load for Prometheus (Settings → Telemetry, telemetry.py)."""
        ok = await telemetry.check(db, clients.bearer(request.headers.get("authorization")))
        if ok is None:
            raise HTTPException(404, "telemetry_off")
        if not ok:
            await asyncio.sleep(1)  # slow down guessing
            raise HTTPException(401, "bad_key", headers={"WWW-Authenticate": "Bearer"})
        async with db.connection() as conn:
            rows = await (await conn.execute("SELECT name FROM nodes ORDER BY name")).fetchall()
        names = [r["name"] for r in rows]
        text = telemetry.render(
            __version__, names, {n: hub.metrics(n) for n in names}, await llm.load()
        )
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4")

    @app.get("/node/install")
    async def node_install(request: Request):
        """The script that installs prophet-node from this core and joins the machine."""
        core = f"{request.url.scheme}://{request.url.netloc}"
        return PlainTextResponse(node_install_script(core), media_type="text/x-shellscript")

    @app.get("/node/{filename}")
    async def node_wheel(filename: str):
        """The node package this core runs, as a wheel (only the current one)."""
        if filename != node_wheel_name():
            raise HTTPException(404, "no_such_package")
        return Response(node_wheel_bytes(), media_type="application/octet-stream")

    @app.websocket("/node/ws")
    async def node_ws(ws: WebSocket):
        await hub.serve(ws)

    # ---- webhooks: a POST from outside starts an agent's case (prophet/hooks.py) --
    # The key is the hook's: in the path, or as a Bearer header. No cookie, no /api.

    async def _hook(request: Request, key: str | None):
        hook = await hooks.find(db, key)
        if hook is None:
            raise HTTPException(404, "no_such_hook")
        if int(request.headers.get("content-length") or 0) > hooks.MAX_BODY:
            raise HTTPException(413, "too_large")
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > hooks.MAX_BODY:
                raise HTTPException(413, "too_large")
        status = await hooks.receive(
            db, cases, hook, bytes(raw), request.headers.get("content-type", ""), request.headers
        )
        return JSONResponse({"status": status}, status_code=202)

    @app.post("/hooks/{key}")
    async def hook_by_path(key: str, request: Request):
        return await _hook(request, key)

    @app.post("/hooks")
    async def hook_by_header(request: Request):
        return await _hook(request, clients.bearer(request.headers.get("authorization")))

    # ---- clients: programs with a key from Settings → Clients ---------------------
    # They never reach /api (the owner's, signed in by cookie): only /api/v1 and /mcp.

    app.add_route("/mcp", mcp, methods=["GET", "POST", "DELETE"])

    app.include_router(client_router(client_ops, db))

    async def require_session(prophet_session: Annotated[str | None, Cookie()] = None):
        if not await session_valid(db, prophet_session):
            raise HTTPException(401, "login_required")
        return prophet_session

    api = APIRouter(prefix="/api", dependencies=[Depends(require_session)])

    @api.post("/logout")
    async def api_logout(response: Response, token: Annotated[str, Depends(require_session)]):
        await logout(db, token)
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @api.get("/me")
    async def api_me():
        return {"ok": True}

    # ---- conversation and runs ---------------------------------------------

    async def _conversation(conn, project_id: int | None) -> int:
        if project_id is None:
            return MAIN_CONVERSATION
        row = await (
            await conn.execute("SELECT conversation_id FROM projects WHERE id = %s", (project_id,))
        ).fetchone()
        if row is None:
            raise HTTPException(404, "no_such_project")
        return row["conversation_id"]

    # ---- what the owner has not seen yet ----------------------------------------

    @api.get("/unread")
    async def api_unread():
        async with db.connection() as conn:
            out = await unread.summary(conn)
        # Machines online with an older node that can update itself: the small
        # Update button by Nodes in the menu.
        out["nodes_outdated"] = [n["name"] for n in await _nodes_to_update()]
        return out

    @api.post("/chat-seen")
    async def api_chat_seen(body: ChatSeenBody):
        async with db.connection() as conn:
            conversation = await _conversation(conn, body.project_id)
            await unread.see_chat(conn, conversation, body.message_id)
        return {"ok": True}

    @api.post("/{table}/{item_id}/seen")
    async def api_seen(table: str, item_id: int):
        if table not in ("tasks", "goals", "skills", "cases"):
            raise HTTPException(404, "not_found")
        async with db.connection() as conn:
            if table == "cases":  # a failed case leaves the "Needs you" list
                if not await needs.see_case(conn, item_id):
                    raise HTTPException(404, "no_failed_case")
                return {"ok": True}
            if not await unread.see(conn, table, item_id):
                raise HTTPException(404, f"no_such_{table[:-1]}")
        return {"ok": True}

    @api.get("/needs-you")
    async def api_needs_you():
        """Everything waiting for the owner, in one list (Prophet_v2#257)."""
        async with db.connection() as conn:
            return {"items": await needs.items(conn)}

    @api.get("/messages")
    async def api_messages(
        limit: int = 100,
        project_id: int | None = None,
        before: int | None = None,
        since: int | None = None,
    ):
        """The chat's latest messages, oldest first. `before` (a message id) pages
        back to older ones; `since` keeps every message from that id on, so a chat
        that loaded older pages refreshes all it shows."""
        limit = max(1, min(limit, 2000))
        async with db.connection() as conn:
            conversation = await _conversation(conn, project_id)
            rows = await (
                await conn.execute(
                    "SELECT * FROM (SELECT m.id, m.role, m.content, m.channel, m.run_id,"
                    " m.task_id, m.files, m.created_at, r.status AS run_status,"
                    " CASE WHEN m.role = 'assistant' THEN r.state -> 'fallback' END AS fallback,"
                    # Where the answer comes from (Prophet_v2#284): counts here, pieces on click.
                    " CASE WHEN m.role = 'assistant' AND r.state ? 'sources' THEN"
                    "  jsonb_build_object('n', jsonb_array_length(r.state -> 'sources' -> 'items'),"
                    "  'missing', jsonb_array_length(r.state -> 'sources' -> 'missing'),"
                    "  'looked', r.state -> 'sources' -> 'looked') END AS sources,"
                    " m.retried_at IS NOT NULL AS retried,"
                    " (SELECT jsonb_build_object('good', g.good, 'note', g.note) FROM ratings g"
                    "  WHERE g.message_id = m.id) AS rating,"
                    " EXISTS (SELECT 1 FROM topic_breaks b WHERE b.conversation_id ="
                    "  m.conversation_id AND b.after_message = m.id) AS topic_after"
                    " FROM messages m"
                    " LEFT JOIN runs r ON r.id = m.run_id WHERE m.conversation_id = %s"
                    " AND m.channel <> 'stage'"
                    " AND (%s::bigint IS NULL OR m.id < %s)"
                    " AND (%s::bigint IS NULL OR m.id >= %s)"
                    " ORDER BY m.id DESC LIMIT %s) x ORDER BY id",
                    (conversation, before, before, since, since, limit),
                )
            ).fetchall()
            # A task card shows the task as it is now, not as it was when it started.
            cards = [m["task_id"] for m in rows if m["channel"] == "task" and m["task_id"]]
            live = {}
            if cards:
                found = await (
                    await conn.execute(
                        "SELECT t.id, t.goal, t.status, t.error, t.created_at, t.finished_at,"
                        " (SELECT count(*) FROM task_steps s WHERE s.task_id = t.id) AS steps,"
                        " (SELECT count(*) FROM task_steps s WHERE s.task_id = t.id"
                        "  AND s.status = 'done') AS steps_done,"
                        " (SELECT coalesce(array_agg(s.title ORDER BY s.position), '{}')"
                        "  FROM task_steps s WHERE s.task_id = t.id AND s.status = 'running')"
                        "  AS running,"
                        " (SELECT count(*) FROM questions q JOIN runs r ON r.id = q.run_id"
                        "  WHERE r.conversation_id = t.conversation_id AND q.status = 'open')"
                        "  AS questions"
                        " FROM tasks t WHERE t.id = ANY(%s)",
                        (cards,),
                    )
                ).fetchall()
                live = {t["id"]: t for t in found}
        for m in rows:
            m["task"] = live.get(m["task_id"]) if m["channel"] == "task" else None
        return rows

    @api.get("/messages/{message_id}/sources")
    async def api_message_sources(message_id: int):
        """Where an answer comes from (Prophet_v2#284): the pieces of what its run's tools
        returned that the answer draws on, and its quotes not found there."""
        async with db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT r.state -> 'sources' AS sources FROM messages m"
                    " JOIN runs r ON r.id = m.run_id WHERE m.id = %s AND m.role = 'assistant'",
                    (message_id,),
                )
            ).fetchone()
        if row is None:
            raise HTTPException(404, "no_such_message")
        return row["sources"] or {"items": [], "more": 0, "missing": [], "looked": False}

    @api.post("/messages")
    async def api_post_message(body: MessageBody):
        files = [f.model_dump() for f in body.files]
        if not body.text.strip() and not files:
            raise HTTPException(422, "text: a message, or a file")
        async with db.connection() as conn:
            await _conversation(conn, body.project_id)  # 404 for an unknown project
        reply = None if files else await runner.control(body.text)
        if reply is not None:
            return {"control": reply}
        if body.question_id:
            if not await runner.answer(body.question_id, body.text, channel="web", files=files):
                raise HTTPException(409, "question_not_open")
            return {"control": f"Answer to question #{body.question_id} received, continuing."}
        open_ = [] if body.question_id == 0 else await runner.open_questions(body.project_id)
        if len(open_) == 1:  # Prophet asked one thing in this chat: this is the answer
            question_id = open_[0]["id"]
            if await runner.answer(question_id, body.text, channel="web", files=files):
                return {"control": f"Answer to question #{question_id} received, continuing."}
        try:
            run_id = await runner.ask(
                body.text, channel="web", project_id=body.project_id, files=files
            )
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"run_id": run_id}

    @api.post("/messages/{message_id}/retry")
    async def api_retry_message(message_id: int, project_id: int | None = None):
        """Ask the chat's last answer again; the old answer stays, folded."""
        try:
            return {"run_id": await runner.retry_message(message_id, project_id)}
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.post("/topics")
    async def api_new_topic(project_id: int | None = None):
        """New topic: the model no longer reads the chat before this point."""
        async with db.connection() as conn:
            await _conversation(conn, project_id)  # 404 for an unknown project
        return {"after_message": await runner.new_topic(project_id)}

    # ---- projects ----------------------------------------------------------------

    @api.get("/projects")
    async def api_projects():
        async with db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT p.id, p.name, p.description, p.default_kind, p.created_at,"
                    " p.updated_at,"
                    " length(p.notes) AS notes_length,"
                    " (SELECT count(*) FROM tasks t WHERE t.project_id = p.id) AS tasks,"
                    " (SELECT count(*) FROM tasks t WHERE t.project_id = p.id"
                    "  AND t.status = 'running') AS tasks_running,"
                    " (SELECT count(*) FROM questions q JOIN runs r ON r.id = q.run_id"
                    "  WHERE r.project_id = p.id AND q.status = 'open') AS questions,"
                    " (SELECT count(*) FROM note_proposals n WHERE n.project_id = p.id"
                    "  AND n.status = 'proposed') AS proposals"
                    " FROM projects p ORDER BY p.position NULLS LAST, p.id"
                )
            ).fetchall()

    @api.put("/projects/order")
    async def api_order_projects(body: ProjectOrder):
        """The owner's order of projects: the ids listed first, in that order."""
        if len(set(body.project_ids)) != len(body.project_ids):
            raise HTTPException(422, "repeated_project")
        async with db.connection() as conn:
            async with conn.transaction():
                # Projects not listed (made on another device meanwhile) keep their
                # order after the listed ones.
                await conn.execute(
                    "UPDATE projects p SET position = o.n FROM ("
                    " SELECT p.id, row_number() OVER (ORDER BY"
                    "  array_position(%s::bigint[], p.id) NULLS LAST,"
                    "  p.position NULLS LAST, p.id) AS n FROM projects p) o"
                    " WHERE o.id = p.id",
                    (body.project_ids,),
                )
        return {"ok": True}

    @api.post("/projects")
    async def api_create_project(body: ProjectBody):
        name = body.name.strip()
        if not name:
            raise HTTPException(422, "empty_name")
        async with db.connection() as conn:
            async with conn.transaction():
                if await projects_find(conn, name):
                    raise HTTPException(409, "project_exists")
                conv = await (
                    await conn.execute(
                        "INSERT INTO conversations (title) VALUES (%s) RETURNING id",
                        (f"Project: {name}",),
                    )
                ).fetchone()
                row = await (
                    await conn.execute(
                        "INSERT INTO projects (name, description, conversation_id, position)"
                        " VALUES (%s, %s, %s,"
                        " (SELECT coalesce(max(position), 0) + 1 FROM projects)) RETURNING id",
                        (name, body.description.strip(), conv["id"]),
                    )
                ).fetchone()
        return {"project_id": row["id"]}

    @api.get("/projects/{project_id}")
    async def api_project(project_id: int):
        async with db.connection() as conn:
            project = await (
                await conn.execute(
                    "SELECT id, name, description, notes, models, default_kind, created_at,"
                    " updated_at, coalesce((SELECT array_agg(skill_id ORDER BY position)"
                    " FROM project_skills WHERE project_id = projects.id), '{}') AS skill_ids"
                    " FROM projects WHERE id = %s",
                    (project_id,),
                )
            ).fetchone()
        if project is None:
            raise HTTPException(404, "no_such_project")
        project["sources"] = [s["id"] for s in await sources.all() if project_id in s["projects"]]
        return project

    @api.get("/projects/{project_id}/agents")
    async def api_project_agents(project_id: int):
        """The project's agents as Live shows them, for the Agents panel in its chat."""
        async with db.connection() as conn:
            return await agents.live(conn, project_id)

    @api.put("/projects/{project_id}/sources")
    async def api_project_sources(project_id: int, body: ProjectSources):
        """The sources this project's chat and tasks may query (none: every unlinked one)."""
        async with db.connection() as conn:
            async with conn.transaction():
                found = await (
                    await conn.execute("SELECT id FROM projects WHERE id = %s", (project_id,))
                ).fetchone()
                if found is None:
                    raise HTTPException(404, "no_such_project")
                known = await (
                    await conn.execute(
                        "SELECT id FROM sources WHERE id = ANY(%s)", (body.source_ids,)
                    )
                ).fetchall()
                if len(known) != len(set(body.source_ids)):
                    raise HTTPException(422, "no_such_source")
                await conn.execute(
                    "DELETE FROM project_sources WHERE project_id = %s", (project_id,)
                )
                for source_id in sorted(set(body.source_ids)):
                    await conn.execute(
                        "INSERT INTO project_sources (project_id, source_id) VALUES (%s, %s)",
                        (project_id, source_id),
                    )
        return {"ok": True}

    @api.put("/projects/{project_id}/models")
    async def api_project_models(project_id: int, body: Annotated[dict, Body()]):
        """The project's own model per role, over the ones in Settings; empty: none."""
        try:
            async with db.connection() as conn:
                own = await models.write_project(conn, project_id, body)
        except models.ModelChoiceError as exc:
            raise HTTPException(422, str(exc)) from None
        if own is None:
            raise HTTPException(404, "no_such_project")
        return {"models": own}

    @api.put("/projects/{project_id}/skills")
    async def api_project_skills(project_id: int, body: ProjectSkills):
        """The domain skills the project's steps get when the plan names none."""
        async with db.connection() as conn:
            async with conn.transaction():
                try:
                    await skills.pin(conn, project_id, body.skill_ids)
                except skills.SkillError as exc:
                    raise HTTPException(exc.status, exc.code) from None
        return {"ok": True}

    @api.put("/projects/{project_id}")
    async def api_update_project(project_id: int, body: ProjectUpdate):
        fields = {k: v.strip() for k, v in body.model_dump().items() if v is not None}
        if fields.get("name") == "":
            raise HTTPException(422, "empty_name")
        async with db.connection() as conn:
            async with conn.transaction():
                if "name" in fields:
                    other = await projects_find(conn, fields["name"])
                    if other and other["id"] != project_id:
                        raise HTTPException(409, "project_exists")
                found = await (
                    await conn.execute(
                        "UPDATE projects SET name = coalesce(%s, name),"
                        " description = coalesce(%s, description), notes = coalesce(%s, notes),"
                        " default_kind = coalesce(%s, default_kind),"
                        " updated_at = now() WHERE id = %s RETURNING id",
                        (
                            fields.get("name"),
                            fields.get("description"),
                            fields.get("notes"),
                            fields.get("default_kind"),
                            project_id,
                        ),
                    )
                ).fetchone()
        if found is None:
            raise HTTPException(404, "no_such_project")
        return {"ok": True}

    @api.delete("/projects/{project_id}")
    async def api_delete_project(project_id: int, memory: Literal["delete", "keep"] = "delete"):
        """Delete a project; its tasks, runs and chat stay without a project.

        `memory=keep` moves its memory (facts, things, notes, folders) to Everywhere.
        """
        try:
            async with db.connection() as conn:
                async with conn.transaction():
                    await projects_delete(conn, project_id, keep_memory=memory == "keep")
        except ProjectError as exc:
            raise HTTPException(exc.status, exc.code) from None
        indexer.poke()
        return {"ok": True}

    @api.get("/runs")
    async def api_runs(limit: int = 50):
        limit = max(1, min(limit, 200))
        async with db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT r.id, r.status, r.stop_requested, r.model, r.steps, r.error,"  # noqa: S608
                    " r.started_at, r.finished_at,"
                    " (SELECT content FROM messages m WHERE m.run_id = r.id AND m.role = 'user'"
                    "  ORDER BY id LIMIT 1) AS question,"
                    " (SELECT coalesce(sum(tokens_in), 0) + coalesce(sum(tokens_out), 0)"
                    "  FROM trace_spans s WHERE s.run_id = r.id) AS tokens,"
                    # A task's run that is no step of it (a check's helper, the
                    # step judge, a step's finishing run) belongs to the task
                    # through its parent or its conversation, and says what it is.
                    " coalesce(ts.task_id, ps.task_id, tc.id) AS task_id,"
                    " coalesce(ts.title, ps.title) AS task_step,"
                    " CASE WHEN ts.id IS NULL THEN CASE WHEN ps.id IS NOT NULL THEN 'helper'"
                    "  WHEN tc.id IS NOT NULL THEN coalesce(r.state->>'role', 'check') END"
                    " END AS task_role, r.state->>'label' AS label,"
                    " gc.id AS goal_id, r.state->>'role' AS role,"
                    # An agent's run (a case stage or a schedule check) is named
                    # by its agent; a background memory run by what it does.
                    " ag.name AS agent, cs.stage_name, nullif(ac.note, '') AS agent_note,"
                    f" {BACKGROUND_SQL} AS background"
                    " FROM runs r LEFT JOIN task_steps ts ON ts.run_id = r.id"
                    " LEFT JOIN task_steps ps ON ps.run_id = (r.state->>'parent_run')::bigint"
                    " LEFT JOIN LATERAL (SELECT id FROM tasks"
                    "  WHERE conversation_id = r.conversation_id LIMIT 1) tc ON true"
                    " LEFT JOIN LATERAL (SELECT id FROM goals"
                    "  WHERE conversation_id = r.conversation_id LIMIT 1) gc ON true"
                    " LEFT JOIN LATERAL (SELECT case_id, name AS stage_name FROM agent_case_stages"
                    "  WHERE run_id = r.id LIMIT 1) cs ON true"
                    " LEFT JOIN agent_cases ac"
                    "  ON ac.id = coalesce(cs.case_id, (r.state->>'case')::bigint)"
                    " LEFT JOIN agent_schedules sch ON sch.id = (r.state->>'schedule')::bigint"
                    " LEFT JOIN agents ag ON ag.id = coalesce(ac.agent_id, sch.agent_id)"
                    " ORDER BY r.id DESC LIMIT %s",
                    (limit,),
                )
            ).fetchall()

    def _changes(request: Request, sql: str, poll):
        """Server-Sent Events: `change` whenever the row `sql` gives changes, so a
        page fetches only then and redraws in place. `poll()` is the seconds between looks."""

        async def body():
            seen = None
            quiet = 0.0
            while not await request.is_disconnected():
                async with db.connection() as conn:
                    now = await (await conn.execute(sql)).fetchone()
                if now != seen:
                    if seen is not None:
                        yield "event: change\ndata: {}\n\n"
                    seen, quiet = now, 0.0
                elif quiet >= RUNS_KEEPALIVE:
                    yield ": keepalive\n\n"
                    quiet = 0.0
                await asyncio.sleep(poll())
                quiet += poll()

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def _pushes(request: Request, state, poll):
        """Server-Sent Events: `change` with the page's whole data whenever
        `await state()` gives something new, so a page redraws in place without
        asking again. The first event comes at once."""

        async def body():
            seen = None
            quiet = 0.0
            while not await request.is_disconnected():
                now = json.dumps(jsonable_encoder(await state()), ensure_ascii=False)
                if now != seen:
                    yield f"event: change\ndata: {now}\n\n"
                    seen, quiet = now, 0.0
                elif quiet >= RUNS_KEEPALIVE:
                    yield ": keepalive\n\n"
                    quiet = 0.0
                await asyncio.sleep(poll())
                quiet += poll()

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.get("/runs/events")
    async def api_runs_events(request: Request):
        """For Traces: a run starts, changes status or makes a call."""
        return _changes(
            request,
            "SELECT (SELECT coalesce(max(id), 0) FROM trace_spans) AS span,"
            " (SELECT string_agg(id || ':' || status || ':' || steps, ',') FROM"
            "  (SELECT id, status, steps FROM runs ORDER BY id DESC LIMIT 200) r) AS runs",
            lambda: RUNS_POLL,
        )

    @api.get("/runs/{run_id}/text")
    async def api_run_text(run_id: int, request: Request):
        """Server-Sent Events: `text` with a chat's answer so far while the model
        writes it (Prophet_v2#277), `clear` when that call ended in tool calls instead,
        `end` when the run calls no model any more. Only in memory: nothing is kept."""

        async def body():
            seen, quiet = None, 0.0
            while not await request.is_disconnected():
                now = runner.activity.get(run_id)
                if now is None and not runner.running(run_id):
                    yield "event: end\ndata: {}\n\n"
                    return
                # Between steps (None) the text stays as it was: the answer is
                # being saved, or a tool call comes next and clears it.
                text = seen if now is None else now.get("text")
                if text != seen:
                    if text:
                        yield f"event: text\ndata: {json.dumps({'text': text})}\n\n"
                    else:
                        yield "event: clear\ndata: {}\n\n"
                    seen, quiet = text, 0.0
                elif quiet >= RUNS_KEEPALIVE:
                    yield ": keepalive\n\n"
                    quiet = 0.0
                await asyncio.sleep(TEXT_POLL)
                quiet += TEXT_POLL

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.get("/runs/{run_id}")
    async def api_run(run_id: int, after: int = 0):
        """A run with its calls; `after` gives only the calls after that span id."""
        async with db.connection() as conn:
            run = await (
                await conn.execute(
                    "SELECT id, status, stop_requested, model, steps, error, started_at,"
                    " finished_at FROM runs WHERE id = %s",
                    (run_id,),
                )
            ).fetchone()
            if run is None:
                raise HTTPException(404, "no_such_run")
            run["spans"] = await (
                await conn.execute(
                    "SELECT id, step, kind, name, input, output, error, node, model,"
                    " tokens_in, tokens_out, started_at, duration_ms"
                    " FROM trace_spans WHERE run_id = %s AND id > %s ORDER BY id",
                    (run_id, after),
                )
            ).fetchall()
        # What it is doing right now: a model call (in line for a slot or thinking)
        # or a tool; None between steps and after it ended.
        run["activity"] = runner.activity.get(run_id)
        async with db.connection() as conn:
            run["rating"] = await (
                await conn.execute(
                    "SELECT good, note, message_id, task_id FROM ratings WHERE run_id = %s",
                    (run_id,),
                )
            ).fetchone()
        return run

    async def _control(action, run_id: int):
        if not await action(run_id):
            raise HTTPException(409, "run_not_in_that_state")
        return {"ok": True}

    @api.post("/runs/{run_id}/stop")
    async def api_stop(run_id: int):
        return await _control(runner.stop, run_id)

    @api.post("/runs/{run_id}/cancel")
    async def api_cancel(run_id: int):
        return await _control(runner.cancel, run_id)

    @api.post("/runs/{run_id}/resume")
    async def api_resume(run_id: int):
        return await _control(runner.resume, run_id)

    # ---- questions to the owner and note proposals ----------------------------

    @api.get("/questions")
    async def api_questions(status: str = "open", limit: int = 50):
        limit = max(1, min(limit, 200))
        statuses = ["open"] if status == "open" else ["open", "answered", "cancelled"]
        async with db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT q.id, q.run_id, q.question, q.options, q.answer, q.status,"
                    " q.created_at, q.answered_at, ts.task_id, ts.title AS task_step,"
                    " r.project_id, p.name AS project"
                    " FROM questions q JOIN runs r ON r.id = q.run_id"
                    " LEFT JOIN projects p ON p.id = r.project_id"
                    " LEFT JOIN task_steps ts ON ts.run_id = q.run_id"
                    " WHERE q.status = ANY(%s) ORDER BY q.id DESC LIMIT %s",
                    (statuses, limit),
                )
            ).fetchall()

    @api.post("/questions/{question_id}/answer")
    async def api_answer(question_id: int, body: AnswerBody):
        if not await runner.answer(question_id, body.text, channel="web"):
            raise HTTPException(409, "question_not_open")
        return {"ok": True}

    @api.get("/note-proposals")
    async def api_note_proposals(status: str = "proposed", limit: int = 50):
        limit = max(1, min(limit, 200))
        statuses = ["proposed"] if status == "proposed" else ["proposed", "accepted", "rejected"]
        async with db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT n.id, n.run_id, n.text, n.status, n.created_at, n.decided_at,"
                    " n.project_id, p.name AS project"
                    " FROM note_proposals n LEFT JOIN projects p ON p.id = n.project_id"
                    " WHERE n.status = ANY(%s) ORDER BY n.id DESC LIMIT %s",
                    (statuses, limit),
                )
            ).fetchall()

    async def _decide(proposal_id: int, accept: bool):
        try:
            status = await decide_proposal(db, proposal_id, accept)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if status is None:
            raise HTTPException(409, "proposal_already_decided")
        return {"ok": True, "status": status}

    @api.post("/note-proposals/{proposal_id}/accept")
    async def api_accept_note(proposal_id: int):
        return await _decide(proposal_id, True)

    @api.post("/note-proposals/{proposal_id}/reject")
    async def api_reject_note(proposal_id: int):
        return await _decide(proposal_id, False)

    # ---- tasks ----------------------------------------------------------------

    @api.post("/tasks")
    async def api_create_task(body: TaskBody):
        if body.project_id is not None:
            async with db.connection() as conn:
                await _conversation(conn, body.project_id)  # 404 for an unknown project
        try:
            task_id = await tasks.create(
                body.goal.strip(), body.project_id, kind=body.kind, files=body.files
            )
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc
        except TaskError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"task_id": task_id}

    @api.post("/tasks/{task_id}/again")
    async def api_task_again(task_id: int, body: Annotated[dict, Body()] = None):
        """Run again (no goal) or Change and run (a new goal): a new task."""
        goal = (body or {}).get("goal")
        if goal is not None and (not isinstance(goal, str) or len(goal.strip()) < 10):
            raise HTTPException(422, "goal: at least 10 characters")
        try:
            new_id = await tasks.again(task_id, goal)
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc
        except TaskError as exc:
            raise HTTPException(422, str(exc)) from exc
        if new_id is None:
            raise HTTPException(404, "no_such_task")
        return {"task_id": new_id}

    # ---- files the owner attaches in a chat; bytes pass through, never kept --------

    @api.post("/uploads")
    async def api_upload(request: Request, name: str):
        """A file the owner attaches in Omniscient (the body is the file): into
        ~/Prophet/Uploads on the files node, granted for reading and writing."""
        place = await telegram.files_place()
        if place is None:
            raise HTTPException(
                409, "No connected machine can take files: connect one on the Nodes page."
            )
        data = bytearray()
        async for piece in request.stream():
            data += piece
            if len(data) > UPLOAD_MAX:
                raise HTTPException(413, f"a file up to {UPLOAD_MAX // 2**20} MB")
        if not data:
            raise HTTPException(422, "an empty file")
        try:
            root = await folders.grant_own(place["node"], UPLOADS_PATH, UPLOADS_WHY)
            path = await folders.put_bytes(place["node"], root, name, bytes(data))
        except Exception as exc:
            raise HTTPException(502, f"could not save it on {place['node']}: {exc}") from None
        return {
            "node": place["node"],
            "path": path,
            "name": path.replace("\\", "/").rsplit("/", 1)[-1],
            "size": len(data),
            "image": is_image(path),
        }

    @api.get("/files/picture")
    async def api_picture(node: str, path: str, side: int = 480):
        """A picture in a granted folder, made small on its node (chat thumbnails)."""
        try:
            got = await folders.image(node, path, max(64, min(side, 2048)))
        except ToolError as exc:
            raise HTTPException(404, str(exc)) from None
        except Exception as exc:
            raise HTTPException(502, str(exc) or type(exc).__name__) from None
        return Response(
            base64.b64decode(got["data"]),
            media_type=got["media_type"],
            headers={"Cache-Control": "private, max-age=86400"},
        )

    @api.get("/files/download")
    async def api_download(node: str, path: str):
        """A whole file in a granted folder, passed through from its node."""
        try:
            name, data = await folders.get_bytes(node, path)
        except ToolError as exc:
            raise HTTPException(404, str(exc)) from None
        except Exception as exc:
            raise HTTPException(502, str(exc) or type(exc).__name__) from None
        quoted = quote(name)
        return Response(
            data,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quoted}"},
        )

    @api.get("/folders")
    async def api_folders():
        """Folders Prophet asked to read, waiting for the owner, and folders granted."""
        return await folders.all()

    @api.post("/folders/{folder_id}")
    async def api_folder_decide(folder_id: int, body: FolderDecision):
        try:
            return {"status": await folders.decide(folder_id, body.action)}
        except FolderError as exc:
            raise HTTPException(exc.status, exc.code) from None

    @api.get("/commands")
    async def api_commands():
        """Commands that would write in a folder, waiting for the owner's yes."""
        return await commands.waiting()

    @api.post("/commands/{command_id}")
    async def api_command_decide(command_id: int, body: CommandDecision):
        try:
            return {"status": await commands.decide(command_id, body.decision, body.note)}
        except CommandError as exc:
            raise HTTPException(exc.status, exc.code) from None

    @api.get("/command-rules")
    async def api_command_rules():
        """Commands the owner allowed with "Always like this", by node and folder."""
        return await commands.rules()

    @api.get("/command-auto")
    async def api_command_auto():
        """The chats in Auto: their commands run without a card (the switch above the chat)."""
        return await commands.autos()

    @api.put("/command-auto")
    async def api_command_auto_on(project_id: int | None = None):
        """Put a chat in Auto (no project_id: the main chat)."""
        try:
            await commands.set_auto(project_id, True)
        except CommandError as exc:
            raise HTTPException(exc.status, exc.code) from None
        return {"auto": True}

    @api.delete("/command-auto")
    async def api_command_auto_stop(project_id: int | None = None):
        """Put a chat back in Manual (no project_id: the main chat)."""
        await commands.stop_auto(project_id)
        return {"auto": False}

    @api.delete("/command-rules/{rule_id}")
    async def api_command_rule_drop(rule_id: int):
        try:
            await commands.drop_rule(rule_id)
        except CommandError as exc:
            raise HTTPException(exc.status, exc.code) from None
        return {"ok": True}

    @api.put("/folders/{folder_id}/memory")
    async def api_folder_memory(folder_id: int, body: Annotated[dict, Body()]):
        """Put a granted folder's text files into memory (a project's, or everywhere)."""
        on, project_id = body.get("on"), body.get("project_id")
        if type(on) is not bool or not (project_id is None or type(project_id) is int):
            raise HTTPException(422, "on: true or false; project_id: a project or null")
        try:
            async with db.connection() as conn:
                done = await memory_files.mark(conn, folder_id, on, project_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if not done:
            raise HTTPException(409, "not_granted")
        indexer.poke()
        return {"memory": on, "project_id": project_id if on else None}

    @api.get("/task-kinds")
    async def api_task_kinds():
        """What each kind is for and how its work is accepted; read-only."""
        return {"kinds": general.ABOUT, "auto": general.AUTO}

    @api.get("/tasks")
    async def api_tasks(limit: int = 50, project_id: int | None = None):
        limit = max(1, min(limit, 200))
        async with db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT t.id, t.goal, t.status, t.error, t.created_at, t.finished_at,"
                    " t.project_id, p.name AS project, t.kind,"
                    " (SELECT count(*) FROM task_steps s WHERE s.task_id = t.id) AS steps,"
                    " (SELECT count(*) FROM task_steps s WHERE s.task_id = t.id"
                    "  AND s.status = 'done') AS steps_done"
                    " FROM tasks t LEFT JOIN projects p ON p.id = t.project_id"
                    " WHERE %s::bigint IS NULL OR t.project_id = %s"
                    " ORDER BY t.id DESC LIMIT %s",
                    (project_id, project_id, limit),
                )
            ).fetchall()
            used = await usage.tasks(conn, [t["id"] for t in rows])
        slots = await _slots()
        for t in rows:
            t["usage"] = usage.task_load(t, used.get(t["id"]), slots)
        return rows

    @api.get("/tasks/{task_id}")
    async def api_task(task_id: int):
        async with db.connection() as conn:
            task = await (
                await conn.execute(
                    "SELECT t.id, t.goal, t.status, t.report, t.error, t.created_at,"
                    " t.finished_at, t.project_id, p.name AS project, t.kind, t.kind_reason,"
                    " t.goal_id, t.again_of, t.case_id, ag.id AS agent_id, ag.name AS agent,"
                    " t.corrections"
                    " FROM tasks t LEFT JOIN projects p ON p.id = t.project_id"
                    " LEFT JOIN agent_cases ac ON ac.id = t.case_id"
                    " LEFT JOIN agents ag ON ag.id = ac.agent_id WHERE t.id = %s",
                    (task_id,),
                )
            ).fetchone()
            if task is None:
                raise HTTPException(404, "no_such_task")
            task["steps"] = await (
                await conn.execute(
                    "SELECT s.position, s.kind, s.title, s.instructions, s.status, s.run_id,"
                    " s.result, s.skills, s.material, r.steps AS run_steps, r.status AS run_status,"
                    " r.started_at, r.finished_at,"
                    " (SELECT array_agg(q.id ORDER BY q.id) FROM queries q"
                    "  WHERE q.run_id = s.run_id OR q.run_id IN (SELECT h.id FROM runs h"
                    "  WHERE (h.state->>'parent_run')::bigint = s.run_id)) AS queries"
                    " FROM task_steps s LEFT JOIN runs r ON r.id = s.run_id"
                    " WHERE s.task_id = %s ORDER BY s.position",
                    (task_id,),
                )
            ).fetchall()
            used = await usage.tasks(conn, [task_id])
            helpers = await (
                await conn.execute(
                    "SELECT h.id, h.status FROM runs h JOIN task_steps s"
                    " ON (h.state->>'parent_run')::bigint = s.run_id WHERE s.task_id = %s",
                    (task_id,),
                )
            ).fetchall()
        task["usage"] = usage.task_load(task, used.get(task_id), await _slots())
        # What the task holds right now: its working agents and the model slots they use.
        runs = [s["run_id"] for s in task["steps"] if s["run_status"] == "running"]
        runs += [h["id"] for h in helpers if h["status"] == "running"]
        task["usage"]["agents_now"] = len(runs)
        task["usage"]["slots_now"] = sum(
            1
            for r in runs
            if (a := runner.activity.get(r) or {}).get("kind") == "llm" and not a.get("line")
        )
        # Runs that have not ended: an ended task with some left can still be cancelled.
        task["open_runs"] = len(await tasks.open_runs(task_id))
        async with db.connection() as conn:
            task["rating"] = await (
                await conn.execute(
                    "SELECT good, note, updated_at FROM ratings WHERE task_id = %s", (task_id,)
                )
            ).fetchone()
            task["skill_fixes"] = await lesson_fixes(conn, task_id)
        return task

    def _lesson_error(exc: LessonError) -> HTTPException:
        return HTTPException(exc.status, exc.code)

    @api.put("/messages/{message_id}/rating")
    async def api_rate_message(message_id: int, body: RatingBody):
        """The owner's 👍/👎 on a chat answer, with what is wrong (Prophet_v2#281)."""
        try:
            async with db.connection() as conn:
                return await rate(conn, good=body.good, note=body.note, message_id=message_id)
        except LessonError as exc:
            raise _lesson_error(exc) from None

    @api.delete("/messages/{message_id}/rating")
    async def api_unrate_message(message_id: int):
        async with db.connection() as conn:
            await unrate(conn, message_id=message_id)
        return {"ok": True}

    @api.put("/tasks/{task_id}/rating")
    async def api_rate_task(task_id: int, body: RatingBody):
        """The owner's 👍/👎 on a task's report, with what is wrong (Prophet_v2#281)."""
        try:
            async with db.connection() as conn:
                saved = await rate(conn, good=body.good, note=body.note, task_id=task_id)
        except LessonError as exc:
            raise _lesson_error(exc) from None
        sql_lessons.rated(task_id)  # a 👎 task takes back what it taught
        return saved

    @api.delete("/tasks/{task_id}/rating")
    async def api_unrate_task(task_id: int):
        async with db.connection() as conn:
            await unrate(conn, task_id=task_id)
        sql_lessons.rated(task_id)
        return {"ok": True}

    @api.post("/tasks/{task_id}/skill-fixes")
    async def api_ask_skill_fix(task_id: int):
        """Ask the role Lessons for a skill fix from a task marked wrong."""
        try:
            return {"id": await lessons.ask(task_id)}
        except LessonError as exc:
            raise _lesson_error(exc) from None

    @api.post("/skill-fixes/{fix_id}/accept")
    async def api_accept_skill_fix(fix_id: int):
        try:
            return {"version": await lessons.accept(fix_id)}
        except LessonError as exc:
            raise _lesson_error(exc) from None

    @api.post("/skill-fixes/{fix_id}/reject")
    async def api_reject_skill_fix(fix_id: int):
        try:
            await lessons.reject(fix_id)
        except LessonError as exc:
            raise _lesson_error(exc) from None
        return {"ok": True}

    @api.post("/tasks/{task_id}/cancel")
    async def api_cancel_task(task_id: int):
        if not await tasks.cancel(task_id):
            raise HTTPException(409, "task_not_running")
        return {"ok": True}

    @api.post("/tasks/{task_id}/correct")
    async def api_correct_task(task_id: int, body: CorrectionBody):
        """The owner's correction to a running task: later steps read it (Prophet_v2#278)."""
        try:
            return {"corrections": await tasks.correct(task_id, body.text)}
        except TaskError as exc:
            why = str(exc)
            code = {"no_such_task": 404, "task_not_running": 409}.get(why, 422)
            raise HTTPException(code, why) from None

    @api.post("/tasks/{task_id}/resume")
    async def api_resume_task(task_id: int):
        """Drive a task interrupted by a restart again from where it stopped."""
        if not await tasks.resume(task_id):
            raise HTTPException(409, "task_not_interrupted")
        return {"ok": True}

    # ---- goals ----------------------------------------------------------------

    def _goal_error(exc: GoalError) -> HTTPException:
        text = str(exc)
        return HTTPException(404 if text.startswith("no_such_") else 409, text)

    @api.get("/goals")
    async def api_goals():
        async with db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT g.id, g.goal, g.status, g.project_id, p.name AS project,"
                    " g.created_at, g.closed_at,"
                    " (SELECT count(*) FROM hypotheses h WHERE h.goal_id = g.id) AS hypotheses,"
                    " (SELECT count(*) FROM hypotheses h WHERE h.goal_id = g.id"
                    "  AND h.status = 'confirmed') AS confirmed,"
                    " (SELECT count(*) FROM hypotheses h WHERE h.goal_id = g.id"
                    "  AND h.status = 'refuted') AS refuted"
                    " FROM goals g JOIN projects p ON p.id = g.project_id ORDER BY g.id DESC"
                )
            ).fetchall()

    @api.post("/goals")
    async def api_create_goal(body: GoalBody):
        try:
            goal_id = await goals.create(
                body.project_id,
                body.goal.strip(),
                body.criterion.strip(),
                body.search,
                body.holdout,
            )
        except GoalError as exc:
            raise _goal_error(exc) from exc
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"goal_id": goal_id}

    @api.get("/goals/events")
    async def api_goals_events(request: Request):
        """For Goals: a goal, one of its hypotheses, its generator or a task of it changes."""
        return _changes(
            request,
            "SELECT (SELECT string_agg(concat_ws(':', id, status, md5(goal || criterion),"
            "  next_round_at, generator_run_id, passport_task_id, passport IS NOT NULL), ','"
            "  ORDER BY id) FROM goals) AS goals,"
            " (SELECT string_agg(concat_ws(':', id, status, proposal, misses, watched_to,"
            "  check_run_id, search_task_id, judge_task_id), ',' ORDER BY id)"
            "  FROM hypotheses) AS hyp,"
            " (SELECT string_agg(r.id || ':' || r.status, ',') FROM goals g"
            "  JOIN runs r ON r.id = g.generator_run_id WHERE g.status <> 'closed') AS gen,"
            " (SELECT string_agg(t.id || ':' || t.status, ',') FROM tasks t"
            "  JOIN goals g ON g.id = t.goal_id WHERE g.status <> 'closed') AS tasks",
            lambda: QUERIES_POLL,
        )

    @api.get("/goals/{goal_id}")
    async def api_goal(goal_id: int):
        try:
            g = await goals.get(goal_id)
        except GoalError as exc:
            raise _goal_error(exc) from exc
        async with db.connection() as conn:
            g["hypotheses"] = await (
                await conn.execute(
                    "SELECT h.id, h.source, h.statement, h.prediction, h.status,"
                    " h.search_task_id, h.judge_task_id, h.test_number, h.verdict,"
                    " h.spec, h.alpha, h.check_run_id, h.proposal, h.proposal_at,"
                    " h.misses, h.result->'watch' AS watch,"
                    " h.created_at, h.decided_at FROM hypotheses h WHERE h.goal_id = %s"
                    " ORDER BY h.source = 'owner' DESC, h.id",
                    (goal_id,),
                )
            ).fetchall()
            g["project"] = (
                await (
                    await conn.execute(
                        "SELECT name FROM projects WHERE id = %s", (g["project_id"],)
                    )
                ).fetchone()
            )["name"]
            passport = await (
                await conn.execute(
                    "SELECT status FROM tasks WHERE id = %s", (g["passport_task_id"],)
                )
            ).fetchone()
            g["passport_status"] = passport["status"] if passport else None
            if g["generator_run_id"]:
                run = await (
                    await conn.execute(
                        "SELECT status FROM runs WHERE id = %s", (g["generator_run_id"],)
                    )
                ).fetchone()
                g["generator_status"] = run["status"]
            else:
                g["generator_status"] = None
        g["loop"] = await goals.looping(g)
        return g

    @api.post("/goals/{goal_id}/hypotheses")
    async def api_add_hypothesis(goal_id: int, body: HypothesisBody):
        try:
            return {
                "hypothesis_id": await goals.add(
                    goal_id, body.statement, body.prediction, check=body.check
                )
            }
        except GoalError as exc:
            raise _goal_error(exc) from exc

    @api.post("/goals/{goal_id}/generate")
    async def api_generate(goal_id: int):
        try:
            return {"run_id": await goals.generate(goal_id)}
        except GoalError as exc:
            raise _goal_error(exc) from exc
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.put("/goals/{goal_id}")
    async def api_edit_goal(goal_id: int, body: GoalText):
        try:
            await goals.edit(goal_id, body.goal.strip(), body.criterion.strip())
        except GoalError as exc:
            raise _goal_error(exc) from exc
        return {"ok": True}

    @api.put("/goals/{goal_id}/status")
    async def api_goal_status(goal_id: int, body: GoalStatus):
        try:
            await goals.set_status(goal_id, body.status)
        except GoalError as exc:
            raise _goal_error(exc) from exc
        return {"ok": True}

    @api.delete("/goals/{goal_id}")
    async def api_delete_goal(goal_id: int):
        """Delete a goal and its hypotheses; its tasks, runs and traces stay."""
        try:
            await goals.delete(goal_id)
        except GoalError as exc:
            raise _goal_error(exc) from exc
        return {"ok": True}

    @api.post("/hypotheses/{hypothesis_id}/check")
    async def api_check_hypothesis(hypothesis_id: int):
        try:
            return {"task_id": await goals.check(hypothesis_id)}
        except GoalError as exc:
            raise _goal_error(exc) from exc
        except RunError as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.put("/hypotheses/{hypothesis_id}/proposal")
    async def api_proposal(hypothesis_id: int, body: ProposalBody):
        """The owner applied a confirmed check's proposal, or does not need it."""
        async with db.connection() as conn:
            if not await decide_goal_proposal(conn, hypothesis_id, body.decision):
                raise HTTPException(404, "no_such_proposal")
        return {"ok": True}

    @api.post("/hypotheses/{hypothesis_id}/drop")
    async def api_drop_hypothesis(hypothesis_id: int):
        try:
            await goals.drop(hypothesis_id)
        except GoalError as exc:
            raise _goal_error(exc) from exc
        return {"ok": True}

    # ---- LLM nodes and settings ---------------------------------------------

    @api.get("/live")
    async def api_live():
        """What is working right now, for the Live page: runs, tasks, nodes, tools."""
        return await live_state()

    @api.get("/live/events")
    async def api_live_events(request: Request):
        """For Live: what /api/live gives, each time it changes."""
        return _pushes(request, live_state, lambda: LIVE_POLL)

    async def live_state() -> dict:
        async with db.connection() as conn:
            runs = await (
                await conn.execute(
                    "SELECT r.id, r.status, r.steps, r.started_at, r.finished_at,"  # noqa: S608
                    " p.name AS project,"
                    # A task's run that is no step of it (the step judge, a step's
                    # finishing run) belongs to the task through its conversation.
                    " coalesce(ts.task_id, ps.task_id, tc.id) AS task_id,"
                    " coalesce(ts.title, ps.title) AS step,"
                    " coalesce(ts.kind, CASE WHEN ps.id IS NOT NULL THEN 'helper' END,"
                    "  r.state->>'role') AS kind,"
                    " (r.state->>'parent_run')::bigint AS parent,"
                    " coalesce(ac.agent_id, sch.agent_id) AS agent_id, cs.case_id, cs.stage_name,"
                    " coalesce((r.state->>'generation')::int, 1) AS generation,"
                    " r.state->'plan' AS plan,"
                    " (SELECT left(content, 120) FROM messages m WHERE m.run_id = r.id"
                    "  AND m.role = 'user' ORDER BY id LIMIT 1) AS question,"
                    # Steps of its trace that failed: the agent works on, but
                    # Live marks its card so the owner sees it struggles.
                    " er.errors, er.last_error,"
                    f" {BACKGROUND_SQL} AS background"
                    " FROM runs r LEFT JOIN task_steps ts ON ts.run_id = r.id"
                    " LEFT JOIN LATERAL (SELECT count(*) AS errors,"
                    "  (SELECT left(s2.name || ': ' || s2.error, 160) FROM trace_spans s2"
                    "   WHERE s2.run_id = r.id AND s2.error IS NOT NULL"
                    "   ORDER BY s2.id DESC LIMIT 1) AS last_error"
                    "  FROM trace_spans s WHERE s.run_id = r.id AND s.error IS NOT NULL) er ON true"
                    " LEFT JOIN task_steps ps ON ps.run_id = (r.state->>'parent_run')::bigint"
                    " LEFT JOIN projects p ON p.id = r.project_id"
                    " LEFT JOIN LATERAL (SELECT id FROM tasks"
                    "  WHERE conversation_id = r.conversation_id LIMIT 1) tc ON true"
                    " LEFT JOIN LATERAL (SELECT case_id, name AS stage_name FROM agent_case_stages"
                    "  WHERE run_id = r.id LIMIT 1) cs ON true"
                    " LEFT JOIN agent_cases ac ON ac.id = cs.case_id"
                    " LEFT JOIN agent_schedules sch ON sch.id = (r.state->>'schedule')::bigint"
                    " WHERE r.status IN ('running', 'waiting', 'paused')"
                    "  OR r.finished_at > now() - interval '15 seconds'"
                    " ORDER BY r.id LIMIT 50"
                )
            ).fetchall()
            tasks = await (
                await conn.execute(
                    "SELECT t.id, left(t.goal, 120) AS goal, t.status, p.name AS project,"
                    " t.created_at, t.finished_at,"
                    " (SELECT count(*) FROM task_steps s WHERE s.task_id = t.id) AS steps,"
                    " (SELECT count(*) FROM task_steps s WHERE s.task_id = t.id"
                    "  AND s.status = 'done') AS steps_done"
                    " FROM tasks t LEFT JOIN projects p ON p.id = t.project_id"
                    " WHERE t.status = 'running' OR t.id = ANY(%s) ORDER BY t.id",
                    ([r["task_id"] for r in runs if r["task_id"]],),
                )
            ).fetchall()
            used = await usage.tasks(conn, [t["id"] for t in tasks])
            autonomous = await agents.live(conn)
            served = await usage.servers(conn)
            known = await (
                await conn.execute("SELECT name, info, last_seen_at FROM nodes ORDER BY name")
            ).fetchall()
            tools = await (
                await conn.execute(
                    "SELECT n.name AS node, t.name, t.enabled FROM node_tools t"
                    " JOIN nodes n ON n.id = t.node_id WHERE n.name = ANY(%s)"
                    " ORDER BY n.name, t.name",
                    (sorted(hub.online()),),
                )
            ).fetchall()
        for run in runs:
            run["activity"] = runner.activity.get(run["id"])
        online = hub.online()
        nodes = {
            n["name"]: {
                "name": n["name"],
                "online": n["name"] in online,
                "outdated": (n["info"] or {}).get("build") != prophet_node.build_id(),
                "last_seen_at": n["last_seen_at"],
                "metrics": hub.metrics(n["name"]),
                "tools": [],
            }
            for n in known
        }
        for t in tools:
            nodes[t["node"]]["tools"].append({"name": t["name"], "enabled": t["enabled"]})
        models = await llm.status(loaded=True)
        for m in models:
            m["machine"] = _machine_of(m["base_url"], known)
            m["usage"] = usage.server_load(m, served.get(m["name"]))
        slots = await _slots()
        for t in tasks:
            t["usage"] = usage.task_load(t, used.get(t["id"]), slots)
        async with db.connection() as conn:
            waiting = await needs.items(conn)
            paid = await spend.brief(conn)
        paid["priced"] = any(m.get("prices") for m in models)
        return {
            "needs": waiting,  # the "Needs you" list at the top of Live (Prophet_v2#257)
            "spend": paid,  # what paid models cost today and this month (Prophet_v2#269)
            "runs": runs,
            "tasks": tasks,
            "agents": autonomous,
            "models": models,
            "nodes": list(nodes.values()),
            "core_tools": [t.name for t in runner.builtin],
            "sources": [
                {k: s[k] for k in ("name", "kind", "node", "enabled", "has_password")}
                for s in await sources.all()
            ],
        }

    @api.get("/llm-nodes")
    async def api_nodes(all: bool = False):
        """The servers that are on; with `all` (the Models page) also the
        switched-off servers and models."""
        nodes = await llm.status(include_off=all)
        async with db.connection() as conn:
            served = await usage.servers(conn)
        for n in nodes:
            n["usage"] = usage.server_load(n, served.get(n["name"]))
        return nodes

    async def _slots() -> int:
        """The model slots of the healthy servers for the chosen model; 0 with no model."""
        try:
            return await llm.capacity(await runner.model_for("check"))
        except RunError:
            return 0

    def _server_url_and_key(kind: str, url: str, api_key: str | None) -> tuple[str, str | None]:
        """The address as stored (no /v1) and the pasted key, checked for the kind."""
        base_url = url.rstrip("/").removesuffix("/v1")
        # A key pasted from a note may carry U+2028 or other odd characters;
        # a header takes only printable ASCII.
        key = (api_key or "").strip() or None
        if key and not (key.isascii() and key.isprintable() and " " not in key):
            raise HTTPException(422, "key_has_odd_characters")
        if kind == "ollama" and (key or base_url != url.rstrip("/")):
            raise HTTPException(422, "ollama_takes_no_key_or_path")
        return base_url, key

    @api.post("/llm-nodes")
    async def api_add_node(body: NodeBody):
        base_url, key = _server_url_and_key(body.kind, body.base_url, body.api_key)
        if body.kind == "anthropic" and not key:
            raise HTTPException(422, "anthropic_needs_a_key")
        try:
            async with db.connection() as conn:
                row = await (
                    await conn.execute(
                        "INSERT INTO llm_nodes"
                        " (name, base_url, num_ctx, max_parallel, kind, secret)"
                        " VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                        (
                            body.name,
                            base_url,
                            body.num_ctx,
                            body.max_parallel,
                            body.kind,
                            vault.encrypt(key) if key else None,
                        ),
                    )
                ).fetchone()
        except psycopg.errors.UniqueViolation as exc:
            raise HTTPException(409, "name_taken") from exc
        return row

    @api.put("/llm-nodes/{node_id}")
    async def api_edit_node(node_id: int, body: NodeEdit):
        """Every field of a model server, in place: the id stays, so the roles,
        agents, stages and chats that chose its models keep them. From the next call."""
        async with db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT name, base_url, kind, secret IS NOT NULL AS has_key"
                    " FROM llm_nodes WHERE id = %s",
                    (node_id,),
                )
            ).fetchone()
            if row is None:
                raise HTTPException(404, "no_such_node")
            kind = body.kind or row["kind"]
            url = body.base_url or row["base_url"]
            base_url, key = _server_url_and_key(kind, url, body.api_key)
            # An Ollama server takes no key: a server moved to Ollama drops its key.
            drop = body.drop_key or kind == "ollama"
            if kind == "anthropic" and not key and (drop or not row["has_key"]):
                raise HTTPException(422, "anthropic_needs_a_key")
            secret = vault.encrypt(key) if key else None
            try:
                await conn.execute(
                    "UPDATE llm_nodes SET name = %s, base_url = %s, kind = %s,"
                    " num_ctx = %s, max_parallel = %s,"
                    " secret = CASE WHEN %s::bytea IS NOT NULL THEN %s::bytea"
                    " WHEN %s THEN NULL ELSE secret END WHERE id = %s",
                    (
                        body.name or row["name"],
                        base_url,
                        kind,
                        body.num_ctx,
                        body.max_parallel,
                        secret,
                        secret,
                        drop,
                        node_id,
                    ),
                )
            except psycopg.errors.UniqueViolation as exc:
                raise HTTPException(409, "name_taken") from exc
        llm.forget(node_id)  # a new address or key: list the models again
        return {"ok": True}

    @api.put("/llm-nodes/{node_id}/price")
    async def api_node_price(node_id: int, body: NodePrice):
        """The owner's price of one model on a server (Prophet_v2#269), from the next call."""
        async with db.connection() as conn:
            if body.reset:
                cur = await conn.execute(
                    "UPDATE llm_nodes SET prices = prices - %s WHERE id = %s", (body.model, node_id)
                )
            else:
                price = spend.clean_prices(
                    {body.model: {"in": body.price_in, "out": body.price_out}}
                )
                cur = await conn.execute(
                    "UPDATE llm_nodes SET prices = prices || %s WHERE id = %s",
                    (Jsonb(price), node_id),
                )
        if cur.rowcount != 1:
            raise HTTPException(404, "no_such_node")
        return {"ok": True}

    @api.get("/spend")
    async def api_spend():
        """What paid models cost today and this month, by model and by what spent it."""
        async with db.connection() as conn:
            return await spend.summary(conn)

    @api.put("/settings/spend-limit")
    async def api_spend_limit(body: SpendLimitBody):
        async with db.connection() as conn:
            await spend.set_limit(conn, body.monthly)
        spend_guard.forget()
        async with db.connection() as conn:
            return await spend.summary(conn)

    @api.post("/spend/seen")
    async def api_spend_seen():
        """The owner has seen the 80% notice: it leaves the "Needs you" list."""
        async with db.connection() as conn:
            await spend.see_notice(conn)
        return {"ok": True}

    @api.put("/llm-nodes/{node_id}/switch")
    async def api_switch_node(node_id: int, body: NodeSwitch):
        """A switched-off server or model takes no call at all, from the next call."""
        async with db.connection() as conn:
            if body.model is None:
                cur = await conn.execute(
                    "UPDATE llm_nodes SET enabled = %s WHERE id = %s", (body.enabled, node_id)
                )
            elif body.enabled:
                cur = await conn.execute(
                    "UPDATE llm_nodes SET off_models = array_remove(off_models, %s) WHERE id = %s",
                    (body.model, node_id),
                )
            else:
                cur = await conn.execute(
                    "UPDATE llm_nodes SET off_models = CASE WHEN %s = ANY(off_models)"
                    " THEN off_models ELSE array_append(off_models, %s) END WHERE id = %s",
                    (body.model, body.model, node_id),
                )
        if cur.rowcount != 1:
            raise HTTPException(404, "no_such_node")
        return {"ok": True}

    @api.delete("/llm-nodes/{node_id}")
    async def api_delete_node(node_id: int):
        async with db.connection() as conn:
            cur = await conn.execute("DELETE FROM llm_nodes WHERE id = %s", (node_id,))
        if cur.rowcount != 1:
            raise HTTPException(404, "no_such_node")
        return {"ok": True}

    @api.get("/settings")
    async def api_settings():
        async with db.connection() as conn:
            rows = await (await conn.execute("SELECT key, value FROM settings")).fetchall()
        return {
            r["key"]: r["value"]
            for r in rows
            if not github_token.is_token_key(r["key"]) and not telegram_private(r["key"])
        }

    @api.get("/settings/telegram")
    async def api_telegram():
        """The bot and the linked owner; the token itself is never shown."""
        return await telegram.status()

    @api.put("/settings/telegram")
    async def api_set_telegram(body: TelegramTokenBody):
        try:
            return await telegram.set_token(body.token)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.delete("/settings/telegram")
    async def api_clear_telegram():
        return await telegram.clear_token()

    @api.put("/settings/telegram/files")
    async def api_telegram_files(body: TelegramFilesBody):
        try:
            return await telegram.set_files(body.node, body.path)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.post("/settings/telegram/link")
    async def api_telegram_link():
        try:
            return await telegram.link_code()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.delete("/settings/telegram/owner")
    async def api_telegram_unlink():
        return await telegram.unlink()

    @api.post("/settings/telegram/check")
    async def api_telegram_check():
        try:
            return await telegram.check()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.get("/settings/github")
    async def api_github_token():
        """The owners with a GitHub token; the tokens themselves are never shown."""
        return await github_token.status(db)

    @api.put("/settings/github")
    async def api_set_github_token(body: GithubTokenBody):
        try:
            done = await github_token.write(db, vault, body.token, body.owner, body.nodes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        await hub.send_settings()  # a machine taken off drops the token now
        return done

    @api.delete("/settings/github")
    async def api_clear_github_token(owner: str = ""):
        try:
            done = await github_token.clear(db, owner)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        await hub.send_settings()
        return done

    @api.get("/clients")
    async def api_clients():
        """The client keys; the keys themselves are shown only when made."""
        return {"keys": await clients.all_keys(db), "scopes": clients.SCOPES}

    @api.post("/clients")
    async def api_create_client(body: ClientKeyBody):
        try:
            return await clients.create(db, body.name, body.scopes)
        except clients.ClientError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.put("/clients/{key_id}")
    async def api_client_scopes(key_id: int, body: ClientScopes):
        try:
            found = await clients.set_scopes(db, key_id, body.scopes)
        except clients.ClientError as exc:
            raise HTTPException(422, str(exc)) from None
        if not found:
            raise HTTPException(404, "no_such_client")
        return {"ok": True}

    @api.delete("/clients/{key_id}")
    async def api_revoke_client(key_id: int):
        if not await clients.revoke(db, key_id):
            raise HTTPException(404, "no_such_client")
        return {"ok": True}

    # ---- plugins: added by the owner in Settings → Plugins --------------------------
    def plugin_error(exc: plugins.PluginError) -> HTTPException:
        return HTTPException(422, str(exc))

    @api.get("/plugins")
    async def api_plugins():
        """The plugins with their approved manifests; scripts are not sent here.
        `hosts`: the nodes online that run the plugin's server. `check_minutes`:
        how often the core reads the plugins' sources for new versions."""
        found = await plugins.all_plugins(db)
        hosts = hub.plugin_hosts()
        for plugin in found:
            plugin["hosts"] = hosts.get(plugin["name"], [])
        async with db.connection() as conn:
            every = await plugin_sources.check_minutes(conn)
        return {"plugins": found, "api_version": plugins.API_VERSION, "check_minutes": every}

    @api.get("/plugins/events")
    async def api_plugins_events(request: Request):
        """For Settings → Plugins: the list again whenever it changes, so a server a
        node starts, stops or installs after an approval shows without a reload."""
        return _pushes(request, api_plugins, lambda: NODES_POLL)

    @api.post("/plugins/read")
    async def api_read_plugin(body: PluginSource):
        """Read a plugin at its source for the owner to look at before adding it."""
        try:
            got = await plugin_reader.read(body.source)
        except plugins.PluginError as exc:
            raise plugin_error(exc) from None
        got.pop("script")
        return got

    @api.post("/plugins")
    async def api_add_plugin(body: PluginAdd):
        """Read the plugin again and add it, if it is still the version the owner saw."""
        try:
            got = await plugin_reader.read(body.source)
            if got["fingerprint"] != body.fingerprint:
                raise HTTPException(409, "the plugin changed meanwhile: read it again")
            added = await plugins.add(
                db, got["manifest"], got["script"],
                source=got["source"], commit=got["commit"], install_node=body.install_node,
            )  # fmt: skip
        except plugins.PluginError as exc:
            raise plugin_error(exc) from None
        await hub.push_plugins()
        return added

    @api.post("/plugins/{plugin_id}/check")
    async def api_check_plugin(plugin_id: int):
        """Read the plugin's source now; a new version waits for the owner."""
        try:
            plugin = await plugin_watcher.check(plugin_id)
        except plugins.PluginError as exc:
            raise plugin_error(exc) from None
        if plugin is None:
            raise HTTPException(404, "no_such_plugin")
        return plugin

    @api.post("/plugins/{plugin_id}/later")
    async def api_plugin_later(plugin_id: int, body: PluginApprove):
        """Put a new version off: no dot for it until another version comes."""
        try:
            plugin = await plugins.later(db, plugin_id, body.fingerprint)
        except plugins.PluginError as exc:
            raise HTTPException(409, str(exc)) from None
        if plugin is None:
            raise HTTPException(404, "no_such_plugin")
        return plugin

    @api.put("/settings/plugin-check")
    async def api_plugin_check_every(body: PluginCheckEvery):
        """How often, in minutes, the core looks for new versions of plugins; 0 never."""
        try:
            async with db.connection() as conn:
                return {"minutes": await plugin_sources.set_check_minutes(conn, body.minutes)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.post("/plugins/{plugin_id}/found")
    async def api_plugin_found(plugin_id: int, body: PluginFound):
        try:
            plugin = await plugins.found(db, plugin_id, body.manifest, body.script)
        except plugins.PluginError as exc:
            raise plugin_error(exc) from None
        if plugin is None:
            raise HTTPException(404, "no_such_plugin")
        return plugin

    @api.post("/plugins/{plugin_id}/approve")
    async def api_approve_plugin(plugin_id: int, body: PluginApprove):
        try:
            done = await plugins.approve(db, plugin_id, body.fingerprint)
        except plugins.PluginError as exc:
            raise HTTPException(409, str(exc)) from None
        if done is None:
            raise HTTPException(404, "no_such_plugin")
        await hub.push_plugins()  # a node that installs it moves its clone to this version
        return done

    @api.post("/plugins/{plugin_id}/key")
    async def api_plugin_new_key(plugin_id: int):
        try:
            done = await plugins.new_key(db, plugin_id)
        except plugins.PluginError as exc:
            raise HTTPException(409, str(exc)) from None
        if done is None:
            raise HTTPException(404, "no_such_plugin")
        return done

    @api.put("/plugins/{plugin_id}")
    async def api_plugin_enabled(plugin_id: int, body: PluginEnabled):
        if not await plugins.set_enabled(db, plugin_id, body.enabled):
            raise HTTPException(404, "no_such_plugin")
        await hub.push_plugins()  # a node stops or starts the plugin's server
        return {"ok": True}

    @api.put("/plugins/{plugin_id}/settings")
    async def api_plugin_settings(plugin_id: int, body: PluginSettings):
        try:
            now = await plugins.set_settings(db, plugin_id, body.values)
        except plugins.PluginError as exc:
            raise plugin_error(exc) from None
        if now is None:
            raise HTTPException(404, "no_such_plugin")
        return {"settings": now}

    @api.get("/plugins/{name}/script.js")
    async def api_plugin_script(name: str):
        """The approved copy of an enabled plugin's script, for Omniscient to load.
        It is the owner's code (CLAUDE.md, rule 6), served only to the owner."""
        found = await plugins.script_of(db, name)
        if found is None:
            raise HTTPException(404, "no_such_plugin")
        script, sha = found
        return Response(
            script,
            media_type="text/javascript",
            headers={"Cache-Control": "no-store", "ETag": f'"{sha}"'},
        )

    @api.api_route(
        "/plugins/{name}/http/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"]
    )
    async def api_plugin_http(name: str, path: str, request: Request):
        """Omniscient's request to a plugin's server on the node that runs it, for a
        server that listens only there (http://127.0.0.1:<port>): the core passes
        it to that node, the node to the server, so no port or tunnel is needed.
        The body (a sign-in code, say) is in transit only: never kept or logged."""
        try:
            node, address = await plugins.relay_target(db, name, hub.plugin_hosts())
        except plugins.PluginError as exc:
            raise HTTPException(409, str(exc)) from None
        body = await request.body()
        if len(body) > PLUGIN_BODY_MAX:
            raise HTTPException(413, "the body is too big")
        query = request.url.query
        try:
            out = await hub.call(
                node,
                "plugin_http",
                {
                    "plugin": name,
                    "address": address,
                    "method": request.method,
                    "path": "/" + path + (f"?{query}" if query else ""),
                    "content_type": request.headers.get("content-type", ""),
                    "body": base64.b64encode(body).decode(),
                },
                timeout=60,
            )
            data = base64.b64decode(out["body"])
            status = int(out["status"])
        except ToolError as exc:
            raise HTTPException(502, str(exc)) from None
        except (TypeError, KeyError, ValueError):
            raise HTTPException(502, "the node's answer is not one") from None
        return Response(
            data,
            status_code=status,
            media_type=out.get("content_type") or None,
            headers={"Cache-Control": "no-store"},
        )

    @api.delete("/plugins/{plugin_id}")
    async def api_remove_plugin(plugin_id: int):
        if not await plugins.remove(db, plugin_id):
            raise HTTPException(404, "no_such_plugin")
        await hub.push_plugins()
        return {"ok": True}

    @api.get("/settings/limits")
    async def api_limits():
        return {"values": await limits.read(db), "limits": limits.described()}

    @api.put("/settings/limits")
    async def api_set_limits(body: Annotated[dict, Body()]):
        try:
            return {"values": await limits.write(db, body)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.get("/settings/models")
    async def api_role_models():
        """The model per role in Settings, and the roles there are."""
        async with db.connection() as conn:
            return {"models": await models.read_global(conn), "roles": models.ROLES}

    @api.put("/settings/models")
    async def api_set_role_models(body: Annotated[dict, Body()]):
        """The model per role; a role left out takes the default model."""
        try:
            async with db.connection() as conn:
                return {"models": await models.write_global(conn, body)}
        except models.ModelChoiceError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.get("/settings/embed")
    async def api_embed_model():
        """The model of the "Embeddings" role and how far memory is indexed."""
        async with db.connection() as conn:
            return await memory.stats(conn)

    @api.put("/settings/embed")
    async def api_set_embed_model(body: Annotated[dict, Body()]):
        """The model that turns memory into vectors; "" searches by words only."""
        try:
            async with db.connection() as conn:
                model = await memory.set_embed_model(conn, body.get("model", ""))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        indexer.poke()
        return {"model": model}

    @api.get("/settings/speech")
    async def api_speech_model():
        """The model of the "Speech to text" role; null: no voice input."""
        async with db.connection() as conn:
            return {"model": await speech_model(conn)}

    @api.put("/settings/speech")
    async def api_set_speech_model(body: Annotated[dict, Body()]):
        """The model that turns the owner's voice into words; "" switches it off."""
        try:
            async with db.connection() as conn:
                return {"model": await set_speech_model(conn, body.get("model", ""))}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.post("/transcribe")
    async def api_transcribe(request: Request, name: str = "voice.webm"):
        """The owner's recording from the chat's microphone (the body is the
        sound) as words, for the message field. The sound is not kept."""
        data = bytearray()
        async for piece in request.stream():
            data += piece
            if len(data) > SPEECH_MAX:
                raise HTTPException(413, f"a recording up to {SPEECH_MAX // 2**20} MB")
        try:
            text = await speech.transcribe(
                bytes(data), name, request.headers.get("content-type"), "chat"
            )
        except SpeechError as exc:
            raise HTTPException(422, str(exc)) from None
        return {"text": text}

    # ---- facts in memory (Memory page) -------------------------------------------
    def fact_error(exc: facts.FactError):
        return HTTPException(422, str(exc))

    @api.get("/facts")
    async def api_facts(status: str | None = None, project_id: int | None = None):
        """Proposed and confirmed facts, proposals first; and whether proposals are on."""
        async with db.connection() as conn:
            return {
                "facts": await facts.listing(conn, status, project_id),
                "proposing": await facts.proposing(conn),
                "auto": await facts.auto(conn),
                "linking": await links.linking(conn),
                "tidying": await tidy.tidying(conn),
                "conflicts": await tidy.conflicts(conn),
                "model": await models.pick(conn, facts.ROLE),
            }

    @api.get("/facts/page")
    async def api_facts_page(
        scope: str = "all",
        q: str = "",
        thing: int | None = None,
        fact: int | None = None,
        before: int | None = None,
        limit: int = facts.PAGE,
    ):
        """The Memory page's facts a page at a time, filtered in SQL (facts.page)."""
        try:
            async with db.connection() as conn:
                out = await facts.page(
                    conn,
                    scope=scope,
                    words=q,
                    thing_id=thing,
                    fact_id=fact,
                    before=before,
                    limit=limit,
                )
                out.update(
                    proposing=await facts.proposing(conn),
                    auto=await facts.auto(conn),
                    linking=await links.linking(conn),
                    tidying=await tidy.tidying(conn),
                    conflicts=await tidy.conflicts(conn),
                    model=await models.pick(conn, facts.ROLE),
                )
                return out
        except facts.FactError as exc:
            raise fact_error(exc) from None

    @api.get("/facts/dates")
    async def api_facts_dates():
        """Confirmed facts' ids and dates only, for Soul's timeline on a big memory."""
        async with db.connection() as conn:
            return {"facts": await facts.dates(conn)}

    @api.get("/facts/count")
    async def api_facts_count():
        async with db.connection() as conn:
            return {"proposed": await facts.proposed_count(conn)}

    @api.post("/facts")
    async def api_add_fact(body: Annotated[dict, Body()]):
        """A fact the owner writes: confirmed at once."""
        try:
            async with db.connection() as conn:
                row = await facts.add(
                    conn,
                    body.get("text"),
                    body.get("project_id"),
                    body.get("remind_on"),
                    body.get("holds_until"),
                    remind_time=body.get("remind_time"),
                )
        except facts.FactError as exc:
            raise fact_error(exc) from None
        indexer.poke()
        return {"id": row["id"], "status": row["status"]}

    @api.put("/facts/{fact_id}")
    async def api_edit_fact(fact_id: int, body: Annotated[dict, Body()]):
        try:
            async with db.connection() as conn:
                done = await facts.edit(
                    conn,
                    fact_id,
                    body.get("text"),
                    body.get("project_id"),
                    body.get("remind_on"),
                    body.get("holds_until"),
                    remind_time=body.get("remind_time"),
                )
        except facts.FactError as exc:
            raise fact_error(exc) from None
        if not done:
            raise HTTPException(404, "no such fact")
        indexer.poke()
        return {"ok": True}

    @api.post("/facts/{fact_id}/{action}")
    async def api_decide_fact(fact_id: int, action: str):
        """confirm or reject a proposal; done: the owner has dealt with a reminder."""
        if action not in ("confirm", "reject", "done"):
            raise HTTPException(404, "confirm, reject or done")
        async with db.connection() as conn:
            if action == "done":
                if not await facts.done(conn, fact_id):
                    raise HTTPException(409, "no reminder")
                return {"status": "done"}
            status = await facts.decide(conn, fact_id, action == "confirm")
        if status is None:
            raise HTTPException(409, "not a proposal")
        indexer.poke()
        return {"status": status}

    @api.delete("/facts/{fact_id}")
    async def api_delete_fact(fact_id: int):
        async with db.connection() as conn:
            if not await facts.delete(conn, fact_id):
                raise HTTPException(404, "no such fact")
        indexer.poke()
        return {"ok": True}

    @api.get("/entities")
    async def api_entities(project_id: int | None = None):
        """The things confirmed facts are about, with their links."""
        async with db.connection() as conn:
            return await links.listing(conn, project_id)

    @api.get("/entities/events")
    async def api_entities_events(request: Request):
        """`change` with a mark of all things and links whenever memory's graph
        changes (Soul reads it again); checked every MEMORY_POLL seconds."""

        async def state():
            async with db.connection() as conn:
                return {"mark": await links.mark(conn)}

        return _pushes(request, state, lambda: MEMORY_POLL)

    @api.get("/entities/page")
    async def api_entities_page(q: str = "", offset: int = 0, limit: int = links.PAGE):
        """The Memory page's things a page at a time; also the search of "Merge into"."""
        async with db.connection() as conn:
            return await links.page(conn, q, offset, limit)

    @api.get("/entities/{entity_id}")
    async def api_entity_card(entity_id: int):
        """A thing with every fact about it and every link it is in (Soul's card)."""
        async with db.connection() as conn:
            thing = await links.card(conn, entity_id)
        if thing is None:
            raise HTTPException(404, "no such thing")
        return thing

    @api.post("/entities/{entity_id}/facts")
    async def api_entity_fact(entity_id: int, body: Annotated[dict, Body()]):
        """A fact the owner writes on a thing's card: confirmed, about this thing."""
        try:
            async with db.connection() as conn:
                row = await links.add_fact(
                    conn, entity_id, body.get("text"), body.get("project_id")
                )
        except facts.FactError as exc:
            raise fact_error(exc) from None
        except links.LinkError as exc:
            raise HTTPException(404, str(exc)) from None
        indexer.poke()
        return {"id": row["id"]}

    @api.post("/links")
    async def api_draw_link(body: Annotated[dict, Body()]):
        """A link the owner draws between two things (or to a new one, by name)."""
        try:
            async with db.connection() as conn, conn.transaction():
                out = await links.draw(
                    conn,
                    body.get("subject_id"),
                    body.get("relation"),
                    body.get("object_id"),
                    body.get("object_name"),
                    body.get("object_label"),
                    body.get("reverse") is True,
                )
        except (links.LinkError, facts.FactError) as exc:
            raise HTTPException(422, str(exc)) from None
        indexer.poke()
        return out

    @api.put("/links/{link_id}")
    async def api_rename_link(link_id: int, body: Annotated[dict, Body()]):
        try:
            async with db.connection() as conn, conn.transaction():
                done = await links.rename_link(conn, link_id, body.get("relation"))
        except (links.LinkError, facts.FactError) as exc:
            raise HTTPException(422, str(exc)) from None
        if not done:
            raise HTTPException(404, "no such link")
        indexer.poke()
        return {"ok": True}

    @api.delete("/links/{link_id}")
    async def api_erase_link(link_id: int):
        async with db.connection() as conn, conn.transaction():
            if not await links.erase_link(conn, link_id):
                raise HTTPException(404, "no such link")
        indexer.poke()
        return {"ok": True}

    @api.put("/entities/{entity_id}")
    async def api_edit_entity(entity_id: int, body: Annotated[dict, Body()]):
        try:
            async with db.connection() as conn:
                done = await links.edit(
                    conn, entity_id, body.get("name"), body.get("label"), body.get("aliases")
                )
        except links.LinkError as exc:
            raise HTTPException(422, str(exc)) from None
        if not done:
            raise HTTPException(404, "no such thing")
        return {"ok": True}

    @api.post("/entities/{entity_id}/merge")
    async def api_merge_entity(entity_id: int, body: Annotated[dict, Body()]):
        """Fold this thing into another (`into`): names, facts and links move over."""
        try:
            async with db.connection() as conn:
                done = await links.merge(conn, entity_id, body.get("into"))
        except links.LinkError as exc:
            raise HTTPException(422, str(exc)) from None
        if not done:
            raise HTTPException(404, "no such thing")
        return {"ok": True}

    @api.post("/entity-merges/{merge_id}/undo")
    async def api_undo_entity_merge(merge_id: int):
        """Bring back a thing the night tidy merged into another."""
        try:
            async with db.connection() as conn:
                back = await links.undo_merge(conn, merge_id)
        except links.LinkError as exc:
            raise HTTPException(409, str(exc)) from None
        if back is None:
            raise HTTPException(404, "no such merge, or it was undone")
        return {"id": back}

    @api.delete("/entities/{entity_id}")
    async def api_delete_entity(entity_id: int):
        async with db.connection() as conn:
            if not await links.delete(conn, entity_id):
                raise HTTPException(404, "no such thing")
        return {"ok": True}

    @api.put("/settings/memory-links")
    async def api_memory_links(body: Annotated[dict, Body()]):
        """Let the Memory role map confirmed facts onto things and links."""
        on = body.get("on")
        if type(on) is not bool:
            raise HTTPException(422, "on: true or false")
        async with db.connection() as conn:
            await links.set_linking(conn, on)
        indexer.poke()
        return {"linking": on}

    @api.get("/memory-checks")
    async def api_memory_checks():
        """The search check: its questions, the threshold search uses, the last run."""
        async with db.connection() as conn:
            return {
                "checks": await memory_check.listing(conn),
                "current": await memory.max_distance(conn),
                "default": memory.MAX_DISTANCE,
                "last": await memory_check.last(conn),
            }

    @api.post("/memory-checks")
    async def api_add_memory_check(body: Annotated[dict, Body()]):
        try:
            async with db.connection() as conn:
                return await memory_check.add(
                    conn, body.get("question"), body.get("expect"), body.get("project_id")
                )
        except memory_check.CheckError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.delete("/memory-checks/{check_id}")
    async def api_delete_memory_check(check_id: int):
        async with db.connection() as conn:
            if not await memory_check.delete(conn, check_id):
                raise HTTPException(404, "no such question")
        return {"ok": True}

    @api.post("/memory-checks/run")
    async def api_run_memory_checks():
        try:
            return await memory_check.run(db, llm)
        except memory_check.CheckError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.put("/settings/memory-distance")
    async def api_memory_distance(body: Annotated[dict, Body()]):
        """The threshold of search by meaning; null: the default."""
        try:
            async with db.connection() as conn:
                await memory.set_max_distance(conn, body.get("value"))
                return {"current": await memory.max_distance(conn)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.put("/settings/memory-tidy")
    async def api_memory_tidy(body: Annotated[dict, Body()]):
        """Let the Memory role tidy confirmed facts and things at night."""
        on = body.get("on")
        if type(on) is not bool:
            raise HTTPException(422, "on: true or false")
        async with db.connection() as conn:
            await tidy.set_tidying(conn, on)
        return {"tidying": on}

    @api.post("/facts/tidy")
    async def api_tidy_now():
        """Tidy now: near facts and new things, whatever the hour."""
        async with db.connection() as conn:
            model = await memory.embed_model(conn)
        return await tidy.Tidy(db, llm, memory.trace).run(model)

    @api.post("/conflicts/{conflict_id}")
    async def api_settle_conflict(conflict_id: int, body: Annotated[dict, Body()]):
        """keep: the fact that holds (the others are replaced); null: both hold."""
        keep = body.get("keep")
        if keep is not None and type(keep) is not int:
            raise HTTPException(422, "keep: a fact's number, or null when both hold")
        try:
            async with db.connection() as conn:
                status = await tidy.settle(conn, conflict_id, keep)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if status is None:
            raise HTTPException(404, "no such open contradiction")
        indexer.poke()
        return {"status": status}

    @api.put("/settings/memory-auto")
    async def api_memory_auto(body: Annotated[dict, Body()]):
        """Auto memory: proposals confirmed without the owner; on confirms those waiting."""
        on = body.get("on")
        if type(on) is not bool:
            raise HTTPException(422, "on: true or false")
        async with db.connection() as conn, conn.transaction():
            confirmed = await facts.set_auto(conn, on)
        indexer.poke()
        return {"auto": on, "confirmed": confirmed}

    @api.put("/settings/memory")
    async def api_memory_switch(body: Annotated[dict, Body()]):
        """The one Memory switch (Prophet_v2#267): proposals, things and links, night tidy."""
        on = body.get("on")
        if type(on) is not bool:
            raise HTTPException(422, "on: true or false")
        async with db.connection() as conn, conn.transaction():
            await facts.set_proposing(conn, on)
            await links.set_linking(conn, on)
            await tidy.set_tidying(conn, on)
        indexer.poke()
        return {"memory": on}

    @api.put("/settings/memory-propose")
    async def api_memory_propose(body: Annotated[dict, Body()]):
        """Let the Memory role propose facts from new chat answers and task reports."""
        on = body.get("on")
        if type(on) is not bool:
            raise HTTPException(422, "on: true or false")
        async with db.connection() as conn:
            await facts.set_proposing(conn, on)
        indexer.poke()
        return {"proposing": on}

    @api.put("/settings/model")
    async def api_set_model(body: ModelBody):
        async with db.connection() as conn:
            await conn.execute(
                "INSERT INTO settings (key, value) VALUES ('model', %s)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
                (Jsonb(", ".join(chain(body.model))),),
            )
        return {"ok": True}

    # ---- SQL evidence -----------------------------------------------------------

    @api.get("/queries")
    async def api_queries(run_id: int | None = None, limit: int = 100):
        limit = max(1, min(limit, 500))
        async with db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT q.id, q.run_id, q.step, q.node, q.tool, q.sql, q.row_count,"
                    " q.result_sha256, q.stats, q.created_at,"
                    " (SELECT row_to_json(c) FROM (SELECT matched, error, checked_at"
                    "   FROM query_checks WHERE query_id = q.id ORDER BY id DESC LIMIT 1) c)"
                    "   AS last_check"
                    " FROM queries q WHERE (%s::bigint IS NULL OR q.run_id = %s)"
                    " ORDER BY q.id DESC LIMIT %s",
                    (run_id, run_id, limit),
                )
            ).fetchall()

    @api.get("/queries/events")
    async def api_queries_events(request: Request):
        """For Queries: an agent runs SQL or a query is re-checked."""
        return _changes(
            request,
            "SELECT (SELECT coalesce(max(id), 0) FROM queries) AS query,"
            " (SELECT coalesce(max(id), 0) FROM query_checks) AS checked",
            lambda: QUERIES_POLL,
        )

    @api.get("/queries/{query_id}")
    async def api_query(query_id: int):
        async with db.connection() as conn:
            query = await (
                await conn.execute("SELECT * FROM queries WHERE id = %s", (query_id,))
            ).fetchone()
            if query is None:
                raise HTTPException(404, "no_such_query")
            query["checks"] = await (
                await conn.execute(
                    "SELECT id, result_sha256, row_count, matched, error, checked_at"
                    " FROM query_checks WHERE query_id = %s ORDER BY id DESC",
                    (query_id,),
                )
            ).fetchall()
        return query

    @api.post("/queries/{query_id}/recheck")
    async def api_recheck(query_id: int):
        check = await recheck(db, hub.call, query_id, sources.run)
        if check is None:
            raise HTTPException(404, "no_such_query")
        return check

    @api.put("/settings/time-zone")
    async def api_set_time_zone(body: TimeZoneBody):
        """The owner's time zone (prophet/clock.py): the "now" every model is told."""
        async with db.connection() as conn:
            try:
                return {"zone": await clock.set_zone(conn, body.zone)}
            except clock.ZoneError as exc:
                raise HTTPException(422, str(exc)) from None

    @api.put("/settings/notes")
    async def api_set_notes(body: NotesBody):
        async with db.connection() as conn:
            await conn.execute(
                "INSERT INTO settings (key, value) VALUES ('notes', %s)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
                (Jsonb(body.notes),),
            )
        return {"ok": True}

    @api.get("/nodes")
    async def api_machines():
        return await nodes_state()

    @api.get("/nodes/events")
    async def api_nodes_events(request: Request):
        """For Nodes: its machines (with their load) and granted folders, each time they change."""

        async def state():
            return {
                "nodes": await nodes_state(),
                "folders": await folders.all(),
                "command_rules": await commands.rules(),
            }

        return _pushes(request, state, lambda: NODES_POLL)

    async def nodes_state() -> list[dict]:
        async with db.connection() as conn:
            nodes = await (
                await conn.execute(
                    "SELECT id, name, info, commands, command_mode, wild_until, created_at,"
                    " last_seen_at FROM nodes ORDER BY name"
                )
            ).fetchall()
            tools = await (
                await conn.execute(
                    "SELECT node_id, name, description, parameters, enabled, acts, server"
                    " FROM node_tools ORDER BY name"
                )
            ).fetchall()
        online = hub.online()
        for node in nodes:
            node["online"] = node["name"] in online
            node["metrics"] = hub.metrics(node["name"])
            node["tools"] = [t for t in tools if t["node_id"] == node["id"]]
            # An older node: its code differs from the node package this core serves.
            build = (node["info"] or {}).get("build")
            node["outdated"] = build != prophet_node.build_id()
            # A node that can update itself when the owner presses Update.
            node["updatable"] = UPDATE_CAPABILITY in (
                (node["info"] or {}).get("capabilities") or []
            )
            # How commands run there: a wild mode that ran out is safe again.
            node["command_mode"] = command_mode(node)
            if node["command_mode"] != "wild":
                node["wild_until"] = None
        return nodes

    @api.post("/nodes/join-codes")
    async def api_join_code(body: JoinCodeBody):
        return await new_join_code(db, body.name)

    async def _update_node(name: str) -> dict:
        """The node installs the package this core serves and restarts."""
        done = await hub.call(name, UPDATE_CAPABILITY, {"wheel": node_wheel_name()}, timeout=660)
        return {k: done.get(k) for k in ("installed", "restart", "note", "output")}

    async def _nodes_to_update() -> list[dict]:
        """Nodes online whose code differs from the package this core serves and
        that can update themselves."""
        async with db.connection() as conn:
            rows = await (await conn.execute("SELECT id, name, info FROM nodes")).fetchall()
        online, build = hub.online(), prophet_node.build_id()
        return [
            n
            for n in rows
            if n["name"] in online
            and (n["info"] or {}).get("build") != build
            and UPDATE_CAPABILITY in ((n["info"] or {}).get("capabilities") or [])
        ]

    @api.get("/telemetry")
    async def api_telemetry():
        return await telemetry.state(db)

    @api.post("/telemetry/key")
    async def api_telemetry_key():
        """A new key for Prometheus, shown once; the old one stops working."""
        return {"key": await telemetry.new_key(db)}

    @api.delete("/telemetry")
    async def api_telemetry_off():
        await telemetry.turn_off(db)
        return {"on": False}

    @api.get("/release")
    async def api_release():
        """This core's version and, on a server installed by deploy/, the release
        waiting on the release branch and what the last Update did."""
        return await asyncio.to_thread(release.info)

    @api.post("/release/update")
    async def api_release_update():
        """The owner's Update button for the core. Only this endpoint starts it; no
        model, agent or client can (CLAUDE.md, rule 6)."""
        now = await asyncio.to_thread(release.info)
        if not now["deployed"]:
            raise HTTPException(409, "not_a_server_install")
        if not now["available"]:
            raise HTTPException(409, "no_new_release")
        if (now["update"] or {}).get("state") == "running":
            raise HTTPException(409, "update_running")
        try:
            await asyncio.to_thread(release.start)
        except (OSError, subprocess.SubprocessError) as exc:
            raise HTTPException(502, f"could not start the update: {exc}") from None
        return {"started": True, "to": now["available"]["version"]}

    @api.post("/release/check")
    async def api_release_check():
        """The owner's Check now: the timer's fetch of the release branch runs at once,
        outside the core (deploy/release-check.sh); the core itself never goes out."""
        now = await asyncio.to_thread(release.info)
        if not now["deployed"]:
            raise HTTPException(409, "not_a_server_install")
        if (now["update"] or {}).get("state") == "running":
            raise HTTPException(409, "update_running")
        try:
            await asyncio.to_thread(release.start, release.CHECK_UNIT)
        except (OSError, subprocess.SubprocessError) as exc:
            raise HTTPException(502, f"could not look for releases: {exc}") from None
        return {"started": True, "checked_at": now["checked_at"]}

    @api.post("/nodes/{node_id}/update")
    async def api_node_update(node_id: int):
        """The owner's Update button: the node installs the package this core serves and
        restarts. Only this endpoint and the next ask for it; no model or agent can."""
        async with db.connection() as conn:
            node = await (
                await conn.execute("SELECT name, info FROM nodes WHERE id = %s", (node_id,))
            ).fetchone()
        if node is None:
            raise HTTPException(404, "no_such_node")
        if node["name"] not in hub.online():
            raise HTTPException(409, "node_offline")
        if UPDATE_CAPABILITY not in ((node["info"] or {}).get("capabilities") or []):
            raise HTTPException(409, "node_too_old_for_update")
        try:
            return await _update_node(node["name"])
        except ToolError as exc:
            raise HTTPException(502, str(exc)) from None

    @api.post("/nodes/update-all")
    async def api_nodes_update_all():
        """The owner's Update by Nodes in the menu: every node online with older code
        that can update itself does, side by side. Per node: its result or error."""
        nodes = await _nodes_to_update()

        async def one(name: str) -> dict:
            try:
                return {"node": name, **await _update_node(name)}
            except ToolError as exc:
                return {"node": name, "error": str(exc)}

        return {"nodes": list(await asyncio.gather(*(one(n["name"]) for n in nodes)))}

    @api.get("/mcp-catalog")
    async def api_mcp_catalog():
        return mcp_catalog.catalog()

    async def _mcp_node(node_id: int) -> dict:
        async with db.connection() as conn:
            node = await (
                await conn.execute("SELECT name, info FROM nodes WHERE id = %s", (node_id,))
            ).fetchone()
        if node is None:
            raise HTTPException(404, "no_such_node")
        if node["name"] not in hub.online():
            raise HTTPException(409, "node_offline")
        if mcp_catalog.CAPABILITY not in ((node["info"] or {}).get("capabilities") or []):
            raise HTTPException(409, "node_too_old_for_mcp")
        return node

    @api.put("/nodes/{node_id}/mcp/{name}")
    async def api_node_mcp_set(node_id: int, name: str, body: MCPServerBody):
        """The owner's form on Nodes: add or change a catalog MCP server on a node.
        The node writes its config and restarts; its new tools come disabled.
        Only this endpoint asks for it; no model or agent can (rule 6)."""
        node = await _mcp_node(node_id)
        have = ((node["info"] or {}).get("mcp_servers") or {}).get(name) or {}
        try:
            args = mcp_catalog.message(body.server, name, body.settings, have.get("env"))
        except mcp_catalog.CatalogError as exc:
            raise HTTPException(400, str(exc)) from None
        try:
            done = await hub.call(node["name"], mcp_catalog.CAPABILITY, args, timeout=30)
        except ToolError as exc:
            raise HTTPException(502, str(exc)) from None
        return {k: done.get(k) for k in ("saved", "restart", "note")}

    @api.delete("/nodes/{node_id}/mcp/{name}")
    async def api_node_mcp_remove(node_id: int, name: str):
        node = await _mcp_node(node_id)
        try:
            done = await hub.call(
                node["name"], mcp_catalog.CAPABILITY, {"name": name, "remove": True}, timeout=30
            )
        except ToolError as exc:
            raise HTTPException(502, str(exc)) from None
        return {k: done.get(k) for k in ("saved", "restart", "note")}

    @api.put("/nodes/{node_id}/command-mode")
    async def api_node_command_mode(node_id: int, body: CommandMode):
        """The owner's mode for commands on a node: off, safe, normal or wild (for a
        few hours), from a chat or the Nodes page."""
        try:
            return await commands.set_mode(node_id, body.mode)
        except CommandError as exc:
            raise HTTPException(exc.status, exc.code) from None

    @api.put("/nodes/{node_id}/commands")
    async def api_node_commands(node_id: int, body: CommandsSwitch):
        """Allow shell commands on a node (in its sandbox, in granted folders), or stop them."""
        try:
            return {"commands": await commands.allow(node_id, body.on)}
        except CommandError as exc:
            raise HTTPException(exc.status, exc.code) from None

    @api.put("/nodes/{node_id}/tools/{tool}")
    async def api_switch_tool(node_id: int, tool: str, body: ToolSwitchBody):
        async with db.connection() as conn:
            cur = await conn.execute(
                "UPDATE node_tools SET enabled = coalesce(%s, enabled), acts = coalesce(%s, acts)"
                " WHERE node_id = %s AND name = %s",
                (body.enabled, body.acts, node_id, tool),
            )
        if cur.rowcount != 1:
            raise HTTPException(404, "no_such_tool")
        return {"ok": True}

    @api.put("/nodes/{node_id}/tools")
    async def api_switch_tools(node_id: int, body: ToolsSwitchBody):
        """Several tools of a node at once: allowed or not, reading or acting."""
        async with db.connection() as conn:
            cur = await conn.execute(
                "UPDATE node_tools SET enabled = coalesce(%s, enabled), acts = coalesce(%s, acts)"
                " WHERE node_id = %s AND name = ANY(%s)",
                (body.enabled, body.acts, node_id, body.tools),
            )
        return {"changed": cur.rowcount}

    @api.delete("/nodes/{node_id}")
    async def api_remove_machine(node_id: int):
        async with db.connection() as conn:
            row = await (
                await conn.execute("DELETE FROM nodes WHERE id = %s RETURNING name", (node_id,))
            ).fetchone()
        if row is None:
            raise HTTPException(404, "no_such_node")
        await hub.disconnect(row["name"])
        return {"ok": True}

    # ---- data sources ---------------------------------------------------------
    # ---- agents: a name over a project and the node tools it may use -----------

    async def _agent_edit(fn, *args):
        async with db.connection() as conn:
            async with conn.transaction():
                try:
                    return await fn(conn, *args)
                except agents.AgentError as exc:
                    raise HTTPException(exc.status, exc.code) from None

    async def _agent_detail(conn, agent: dict) -> dict:
        agent["tools"] = await agents.tools(conn, agent["id"], hub.online())
        agent["stages"] = await agents.stages(conn, agent["id"])
        agent["cases"] = await agents.recent_cases(conn, agent["id"])
        agent["schedules"] = await schedules.of_agent(conn, agent["id"])
        agent["hooks"] = await hooks.of_agent(conn, agent["id"])
        agent["links"] = await agents.links(conn, agent["id"])
        agent["versions"] = len(await builder.versions(conn, agent["id"]))
        return agent

    @api.get("/agent-templates")
    async def api_agent_templates():
        """Templates for the Agent builder, and which node tools each one lacks (Prophet_v2#279)."""
        async with db.connection() as conn:
            return await agent_templates.listing(conn)

    @api.get("/agents")
    async def api_agents():
        return await agents_state()

    @api.get("/agents/events")
    async def api_agents_events(request: Request):
        """For Agents: what /api/agents gives, each time it changes."""
        return _pushes(request, agents_state, lambda: NODES_POLL)

    async def agents_state() -> list[dict]:
        async with db.connection() as conn:
            return [await _agent_detail(conn, a) for a in await agents.all_agents(conn)]

    @api.post("/agents")
    async def api_add_agent(body: AgentBody):
        return {"id": await _agent_edit(agents.create, body.model_dump())}

    @api.get("/agents/{agent_id}")
    async def api_agent(agent_id: int):
        async def read(conn, agent_id):
            return await _agent_detail(conn, await agents.get(conn, agent_id))

        return await _agent_edit(read, agent_id)

    @api.put("/agents/{agent_id}")
    async def api_change_agent(agent_id: int, body: AgentPatch):
        change = {k: v for k, v in body.model_dump(exclude_unset=True).items() if v is not None}
        return await _agent_edit(agents.update, agent_id, change)

    @api.put("/agents/{agent_id}/tools")
    async def api_agent_tool(agent_id: int, body: AgentToolBody):
        await _agent_edit(agents.set_tool, agent_id, body.node_id, body.tool, body.mode)
        return {"ok": True}

    @api.put("/agents/{agent_id}/tools/many")
    async def api_agent_tools(agent_id: int, body: AgentToolsBody):
        """The agent's mode for several tools of a node at once (a group on the Agents page)."""
        changed = await _agent_edit(agents.set_tools, agent_id, body.node_id, body.tools, body.mode)
        return {"changed": changed}

    @api.delete("/agents/{agent_id}")
    async def api_remove_agent(agent_id: int):
        await _agent_edit(agents.delete, agent_id)
        return {"ok": True}

    @api.put("/agents/{agent_id}/stages")
    async def api_agent_stages(agent_id: int, body: StagesBody):
        given = [s.model_dump() for s in body.stages]
        return await _agent_edit(agents.set_stages, agent_id, given)

    async def _hook_edit(fn, *args):
        async with db.connection() as conn:
            async with conn.transaction():
                try:
                    return await fn(conn, *args)
                except (agents.AgentError, hooks.HookError) as exc:
                    raise HTTPException(exc.status, exc.code) from None

    @api.post("/agents/{agent_id}/hooks")
    async def api_add_hook(agent_id: int, body: Annotated[dict, Body()]):
        """A new webhook; its key comes back this once."""
        return await _hook_edit(hooks.create, agent_id, body)

    @api.put("/hooks/{hook_id}")
    async def api_change_hook(hook_id: int, body: Annotated[dict, Body()]):
        await _hook_edit(hooks.update, hook_id, body)
        return {"ok": True}

    @api.post("/hooks/{hook_id}/renew")
    async def api_renew_hook(hook_id: int):
        return {"key": await _hook_edit(hooks.renew, hook_id)}

    @api.delete("/hooks/{hook_id}")
    async def api_remove_hook(hook_id: int):
        await _hook_edit(hooks.delete, hook_id)
        return {"ok": True}

    @api.post("/agents/{agent_id}/links")
    async def api_add_link(agent_id: int, body: LinkBody):
        rounds = 5 if body.rounds is None else body.rounds
        return {"id": await _agent_edit(agents.add_link, agent_id, body.to_agent_id, rounds)}

    @api.put("/agent-links/{link_id}")
    async def api_change_link(link_id: int, body: LinkPatch):
        await _agent_edit(agents.change_link, link_id, body.rounds, body.enabled)
        return {"ok": True}

    @api.delete("/agent-links/{link_id}")
    async def api_remove_link(link_id: int):
        await _agent_edit(agents.remove_link, link_id)
        return {"ok": True}

    @api.post("/agents/{agent_id}/cases")
    async def api_start_case(agent_id: int, body: CaseBody):
        try:
            return {"id": await cases.start(agent_id, "owner", body.note)}
        except agents.AgentError as exc:
            raise HTTPException(exc.status, exc.code) from None
        except CaseError as exc:
            raise HTTPException(exc.status, exc.code) from None

    async def _schedule_edit(fn, *args):
        async with db.connection() as conn:
            async with conn.transaction():
                try:
                    return await fn(conn, *args)
                except (agents.AgentError, schedules.ScheduleError) as exc:
                    raise HTTPException(exc.status, exc.code) from None

    @api.post("/agents/{agent_id}/schedules")
    async def api_add_schedule(agent_id: int, body: Annotated[dict, Body()]):
        return {"id": await _schedule_edit(schedules.create, agent_id, body)}

    @api.put("/schedules/{schedule_id}")
    async def api_change_schedule(schedule_id: int, body: Annotated[dict, Body()]):
        await _schedule_edit(schedules.update, schedule_id, body)
        return {"ok": True}

    @api.delete("/schedules/{schedule_id}")
    async def api_remove_schedule(schedule_id: int):
        await _schedule_edit(schedules.delete, schedule_id)
        return {"ok": True}

    @api.post("/schedules/{schedule_id}/run")
    async def api_run_schedule(schedule_id: int):
        """Do what the schedule does, now; its next time stays."""
        async with db.connection() as conn:
            s = await (
                await conn.execute("SELECT * FROM agent_schedules WHERE id = %s", (schedule_id,))
            ).fetchone()
        if s is None:
            raise HTTPException(404, "no_such_schedule")
        return {"status": await scheduler.fire(s)}

    @api.get("/agent-proposals")
    async def api_agent_proposals():
        async with db.connection() as conn:
            return await builder.waiting(conn)

    @api.post("/agent-proposals/{proposal_id}/create")
    async def api_create_proposed_agent(proposal_id: int):
        async with db.connection() as conn:
            async with conn.transaction():
                try:
                    return {"id": await builder.create(conn, proposal_id, hub.online())}
                except (builder.BuilderError, agents.AgentError, schedules.ScheduleError) as exc:
                    raise HTTPException(exc.status, exc.code) from None

    @api.post("/agent-proposals/{proposal_id}/apply")
    async def api_apply_proposed_change(proposal_id: int):
        async with db.connection() as conn:
            async with conn.transaction():
                try:
                    return {"id": await builder.apply(conn, proposal_id, hub.online())}
                except (builder.BuilderError, agents.AgentError, schedules.ScheduleError) as exc:
                    raise HTTPException(exc.status, exc.code) from None

    @api.post("/agents/{agent_id}/undo")
    async def api_undo_agent_change(agent_id: int):
        """Put the agent back as it was before the last change the owner applied."""
        async with db.connection() as conn:
            async with conn.transaction():
                try:
                    return {"version": await builder.undo(conn, agent_id, hub.online())}
                except (builder.BuilderError, agents.AgentError, schedules.ScheduleError) as exc:
                    raise HTTPException(exc.status, exc.code) from None

    @api.post("/agent-proposals/{proposal_id}/reject")
    async def api_reject_proposed_agent(proposal_id: int):
        async with db.connection() as conn:
            try:
                await builder.reject(conn, proposal_id)
            except builder.BuilderError as exc:
                raise HTTPException(exc.status, exc.code) from None
        return {"ok": True}

    @api.get("/approvals")
    async def api_approvals():
        async with db.connection() as conn:
            return await approvals.waiting(conn)

    @api.post("/approvals/{approval_id}")
    async def api_decide(approval_id: int, body: DecisionBody):
        try:
            status = await approvals.decide(
                approval_id, body.decision, arguments=body.arguments, note=body.note
            )
            return {"status": status}
        except ApprovalError as exc:
            raise HTTPException(exc.status, exc.code) from None

    @api.get("/approvals/{approval_id}/attachments/{index}")
    async def api_approval_attachment(approval_id: int, index: int):
        """A file the waiting call would attach, passed through from its node so the
        owner sees it before approving (a PDF opens in the browser)."""
        try:
            name, data = await approvals.attachment(approval_id, index)
        except ApprovalError as exc:
            raise HTTPException(exc.status, exc.code) from None
        kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
        shown = ("application/pdf", "text/plain", "image/png", "image/jpeg", "image/gif")
        how = "inline" if kind in shown else "attachment"
        return Response(
            data,
            media_type=kind,
            headers={
                "Content-Disposition": f"{how}; filename*=UTF-8''{quote(name)}",
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @api.get("/cases/{case_id}")
    async def api_case(case_id: int):
        async with db.connection() as conn:
            case = await agents.case(conn, case_id)
        if case is None:
            raise HTTPException(404, "no_such_case")
        return case

    @api.post("/cases/{case_id}/cancel")
    async def api_cancel_case(case_id: int):
        if not await cases.cancel(case_id):
            raise HTTPException(409, "not_running")
        return {"ok": True}

    @api.post("/cases/{case_id}/check-now")
    async def api_case_check_now(case_id: int):
        if not await cases.check_now(case_id):
            raise HTTPException(409, "not_waiting")
        return {"ok": True}

    @api.post("/cases/{case_id}/wait-longer")
    async def api_case_wait_longer(case_id: int):
        if not await cases.wait_longer(case_id):
            raise HTTPException(409, "not_waiting")
        return {"ok": True}

    # ---- skills: method the agents follow, versioned ---------------------------

    async def _skill_edit(fn, *args):
        async with db.connection() as conn:
            async with conn.transaction():
                try:
                    return await fn(conn, *args)
                except skills.SkillError as exc:
                    raise HTTPException(exc.status, exc.code) from None
                except psycopg.errors.ForeignKeyViolation:
                    raise HTTPException(422, "no_such_project") from None

    @api.get("/skills")
    async def api_skills():
        async with db.connection() as conn:
            return await skills.all_skills(conn)

    @api.post("/skills")
    async def api_add_skill(body: SkillBody):
        return {"id": await _skill_edit(skills.create, body.model_dump())}

    @api.get("/skills/events")
    async def api_skills_events(request: Request):
        """For Skills: a skill is added, changed, deleted, opened or pinned to a project."""
        return _changes(
            request,
            "SELECT (SELECT string_agg(id || ':' || version || ':' || updated_at"
            "  || ':' || (seen_at IS NULL), ',' ORDER BY id) FROM skills) AS skills,"
            " (SELECT string_agg(project_id || ':' || skill_id, ',' ORDER BY project_id,"
            "  position) FROM project_skills) AS pins,"
            " (SELECT string_agg(id || ':' || name, ',' ORDER BY id) FROM projects) AS projects",
            lambda: SKILLS_POLL,
        )

    @api.post("/skills/import")
    async def api_import_skills(body: SkillFiles):
        """Add the skills in files the owner dropped on the Skills page."""
        return await _skill_edit(skills.import_files, [f.model_dump() for f in body.files])

    @api.post("/skills/seen")
    async def api_skills_seen():
        """Every new skill counts as seen."""
        async with db.connection() as conn:
            await unread.see_all_skills(conn)
        return {"ok": True}

    @api.get("/skills/standard")
    async def api_standard_skills():
        """The standard skills and which of them this install has, by name."""
        async with db.connection() as conn:
            have = {r["name"] for r in await skills.all_skills(conn)}
        return [
            {k: s.get(k) for k in ("name", "axis", "parent", "role", "task_kind", "summary")}
            | {"present": s["name"] in have}
            for s in skills.standard()
        ]

    @api.post("/skills/standard")
    async def api_add_standard_skills():
        """Add the missing standard skills; one with the same name is never changed."""
        return await _skill_edit(skills.add_standard)

    @api.put("/skills/{skill_id}")
    async def api_change_skill(skill_id: int, body: SkillPatch):
        return await _skill_edit(skills.update, skill_id, body.model_dump(exclude_unset=True))

    @api.get("/skills/{skill_id}/versions")
    async def api_skill_versions(skill_id: int):
        async with db.connection() as conn:
            return await skills.versions(conn, skill_id)

    @api.put("/skills/{skill_id}/version")
    async def api_use_skill_version(skill_id: int, body: SkillVersion):
        await _skill_edit(skills.use_version, skill_id, body.version)
        return {"ok": True}

    @api.delete("/skills/{skill_id}")
    async def api_remove_skill(skill_id: int):
        await _skill_edit(skills.delete, skill_id)
        return {"ok": True}

    # A password goes in and is never sent back: responses carry has_password.

    @api.get("/sources")
    async def api_sources():
        listed = await sources.all()
        online = hub.online()
        async with db.connection() as conn:
            lessons_of = await source_lessons.listed(conn)
            templates_of: dict[int, list] = {}
            for t in await query_templates.listed(conn):
                templates_of.setdefault(t["source_id"], []).append(t)
        for s in listed:
            s["online"] = s["node"] in online
            s["tool"] = source_tool_name(s["name"])
            s["lessons"] = lessons_of.get(s["id"], [])
            s["templates"] = templates_of.get(s["id"], [])
            s["template_tool"] = query_templates.tool_name(s["name"])
        return listed

    # Query templates (query_templates.py): checked SQL with typed values. The
    # owner writes, tries and marks them; models only call them by name.

    @api.post("/sources/{source_id}/templates")
    async def api_add_query_template(source_id: int, body: QueryTemplateBody):
        try:
            async with db.connection() as conn:
                return {"id": await query_templates.create(conn, source_id, body.model_dump())}
        except query_templates.TemplateError as exc:
            raise HTTPException(422, str(exc)) from None
        except psycopg.errors.ForeignKeyViolation as exc:
            raise HTTPException(404, "no_such_source") from exc

    @api.put("/query-templates/{template_id}")
    async def api_change_query_template(template_id: int, body: QueryTemplateBody):
        try:
            async with db.connection() as conn:
                found = await query_templates.update(conn, template_id, body.model_dump())
        except query_templates.TemplateError as exc:
            raise HTTPException(422, str(exc)) from None
        if not found:
            raise HTTPException(404, "no_such_template")
        return {"ok": True}

    @api.put("/query-templates/{template_id}/checked")
    async def api_mark_query_template(template_id: int, body: TemplateMark):
        async with db.connection() as conn:
            if not await query_templates.mark(conn, template_id, body.checked):
                raise HTTPException(404, "no_such_template")
        return {"ok": True}

    @api.delete("/query-templates/{template_id}")
    async def api_remove_query_template(template_id: int):
        async with db.connection() as conn:
            if not await query_templates.delete(conn, template_id):
                raise HTTPException(404, "no_such_template")
        return {"ok": True}

    @api.post("/query-templates/{template_id}/try")
    async def api_try_query_template(template_id: int, body: TemplateTry):
        """The owner runs a template with values to compare its numbers with known ones."""
        async with db.connection() as conn:
            template = await query_templates.get(conn, template_id=template_id)
        if template is None:
            raise HTTPException(404, "no_such_template")
        try:
            sql = query_templates.render(template["kind"], template, body.values)
            out = await sources.run(template["source"], sql)
        except ToolError as exc:
            return {"ok": False, "error": str(exc)}
        if not isinstance(out, dict) or out.get("kind") != "sql_result":
            return {"ok": False, "error": "the node gave no query result"}
        rows = out.get("rows") or []
        return {
            "ok": True,
            "sql": sql,
            "columns": out.get("columns") or [],
            "rows": rows[:TEMPLATE_TRY_ROWS],
            "row_count": out.get("row_count", len(rows)),
        }

    @api.put("/source-lessons/{lesson_id}")
    async def api_edit_source_lesson(lesson_id: int, body: SourceLessonBody):
        """The owner's words for a lesson from SQL errors: shown as written."""
        try:
            async with db.connection() as conn:
                await source_lessons.edit(conn, lesson_id, body.rule)
        except source_lessons.LessonEditError as exc:
            raise HTTPException(exc.status, exc.code) from None
        return {"ok": True}

    @api.delete("/source-lessons/{lesson_id}")
    async def api_remove_source_lesson(lesson_id: int):
        """Never shown again, and its mistake is not learned again."""
        try:
            async with db.connection() as conn:
                await source_lessons.remove(conn, lesson_id)
        except source_lessons.LessonEditError as exc:
            raise HTTPException(exc.status, exc.code) from None
        return {"ok": True}

    @api.post("/sources")
    async def api_add_source(body: SourceBody):
        if not _url_fits(body.kind, body.url):
            raise HTTPException(422, "address_does_not_fit_kind")
        if body.kind != "files" and not body.username.strip():
            raise HTTPException(422, "username_needed")
        try:
            source_id = await sources.create(body.model_dump())
        except psycopg.errors.UniqueViolation as exc:
            raise HTTPException(409, "source_exists") from exc
        except psycopg.errors.ForeignKeyViolation as exc:
            raise HTTPException(422, "no_such_node") from exc
        return {"id": source_id}

    @api.put("/sources/{source_id}")
    async def api_change_source(source_id: int, body: SourcePatch):
        if body.url is not None:
            kinds = {s["id"]: s["kind"] for s in await sources.all()}
            if source_id in kinds and not _url_fits(kinds[source_id], body.url):
                raise HTTPException(422, "address_does_not_fit_kind")
        try:
            found = await sources.update(source_id, body.model_dump(exclude_unset=True))
        except psycopg.errors.ForeignKeyViolation as exc:
            raise HTTPException(422, "no_such_node") from exc
        if not found:
            raise HTTPException(404, "no_such_source")
        return {"ok": True}

    @api.delete("/sources/{source_id}")
    async def api_remove_source(source_id: int):
        if not await sources.delete(source_id):
            raise HTTPException(404, "no_such_source")
        return {"ok": True}

    @api.post("/sources/{source_id}/test")
    async def api_test_source(source_id: int):
        result = await sources.test(source_id)
        if result is None:
            raise HTTPException(404, "no_such_source")
        return result

    app.include_router(api)
    return app
