"""Fixed tools a model may call.

A tool is a reviewed Python function with a JSON schema. The model only
chooses a tool and its arguments; the arguments are checked against the
schema before the function runs. Tool output goes back to the model as
data.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from prophet import clock

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool}


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict, Any], Awaitable[Any]]
    node: str | None = None  # the machine that runs it, for node tools
    remote: str | None = None  # the tool's own name on that machine
    source: str | None = None  # the data source it queries (prophet/sources.py)
    server: str | None = None  # the node's MCP server it comes from, for node tools
    concurrent: bool = False  # several calls in one answer run at the same time
    # Set for a node tool the agent may call only with the owner's approval
    # (`prophet/approvals.py`): {"node_id", "node", "name"} of the node tool.
    ask: dict | None = None
    # Set for a query template tool (`prophet/query_templates.py`): turns the
    # arguments into the SQL the run's guards check and the source runs.
    render: Callable[[dict], Awaitable[str]] | None = None

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def validate(parameters: dict, args: Any) -> dict:
    """Check arguments against a flat object schema. No coercion."""
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    props = parameters.get("properties", {})
    unknown = set(args) - set(props)
    if unknown:
        raise ToolError(f"unknown arguments: {sorted(unknown)}")
    missing = set(parameters.get("required", [])) - set(args)
    if missing:
        raise ToolError(f"missing arguments: {sorted(missing)}")
    for key, value in args.items():
        kind = props[key].get("type")
        if kind in _TYPES:
            # bool is an int in Python; never accept it for a number.
            if isinstance(value, bool) and kind != "boolean":
                raise ToolError(f"{key} must be {kind}")
            if not isinstance(value, _TYPES[kind]):
                raise ToolError(f"{key} must be {kind}")
        elif kind == "array" and not isinstance(value, list):
            raise ToolError(f"{key} must be array")
        elif kind == "object" and not isinstance(value, dict):
            raise ToolError(f"{key} must be an object {{...}}, not a string or a list")
        # Deeper checks for node tools are the node's job: its MCP server
        # validates its own schema.
        if "enum" in props[key] and value not in props[key]["enum"]:
            raise ToolError(f"{key} must be one of {props[key]['enum']}")
    return args


async def _current_time(args: dict, ctx: Any) -> dict:
    now = datetime.now(UTC)
    tz = clock.core_zone()
    if getattr(ctx, "db", None) is not None:
        async with ctx.db.connection() as conn:
            tz = await clock.zone(conn)
    local = now.astimezone(tz)
    return {
        "local": local.isoformat(timespec="seconds"),
        "weekday": local.strftime("%A"),
        "time_zone": clock.label(tz, local),
        "utc": now.isoformat(timespec="seconds"),
    }


async def _list_llm_nodes(args: dict, ctx: Any) -> list[dict]:
    return [
        {k: n[k] for k in ("name", "healthy", "busy", "models", "num_ctx")}
        for n in await ctx.llm.status()
    ]


_NO_ARGS = {"type": "object", "properties": {}, "required": []}

PLAN = "plan"
PLAN_ITEMS = 12
PLAN_CHARS = 200
PLAN_STATUSES = ("todo", "doing", "done")


async def _plan(args: dict, ctx: Any) -> dict:
    """The run's list of things to do, whole each time; the run keeps it
    (`agent.py`) and shows it to the model on every call, also in a new generation."""
    items = args["items"]
    if not 1 <= len(items) <= PLAN_ITEMS:
        raise ToolError(f"items: 1 to {PLAN_ITEMS} things to do")
    plan = []
    for item in items:
        if not isinstance(item, dict) or set(item) - {"text", "status"}:
            raise ToolError('each item: {"text": "...", "status": "todo" | "doing" | "done"}')
        text, status = item.get("text"), item.get("status", "todo")
        if not isinstance(text, str) or not text.strip():
            raise ToolError("text: what to do, in a few words")
        if status not in PLAN_STATUSES:
            raise ToolError(f"status: one of {', '.join(PLAN_STATUSES)}")
        plan.append({"text": " ".join(text.split())[:PLAN_CHARS], "status": status})
    done = sum(1 for p in plan if p["status"] == "done")
    return {"plan": plan, "note": f"{done} of {len(plan)} done; the plan is kept for this work"}


def plan_text(plan: list[dict]) -> str:
    """The plan as the model sees it at the end of its instructions."""
    lines = [f"{i}. [{p['status']}] {p['text']}" for i, p in enumerate(plan, 1)]
    return (
        "\n\nYour plan for this work (call plan with the whole list to change it or mark "
        "progress; a later plan result in the conversation is newer than this list):\n"
        + "\n".join(lines)
    )


BUILTIN = [
    Tool(
        "current_time",
        "Current date and time in the owner's time zone (and UTC).",
        _NO_ARGS,
        _current_time,
    ),
    Tool(
        PLAN,
        "Your plan for work of several steps (a script to write, run and fix; many files): "
        "3 to 8 things to do, each todo, doing or done. Give the whole list each time; "
        "update it as you go. It is shown to you on every call and kept when your context "
        "is renewed. Not needed for a short answer.",
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": 'the whole plan: [{"text": "...", "status": "todo"}, ...]',
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "status": {"type": "string", "enum": list(PLAN_STATUSES)},
                        },
                        "required": ["text", "status"],
                    },
                }
            },
            "required": ["items"],
        },
        _plan,
    ),
    Tool(
        "list_llm_nodes",
        "Ollama nodes: whether each is up, how many requests it is serving, which models it has.",
        _NO_ARGS,
        _list_llm_nodes,
    ),
]
