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

BUILTIN = [
    Tool(
        "current_time",
        "Current date and time in the owner's time zone (and UTC).",
        _NO_ARGS,
        _current_time,
    ),
    Tool(
        "list_llm_nodes",
        "Ollama nodes: whether each is up, how many requests it is serving, which models it has.",
        _NO_ARGS,
        _list_llm_nodes,
    ),
]
