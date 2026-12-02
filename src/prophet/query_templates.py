"""Query templates: checked SQL with typed parameters, saved with a source.

A person writes a template once: one SELECT with `{name}` placeholders and
the list of its parameters, each with a type. Models never write or change
a template's SQL. They call `template_<source>` with the template's name and
values; the code checks every value against its parameter and puts it into
the SQL as a literal; then the query runs the way a `query_<source>` query
runs (the run's SQL guards, the source's node, evidence). Code that needs a
measure (goals, checks) renders a template the same way.

The owner marks a template checked once its numbers match known ones; a
change to its SQL or parameters takes the mark off. Both kinds are offered
to the models; the description says which are checked.
"""

import re
from datetime import date
from typing import Any

from psycopg.types.json import Jsonb

from prophet.tools import ToolError

NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
PLACEHOLDER = re.compile(r"\{([a-z][a-z0-9_]*)\}")
TYPES = ("date", "integer", "number", "text", "text_list", "integer_list")
MAX_SQL = 20_000
MAX_PARAMS = 20
MAX_TEXT = 200
MAX_LIST = 500
SHOWN = 20  # templates described in one source's tool
# A text value is put between quotes: these could end the quotes or start a comment.
_UNSAFE = re.compile(r"['\"\\;\x00-\x1f\x7f]|--|/\*|\*/")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "template": {"type": "string", "description": "The template's name."},
        "values": {
            "type": "object",
            "description": "The template's parameters by name. Leave out one that has a"
            " default to use it.",
        },
    },
    "required": ["template"],
}


class TemplateError(Exception):
    """A template that cannot be saved as given; the message says why."""


def tool_name(source: str) -> str:
    return f"template_{source}"


# ---- checking a template -------------------------------------------------


def check(sql: str, params: list) -> list[dict]:
    """The template's parameters, cleaned; raises TemplateError when the SQL and
    the parameters do not fit each other."""
    if not isinstance(sql, str) or not sql.strip():
        raise TemplateError("the SQL is empty")
    if len(sql) > MAX_SQL:
        raise TemplateError(f"the SQL is longer than {MAX_SQL} characters")
    if not re.match(r"^\s*(--[^\n]*\n\s*)*(SELECT|WITH)\b", sql, re.I):
        raise TemplateError("a template is one SELECT (it may start with WITH)")
    if not isinstance(params, list) or len(params) > MAX_PARAMS:
        raise TemplateError(f"parameters must be a list of at most {MAX_PARAMS}")
    clean, names = [], set()
    for p in params:
        if not isinstance(p, dict):
            raise TemplateError("each parameter is an object with a name and a type")
        name, kind = p.get("name"), p.get("type")
        if not isinstance(name, str) or not NAME.match(name):
            raise TemplateError(f"parameter name {name!r}: lowercase letters, digits and _")
        if name in names:
            raise TemplateError(f"parameter {name} is listed twice")
        if kind not in TYPES:
            raise TemplateError(f"parameter {name}: type must be one of {', '.join(TYPES)}")
        names.add(name)
        item = {"name": name, "type": kind, "description": str(p.get("description") or "")[:300]}
        if p.get("choices") is not None:
            choices = p["choices"]
            if not isinstance(choices, list) or not choices or len(choices) > MAX_LIST:
                raise TemplateError(f"parameter {name}: choices must be a non-empty list")
            scalar = kind.removesuffix("_list")
            try:
                item["choices"] = [_value(scalar, c, name) for c in choices]
            except ToolError as exc:
                raise TemplateError(str(exc)) from None
        if "default" in p and p["default"] is not None:
            try:
                item["default"] = _check_value(item, p["default"])
            except ToolError as exc:
                raise TemplateError(f"default: {exc}") from None
        clean.append(item)
    used = set(PLACEHOLDER.findall(sql))
    if used - names:
        raise TemplateError(f"the SQL uses parameters that are not listed: {sorted(used - names)}")
    if names - used:
        raise TemplateError(f"listed parameters the SQL never uses: {sorted(names - used)}")
    return clean


# ---- values --------------------------------------------------------------


def _value(kind: str, v: Any, name: str):
    """One scalar value of a type, checked; no coercion except a date's text."""
    if kind == "date":
        if not isinstance(v, str) or not _DATE.match(v):
            raise ToolError(f"{name} must be a date YYYY-MM-DD")
        try:
            return date.fromisoformat(v).isoformat()
        except ValueError:
            raise ToolError(f"{name}: {v} is not a date") from None
    if kind == "integer":
        if isinstance(v, bool) or not isinstance(v, int):
            raise ToolError(f"{name} must be a whole number")
        return v
    if kind == "number":
        if (
            isinstance(v, bool)
            or not isinstance(v, int | float)
            or v != v
            or v
            in (
                float("inf"),
                float("-inf"),
            )
        ):
            raise ToolError(f"{name} must be a number")
        return v
    if kind == "text":
        if not isinstance(v, str):
            raise ToolError(f"{name} must be text")
        if len(v) > MAX_TEXT or _UNSAFE.search(v):
            raise ToolError(
                f"{name}: text up to {MAX_TEXT} characters without quotes, backslashes,"
                " semicolons, comments or line breaks"
            )
        return v
    raise ToolError(f"{name}: unknown type {kind}")


def _check_value(param: dict, v: Any):
    kind, name = param["type"], param["name"]
    if kind.endswith("_list"):
        if not isinstance(v, list):
            raise ToolError(f"{name} must be a list")
        if len(v) > MAX_LIST:
            raise ToolError(f"{name}: at most {MAX_LIST} items")
        out = [_value(kind.removesuffix("_list"), x, name) for x in v]
        bad = [x for x in out if "choices" in param and x not in param["choices"]]
        if bad:
            raise ToolError(f"{name}: {bad[:5]} not among {param['choices'][:20]}")
        return out
    out = _value(kind, v, name)
    if "choices" in param and out not in param["choices"]:
        raise ToolError(f"{name} must be one of {param['choices'][:20]}")
    return out


def values(params: list[dict], given: Any) -> dict:
    """Every parameter's value: the given one checked, else its default."""
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise ToolError("values must be an object {name: value}")
    names = {p["name"] for p in params}
    unknown = set(given) - names
    if unknown:
        raise ToolError(f"unknown values: {sorted(unknown)}; the template takes {sorted(names)}")
    out = {}
    for p in params:
        if p["name"] in given:
            out[p["name"]] = _check_value(p, given[p["name"]])
        elif "default" in p:
            out[p["name"]] = p["default"]
        else:
            raise ToolError(f"missing value: {p['name']} ({p['type']})")
    return out


# ---- literals ------------------------------------------------------------

_ARRAY = {  # a source kind's empty list of each type, and how a list is written
    "clickhouse": ("CAST([], 'Array({t})')", "[{items}]", {"text": "String", "integer": "Int64"}),
    "files": ("CAST([] AS {t}[])", "[{items}]", {"text": "VARCHAR", "integer": "BIGINT"}),
    "postgres": ("ARRAY[]::{t}[]", "ARRAY[{items}]::{t}[]", {"text": "text", "integer": "bigint"}),
    "mssql": ("(NULL)", "({items})", {"text": "", "integer": ""}),
}


def _scalar(kind: str, v) -> str:
    if kind in ("date", "text"):
        return f"'{v}'"  # checked: no quote or backslash inside
    return repr(v) if isinstance(v, float) else str(v)


def literal(source_kind: str, param_type: str, v) -> str:
    """The SQL literal for a checked value on a source of this kind."""
    if not param_type.endswith("_list"):
        return _scalar(param_type, v)
    scalar = param_type.removesuffix("_list")
    empty, full, types = _ARRAY.get(source_kind, _ARRAY["clickhouse"])
    if not v:
        return empty.format(t=types[scalar])
    items = ", ".join(_scalar(scalar, x) for x in v)
    return full.format(items=items, t=types[scalar])


def render(source_kind: str, template: dict, given: Any) -> str:
    """The template's SQL with the checked values in place."""
    params = template["params"]
    vals = values(params, given)
    types = {p["name"]: p["type"] for p in params}
    return PLACEHOLDER.sub(
        lambda m: (
            literal(source_kind, types[m.group(1)], vals[m.group(1)])
            if m.group(1) in vals
            else m.group(0)
        ),
        template["sql"],
    )


# ---- what the models see -------------------------------------------------


def signature(t: dict) -> str:
    parts = []
    for p in t["params"]:
        bit = f"{p['name']}: {p['type']}"
        if "choices" in p:
            bit += f" one of {p['choices'][:12]}"
        if "default" in p:
            bit += f" = {p['default']!r}"
        if p.get("description"):
            bit += f" ({p['description']})"
        parts.append(bit)
    return "; ".join(parts) or "no values"


def describe(source: str, templates: list[dict]) -> str:
    lines = [
        f"[source {source}] Run a saved query template on {source} by name: give"
        f" `template` and its `values`; the code checks the values and writes the SQL,"
        f" which you never see or change. The result is kept as a query, like a"
        f" query_{source} result. Prefer a template that measures what you need over"
        f" writing that SQL yourself. Templates:"
    ]
    for t in templates[:SHOWN]:
        mark = "checked" if t.get("checked_at") else "not checked yet"
        about = f" {t['description']}" if t["description"] else ""
        lines.append(f"- {t['name']} ({mark}):{about} Values: {signature(t)}.")
    return "\n".join(lines)


# ---- storage -------------------------------------------------------------

_SELECT = (
    "SELECT t.id, t.source_id, s.name AS source, s.kind, t.name, t.description, t.sql,"
    " t.params, t.checked_at, t.created_at, t.updated_at"
    " FROM query_templates t JOIN sources s ON s.id = t.source_id"
)


async def listed(conn, source_id: int | None = None) -> list[dict]:
    return await (
        await conn.execute(
            _SELECT + " WHERE %s::bigint IS NULL OR t.source_id = %s ORDER BY s.name, t.name",
            (source_id, source_id),
        )
    ).fetchall()


async def get(
    conn, *, template_id: int | None = None, source: str | None = None, name: str | None = None
) -> dict | None:
    return await (
        await conn.execute(
            _SELECT + " WHERE t.id = %s OR (s.name = %s AND t.name = %s)",
            (template_id, source, name),
        )
    ).fetchone()


def _fields(body: dict) -> tuple[str, str, str, list[dict]]:
    name = body.get("name")
    if not isinstance(name, str) or not NAME.match(name):
        raise TemplateError("the name: lowercase letters, digits and _, starting with a letter")
    sql = body.get("sql") or ""
    params = check(sql, body.get("params") or [])
    return name, str(body.get("description") or "")[:1000], sql, params


async def create(conn, source_id: int, body: dict) -> int:
    name, description, sql, params = _fields(body)
    row = await (
        await conn.execute(
            "INSERT INTO query_templates (source_id, name, description, sql, params)"
            " VALUES (%s, %s, %s, %s, %s) ON CONFLICT (source_id, name) DO NOTHING RETURNING id",
            (source_id, name, description, sql, Jsonb(params)),
        )
    ).fetchone()
    if row is None:
        raise TemplateError(f"the source already has a template {name}")
    return row["id"]


async def update(conn, template_id: int, body: dict) -> bool:
    """Replace a template; a change to its SQL or parameters takes the checked mark off."""
    name, description, sql, params = _fields(body)
    old = await get(conn, template_id=template_id)
    if old is None:
        return False
    same = old["sql"] == sql and old["params"] == params
    clash = await (
        await conn.execute(
            "SELECT 1 FROM query_templates WHERE source_id = %s AND name = %s AND id <> %s",
            (old["source_id"], name, template_id),
        )
    ).fetchone()
    if clash:
        raise TemplateError(f"the source already has a template {name}")
    await conn.execute(
        "UPDATE query_templates SET name = %s, description = %s, sql = %s, params = %s,"
        " checked_at = CASE WHEN %s THEN checked_at END, updated_at = now() WHERE id = %s",
        (name, description, sql, Jsonb(params), same, template_id),
    )
    return True


async def mark(conn, template_id: int, checked: bool) -> bool:
    cur = await conn.execute(
        "UPDATE query_templates SET checked_at = CASE WHEN %s THEN now() END WHERE id = %s",
        (checked, template_id),
    )
    return cur.rowcount == 1


async def delete(conn, template_id: int) -> bool:
    cur = await conn.execute("DELETE FROM query_templates WHERE id = %s", (template_id,))
    return cur.rowcount == 1
