"""Rows a task takes out of many files by one form, and counts made by code over them.

A General task over many similar files (chats, letters, contracts) may read
each file on its own and fill one form for it: a few named, typed fields.
Code checks every row against the form and the file, keeps the rows in
`extract_rows`, and counts over them with `count_rows`: the model chooses
what to count, code builds the query and saves the result as a query #N,
like SQL on a source. `show_rows` gives rows with their quotes, as examples.

A form:

    {"row": "one chat with a client",
     "many": false,
     "fields": [{"name": "stage", "type": "choice", "options": ["contact", "price", "paid"],
                 "ordered": true, "about": "the furthest stage the chat reached",
                 "quote": true},
                {"name": "amount", "type": "number", "about": "the price agreed"}]}

`many` is true when one file holds several rows (each order in a chat);
`quote` asks for the words of the file that back the field's value.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from decimal import Decimal

from psycopg import sql

from prophet.db import json_text
from prophet.tools import Tool, ToolError

TYPES = ("text", "number", "date", "yesno", "choice")
FIELDS_MAX = 12
OPTIONS_MAX = 20
NAME = re.compile(r"^[a-z][a-z0-9_]{0,30}$")
RESERVED = {"quotes", "rows", "file", "unit", "item"}
TEXT_CHARS = 300
QUOTE_CHARS = 300
# A text answer that says there is nothing: needs no quote, kept empty. Task #89
# read every part twice: "rejection_reason": "none" had no words to quote.
NOTHING = {
    "none",
    "no",
    "null",
    "n/a",
    "na",
    "-",
    "—",
    "nothing",
    "unknown",
    "not given",
    "not stated",
    "нет",
    "не указано",
    "неизвестно",
}
ROWS_PER_FILE = 50
GROUPS_MAX = 2
TOP_MAX = 200
SHOW_MAX = 20
PERIODS = ("day", "week", "month", "year")
MEASURES = ("count", "files", "sum", "avg", "min", "max")


class FormError(ValueError):
    """A form or a row that does not hold; the reason goes back to the model."""


# ---- the form -------------------------------------------------------------------


def check_form(raw: object) -> dict:
    """The form as code keeps it, or FormError naming what is wrong."""
    if not isinstance(raw, dict):
        raise FormError("the form is a JSON object with fields")
    fields = raw.get("fields")
    if not isinstance(fields, list) or not 1 <= len(fields) <= FIELDS_MAX:
        raise FormError(f"the form has 1 to {FIELDS_MAX} fields")
    out, seen = [], set()
    for n, f in enumerate(fields, start=1):
        if not isinstance(f, dict):
            raise FormError(f"field {n} is not an object")
        name = str(f.get("name") or "").strip().lower()
        if not NAME.match(name) or name in RESERVED:
            raise FormError(
                f"field {n}: the name {name!r} is lowercase latin letters, digits and _, "
                f"starts with a letter, at most 31 characters, not one of {sorted(RESERVED)}"
            )
        if name in seen:
            raise FormError(f"two fields are named {name}")
        seen.add(name)
        kind = str(f.get("type") or "").strip().lower()
        if kind not in TYPES:
            raise FormError(f"field {name}: the type is one of {', '.join(TYPES)}")
        field = {"name": name, "type": kind, "about": str(f.get("about") or "").strip()[:300]}
        if kind == "choice":
            options = f.get("options")
            if not isinstance(options, list):
                raise FormError(f"field {name}: a choice lists its options")
            options = list(dict.fromkeys(str(o).strip()[:60] for o in options if str(o).strip()))
            if not 2 <= len(options) <= OPTIONS_MAX:
                raise FormError(f"field {name}: a choice has 2 to {OPTIONS_MAX} options")
            field["options"] = options
            field["ordered"] = f.get("ordered") is True
        if f.get("quote") is True:
            field["quote"] = True
        out.append(field)
    return {
        "row": str(raw.get("row") or "one file").strip()[:200],
        "many": raw.get("many") is True,
        "fields": out,
    }


def form_hash(form: dict) -> str:
    return hashlib.sha256(
        json.dumps(form, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]


def describe(form: dict) -> str:
    """The form in words, for the model that fills it and for the owner."""
    lines = []
    for f in form["fields"]:
        kind = f["type"]
        if kind == "choice":
            joined = " < ".join(f["options"]) if f.get("ordered") else " / ".join(f["options"])
            kind = f"one of: {joined}"
        elif kind == "date":
            kind = "date YYYY-MM-DD"
        elif kind == "yesno":
            kind = "true or false"
        about = f" — {f['about']}" if f["about"] else ""
        quote = " (quote the words that show it)" if f.get("quote") else ""
        lines.append(f"- {f['name']}: {kind}{about}{quote}")
    return "\n".join(lines)


# ---- one row ----------------------------------------------------------------------


def _number(value: object) -> float | int:
    if isinstance(value, bool):
        raise ValueError
    if isinstance(value, int | float):
        return value
    if isinstance(value, str):
        text = value.strip().replace(" ", "").replace(" ", "")
        if text.count(",") == 1 and "." not in text:
            text = text.replace(",", ".")
        number = float(text)
        return int(number) if number.is_integer() and "." not in text else number
    raise ValueError


def _value(field: dict, value: object) -> object:
    """The value as stored, or ValueError when it does not fit the field."""
    kind = field["type"]
    if kind == "number":
        return _number(value)
    if kind == "date":
        if not isinstance(value, str):
            raise ValueError
        return date.fromisoformat(value.strip()[:10]).isoformat()
    if kind == "yesno":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("yes", "no", "true", "false"):
            return value.strip().lower() in ("yes", "true")
        raise ValueError
    if kind == "choice":
        wanted = str(value).strip().casefold()
        for option in field["options"]:
            if option.casefold() == wanted:
                return option
        raise ValueError
    if not isinstance(value, str | int | float) or isinstance(value, bool):
        raise ValueError
    return str(value).strip()[:TEXT_CHARS]


def _expected(field: dict) -> str:
    return {
        "number": "a number",
        "date": "a date YYYY-MM-DD",
        "yesno": "true or false",
        "choice": "one of " + ", ".join(field.get("options", [])),
        "text": "text",
    }[field["type"]]


def check_row(form: dict, raw: object, holds) -> tuple[dict, dict, list[str]]:
    """One row as stored: its fields, its quotes, and what code struck.

    `holds(quote)` tells whether a quote is in the file word for word. A
    value that does not fit its field, or whose quote is not in the file, is
    struck (kept empty) and named in the problems.
    """
    if not isinstance(raw, dict):
        raise FormError("a row is a JSON object of the form's fields")
    fields = {f["name"]: f for f in form["fields"]}
    given_quotes = raw.get("quotes") if isinstance(raw.get("quotes"), dict) else {}
    unknown = sorted(set(raw) - set(fields) - {"quotes"})
    problems = [f"no such field: {', '.join(unknown)}"] if unknown else []
    data, quotes = {}, {}
    for name, field in fields.items():
        value = raw.get(name)
        if (
            value is None
            or value == ""
            or (
                isinstance(value, str)
                and value.strip().strip(".").casefold() in NOTHING
                and field["type"] in ("text", "number", "date")  # a yes/no or a choice may say "no"
            )
        ):
            data[name] = None
            continue
        try:
            data[name] = _value(field, value)
        except (ValueError, TypeError):
            data[name] = None
            problems.append(
                f"{name}: {json.dumps(value, ensure_ascii=False)[:80]} is not {_expected(field)}"
            )
            continue
        if field.get("quote"):
            quote = given_quotes.get(name)
            if not isinstance(quote, str) or not quote.strip():
                data[name] = None
                problems.append(f"{name}: no quote from the file backs it")
            elif not holds(quote.strip()):
                data[name] = None
                problems.append(
                    f'{name}: the quote "{quote.strip()[:80]}" is not in the file word for word'
                )
            else:
                quotes[name] = quote.strip()[:QUOTE_CHARS]
    return data, quotes, problems


def answer_rows(form: dict, answer: object) -> list:
    """The rows in a model's answer: one object, or {"rows": [...]} for a form with many."""
    if isinstance(answer, dict) and isinstance(answer.get("rows"), list):
        rows = answer["rows"]
    elif isinstance(answer, list):
        rows = answer
    elif isinstance(answer, dict):
        rows = [answer]
    else:
        raise FormError("the answer is not JSON")
    if not form["many"] and len(rows) != 1:
        raise FormError("one file is one row: answer with one JSON object")
    if len(rows) > ROWS_PER_FILE:
        raise FormError(f"at most {ROWS_PER_FILE} rows from one file")
    return rows


# ---- storing --------------------------------------------------------------------------


async def save(
    conn,
    task_id: int,
    fhash: str,
    unit: str,
    name: str,
    text_hash: str,
    rows: list[tuple[dict | None, dict, str | None, bool]],
) -> None:
    """The rows of one file, replacing what it had: [(data, quotes, problem, ok)].

    No rows: the file was read and has nothing for the form (item 0)."""
    await conn.execute(
        "DELETE FROM extract_rows WHERE task_id = %s AND form_hash = %s AND unit = %s",
        (task_id, fhash, unit),
    )
    entries = rows or [(None, {}, None, True)]
    for n, (data, quotes, problem, ok) in enumerate(entries, start=0 if not rows else 1):
        await conn.execute(
            "INSERT INTO extract_rows (task_id, form_hash, unit, name, text_hash, item, data,"
            " quotes, problem, ok) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                task_id,
                fhash,
                unit,
                name,
                text_hash,
                n,
                json_text(data, ensure_ascii=False) if data is not None else None,
                json_text(quotes, ensure_ascii=False),
                problem,
                ok,
            ),
        )


async def done_units(conn, task_id: int, fhash: str) -> set[str]:
    rows = await (
        await conn.execute(
            "SELECT DISTINCT unit FROM extract_rows WHERE task_id = %s AND form_hash = %s",
            (task_id, fhash),
        )
    ).fetchall()
    return {r["unit"] for r in rows}


async def summary(conn, task_id: int, fhash: str) -> dict:
    """Files read, rows kept, rows that could not be read, values struck."""
    row = await (
        await conn.execute(
            "SELECT count(DISTINCT unit) AS files,"
            " count(*) FILTER (WHERE ok AND data IS NOT NULL) AS rows,"
            " count(*) FILTER (WHERE item = 0) AS empty,"
            " count(*) FILTER (WHERE NOT ok) AS failed,"
            " count(*) FILTER (WHERE ok AND problem IS NOT NULL) AS struck,"
            " count(DISTINCT unit) FILTER (WHERE taken_from IS NOT NULL) AS taken"
            " FROM extract_rows WHERE task_id = %s AND form_hash = %s",
            (task_id, fhash),
        )
    ).fetchone()
    return dict(row)


async def failures(conn, task_id: int, fhash: str, limit: int = 20) -> list[dict]:
    rows = await (
        await conn.execute(
            "SELECT name, problem, ok FROM extract_rows WHERE task_id = %s AND form_hash = %s"
            " AND problem IS NOT NULL ORDER BY NOT ok DESC, id LIMIT %s",
            (task_id, fhash, limit),
        )
    ).fetchall()
    return [dict(r) for r in rows]


# ---- counting ---------------------------------------------------------------------------


def _field(form: dict, name: str, what: str) -> dict:
    for f in form["fields"]:
        if f["name"] == name:
            return f
    raise ToolError(
        f"{what}: no field {name!r}; the fields are " + ", ".join(f["name"] for f in form["fields"])
    )


def _expr(field: dict, period: str | None = None) -> sql.Composable:
    raw = sql.SQL("(data->>{})").format(sql.Literal(field["name"]))
    kind = field["type"]
    if kind == "number":
        return sql.SQL("{}::numeric").format(raw)
    if kind == "date":
        if period:
            return sql.SQL("date_trunc({}, {}::date)::date").format(sql.Literal(period), raw)
        return sql.SQL("{}::date").format(raw)
    if kind == "yesno":
        return sql.SQL("{}::boolean").format(raw)
    return raw


def _where(form: dict, where: object) -> list[sql.Composable]:
    if where is None:
        return []
    if not isinstance(where, dict):
        raise ToolError(
            'where is an object: {"field": value}, {"field": [values]} or '
            '{"field": {"from": x, "to": y}}'
        )
    out = []
    for name, cond in where.items():
        field = _field(form, name, "where")
        expr = _expr(field)
        try:
            if cond is None:
                out.append(sql.SQL("{} IS NULL").format(expr))
            elif isinstance(cond, list):
                if not cond:
                    raise ToolError(f"where {name}: the list of values is empty")
                values = [_value(field, v) for v in cond]
                out.append(
                    sql.SQL("{} IN ({})").format(
                        expr, sql.SQL(", ").join(sql.Literal(v) for v in values)
                    )
                )
            elif isinstance(cond, dict):
                if field["type"] not in ("number", "date") or not set(cond) <= {"from", "to"}:
                    raise ToolError(
                        f'where {name}: {{"from": x, "to": y}} is for numbers and dates'
                    )
                if "from" in cond:
                    out.append(
                        sql.SQL("{} >= {}").format(expr, sql.Literal(_value(field, cond["from"])))
                    )
                if "to" in cond:
                    out.append(
                        sql.SQL("{} <= {}").format(expr, sql.Literal(_value(field, cond["to"])))
                    )
            else:
                out.append(sql.SQL("{} = {}").format(expr, sql.Literal(_value(field, cond))))
        except (ValueError, TypeError) as exc:
            raise ToolError(f"where {name}: a value is not {_expected(field)}") from exc
    return out


def build_count(
    task_id: int, fhash: str, form: dict, args: dict
) -> tuple[sql.Composable, list[str], dict]:
    """The query for count_rows, its column names and how to finish its rows."""
    groups = args.get("group_by") or []
    groups = [groups] if isinstance(groups, str) else groups
    if not isinstance(groups, list) or len(groups) > GROUPS_MAX:
        raise ToolError(f"group_by is a list of at most {GROUPS_MAX} fields")
    measure = args.get("measure") or "count"
    if measure not in MEASURES:
        raise ToolError(f"measure is one of {', '.join(MEASURES)}")
    of = args.get("of")
    select, names, keys = [], [], []
    for g in groups:
        name, _, period = str(g).partition(":")
        field = _field(form, name.strip(), "group_by")
        period = period.strip() or None
        if period and (field["type"] != "date" or period not in PERIODS):
            raise ToolError(f"group_by {g}: a date field may be grouped by {', '.join(PERIODS)}")
        expr = _expr(field, period)
        select.append(expr)
        keys.append(expr)
        names.append(f"{field['name']}:{period}" if period else field["name"])
    if measure == "count":
        select.append(sql.SQL("count(*)"))
        names.append("rows")
    elif measure == "files":
        select.append(sql.SQL("count(DISTINCT unit)"))
        names.append("files")
    else:
        if not of:
            raise ToolError(f"measure {measure} needs of: the field to measure")
        field = _field(form, str(of), "of")
        if field["type"] != "number" and not (
            measure in ("min", "max") and field["type"] == "date"
        ):
            raise ToolError(f"{measure} of {field['name']}: it is {field['type']}, not a number")
        select.append(sql.SQL("{}({})").format(sql.SQL(measure), _expr(field)))
        names.append(f"{measure}_{field['name']}")
        if measure in ("sum", "avg"):
            select.append(sql.SQL("count({})").format(_expr(field)))
            names.append("rows_with_value")
    conds = [
        sql.SQL("task_id = {}").format(sql.Literal(task_id)),
        sql.SQL("form_hash = {}").format(sql.Literal(fhash)),
        sql.SQL("ok AND data IS NOT NULL"),
        *_where(form, args.get("where")),
    ]
    query = sql.SQL("SELECT {} FROM extract_rows WHERE {}").format(
        sql.SQL(", ").join(select), sql.SQL(" AND ").join(conds)
    )
    finish = {"funnel": False}
    if keys:
        query += sql.SQL(" GROUP BY {}").format(
            sql.SQL(", ").join(sql.Literal(i + 1) for i in range(len(keys)))
        )
    funnel = args.get("funnel") is True
    if funnel:
        if len(groups) != 1 or measure not in ("count", "files"):
            raise ToolError("funnel: group_by one ordered choice field, measure count or files")
        field = _field(form, str(groups[0]).partition(":")[0].strip(), "funnel")
        if field["type"] != "choice" or not field.get("ordered"):
            raise ToolError(f"funnel: {field['name']} is not an ordered choice")
        finish = {"funnel": True, "options": field["options"]}
        return query, names, finish
    top = args.get("top", 50)
    if type(top) is not int or not 1 <= top <= TOP_MAX:
        raise ToolError(f"top is a whole number from 1 to {TOP_MAX}")
    if keys:
        if args.get("order") == "group":  # by the groups: dates in time order
            order = sql.SQL(", ").join(
                sql.SQL("{} NULLS LAST").format(sql.Literal(i + 1)) for i in range(len(keys))
            )
        else:
            direction = sql.SQL("ASC" if args.get("order") == "asc" else "DESC")
            order = sql.SQL("{} {} NULLS LAST, 1").format(sql.Literal(len(keys) + 1), direction)
        query += sql.SQL(" ORDER BY {} LIMIT {}").format(order, sql.Literal(top + 1))
    finish["top"] = top
    return query, names, finish


def _plain(value: object) -> object:
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else round(float(value), 4)
    if isinstance(value, date):
        return value.isoformat()
    return value


def _funnel(rows: list[list], options: list[str]) -> tuple[list[str], list[list]]:
    """Rows that reached each stage or a later one, and the share kept from the
    first stage and from the stage before."""
    by = {r[0]: r[1] for r in rows}
    reached, total = [], 0
    for option in reversed(options):
        total += by.get(option, 0) or 0
        reached.append(total)
    reached.reverse()
    out = []
    for i, option in enumerate(options):
        first = reached[0] or 0
        prev = reached[i - 1] if i else reached[0]
        out.append(
            [
                option,
                by.get(option, 0) or 0,
                reached[i],
                round(100 * reached[i] / first, 1) if first else None,
                round(100 * reached[i] / prev, 1) if prev else None,
            ]
        )
    if None in by:
        out.append([None, by[None], None, None, None])
    return ["stage", "stopped_here", "reached", "pct_of_first", "pct_of_previous"], out


async def count(conn, task_id: int, fhash: str, form: dict, args: dict) -> dict:
    """count_rows as a query result: {"sql", "columns", "rows", "row_count", "sha256"}."""
    query, names, finish = build_count(task_id, fhash, form, args)
    text = query.as_string(conn)
    cur = await conn.execute(query, prepare=False)
    got = [
        [_plain(v) for v in (r.values() if isinstance(r, dict) else r)]
        for r in await cur.fetchall()
    ]
    note = None
    if finish["funnel"]:
        field_name = names[0]
        names, got = _funnel(got, finish["options"])
        names[0] = field_name
        note = "funnel: reached = rows at this stage or a later one"
    elif len(got) > finish["top"]:
        got = got[: finish["top"]]
        note = f"only the top {finish['top']} groups are shown"
    out = {
        "kind": "sql_result",
        "sql": text,
        "columns": [{"name": n, "type": ""} for n in names],
        "rows": got,
        "row_count": len(got),
        "sha256": hashlib.sha256(json.dumps(got, default=str).encode()).hexdigest(),
    }
    if note:
        out["note"] = note
    return out


async def show(conn, task_id: int, fhash: str, form: dict, args: dict) -> dict:
    """Rows with their files and quotes, for examples and checks."""
    limit = args.get("limit", 10)
    if type(limit) is not int or not 1 <= limit <= SHOW_MAX:
        raise ToolError(f"limit is a whole number from 1 to {SHOW_MAX}")
    conds = [
        sql.SQL("task_id = {}").format(sql.Literal(task_id)),
        sql.SQL("form_hash = {}").format(sql.Literal(fhash)),
        sql.SQL("ok AND data IS NOT NULL"),
        *_where(form, args.get("where")),
    ]
    where = sql.SQL(" AND ").join(conds)
    total = await (
        await conn.execute(sql.SQL("SELECT count(*) AS n FROM extract_rows WHERE {}").format(where))
    ).fetchone()
    rows = await (
        await conn.execute(
            sql.SQL(
                "SELECT unit, name, item, data, quotes FROM extract_rows WHERE {}"
                " ORDER BY unit, item LIMIT {}"
            ).format(where, sql.Literal(limit))
        )
    ).fetchall()
    return {
        "matched": total["n"],
        "rows": [
            {
                "file": r["name"],
                "unit": r["unit"],
                "item": r["item"],
                **r["data"],
                **({"quotes": r["quotes"]} if r["quotes"] else {}),
            }
            for r in rows
        ],
    }


# ---- the tools ------------------------------------------------------------------------------


async def task_of_run(conn, run_id: int) -> dict:
    row = await (
        await conn.execute(
            "SELECT t.id, t.form FROM runs r JOIN tasks t ON t.conversation_id = r.conversation_id"
            " WHERE r.id = %s",
            (run_id,),
        )
    ).fetchone()
    if row is None or not row["form"]:
        raise ToolError("this run has no rows to count: it is not a task that read files by a form")
    return {"id": row["id"], "form": row["form"]["form"], "hash": row["form"]["hash"]}


_WHERE = {
    "type": "object",
    "description": 'only rows where: {"field": value}, {"field": [value, …]}, '
    '{"field": null} for empty, {"field": {"from": x, "to": y}} for numbers and dates',
}


async def _count_rows(args: dict, ctx) -> dict:
    from prophet import evidence

    async with ctx.db.connection() as conn:
        task = await task_of_run(conn, ctx.run_id)
        output = await count(conn, task["id"], task["hash"], task["form"], args)
    view = await evidence.record(
        ctx.db, ctx.run_id, None, evidence.CORE, "count_rows", args, output
    )
    if output.get("note"):
        view["note"] = output["note"] + (f"; {view['note']}" if view.get("note") else "")
    return view


async def _show_rows(args: dict, ctx) -> dict:
    async with ctx.db.connection() as conn:
        task = await task_of_run(conn, ctx.run_id)
        return await show(conn, task["id"], task["hash"], task["form"], args)


async def recount(db, run_id: int | None, args: dict) -> dict:
    """count_rows again for a saved query: the same rows give the same result."""
    if run_id is None:
        raise ToolError("the run of this query is gone")
    async with db.connection() as conn:
        task = await task_of_run(conn, run_id)
        return await count(conn, task["id"], task["hash"], task["form"], args)


COUNT_ROWS = Tool(
    "count_rows",
    "Count over the rows this task took out of its files, exactly, by code: never count or "
    'add up rows yourself. group_by: up to 2 fields (a date field as "field:month", '
    "day, week or year); measure: count (rows), files, sum/avg/min/max of a number field "
    "(of); where: filters; funnel: true with group_by one ordered choice field gives the "
    "rows that reached each stage or a later one and the share kept. The result is saved as "
    "query #N: cite it.",
    {
        "type": "object",
        "properties": {
            "group_by": {"type": "array", "items": {"type": "string"}},
            "measure": {"type": "string", "enum": list(MEASURES)},
            "of": {"type": "string", "description": "the field sum/avg/min/max is taken of"},
            "where": _WHERE,
            "funnel": {"type": "boolean"},
            "top": {"type": "integer", "description": f"groups shown, at most {TOP_MAX}"},
            "order": {
                "type": "string",
                "enum": ["desc", "asc", "group"],
                "description": "by the measure (desc, the default, or asc), or by the groups",
            },
        },
        "required": [],
    },
    _count_rows,
)

SHOW_ROWS = Tool(
    "show_rows",
    "Rows this task took out of its files, with the file each came from and the quotes "
    f"that back them: examples to quote, or to check a count. At most {SHOW_MAX}.",
    {
        "type": "object",
        "properties": {
            "where": _WHERE,
            "limit": {"type": "integer"},
        },
        "required": [],
    },
    _show_rows,
)

TOOLS = (COUNT_ROWS, SHOW_ROWS)
