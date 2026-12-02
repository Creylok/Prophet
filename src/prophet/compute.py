"""`compute`: exact arithmetic on numbers taken from saved query results.

The model names its inputs (a query number, a row and a column, or a
literal number) and writes a formula over those names. The formula is
parsed into a tree and walked here: only numbers, the inputs, + - * /,
parentheses and round/abs/min/max are allowed. Nothing is evaluated by
Python itself. Arithmetic is decimal, so 1256647 / 7447107 * 100 is the
same every time.
"""

import ast
from decimal import Decimal, DivisionByZero, InvalidOperation, getcontext
from typing import Any

from prophet.tools import Tool, ToolError

getcontext().prec = 28
MAX_FORMULA = 500
MAX_NODES = 200

_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


def _round(x: Decimal, digits: Decimal = Decimal(0)) -> Decimal:
    if digits != digits.to_integral_value() or not 0 <= digits <= 12:
        raise ToolError("round: digits from 0 to 12")
    return x.quantize(Decimal(1).scaleb(-int(digits)))


_FUNCTIONS = {
    "round": (_round, 1, 2),
    "abs": (lambda x: abs(x), 1, 1),
    "min": (lambda *xs: min(xs), 1, 20),
    "max": (lambda *xs: max(xs), 1, 20),
}


def number(value: Any) -> Decimal:
    """A number from a query result: ClickHouse sends big integers as strings."""
    if isinstance(value, bool):
        raise ToolError("a boolean is not a number")
    if isinstance(value, (int, float, str)):
        try:
            d = Decimal(str(value).strip())
        except InvalidOperation:
            raise ToolError(f"not a number: {str(value)[:50]!r}") from None
        if d.is_finite():
            return d
    raise ToolError(f"not a number: {str(value)[:50]!r}")


def evaluate(formula: str, values: dict[str, Decimal]) -> Decimal:
    if not isinstance(formula, str) or not formula.strip() or len(formula) > MAX_FORMULA:
        raise ToolError(f"the formula must be a string of at most {MAX_FORMULA} characters")
    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except SyntaxError:
        raise ToolError("the formula could not be parsed") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ToolError("the formula is too long")

    def walk(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Decimal(str(node.value))
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ToolError(f"no input {node.id!r}")
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            x = walk(node.operand)
            return -x if isinstance(node.op, ast.USub) else x
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](walk(node.left), walk(node.right))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
            and not node.keywords
        ):
            fn, least, most = _FUNCTIONS[node.func.id]
            if not least <= len(node.args) <= most:
                raise ToolError(f"{node.func.id}: wrong number of arguments")
            return fn(*(walk(a) for a in node.args))
        if isinstance(node, ast.Constant):
            raise ToolError(
                f"not a number in the formula: {str(node.value)[:30]!r}; take values from "
                "queries through inputs and use the input names in the formula"
            )
        if isinstance(node, ast.Compare):
            raise ToolError(
                "comparisons are not allowed: compute each value, then compare them in text"
            )
        raise ToolError(f"not allowed in a formula: {type(node).__name__}")

    try:
        return walk(tree)
    except (DivisionByZero, ZeroDivisionError):
        raise ToolError("division by zero") from None
    except InvalidOperation:
        raise ToolError("operation not allowed") from None


def _plain(d: Decimal) -> str:
    text = format(d.normalize(), "f")
    return "0" if text in ("-0", "") else text


async def _resolve(db, name: str, spec: Any) -> dict:
    if not isinstance(spec, dict):
        return {"value": number(spec)}
    query_id, row, column = spec.get("query_id"), spec.get("row", 0), spec.get("column")
    if type(query_id) is not int or type(row) is not int or not isinstance(column, str):
        raise ToolError(f"input {name}: needs query_id (int), row (int) and column (string)")
    async with db.connection() as conn:
        q = await (
            await conn.execute("SELECT columns, rows FROM queries WHERE id = %s", (query_id,))
        ).fetchone()
    if q is None:
        raise ToolError(f"input {name}: no query #{query_id}")
    names = [c.get("name") for c in q["columns"]]
    if column not in names:
        raise ToolError(f"input {name}: query #{query_id} has no column {column!r}")
    if not 0 <= row < len(q["rows"]):
        raise ToolError(f"input {name}: query #{query_id} has no row {row}")
    value = q["rows"][row][names.index(column)]
    return {"value": number(value), "query_id": query_id, "row": row, "column": column}


async def _compute(args: dict, ctx: Any) -> dict:
    inputs = args.get("inputs") or {}
    if not isinstance(inputs, dict) or len(inputs) > 50:
        raise ToolError("inputs: an object with at most 50 inputs")
    resolved = {}
    for name, spec in inputs.items():
        if not str(name).isidentifier():
            raise ToolError(f"input name {name!r}: letters, digits and _ only")
        resolved[name] = await _resolve(ctx.db, name, spec)
    value = evaluate(args["formula"], {k: v["value"] for k, v in resolved.items()})
    return {
        "value": _plain(value),
        "formula": args["formula"],
        "inputs": {k: {**v, "value": _plain(v["value"])} for k, v in resolved.items()},
    }


COMPUTE = Tool(
    "compute",
    "Compute a formula exactly over numbers from saved queries: shares, percentages, "
    "differences, ratios. Never calculate in your head. inputs: name → {query_id, row, column} "
    "(row from 0) or a number; inputs is an object, not a string. formula: + - * / and "
    "brackets, functions round(x, digits), abs, min, max; only numbers and input names, no % sign, "
    "no text, column names or comparisons. One value per call. "
    'Example: inputs {"a": {"query_id": 3, "row": 0, "column": "orders"}, '
    '"b": 7447107}, '
    'formula "round(a / b * 100, 2)".',
    {
        "type": "object",
        "properties": {
            "formula": {"type": "string", "description": "a formula over the input names"},
            "inputs": {"type": "object", "description": "name → {query_id, row, column} or number"},
        },
        "required": ["formula", "inputs"],
    },
    _compute,
)
