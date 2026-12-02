"""A goal's hypothesis checked by code over a query template, without a model.

A hypothesis may carry a check: which template to run (`query_templates.py`)
with which values, which result rows form group A and group B, and which
two columns make the share (count / total). The code runs the template on
recent weeks, compares the two groups' shares day by day, and decides:

A and B differ in one column only, the thing compared; what they share is a
filter (`where`). The measure is a `share` (count out of total, 0 to 1;
`min_diff` in points) or a `ratio` (count per unit of total, such as a cost
per answered order; `min_diff` relative to B's value, 0.1 = 10%).

search  the four weeks before the last two. Supported when the shares of
        the whole period differ in the predicted direction by at least
        `min_diff`, the daily differences say so with p < 0.05 (a paired t
        test over days: events of one day are not independent), it holds in
        at least `weeks_needed` of the weeks, and still without the week
        that adds the most.
judge   the last two full weeks (the fourteen days before today, in the
        owner's time zone), which the search never ran on: a week has only
        five or so working days, too few for a daily test at a small level.
        Confirmed when the share differs by at least `min_diff` in the same
        direction and the daily test's one-sided p is below the goal's next
        level (LOND online false discovery rate at 10%: each later test gets
        a smaller level, a confirmation raises it again; a decision once
        made stays). A difference that is there but short of the level is
        "cannot test" (too few days), not refuted.
watch   a confirmed check, each new week on the last seven days: it holds
        while the difference is at least `min_diff` the predicted way.

Nothing here knows what the data is: the template, its values, its columns
and the groups come with the hypothesis.
"""

import json
import math
import re
from datetime import date, timedelta
from typing import Any

from prophet import analyze, query_templates
from prophet.tools import ToolError

Q = 0.10  # the false discovery rate the goal's judges keep
SEARCH_P = 0.05
WEEKS = 4
JUDGE_WEEKS = 2
WEEKS_NEEDED = 3
MIN_TOTAL = 300
DAYS_LEAST = 3  # days with both groups present, at least, for the daily test
MEASURES = ("share", "ratio")
WATCH_MISSES = 2  # weeks in a row a confirmed check fails before it no longer holds


class CheckError(Exception):
    """A check that cannot be used as given; the text says why."""


def gamma(k: int) -> float:
    """The share of the error budget for the k-th test: half on the first tests
    (6/(pi k)^2: the first one gets about 0.3), half spread over a long run
    (Javanmard & Montanari). Both halves sum to at most one."""
    early = 6 / (math.pi * k) ** 2
    late = 0.0722 * math.log(max(k, 2)) / (k * math.exp(math.sqrt(math.log(max(k, 2)))))
    return 0.5 * early + 0.5 * late


def level(k: int, found: int) -> float:
    """LOND: the k-th judged test of a goal, after `found` confirmations."""
    return Q * gamma(k) * (found + 1)


# ---- the check as written ------------------------------------------------


def _match(spec: Any, what: str) -> dict:
    if not isinstance(spec, dict) or not spec:
        raise CheckError(f"{what} must be an object {{column: value or [values]}}")
    out = {}
    for col, v in spec.items():
        if not isinstance(col, str) or not col:
            raise CheckError(f"{what}: column names are text")
        vals = v if isinstance(v, list) else [v]
        if not vals or any(
            not isinstance(x, str | int | float) or isinstance(x, bool) for x in vals
        ):
            raise CheckError(f"{what}.{col}: a value or a list of text or numbers")
        out[col] = vals
    return out


def clean(check: Any, templates: dict[tuple[str, str], dict]) -> dict:
    """The check, cleaned; raises CheckError. `templates` by (source, name)."""
    if not isinstance(check, dict):
        raise CheckError("the check must be an object")
    source, name = check.get("source"), check.get("template")
    template = templates.get((source, name))
    if template is None:
        known = ", ".join(f"{s}/{n}" for s, n in sorted(templates)) or "none"
        raise CheckError(f"no template {source}/{name}; there are: {known}")
    period = check.get("period") or ["d_from", "d_to"]
    params = {p["name"]: p for p in template["params"]}
    if (
        not isinstance(period, list)
        or len(period) != 2
        or any(params.get(p, {}).get("type") != "date" for p in period)
    ):
        raise CheckError(
            f"period must name the template's two date values (first day, the day after the"
            f" last); {name} has {[p for p, x in params.items() if x['type'] == 'date']}"
        )
    values = check.get("values") or {}
    if not isinstance(values, dict) or set(values) & set(period):
        raise CheckError("values: an object without the period's dates (the code sets them)")
    try:  # every value checked now, with stand-in dates
        query_templates.values(
            template["params"], {**values, period[0]: "2000-01-01", period[1]: "2000-01-02"}
        )
    except ToolError as exc:
        raise CheckError(f"values: {exc}") from None
    where, a, b = one_difference(
        _match(check["where"], "where") if check.get("where") else {},
        _match(check.get("a"), "a"),
        _match(check.get("b"), "b"),
    )
    out = {
        "source": source,
        "template": name,
        "values": values,
        "period": period,
        "day": str(check.get("day") or "day"),
        "where": where,
        "a": a,
        "b": b,
        "count": check.get("count"),
        "total": check.get("total"),
        "direction": check.get("direction", "higher"),
    }
    if not isinstance(out["count"], str) or not isinstance(out["total"], str):
        raise CheckError("count and total name the result's columns of the share")
    if out["direction"] not in ("higher", "lower"):
        raise CheckError("direction: higher (A's share above B's) or lower")
    measure = check.get("measure", "share")
    if measure not in MEASURES:
        raise CheckError("measure: share (count out of total) or ratio (count per total)")
    if measure != "share":  # a share check keeps its old form, and so its key
        out["measure"] = measure
    for key, default, lo, hi in (
        ("min_diff", None, 0.0, 1.0 if measure == "share" else 10.0),
        ("min_total", MIN_TOTAL, 1, 10**9),
    ):
        v = check.get(key, default)
        if isinstance(v, bool) or not isinstance(v, int | float) or not lo < v <= hi:
            raise CheckError(f"{key}: a number above {lo}, at most {hi}")
        out[key] = v
    if check.get("cost") is not None:
        if not isinstance(check["cost"], str):
            raise CheckError("cost names a column to sum (its total per counted event is shown)")
        out["cost"] = check["cost"]
    return out


def _same(x: list, y: list) -> bool:
    return sorted(map(str, x)) == sorted(map(str, y))


def one_difference(where: dict, a: dict, b: dict) -> tuple[dict, dict, dict]:
    """A and B as one comparison: the same columns, values that differ in one of
    them (the thing compared). The columns they share move to `where`, so a
    check reads the same however it is written. Raises CheckError otherwise."""
    if set(a) != set(b):
        raise CheckError(
            f"A and B name different columns ({sorted(a)} and {sorted(b)}): give both the"
            " same columns, so they differ in one thing only"
        )
    differ = [col for col in a if not _same(a[col], b[col])]
    if len(differ) != 1:
        raise CheckError(
            f"A and B differ in {differ or 'nothing'}: a check compares one thing, so they"
            " differ in one column only; what they share belongs in where, and a comparison"
            " of two things at once is two checks"
        )
    col = differ[0]
    where = dict(where)
    for k in a:
        if k == col:
            continue
        if k in where and not _same(where[k], a[k]):
            raise CheckError(f"where.{k} and A's and B's {k} do not agree")
        where[k] = a[k]
    return where, {col: a[col]}, {col: b[col]}


def ratio(c: dict) -> bool:
    return c.get("measure") == "ratio"


def describe(c: dict) -> str:
    """The check in words, for the board and the prediction."""
    sign = "above" if c["direction"] == "higher" else "below"

    def groups(g: dict) -> str:
        return ", ".join(f"{k} in {v}" if len(v) > 1 else f"{k} = {v[0]}" for k, v in g.items())

    where = f" where {groups(c['where'])}" if c["where"] else ""
    if ratio(c):
        return (
            f"{c['source']}/{c['template']} {c['values']}{where}: {c['count']} per "
            f"{c['total']} of A ({groups(c['a'])}) is {sign} B's ({groups(c['b'])}) by at least "
            f"{100 * c['min_diff']:g}% of B's, each group with at least {c['min_total']}"
            f" {c['total']}"
        )
    return (
        f"{c['source']}/{c['template']} {c['values']}{where}: the share {c['count']}/"
        f"{c['total']} of A ({groups(c['a'])}) is {sign} B's ({groups(c['b'])}) by at least "
        f"{c['min_diff']:g}, each group with at least {c['min_total']} {c['total']}"
    )


def key(c: dict) -> str:
    """The comparison a check makes, however it is written: lists in any order,
    A above B or B below A. Two checks with one key are one check."""

    def norm(v):
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in sorted(v.items())}
        if isinstance(v, list):
            return sorted((norm(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True))
        return v

    a, b = (c["a"], c["b"]) if c["direction"] == "higher" else (c["b"], c["a"])
    return json.dumps(
        [c["source"], c["template"], norm(c["values"]), norm(c["where"]), norm(a), norm(b)]
        + [c["count"], c["total"]]
        + ([c["measure"]] if c.get("measure") else []),
        sort_keys=True,
    )


def brief(c: dict) -> str:
    """The check in a line, for the generator's board."""
    return f"{c['source']}/{c['template']} {json.dumps(c['values'])}, A {c['a']} vs B {c['b']}"


# ---- periods -------------------------------------------------------------


def last_week(today: date) -> tuple[date, date]:
    """The seven days before today: whole days, last day included."""
    return today - timedelta(days=7), today - timedelta(days=1)


def weeks(today: date, n: int = WEEKS) -> tuple[list[tuple[date, date]], list[tuple[date, date]]]:
    """(the judge's weeks, the search's weeks), each oldest first: whole days."""
    a, b = last_week(today)

    def back(i: int) -> tuple[date, date]:
        return a - timedelta(days=7 * i), b - timedelta(days=7 * i)

    held = [back(i) for i in range(JUDGE_WEEKS - 1, -1, -1)]
    search = [back(i) for i in range(JUDGE_WEEKS + n - 1, JUDGE_WEEKS - 1, -1)]
    return held, search


_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def summed(kind: str, sql: str, c: dict) -> str:
    """The template's SQL summed by day and the columns the check matches on, so
    a wide template sends the core a few rows a day (count, total and cost are
    the only numbers the check reads). SQL Server keeps the rows as they are: it
    takes no ORDER BY inside a subquery."""
    keys = list(dict.fromkeys([c["day"], *c["where"], *c["a"], *c["b"]]))
    sums = list(dict.fromkeys([c["count"], c["total"], *([c["cost"]] if c.get("cost") else [])]))
    if kind == "mssql" or not all(_NAME.match(x) for x in keys + sums) or set(keys) & set(sums):
        return sql
    # Qualified, so ClickHouse does not read SUM(ok) AS ok as its own alias.
    by = ", ".join(f'checked_rows."{k}"' for k in keys)
    cols = [f'checked_rows."{k}" AS "{k}"' for k in keys]
    cols += [f'SUM(checked_rows."{x}") AS "{x}"' for x in sums]
    body = sql.strip().rstrip(";")
    return f"SELECT {', '.join(cols)}\nFROM (\n{body}\n) AS checked_rows\nGROUP BY {by}"


def values_for(c: dict, a: date, b: date) -> dict:
    return {
        **c["values"],
        c["period"][0]: a.isoformat(),
        c["period"][1]: (b + timedelta(days=1)).isoformat(),
    }


# ---- counting --------------------------------------------------------------


def _num(v) -> float:
    if v is None:
        return 0.0
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise CheckError(f"{v!r} is not a number") from None
    if math.isnan(x) or math.isinf(x):
        raise CheckError(f"{v!r} is not a number")
    return x


def _in(row: dict, match: dict) -> bool:
    return all(str(row.get(col)) in {str(x) for x in vals} for col, vals in match.items())


def has_columns(c: dict, names: list[str]) -> None:
    """Raises CheckError when the result lacks a column the check reads."""
    need = {c["day"], c["count"], c["total"], *c["where"], *c["a"], *c["b"]}
    if c.get("cost"):
        need.add(c["cost"])
    missing = need - set(names)
    if missing:
        raise CheckError(f"the template's result has no columns {sorted(missing)}; it has {names}")


def days(c: dict, columns: list, rows: list) -> dict[str, dict]:
    """Per day: A's and B's count, total (and cost) from the template's rows."""
    names = [x["name"] if isinstance(x, dict) else str(x) for x in columns]
    has_columns(c, names)
    out: dict[str, dict] = {}
    for raw in rows:
        row = dict(zip(names, raw, strict=False))
        if not _in(row, c["where"]):
            continue
        for g in ("a", "b"):
            if _in(row, c[g]):
                d = out.setdefault(str(row[c["day"]]), {})
                s = d.setdefault(g, [0.0, 0.0, 0.0])
                s[0] += _num(row[c["count"]])
                s[1] += _num(row[c["total"]])
                if c.get("cost"):
                    s[2] += _num(row[c["cost"]])
    return out


def _sums(per_day: dict, skip: set | None = None) -> dict:
    t = {"a": [0.0, 0.0, 0.0], "b": [0.0, 0.0, 0.0]}
    for day, d in per_day.items():
        if skip and day in skip:
            continue
        for g in ("a", "b"):
            for i, x in enumerate(d.get(g, (0, 0, 0))):
                t[g][i] += x
    return t


def _share(s) -> float | None:
    return s[0] / s[1] if s[1] > 0 else None


def _diff(c: dict, sa: float, sb: float) -> float | None:
    """A's value against B's in the predicted direction: points of a share, or a
    ratio's change relative to B's (None when B's is zero)."""
    sign = 1 if c["direction"] == "higher" else -1
    if ratio(c):
        return None if sb == 0 else sign * (sa / sb - 1)
    return sign * (sa - sb)


def compare(c: dict, per_day: dict) -> dict:
    """Shares (or ratios) of the whole period, their difference in the predicted
    direction, and the daily paired test (one-sided p)."""
    t = _sums(per_day)
    sa, sb = _share(t["a"]), _share(t["b"])
    sign = 1 if c["direction"] == "higher" else -1
    diffs = [
        x
        for d in per_day.values()
        if d.get("a", [0, 0])[1] > 0 and d.get("b", [0, 0])[1] > 0
        for x in [_diff(c, d["a"][0] / d["a"][1], d["b"][0] / d["b"][1])]
        if x is not None
    ]
    p = None
    if len(diffs) >= DAYS_LEAST:
        mean = sum(diffs) / len(diffs)
        var = sum((x - mean) ** 2 for x in diffs) / (len(diffs) - 1)
        if var == 0:
            p = 0.0 if mean > 0 else 1.0
        else:
            tval = mean / math.sqrt(var / len(diffs))
            two = analyze.t_two_sided(tval, len(diffs) - 1)
            p = two / 2 if tval > 0 else 1 - two / 2
    out = {
        "share_a": sa,
        "share_b": sb,
        "total_a": t["a"][1],
        "total_b": t["b"][1],
        "diff": None if sa is None or sb is None else _diff(c, sa, sb),
        "days": len(diffs),
        "p": p,
    }
    if ratio(c):  # the difference per unit, for the size of the effect
        out["abs_diff"] = None if sa is None or sb is None else sign * (sa - sb)
    if c.get("cost"):
        out["cost_per_1000_a"] = 1000 * t["a"][2] / t["a"][0] if t["a"][0] else None
        out["cost_per_1000_b"] = 1000 * t["b"][2] / t["b"][0] if t["b"][0] else None
    return out


def enough(c: dict, r: dict) -> bool:
    return (
        r["diff"] is not None
        and r["total_a"] >= c["min_total"]
        and r["total_b"] >= c["min_total"]
        and r["days"] >= DAYS_LEAST
    )


def search(c: dict, by_week: list[dict]) -> tuple[str, dict]:
    """The search's outcome over its weeks: supported, not supported or cannot test."""
    merged: dict = {}
    for w in by_week:
        merged.update(w)
    whole = compare(c, merged)
    week_r = [compare(c, w) for w in by_week]
    if not enough(c, whole):
        return "cannot test", {"whole": whole, "weeks": week_r, "why": "too little data"}
    holding = sum(1 for r in week_r if r["diff"] is not None and r["diff"] > 0)
    # The week that adds the most to the difference, left out.
    gains = [(r["diff"] or 0) * (r["total_b"] or 0) for r in week_r]
    top = max(range(len(by_week)), key=lambda i: gains[i]) if by_week else None
    rest = {k: v for i, w in enumerate(by_week) if i != top for k, v in w.items()}
    without = compare(c, rest)
    result = {"whole": whole, "weeks": week_r, "holding_weeks": holding, "without_top": without}
    ok = (
        whole["diff"] >= c["min_diff"]
        and whole["p"] is not None
        and whole["p"] < SEARCH_P
        and holding >= min(WEEKS_NEEDED, len(by_week))
        and without["diff"] is not None
        and without["diff"] >= c["min_diff"]
    )
    return ("supported" if ok else "not supported"), result


def judge(c: dict, per_day: dict, alpha: float) -> tuple[str, dict]:
    r = compare(c, per_day)
    if not enough(c, r):
        return "cannot test", {"week": r, "alpha": alpha, "why": "too little data"}
    if r["diff"] < c["min_diff"]:
        return "refuted", {"week": r, "alpha": alpha}
    if r["p"] is not None and r["p"] < alpha:
        return "confirmed", {"week": r, "alpha": alpha}
    why = f"the difference is there, but {r['days']} days are too few for the level"
    return "cannot test", {"week": r, "alpha": alpha, "why": why}


def watch(c: dict, per_day: dict) -> tuple[str, dict]:
    """A confirmed check on a new week: does it still hold? Not a new finding,
    so no level is spent: it holds while the difference is at least min_diff."""
    r = compare(c, per_day)
    if not enough(c, r):
        return "cannot test", {"week": r, "why": "too little data"}
    return ("confirmed" if r["diff"] >= c["min_diff"] else "refuted"), {"week": r}


def gain_per_day(c: dict, r: dict, n_days: int) -> float | None:
    """Counted events a day if all of B's total had A's share (or ratio): an upper
    bound of the effect, since A may not have room for B's total."""
    d = r.get("abs_diff") if ratio(c) else r.get("diff")
    if d is None or not n_days:
        return None
    return d * r["total_b"] / n_days


def gain_text(c: dict, gain: float | None) -> str:
    """The size of the effect in words, or "" when there is none to tell."""
    if not gain or gain <= 0:
        return ""
    more = "fewer" if ratio(c) and c["direction"] == "lower" else "more"
    what = "ratio" if ratio(c) else "share"
    return (
        f"; at most about {gain:,.0f} {more} {c['count']} a day (an upper bound: if all of"
        f" B's {c['total']} had A's {what})"
    )


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.2f}%"


def points(x) -> str:
    return "—" if x is None else f"{100 * x:+.2f} pt"


def diff_text(c: dict, x) -> str:
    """A difference as the check measures it: points of a share, or percent of B's ratio."""
    if x is None:
        return "—"
    return f"{100 * x:+.1f}%" if ratio(c) else points(x)


def _value(c: dict, x) -> str:
    return pct(x) if not ratio(c) else ("—" if x is None else f"{x:,.4g}")


def summary(c: dict, r: dict) -> str:
    per = f" {c['count']} per {c['total']}" if ratio(c) else ""
    s = (
        f"A {_value(c, r['share_a'])}{per} of {r['total_a']:,.0f}, B {_value(c, r['share_b'])}"
        f"{per} of {r['total_b']:,.0f}, difference {diff_text(c, r['diff'])} over"
        f" {r['days']} days"
    )
    if r.get("p") is not None:
        s += f", p = {r['p']:.3g}"
    if c.get("cost"):
        a, b = r.get("cost_per_1000_a"), r.get("cost_per_1000_b")
        if a is not None and b is not None:
            s += f"; {c['cost']} per 1000 {c['count']}: A {a:,.2f}, B {b:,.2f}"
    return s
