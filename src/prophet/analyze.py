"""analyze: statistics over a saved query result, computed by code.

The model names a saved query, a method and the columns; the numbers come
from the rows the query saved, never from the model. Methods:

- summary: n, mean, standard deviation, min, quartiles, max of a column;
- correlation: Pearson r with its 95% interval and p-value, and Spearman rho;
- regression: y = intercept + slope * x, with the slope's 95% interval, p and R²;
- compare_means: Welch's t-test of a column between two groups (a group
  column and its two values);
- compare_paired: paired t-test of two columns of the same rows (a test and
  a control on the same days);
- compare_proportions: two-proportion z-test; per group, a column of
  successes and a column of totals, summed over the group's rows.

A test is significant when p < alpha / tests (Bonferroni: `tests` is how
many tests the question makes, a goal's judge gives its test number).
Pure Python, so it runs in the core with no extra libraries. A query keeps at most 500 rows; a
result with more rows is refused rather than analysed in part.
"""

import math
from statistics import mean, stdev
from typing import Any

from prophet.tools import Tool, ToolError

METHODS = (
    "summary",
    "correlation",
    "regression",
    "compare_means",
    "compare_paired",
    "compare_proportions",
)
MIN_N = 3
DIGITS = 6

# ---- distributions ----------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 3e-16
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((a + m2 - 1) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x)
    front = math.exp(ln + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_two_sided(t: float, df: float) -> float:
    """P(|T| >= |t|) for Student's t with df degrees of freedom."""
    if math.isinf(t):
        return 0.0
    return betainc(df / 2, 0.5, df / (df + t * t))


def t_quantile(p: float, df: float) -> float:
    """The t with P(T <= t) = p, for p in (0.5, 1): by bisection."""
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - t_two_sided(mid, df) / 2 < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def z_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


Z975 = 1.959963984540054

# ---- reading the rows -------------------------------------------------------------


def _number(value: Any, column: str, row: int) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ToolError(f"column {column!r}, row {row}: {value!r} is not a number") from None
    if not math.isfinite(x):
        raise ToolError(f"column {column!r}, row {row}: {value!r} is not a finite number")
    return x


class Rows:
    def __init__(self, query_id: int, columns: list, rows: list):
        self.query_id = query_id
        self.names = [c.get("name") if isinstance(c, dict) else c for c in columns]
        self.rows = rows

    def index(self, column: Any) -> int:
        if not isinstance(column, str) or column not in self.names:
            raise ToolError(f"query #{self.query_id} has no column {column!r}; it has {self.names}")
        return self.names.index(column)

    def numbers(self, *columns: str, where=None) -> list[tuple[float, ...]]:
        """Rows where every named column is a number (NULLs are left out)."""
        idx = [self.index(c) for c in columns]
        out = []
        for r, row in enumerate(self.rows):
            if where is not None and not where(row):
                continue
            values = [_number(row[i], c, r) for i, c in zip(idx, columns, strict=True)]
            if all(v is not None for v in values):
                out.append(tuple(values))
        return out

    def group(self, column: str, value: Any):
        i = self.index(column)
        wanted = str(value)
        if not any(str(row[i]) == wanted for row in self.rows):
            seen = sorted({str(row[i]) for row in self.rows})[:20]
            raise ToolError(f"no row has {column} = {wanted!r}; values: {seen}")
        return lambda row: str(row[i]) == wanted


# ---- the methods ---------------------------------------------------------------------


def _r(x: float | None) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return round(x, DIGITS - 1 - int(math.floor(math.log10(abs(x)))))


def _enough(n: int, what: str, least: int = MIN_N) -> None:
    if n < least:
        raise ToolError(f"{what}: {n} values, at least {least} are needed")


def _quantile(xs: list[float], q: float) -> float:
    """Linear interpolation between order statistics (as numpy's default)."""
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summary(rows: Rows, x: str) -> dict:
    xs = [v[0] for v in rows.numbers(x)]
    _enough(len(xs), x, 1)
    out = {"n": len(xs), "mean": mean(xs), "min": min(xs), "max": max(xs)}
    if len(xs) > 1:
        out["sd"] = stdev(xs)
    out.update(q1=_quantile(xs, 0.25), median=_quantile(xs, 0.5), q3=_quantile(xs, 0.75))
    return out


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = mean(xs), mean(ys)
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    if sxx == 0 or syy == 0:
        raise ToolError("a column has the same value in every row: no correlation to measure")
    return sxy / math.sqrt(sxx * syy)


def _r_p(r: float, n: int) -> float:
    if abs(r) >= 1:
        return 0.0
    return t_two_sided(r * math.sqrt((n - 2) / (1 - r * r)), n - 2)


def correlation(rows: Rows, x: str, y: str) -> dict:
    pairs = rows.numbers(x, y)
    n = len(pairs)
    _enough(n, f"{x} and {y}", 4)
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    r = _pearson(xs, ys)
    z, se = math.atanh(max(min(r, 0.999999999), -0.999999999)), 1 / math.sqrt(n - 3)
    rho = _pearson(_ranks(xs), _ranks(ys))
    return {
        "n": n,
        "pearson_r": r,
        "r_ci95": [math.tanh(z - Z975 * se), math.tanh(z + Z975 * se)],
        "p": _r_p(r, n),
        "spearman_rho": rho,
        "spearman_p": _r_p(rho, n),
    }


def regression(rows: Rows, x: str, y: str) -> dict:
    pairs = rows.numbers(x, y)
    n = len(pairs)
    _enough(n, f"{x} and {y}")
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    mx, my = mean(xs), mean(ys)
    sxx = sum((a - mx) ** 2 for a in xs)
    if sxx == 0:
        raise ToolError(f"{x} has the same value in every row: no slope to fit")
    slope = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True)) / sxx
    intercept = my - slope * mx
    sse = sum((b - intercept - slope * a) ** 2 for a, b in pairs)
    sst = sum((b - my) ** 2 for b in ys)
    df = n - 2
    se = math.sqrt(sse / df / sxx)
    t = slope / se if se else math.inf
    half = t_quantile(0.975, df) * se
    return {
        "n": n,
        "slope": slope,
        "slope_ci95": [slope - half, slope + half],
        "intercept": intercept,
        "r2": 1 - sse / sst if sst else 1.0,
        "t": t,
        "df": df,
        "p": t_two_sided(t, df),
    }


def _welch(a: list[float], b: list[float]) -> dict:
    na, nb = len(a), len(b)
    va, vb = stdev(a) ** 2 / na, stdev(b) ** 2 / nb
    diff = mean(a) - mean(b)
    se = math.sqrt(va + vb)
    if se == 0:
        raise ToolError("both groups have no spread: a t-test cannot judge them")
    df = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
    t = diff / se
    half = t_quantile(0.975, df) * se
    return {"diff": diff, "diff_ci95": [diff - half, diff + half], "t": t, "df": df}


def compare_means(rows: Rows, x: str, group: str, a: Any, b: Any) -> dict:
    xa = [v[0] for v in rows.numbers(x, where=rows.group(group, a))]
    xb = [v[0] for v in rows.numbers(x, where=rows.group(group, b))]
    _enough(len(xa), f"group {a}", 2)
    _enough(len(xb), f"group {b}", 2)
    w = _welch(xa, xb)
    return {
        "n_a": len(xa),
        "n_b": len(xb),
        "mean_a": mean(xa),
        "mean_b": mean(xb),
        **w,
        "p": t_two_sided(w["t"], w["df"]),
        "note": "diff = mean_a - mean_b (Welch's t-test, unequal variances)",
    }


def compare_paired(rows: Rows, x: str, y: str) -> dict:
    pairs = rows.numbers(x, y)
    n = len(pairs)
    _enough(n, f"{x} and {y}")
    d = [p[0] - p[1] for p in pairs]
    sd = stdev(d)
    diff = mean(d)
    if sd == 0:
        raise ToolError("every pair has the same difference: a t-test cannot judge it")
    se = sd / math.sqrt(n)
    t = diff / se
    half = t_quantile(0.975, n - 1) * se
    return {
        "n": n,
        "mean_x": mean(p[0] for p in pairs),
        "mean_y": mean(p[1] for p in pairs),
        "diff": diff,
        "diff_ci95": [diff - half, diff + half],
        "t": t,
        "df": n - 1,
        "p": t_two_sided(t, n - 1),
        "note": "diff = mean of (x - y) per row (paired t-test)",
    }


def compare_proportions(rows: Rows, x: str, total: str, group: str, a: Any, b: Any) -> dict:
    def sums(value):
        got = rows.numbers(x, total, where=rows.group(group, value))
        return sum(p[0] for p in got), sum(p[1] for p in got)

    (sa, ta), (sb, tb) = sums(a), sums(b)
    for s, t, name in ((sa, ta, a), (sb, tb, b)):
        if t <= 0 or s < 0 or s > t:
            raise ToolError(f"group {name}: {s} successes of {t}: need 0 <= successes <= total > 0")
    pa, pb = sa / ta, sb / tb
    pooled = (sa + sb) / (ta + tb)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / ta + 1 / tb))
    se = math.sqrt(pa * (1 - pa) / ta + pb * (1 - pb) / tb)
    z = (pa - pb) / se0 if se0 else 0.0
    return {
        "successes_a": sa,
        "total_a": ta,
        "share_a": pa,
        "successes_b": sb,
        "total_b": tb,
        "share_b": pb,
        "diff": pa - pb,
        "diff_ci95": [pa - pb - Z975 * se, pa - pb + Z975 * se],
        "z": z,
        "p": z_two_sided(z),
        "note": "diff = share_a - share_b. Events of one day or one object are not independent: "
        "with millions of events almost any difference is 'significant'; to judge an effect "
        "across days, compare per-day shares with compare_means or compare_paired",
    }


# ---- the tool ----------------------------------------------------------------------------


def _clean(value):
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return int(value)  # a count stays exact
        return _r(value)
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def run_method(rows: Rows, args: dict) -> dict:
    method = args["method"]
    need = {
        "summary": ("x",),
        "correlation": ("x", "y"),
        "regression": ("x", "y"),
        "compare_means": ("x", "group", "a", "b"),
        "compare_paired": ("x", "y"),
        "compare_proportions": ("x", "total", "group", "a", "b"),
    }[method]
    missing = [k for k in need if args.get(k) is None]
    if missing:
        raise ToolError(f"{method} needs {', '.join(need)}; missing: {', '.join(missing)}")
    fn = {
        "summary": summary,
        "correlation": correlation,
        "regression": regression,
        "compare_means": compare_means,
        "compare_paired": compare_paired,
        "compare_proportions": compare_proportions,
    }[method]
    return fn(rows, *(args[k] for k in need))


async def _analyze(args: dict, ctx) -> dict:
    query_id = args["query_id"]
    if args["method"] not in METHODS:
        raise ToolError(f"method: one of {', '.join(METHODS)}")
    alpha = args.get("alpha", 0.05)
    tests = args.get("tests", 1)
    if not 0 < alpha < 1:
        raise ToolError("alpha: a number between 0 and 1, such as 0.05")
    if type(tests) is not int or tests < 1:
        raise ToolError("tests: how many tests this question makes, 1 or more")
    async with ctx.db.connection() as conn:
        q = await (
            await conn.execute(
                "SELECT columns, rows, row_count FROM queries WHERE id = %s", (query_id,)
            )
        ).fetchone()
    if q is None:
        raise ToolError(f"no query #{query_id}: use only query numbers from tool results")
    if q["row_count"] > len(q["rows"]):
        raise ToolError(
            f"query #{query_id} has {q['row_count']} rows and only {len(q['rows'])} are saved: "
            "aggregate in SQL first (for example one row per day), then analyze that query"
        )
    result = run_method(Rows(query_id, q["columns"], q["rows"]), args)
    out = {"query_id": query_id, "method": args["method"]}
    out.update({k: _clean(v) for k, v in result.items()})
    if "p" in result:
        level = alpha / tests
        out["alpha"] = _r(level)
        out["significant"] = result["p"] < level
    return out


ANALYZE = Tool(
    "analyze",
    "Statistics over a saved query, computed exactly by code: never estimate a p-value or "
    "a correlation yourself. method: summary (x), correlation (x, y), regression (y on x), "
    "compare_means (x between two groups: group column, values a and b; Welch's t-test), "
    "compare_paired (x vs y in the same rows, e.g. test vs control per day), "
    "compare_proportions (x successes and total per row, summed per group a and b). "
    "Aggregate in SQL first (one row per day or per object): at most 500 rows are saved. "
    "tests: how many tests the question makes (significance is p < alpha / tests).",
    {
        "type": "object",
        "properties": {
            "query_id": {"type": "integer"},
            "method": {"type": "string", "enum": list(METHODS)},
            "x": {"type": "string", "description": "a column of the query"},
            "y": {"type": "string", "description": "a second column"},
            "total": {"type": "string", "description": "compare_proportions: the totals column"},
            "group": {"type": "string", "description": "the column that names the group"},
            # No type: a group value may be a string or a number.
            "a": {"description": "the first group's value (text or number)"},
            "b": {"description": "the second group's value (text or number)"},
            "alpha": {"type": "number"},
            "tests": {"type": "integer"},
        },
        "required": ["query_id", "method"],
    },
    _analyze,
)
