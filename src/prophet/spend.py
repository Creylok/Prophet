"""What paid models cost: prices, spend today and this month, a monthly limit (Prophet_v2#269).

A model server keeps a price per model, in US dollars per million input and
output tokens (`llm_nodes.prices`). The Anthropic API's known prices apply
where the owner set none; a local server costs nothing unless the owner gives
a price. The pool works out each call's cost from the usage the server reports
(cache reads and writes at their own rates) and the trace keeps it with the
call (`trace_spans.cost`), so spend is read from the trace.

The monthly limit (Settings → Limits) counts from the first of the month in
the owner's time zone. Past 80% the owner is told once a month, in Telegram
and on the "Needs you" list. At 100% the pool skips paid models as if no
server had them, so the next model of the choice answers; with none left the
call fails with "monthly limit reached".
"""

import logging
import time
from datetime import datetime

from psycopg.types.json import Jsonb

from prophet import clock

log = logging.getLogger("prophet.spend")

LIMIT_KEY = "spend_limit"  # {"monthly": dollars} or no row: no limit
NOTICE_KEY = "spend_notice"  # {"month": "2026-11", "seen": false}: the 80% notice sent
WARN_AT = 0.8
CACHE_READ = 0.1  # of the input price
CACHE_WRITE = 1.25
FRESH_S = 15.0  # seconds the pool trusts the month's spend it read

# The Anthropic API's prices, dollars per million tokens (input, output); the
# longest prefix of the model's name wins.
KNOWN = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-mythos-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-mythos-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-mythos-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4": (5.0, 25.0),
    "claude-opus-4-1": (15.0, 75.0),
    "claude-opus-4-2025": (15.0, 75.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-haiku-5-5": (0.1, 0.5),
    "claude-haiku-4": (1.0, 5.0),
}


def known(model: str) -> tuple[float, float] | None:
    for prefix in sorted(KNOWN, key=len, reverse=True):
        if model.startswith(prefix):
            return KNOWN[prefix]
    return None


def price(prices: dict | None, kind: str, model: str) -> tuple[float, float] | None:
    """(input, output) dollars per million tokens; None: the model is free here."""
    own = (prices or {}).get(model)
    if isinstance(own, dict):
        try:
            p_in, p_out = float(own.get("in") or 0), float(own.get("out") or 0)
        except (TypeError, ValueError):
            p_in = p_out = 0.0
        return (p_in, p_out) if p_in or p_out else None
    return known(model) if kind == "anthropic" else None


def cost(
    p: tuple[float, float] | None,
    tokens_in: int | None,
    tokens_out: int | None,
    cache_read: int | None = 0,
    cache_write: int | None = 0,
) -> float | None:
    """Dollars for one call; `tokens_in` without the cached tokens."""
    if p is None:
        return None
    p_in, p_out = p
    dollars = (
        (tokens_in or 0) * p_in
        + (cache_read or 0) * p_in * CACHE_READ
        + (cache_write or 0) * p_in * CACHE_WRITE
        + (tokens_out or 0) * p_out
    ) / 1_000_000
    return round(dollars, 6)


def clean_prices(prices: dict) -> dict:
    """Prices as the owner gave them, checked: {model: {"in", "out"}}, none below 0."""
    out = {}
    for model, p in (prices or {}).items():
        model = str(model).strip()
        if not model or not isinstance(p, dict):
            continue
        try:
            p_in, p_out = float(p.get("in") or 0), float(p.get("out") or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"the price of {model} is not a number") from exc
        if p_in < 0 or p_out < 0 or p_in > 10_000 or p_out > 10_000:
            raise ValueError(f"the price of {model} must be between 0 and 10000")
        out[model] = {"in": p_in, "out": p_out}
    return out


async def _month_start(conn) -> datetime:
    now = datetime.now(await clock.zone(conn))
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


async def _day_start(conn) -> datetime:
    now = datetime.now(await clock.zone(conn))
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


async def spent(conn, since: datetime) -> float:
    row = await (
        await conn.execute(
            "SELECT coalesce(sum(cost), 0) AS d FROM trace_spans"
            " WHERE cost IS NOT NULL AND started_at >= %s",
            (since,),
        )
    ).fetchone()
    return float(row["d"])


async def limit(conn) -> float | None:
    row = await (
        await conn.execute("SELECT value FROM settings WHERE key = %s", (LIMIT_KEY,))
    ).fetchone()
    value = (row["value"] or {}).get("monthly") if row else None
    return float(value) if isinstance(value, int | float) and value > 0 else None


async def set_limit(conn, monthly: float | None) -> None:
    """The monthly limit in dollars; None or 0 takes it away."""
    if monthly is None or monthly <= 0:
        await conn.execute("DELETE FROM settings WHERE key = %s", (LIMIT_KEY,))
        return
    await conn.execute(
        "INSERT INTO settings (key, value) VALUES (%s, %s)"
        " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
        (LIMIT_KEY, Jsonb({"monthly": round(float(monthly), 6)})),
    )


async def month_state(conn) -> dict:
    """{"limit", "spent", "month"}: this month's spend against the limit."""
    start = await _month_start(conn)
    return {
        "limit": await limit(conn),
        "spent": await spent(conn, start),
        "month": start.strftime("%Y-%m"),
    }


async def brief(conn) -> dict:
    """Today, this month and the limit, for Live."""
    state = await month_state(conn)
    return {
        "today": await spent(conn, await _day_start(conn)),
        "month": state["spent"],
        "limit": state["limit"],
    }


async def summary(conn) -> dict:
    """Spend today and this month, this month's by model and by what spent it."""
    month, day = await _month_start(conn), await _day_start(conn)
    by_model = await (
        await conn.execute(
            "SELECT model, sum(cost)::float AS cost, count(*) AS calls,"
            " coalesce(sum(tokens_in), 0) AS tokens_in, coalesce(sum(tokens_out), 0) AS tokens_out"
            " FROM trace_spans WHERE cost IS NOT NULL AND started_at >= %s"
            " GROUP BY model ORDER BY 2 DESC",
            (month,),
        )
    ).fetchall()
    # What spent it: an agent by its name, a task's runs, Prophet's own memory
    # work, else the chats.
    by_what = await (
        await conn.execute(
            "WITH c AS (SELECT sp.run_id, sum(sp.cost) AS cost FROM trace_spans sp"
            "  WHERE sp.cost IS NOT NULL AND sp.started_at >= %s GROUP BY sp.run_id)"
            " SELECT CASE WHEN ag.name IS NOT NULL THEN 'Agent ' || ag.name"
            "  WHEN EXISTS (SELECT 1 FROM tasks t WHERE t.conversation_id = r.conversation_id)"
            "  THEN 'Tasks'"
            "  WHEN r.conversation_id = (SELECT (value #>> '{}')::bigint FROM settings"
            "   WHERE key = 'memory_conversation') THEN 'Memory'"
            "  ELSE 'Chats' END AS what, sum(c.cost)::float AS cost"
            " FROM c JOIN runs r ON r.id = c.run_id"
            " LEFT JOIN LATERAL (SELECT case_id FROM agent_case_stages"
            "  WHERE run_id = r.id LIMIT 1) cs ON true"
            " LEFT JOIN agent_cases ac ON ac.id = coalesce(cs.case_id, (r.state->>'case')::bigint)"
            " LEFT JOIN agent_schedules sch ON sch.id = (r.state->>'schedule')::bigint"
            " LEFT JOIN agents ag ON ag.id = coalesce(ac.agent_id, sch.agent_id)"
            " GROUP BY 1 ORDER BY 2 DESC",
            (month,),
        )
    ).fetchall()
    state = await month_state(conn)
    return {
        "today": await spent(conn, day),
        "month": state["spent"],
        "limit": state["limit"],
        "month_name": state["month"],
        "by_model": by_model,
        "by_what": by_what,
    }


class Guard:
    """The pool's view of the limit: whether paid models may still answer, and
    the 80% notice, sent once a month."""

    def __init__(self, db, notify=None):
        self.db = db
        self.notify = notify  # async (text) -> None, Telegram
        self._state: dict | None = None
        self._at = -1e9

    async def state(self) -> dict:
        if self._state is None or time.monotonic() - self._at > FRESH_S:
            async with self.db.connection() as conn:
                self._state = await month_state(conn)
            self._at = time.monotonic()
        return self._state

    async def blocked(self) -> str | None:
        """Why paid models may not answer now, or None."""
        s = await self.state()
        if s["limit"] is not None and s["spent"] >= s["limit"]:
            return f"monthly limit reached ({money(s['spent'])} of {money(s['limit'])})"
        return None

    async def spent_now(self, dollars: float | None) -> None:
        """A paid call cost `dollars`: count it, and tell the owner once at 80%."""
        if not dollars:
            return
        s = await self.state()
        s["spent"] += dollars
        if s["limit"] is None or s["spent"] < s["limit"] * WARN_AT:
            return
        async with self.db.connection() as conn:
            async with conn.transaction():
                row = await (
                    await conn.execute(
                        "SELECT value FROM settings WHERE key = %s FOR UPDATE", (NOTICE_KEY,)
                    )
                ).fetchone()
                if row and (row["value"] or {}).get("month") == s["month"]:
                    return
                await conn.execute(
                    "INSERT INTO settings (key, value) VALUES (%s, %s)"
                    " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
                    (NOTICE_KEY, Jsonb({"month": s["month"], "seen": False})),
                )
        if self.notify is not None:
            try:
                await self.notify(notice_text(s))
            except Exception:  # noqa: BLE001 - Telegram down must not fail the call
                log.warning("the spend notice could not be sent", exc_info=True)

    def forget(self) -> None:
        """The limit changed: read the month again on the next call."""
        self._state = None


def money(v: float) -> str:
    """Dollars as people read them: cents, whole dollars past 100, more digits near 0."""
    if v >= 100:
        return f"${v:,.0f}"
    return f"${v:.2f}" if v >= 0.01 or v == 0 else f"${v:.4f}"


def notice_text(s: dict) -> str:
    share = s["spent"] / s["limit"] if s["limit"] else 0
    return (
        f"Paid models have spent {money(s['spent'])} of the {money(s['limit'])} monthly limit"
        f" ({share:.0%}). At the limit Prophet skips paid models until the month ends"
        " (Settings → Limits)."
    )


async def notice(conn) -> dict | None:
    """The 80% notice for "Needs you", while it is this month's and not seen."""
    row = await (
        await conn.execute("SELECT value, updated_at FROM settings WHERE key = %s", (NOTICE_KEY,))
    ).fetchone()
    if row is None or (row["value"] or {}).get("seen"):
        return None
    s = await month_state(conn)
    if row["value"].get("month") != s["month"] or s["limit"] is None:
        return None
    return {**s, "since": row["updated_at"], "text": notice_text(s)}


async def see_notice(conn) -> None:
    await conn.execute(
        "UPDATE settings SET value = jsonb_set(value, '{seen}', 'true') WHERE key = %s",
        (NOTICE_KEY,),
    )
