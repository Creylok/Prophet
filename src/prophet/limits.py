"""Limits the owner can change in Omniscient (Settings → Limits).

Each limit has a default, a range and a hint. The values the owner set are
kept in `settings` under the key "limits"; a run reads them when it starts,
so a change applies to the next run without a restart. Anything missing or
out of range falls back to the default.
"""

from dataclasses import dataclass

from psycopg.types.json import Jsonb


@dataclass(frozen=True)
class Limit:
    default: int
    low: int
    high: int
    group: str
    label: str
    hint: str


LIMITS = {
    "check_generations": Limit(
        3,
        1,
        6,
        "Tasks",
        "Generations per check",
        "A check whose context fills up or whose steps run out hands a legacy to a fresh "
        "generation; a chat's answer gets as many generations of its steps per answer. "
        "1 means no handoff.",
    ),
    "check_steps": Limit(30, 1, 80, "Tasks", "Steps per check generation", ""),
    "max_checks": Limit(8, 3, 12, "Tasks", "Checks in a plan", "At most."),
    "plan_steps": Limit(
        6,
        2,
        30,
        "Tasks",
        "Planner steps",
        "A short look at the data before the plan; the counting is the checks' work.",
    ),
    "parallel_checks": Limit(
        4,
        1,
        8,
        "Tasks",
        "Checks at the same time",
        "At most twice the slots for the model on the model servers.",
    ),
    "judge_redos": Limit(
        1,
        0,
        2,
        "Tasks",
        "Redos after the step judge",
        "After each check a judge model compares its result with its own queries; a step it "
        "fails is done again, at most this many times. 0 turns the judge off.",
    ),
    "general_steps": Limit(
        40,
        1,
        500,
        "Tasks",
        "Steps in a General task",
        "A General task splits its material into steps that each fit half of the model's "
        "context; a material that needs more steps than this is refused before it starts.",
    ),
    "swarm_agents": Limit(
        8,
        2,
        100,
        "Tasks",
        "Agents in a Swarm task",
        "Each works on the whole goal alone, from its own angle; they run side by side as "
        "checks do, so more agents take longer, not more at once.",
    ),
    "swarm_rounds": Limit(
        1,
        0,
        2,
        "Tasks",
        "Critique rounds in a Swarm task",
        "In a round each agent checks two other agents' claims with queries and votes; "
        "0: the agents never see each other's work.",
    ),
    "review_steps": Limit(12, 1, 40, "Tasks", "Reviewer steps", ""),
    "helpers_per_check": Limit(3, 0, 6, "Tasks", "Helpers per check", "0 turns delegation off."),
    "helper_steps": Limit(12, 1, 40, "Tasks", "Helper steps", ""),
    "result_chars": Limit(
        2500,
        500,
        10000,
        "Tasks",
        "Result passed on, characters",
        "How much of a step's result the later steps, the reviewer and the report see.",
    ),
    "approval_hours": Limit(
        24,
        1,
        168,
        "Agents",
        "Wait for an approval, hours",
        "An agent's call that needs your approval and gets none in this time is not made; "
        "the agent is told so. The case waits meanwhile, also across a restart.",
    ),
    "approval_minutes": Limit(
        60,
        1,
        1440,
        "Chat",
        "Wait for a folder answer, minutes",
        "A run that asks to read a folder waits this long for your Allow or Deny, "
        "then goes on without it.",
    ),
    "command_seconds": Limit(
        600,
        10,
        7200,
        "Chat",
        "Longest command, seconds",
        "How long one shell command on a node may run before it is stopped; Prophet asks "
        "for less when it can (2 minutes unless it asks for more). At most 2 hours.",
    ),
    "chat_steps": Limit(16, 1, 60, "Chat", "Steps per answer", ""),
    "history": Limit(20, 1, 100, "Chat", "Earlier messages the model sees", ""),
    "questions_per_run": Limit(
        3, 0, 10, "Chat", "Questions to the owner per run", "0: agents never ask, they decide."
    ),
}


def merge(stored) -> dict[str, int]:
    """The defaults, with every stored value that is a whole number in range."""
    stored = stored if isinstance(stored, dict) else {}
    out = {}
    for name, limit in LIMITS.items():
        value = stored.get(name)
        ok = type(value) is int and limit.low <= value <= limit.high
        out[name] = value if ok else limit.default
    return out


async def read(db) -> dict[str, int]:
    async with db.connection() as conn:
        row = await (
            await conn.execute("SELECT value FROM settings WHERE key = 'limits'")
        ).fetchone()
    return merge(row["value"] if row else None)


async def write(db, values: dict) -> dict[str, int]:
    """Store the given limits; raise ValueError naming the first one that is wrong."""
    for name, value in values.items():
        limit = LIMITS.get(name)
        if limit is None:
            raise ValueError(f"no limit {name}")
        if type(value) is not int or not limit.low <= value <= limit.high:
            raise ValueError(f"{name}: a whole number from {limit.low} to {limit.high}")
    merged = {**await read(db), **values}
    async with db.connection() as conn:
        await conn.execute(
            "INSERT INTO settings (key, value) VALUES ('limits', %s)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
            (Jsonb(merged),),
        )
    return merged


def described() -> list[dict]:
    return [
        {
            "name": name,
            "default": limit.default,
            "low": limit.low,
            "high": limit.high,
            "group": limit.group,
            "label": limit.label,
            "hint": limit.hint,
        }
        for name, limit in LIMITS.items()
    ]
