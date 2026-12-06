"""Which model does which work: one model by default, others per role.

Settings hold the default model (key "model") and, under "role_models",
a model for some roles. A project may pick its own model for any role, or
its own default, in `projects.models`. A choice may name several models,
"qwen3.8:27b, claude-sonnet-5-5": the next is used only when no server has
the one before it (`llm.pool.chain`). A run takes, in this order: the
project's model for its role, the project's default, the role's model in
Settings, the default in Settings.
"""

from psycopg.types.json import Jsonb

from prophet.llm.pool import chain

ROLES = {
    "plan": "Plan",
    "check": "Checks and their helpers",
    "judge": "Step judge",
    "combine": "Combine",
    "review": "Review",
    "report": "Report",
    "chat": "Chat",
    "goals": "Goal hypotheses",
    "memory": "Memory: proposes facts",
    "builder": "Agent builder",
    "lessons": "Lessons: skill fixes from 👎, SQL lessons",
    "dev_plan": "Development: plan",
    "dev_step": "Development: steps (write and run code)",
    "dev_review": "Development: review",
    "dev_report": "Development: report",
}
# A role of its own for one kind of task: unset, it takes the general role's model.
FALLBACK = {"dev_plan": "plan", "dev_step": "check", "dev_review": "review", "dev_report": "report"}
DEFAULT = "default"
MAX_NAME = 200


class ModelChoiceError(ValueError):
    pass


def clean(choice) -> dict[str, str]:
    """A {role: model} map with only known roles and non-empty names."""
    if not isinstance(choice, dict):
        return {}
    keys = set(ROLES) | {DEFAULT}
    return {
        k: v.strip()
        for k, v in choice.items()
        if k in keys and isinstance(v, str) and v.strip() and len(v.strip()) <= MAX_NAME
    }


def check(choice: dict) -> dict[str, str]:
    """The map as given, or ModelChoiceError naming the first wrong entry.

    An empty name means "not set" and is dropped.
    """
    if not isinstance(choice, dict):
        raise ModelChoiceError("a map of role to model")
    out = {}
    for role, model in choice.items():
        if role not in ROLES and role != DEFAULT:
            raise ModelChoiceError(f"no role {role}")
        if not isinstance(model, str) or len(model.strip()) > MAX_NAME:
            raise ModelChoiceError(f"{role}: a model name")
        if model.strip():
            out[role] = ", ".join(chain(model))
    return out


async def pick(conn, role: str, project_id: int | None = None) -> str | None:
    """The model for `role`, or None when nothing is chosen at all."""
    if role in FALLBACK:
        own = await _own(conn, role, project_id)
        return own or await pick(conn, FALLBACK[role], project_id)
    if project_id is not None:
        row = await (
            await conn.execute("SELECT models FROM projects WHERE id = %s", (project_id,))
        ).fetchone()
        own = clean(row["models"]) if row else {}
        if own.get(role) or own.get(DEFAULT):
            return own.get(role) or own[DEFAULT]
    rows = await (
        await conn.execute("SELECT key, value FROM settings WHERE key IN ('model', 'role_models')")
    ).fetchall()
    stored = {r["key"]: r["value"] for r in rows}
    by_role = clean(stored.get("role_models"))
    default = stored.get("model")
    return by_role.get(role) or (default if isinstance(default, str) and default else None)


async def _own(conn, role: str, project_id: int | None) -> str | None:
    """A model chosen for exactly this role, in the project or in Settings."""
    if project_id is not None:
        row = await (
            await conn.execute("SELECT models FROM projects WHERE id = %s", (project_id,))
        ).fetchone()
        if (chosen := clean(row["models"] if row else None).get(role)) is not None:
            return chosen
    return (await read_global(conn)).get(role)


async def read_global(conn) -> dict[str, str]:
    row = await (
        await conn.execute("SELECT value FROM settings WHERE key = 'role_models'")
    ).fetchone()
    return clean(row["value"]) if row else {}


async def write_global(conn, choice: dict) -> dict[str, str]:
    """Store the roles' models in Settings; the default stays the "model" setting."""
    roles = {k: v for k, v in check(choice).items() if k != DEFAULT}
    await conn.execute(
        "INSERT INTO settings (key, value) VALUES ('role_models', %s)"
        " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
        (Jsonb(roles),),
    )
    return roles


async def write_project(conn, project_id: int, choice: dict) -> dict[str, str] | None:
    """Store a project's own models; None when there is no such project."""
    own = check(choice)
    cur = await conn.execute(
        "UPDATE projects SET models = %s, updated_at = now() WHERE id = %s",
        (Jsonb(own), project_id),
    )
    return own if cur.rowcount == 1 else None
