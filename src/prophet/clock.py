"""The owner's time: their time zone and the "now" every model is told.

A model has no clock of its own. Without one, a 27B model guesses what
"yesterday", "on Friday" or "every day at 9" mean, or counts in UTC. So the
owner's time zone is one setting (Settings → Time zone, filled from the
browser the first time Omniscient opens), and every prompt ends with a line
that names the day, the time and the zone. Times that code shows a model
(the chat's history, the tasks list, memory search) are in the same zone.

Without the setting, the core's own zone is used.
"""

from datetime import UTC, date, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from psycopg.types.json import Jsonb

SETTING = "time_zone"


class ZoneError(ValueError):
    pass


def core_zone() -> tzinfo:
    """The zone of the machine the core runs on."""
    return datetime.now().astimezone().tzinfo or UTC


def parse(name) -> ZoneInfo:
    """An IANA zone such as "Asia/Tbilisi"; ZoneError otherwise."""
    if not isinstance(name, str) or not name.strip() or len(name) > 64:
        raise ZoneError("an IANA time zone, such as Europe/Berlin")
    try:
        return ZoneInfo(name.strip())
    except (ZoneInfoNotFoundError, ValueError):
        raise ZoneError(f"unknown time zone: {name.strip()}") from None


async def name(conn) -> str | None:
    """The owner's zone as set, or None."""
    row = await (
        await conn.execute("SELECT value FROM settings WHERE key = %s", (SETTING,))
    ).fetchone()
    value = row["value"] if row else None
    return value if isinstance(value, str) and value else None


async def zone(conn) -> tzinfo:
    """The owner's zone, else the core's."""
    try:
        return parse(await name(conn))
    except ZoneError:
        return core_zone()


async def today(conn) -> date:
    """The owner's date now (the database's current_date is in its own zone)."""
    return datetime.now(await zone(conn)).date()


async def set_zone(conn, value: str) -> str:
    """Save the owner's zone; its canonical name."""
    found = parse(value)
    await conn.execute(
        "INSERT INTO settings (key, value) VALUES (%s, %s)"
        " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
        (SETTING, Jsonb(found.key)),
    )
    return found.key


def label(tz: tzinfo, at: datetime) -> str:
    """For example "Asia/Tbilisi, UTC+04:00" (the offset at that moment)."""
    key = getattr(tz, "key", None) or at.tzname() or ""
    offset = at.strftime("%z")
    if key in ("UTC", "Etc/UTC") or (not key and offset in ("", "+0000")):
        return "UTC"
    offset = f"UTC{offset[:3]}:{offset[3:]}"
    return f"{key}, {offset}" if key and not key.startswith("UTC") else offset


def now_line(tz: tzinfo, now: datetime | None = None) -> str:
    """The line every prompt ends with."""
    local = (now or datetime.now(UTC)).astimezone(tz)
    return (
        f"Now: {local:%A} {local:%d.%m.%Y %H:%M} ({label(tz, local)}), the owner's time. "
        "Count today, yesterday, tomorrow and weekdays from it; times you write for "
        "the owner are in this zone."
    )


def stamp(at: datetime, tz: tzinfo) -> str:
    """A short local time for a message: "13.11 21:40"."""
    return f"{at.astimezone(tz):%d.%m %H:%M}"
