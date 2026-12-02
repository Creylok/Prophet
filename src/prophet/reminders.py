"""Reminders on time (Prophet_v2#271): facts with a day, or a day and a time, told to the owner.

Code only, no model: every TICK seconds the due reminders are marked told and
sent to the owner's Telegram once, with Done and "In 1 hour" buttons. They stay
on the Memory page (Reminders) and on "Needs you" until the owner says Done.
"""

import asyncio
import logging

from prophet import facts

log = logging.getLogger("prophet.reminders")
TICK = 20.0  # seconds between looks for due reminders
LATER_HOURS = 1


def text_of(fact: dict) -> str:
    return f"Reminder from memory (fact #{fact['id']}): {fact['text']}"


def buttons(fact_id: int) -> dict:
    return {
        "inline_keyboard": [
            [
                {"text": "Done", "callback_data": f"rm:done:{fact_id}"},
                {"text": f"In {LATER_HOURS} hour", "callback_data": f"rm:later:{fact_id}"},
            ]
        ]
    }


class Reminders:
    def __init__(self, db, notify=None):
        self.db = db
        self.notify = notify  # async (text, **extra): the owner's Telegram
        self._loop: asyncio.Task | None = None

    async def start(self) -> None:
        self._loop = asyncio.create_task(self._run())

    async def shutdown(self) -> None:
        if self._loop is not None:
            self._loop.cancel()
            await asyncio.gather(self._loop, return_exceptions=True)

    async def _run(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # the clock keeps going
                log.exception("reminder tick failed")
            await asyncio.sleep(TICK)

    async def tick(self) -> list[int]:
        """Tell every reminder that is due, once; return their facts' ids."""
        async with self.db.connection() as conn:
            due = await facts.reminders(conn)
        for fact in due:
            if self.notify is None:
                continue
            try:
                await self.notify(text_of(fact), reply_markup=buttons(fact["id"]))
            except Exception as exc:  # the Memory page and Needs you show it anyway
                log.warning("reminder %s: Telegram failed: %s", fact["id"], type(exc).__name__)
        return [f["id"] for f in due]


async def answer(db, data: str) -> str | None:
    """A Telegram button on a reminder ("rm:done:12", "rm:later:12"): what to say back."""
    _, action, fact_id = (data.split(":") + ["", ""])[:3]
    try:
        fact_id = int(fact_id)
    except ValueError:
        return None
    async with db.connection() as conn:
        if action == "done":
            return "Done." if await facts.done(conn, fact_id) else "That reminder is already done."
        if action == "later":
            moved = await facts.later(conn, fact_id, LATER_HOURS)
            if moved is None:
                return "That reminder is already done."
            return f"I will remind you again at {moved['remind_time']}."
    return None
