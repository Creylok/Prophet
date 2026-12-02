"""The owner's password and browser sessions.

Passwords are hashed with scrypt from the standard library, checked off the
event loop (a check takes tens of milliseconds and 16 MB; in the loop it
would stall every chat and node). Session tokens are random; the database
keeps only their SHA-256. Wrong passwords are counted per address
(`Attempts`): after a few in a minute, and after many in a quarter of an
hour, that address must wait before it may try again.
"""

import asyncio
import hashlib
import hmac
import secrets
import time
from collections import deque
from datetime import UTC, datetime, timedelta

import psycopg

SESSION_DAYS = 30
COOKIE = "prophet_session"
_N, _R, _P = 2**14, 8, 1  # about 16 MB of memory per check
SHORT = (5, 60.0)  # wrong passwords, seconds: past this many, wait out the window
LONG = (20, 900.0)  # and a longer wait after this many in a quarter of an hour
MAX_ADDRESSES = 10_000  # addresses remembered; the oldest are forgotten


class Attempts:
    """Wrong passwords per address, in memory: a restart forgets them."""

    def __init__(self, short=SHORT, long=LONG, clock=time.monotonic):
        self.short, self.long, self.clock = short, long, clock
        self.failed: dict[str, deque[float]] = {}

    def wait(self, address: str) -> int:
        """Seconds this address must wait before it may try; 0 when it may."""
        now = self.clock()
        times = self.failed.get(address)
        if not times:
            return 0
        while times and times[0] <= now - self.long[1]:
            times.popleft()
        waits = [0.0]
        for count, window in (self.short, self.long):
            recent = [t for t in times if t > now - window]
            if len(recent) >= count:  # the whole window again, from the last wrong one
                waits.append(recent[-1] + window - now)
        return max(0, int(-(-max(waits) // 1)))  # rounded up

    def fail(self, address: str) -> None:
        if address not in self.failed and len(self.failed) >= MAX_ADDRESSES:
            self.failed.pop(next(iter(self.failed)))
        self.failed.setdefault(address, deque(maxlen=self.long[0] + 1)).append(self.clock())

    def ok(self, address: str) -> None:
        self.failed.pop(address, None)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    candidate = hashlib.scrypt(
        password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32
    )
    return hmac.compare_digest(candidate.hex(), digest)


def set_password(database_url: str, password: str) -> None:
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO owner (id, password_hash) VALUES (1, %s)"
            " ON CONFLICT (id) DO UPDATE SET password_hash = excluded.password_hash,"
            " updated_at = now()",
            (hash_password(password),),
        )
        # A new password signs out every browser.
        conn.execute("DELETE FROM sessions")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def login(db, password: str) -> str | None:
    """Return a new session token, or None if the password is wrong."""
    async with db.connection() as conn:
        row = await (await conn.execute("SELECT password_hash FROM owner WHERE id = 1")).fetchone()
        if row is None or not await asyncio.to_thread(
            verify_password, password, row["password_hash"]
        ):
            return None
        token = secrets.token_urlsafe(32)
        await conn.execute(
            "INSERT INTO sessions (token_hash, expires_at) VALUES (%s, %s)",
            (_token_hash(token), datetime.now(UTC) + timedelta(days=SESSION_DAYS)),
        )
        await conn.execute("DELETE FROM sessions WHERE expires_at < now()")
    return token


async def session_valid(db, token: str | None) -> bool:
    if not token:
        return False
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT 1 FROM sessions WHERE token_hash = %s AND expires_at > now()",
                (_token_hash(token),),
            )
        ).fetchone()
    return row is not None


async def logout(db, token: str | None) -> None:
    if token:
        async with db.connection() as conn:
            await conn.execute("DELETE FROM sessions WHERE token_hash = %s", (_token_hash(token),))
