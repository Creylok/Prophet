"""Keys for clients: programs that talk to Prophet for the owner.

A client is anything outside the core that chats with Prophet or starts its
work: a voice plugin, another model over MCP, a script. Each one lives in
its own repository and gets a key from Settings → Clients. The core knows
nothing about what a client is; it only checks the key and its scopes.

A key is random; the database keeps only its SHA-256 and its last four
characters (to recognise it in Settings). The key's name is the channel of
the client's messages, "client:<name>", next to "web" and "telegram".

Scopes are checked in code, never by asking a model:
- chat: send messages to Prophet's chats, read them, answer its questions,
  stop a run it started;
- tasks: start tasks, read them, cancel them;
- goals: start goals and read them;
- memory: put texts into long-term memory (a messenger's messages, mail) and
  take them out again; only the client's own texts.
Settings, sources, models, nodes, approvals and the vault are never open to
a key, whatever its scopes.
"""

import hashlib
import re
import secrets

import psycopg

SCOPES = {
    "chat": "Chat with Prophet and answer its questions",
    "tasks": "Start, read and cancel tasks",
    "goals": "Start and read goals",
    "memory": "Put texts into long-term memory and take its own out",
}
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
PREFIX = "pk_"
LIMIT = 50  # keys at most; a client per program, not per request


class ClientError(ValueError):
    pass


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def channel(client: dict) -> str:
    return f"client:{client['name']}"


def _check_scopes(scopes: list[str]) -> list[str]:
    if not scopes:
        raise ClientError("choose at least one scope")
    unknown = sorted(set(scopes) - set(SCOPES))
    if unknown:
        raise ClientError(f"unknown scope: {', '.join(unknown)}")
    return [s for s in SCOPES if s in scopes]


async def create(db, name: str, scopes: list[str]) -> dict:
    """A new key. The returned "key" is the only time anyone sees it."""
    name = name.strip().lower()
    if not NAME.fullmatch(name):
        raise ClientError("a name is 1–40 lowercase letters, digits and dashes")
    scopes = _check_scopes(scopes)
    key = PREFIX + secrets.token_urlsafe(32)
    async with db.connection() as conn:
        count = (await (await conn.execute("SELECT count(*) AS n FROM client_keys")).fetchone())[
            "n"
        ]
        if count >= LIMIT:
            raise ClientError(f"at most {LIMIT} keys")
        try:
            row = await (
                await conn.execute(
                    "INSERT INTO client_keys (name, key_hash, hint, scopes)"
                    " VALUES (%s, %s, %s, %s) RETURNING id, name, hint, scopes, created_at",
                    (name, _hash(key), key[-4:], scopes),
                )
            ).fetchone()
        except psycopg.errors.UniqueViolation as exc:
            raise ClientError("a key with this name exists") from exc
    return {**row, "key": key}


async def all_keys(db) -> list[dict]:
    async with db.connection() as conn:
        return await (
            await conn.execute(
                "SELECT id, name, hint, scopes, created_at, last_used_at"
                " FROM client_keys ORDER BY name"
            )
        ).fetchall()


async def set_scopes(db, key_id: int, scopes: list[str]) -> bool:
    scopes = _check_scopes(scopes)
    async with db.connection() as conn:
        cur = await conn.execute(
            "UPDATE client_keys SET scopes = %s WHERE id = %s", (scopes, key_id)
        )
    return cur.rowcount == 1


async def renew(db, key_id: int) -> str | None:
    """A new key for the same client: its scopes, its channel and what it put
    into memory stay; the old key stops working. None if there is no such key."""
    key = PREFIX + secrets.token_urlsafe(32)
    async with db.connection() as conn:
        cur = await conn.execute(
            "UPDATE client_keys SET key_hash = %s, hint = %s WHERE id = %s",
            (_hash(key), key[-4:], key_id),
        )
    return key if cur.rowcount == 1 else None


async def revoke(db, key_id: int) -> bool:
    """Delete a key: the client is shut out on its next request."""
    async with db.connection() as conn:
        cur = await conn.execute("DELETE FROM client_keys WHERE id = %s", (key_id,))
    return cur.rowcount == 1


async def check(db, key: str | None) -> dict | None:
    """The client of this key ({id, name, scopes}), or None for a wrong key."""
    if not key or not key.startswith(PREFIX) or len(key) > 200:
        return None
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT id, name, scopes, last_used_at < now() - interval '1 minute'"
                " OR last_used_at IS NULL AS stale FROM client_keys WHERE key_hash = %s",
                (_hash(key),),
            )
        ).fetchone()
        if row is None:
            return None
        if row.pop("stale"):  # write at most once a minute, not on every request
            await conn.execute(
                "UPDATE client_keys SET last_used_at = now() WHERE id = %s", (row["id"],)
            )
    return row


def bearer(authorization: str | None) -> str | None:
    """The key in an `Authorization: Bearer <key>` header."""
    scheme, _, key = (authorization or "").partition(" ")
    return key.strip() if scheme.lower() == "bearer" else None
