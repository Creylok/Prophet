"""The owner's read-only GitHub tokens, for nodes to fetch private MCP servers.

Nodes take MCP servers only from GitHub, pinned by tag (`uvx --from
git+https://github.com/<owner>/<repo>@v1`). A fine-grained GitHub token
belongs to one owner (a user or an organization), so Settings keeps one
token per owner, plus at most one for any other owner (owner left empty).
Each token goes only to the machines the owner picked for it (Prophet_v2#266): a
leak on one machine then exposes only the repositories that machine needed.
A new token goes to none until the owner picks; a token set before machines
were picked (no "nodes" in its row) goes to every machine, as it did. The
core hands a machine its tokens when it joins (`POST /node/join`), each time
it connects, and at once when the owner changes a token or its machines (a
"settings" message on the WebSocket; a token left out is dropped). The node
gives a server only the token of the owner in its URL, and only for
github.com.

Tokens are stored encrypted with the vault key and never shown again:
Settings shows each owner and the token's last four characters.
"""

import logging
import re

from psycopg.types.json import Jsonb

from prophet.vault import Vault, VaultError

log = logging.getLogger("prophet.github_token")
KEY = "github_token"  # in `settings`: KEY for any owner, KEY:<owner> per owner
TOKEN = re.compile(r"[A-Za-z0-9_]{20,255}")  # classic (ghp_...) and fine-grained (github_pat_...)
OWNER = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")  # a GitHub user or organization


def _hint(token: str) -> str:
    prefix = next((p for p in ("github_pat_", "ghp_", "gho_", "ghs_") if token.startswith(p)), "")
    return f"{prefix}…{token[-4:]}"


def _key(owner: str) -> str:
    owner = owner.strip().lower()
    if owner and not OWNER.fullmatch(owner):
        raise ValueError("this does not look like a GitHub user or organization name")
    return f"{KEY}:{owner}" if owner else KEY


def is_token_key(key: str) -> bool:
    """Settings rows that GET /api/settings must never return."""
    return key == KEY or key.startswith(f"{KEY}:")


async def _rows(db):
    async with db.connection() as conn:
        rows = await (
            await conn.execute(
                "SELECT key, value, updated_at FROM settings"
                " WHERE key = %s OR key LIKE %s ORDER BY key",
                (KEY, f"{KEY}:%"),
            )
        ).fetchall()
    return [(r["key"].partition(":")[2], r) for r in rows]


async def status(db) -> dict:
    """Each owner with a token: {"tokens": [{owner, hint, updated_at}]}; "" is any owner."""
    tokens = [
        {
            "owner": owner,
            "hint": row["value"].get("hint"),
            "nodes": row["value"].get("nodes"),  # None: every machine (set before Prophet_v2#266)
            "updated_at": row["updated_at"],
        }
        for owner, row in await _rows(db)
    ]
    tokens.sort(key=lambda t: (t["owner"] == "", t["owner"]))  # "any owner" last
    return {"tokens": tokens}


async def write(
    db, vault: Vault, token: str, owner: str = "", nodes: list[str] | None = None
) -> dict:
    """Set an owner's token, its machines, or both. An empty token keeps the stored
    one (only the machines change); nodes None keeps the machines (none for a
    new token)."""
    key = _key(owner)
    token = token.strip()
    kept = dict(next((r["value"] for o, r in await _rows(db) if _key(o) == key), {}))
    if not token and not kept:
        raise ValueError("this does not look like a GitHub token")
    if token and not TOKEN.fullmatch(token):
        raise ValueError("this does not look like a GitHub token")
    new, value = not kept, kept
    if token:
        value.update(secret=vault.encrypt(token).decode(), hint=_hint(token))
    if nodes is not None:
        value["nodes"] = sorted({n.strip() for n in nodes if n.strip()})
    elif new:
        value["nodes"] = []  # a new token goes to no machine until the owner picks
    async with db.connection() as conn:
        await conn.execute(
            "INSERT INTO settings (key, value) VALUES (%s, %s)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
            (key, Jsonb(value)),
        )
    return await status(db)


async def clear(db, owner: str = "") -> dict:
    async with db.connection() as conn:
        await conn.execute("DELETE FROM settings WHERE key = %s", (_key(owner),))
    return await status(db)


async def read_all(db, vault: Vault, node: str | None = None) -> dict[str, str]:
    """The tokens themselves, by owner ("" for any owner); with `node`, only
    those that machine may have."""
    tokens = {}
    for owner, row in await _rows(db):
        allowed = row["value"].get("nodes")
        if node is not None and allowed is not None and node not in allowed:
            continue
        try:
            tokens[owner] = vault.decrypt(row["value"]["secret"].encode())
        except VaultError:
            log.warning(
                "the GitHub token for %s cannot be decrypted with this vault key: enter it again",
                owner or "any owner",
            )
    return tokens


def for_nodes(tokens: dict[str, str]) -> dict:
    """The fields a node gets at join and on connect. `github_token` (any owner)
    stays for nodes from before tokens per owner."""
    return {"github_tokens": tokens, "github_token": tokens.get("")}
