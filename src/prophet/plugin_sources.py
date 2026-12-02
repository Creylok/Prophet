"""Where a plugin comes from: a folder in a GitHub repository.

The owner adds a plugin in Settings → Plugins by its GitHub address,
`https://github.com/<owner>/<repo>` for the repository's root on its default
branch or `.../tree/<branch or tag>/<folder>` for a folder in it (a plugin
often keeps its files in `src/<package>/`), and the node that installs it.

The folder holds `prophet-plugin.json`; the manifest's `script` is a path in
that same folder. The core reads GitHub over HTTPS, with the owner's GitHub
token for that owner when Settings has one (so private repositories work).
The owner's browser does not read the plugin, so the plugin's server needs
no CORS for it.

A source is read at one commit: the branch or tag is turned into its commit
first, and the files are read at that commit. The approved version keeps its
commit, so the node (`install_node`) clones the repository into
~/Prophet/Plugins/<id> at exactly what the owner approved, and moves it only when
the owner approves another version.

Every few minutes (`plugin_check_minutes`, a day unless the owner sets
another; 0 never) the Watcher reads the sources of the enabled plugins again.
A changed one waits for the owner as a new version (plugins.found): until
then Omniscient keeps the approved copy. The owner may put a new version off
("Later"): it stops asking for attention until another version comes.
"""

import asyncio
import json
import logging
import re

import httpx
from psycopg.types.json import Jsonb

from prophet import github_token, plugins

log = logging.getLogger("prophet.plugin_sources")
MANIFEST = "prophet-plugin.json"
SETTING = "plugin_check_minutes"
DEFAULT_MINUTES = 24 * 60  # a day (owner's choice, 2026-11-06)
MAX_MINUTES = 7 * 24 * 60
LOOP_SECONDS = 60.0
READ_TIMEOUT = 30.0
GITHUB = re.compile(
    r"https://github\.com/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))"
    r"/(?P<repo>[A-Za-z0-9._-]{1,100})"
    r"(?:/(?:tree|blob)/(?P<ref>[A-Za-z0-9._-]{1,100})(?P<dir>(?:/[A-Za-z0-9._~-]{1,100}){0,20}))?"
)
RAW = "https://raw.githubusercontent.com"
API = "https://api.github.com"
COMMIT = re.compile(r"[0-9a-f]{40}")


class SourceError(plugins.PluginError):
    pass


def _github(text: str) -> dict:
    text = text.removesuffix("/")
    if text.endswith("/" + MANIFEST):  # a link to the manifest itself
        text = text.removesuffix("/" + MANIFEST)
    m = GITHUB.fullmatch(text)
    if not m:
        raise SourceError(
            "a GitHub address is https://github.com/<owner>/<repo>, or"
            " .../tree/<branch or tag>/<folder> for a folder in it"
        )
    repo = m["repo"].removesuffix(".git")
    folder = (m["dir"] or "").strip("/")
    if repo in (".", "..") or ".." in folder.split("/"):
        raise SourceError("the GitHub address has no . or .. in it")
    ref = m["ref"]
    canonical = f"https://github.com/{m['owner']}/{repo}"
    if ref:
        canonical += f"/tree/{ref}" + (f"/{folder}" if folder else "")
    return {
        "source": canonical,
        "owner": m["owner"],
        "repo": repo,
        "ref": ref or "HEAD",
        "folder": folder,
    }


def parse(source) -> dict:
    """The owner's GitHub address, checked."""
    source = (source or "").strip() if isinstance(source, str) else ""
    if not source:
        raise SourceError("give the plugin's GitHub address")
    if len(source) > 500:
        raise SourceError("the address is too long")
    if not source.startswith(("https://github.com/", "http://github.com/", "github.com/")):
        raise SourceError("a plugin comes from GitHub: https://github.com/<owner>/<repo>")
    return _github("https://" + source.split("://", 1)[-1])


def _script_path(manifest: dict) -> str | None:
    path = manifest.get("script")
    return path if isinstance(path, str) else None


class Reader:
    """Reads a plugin's manifest and script from its source."""

    def __init__(self, db, vault, transport: httpx.AsyncBaseTransport | None = None):
        self.db, self.vault = db, vault
        self.transport = transport

    async def read(self, source) -> dict:
        """{"source", "commit", "manifest", "script", "script_sha256", "fingerprint"},
        with the manifest and the script checked as plugins.add checks them."""
        where = parse(source)
        manifest, script, commit = await self._github(where)
        manifest = plugins.check_manifest(manifest)
        script, sha = plugins.check_script(manifest, script)
        return {
            "source": where["source"],
            "commit": commit,
            "manifest": manifest,
            "script": script,
            "script_sha256": sha,
            "fingerprint": plugins.fingerprint(manifest, sha),
        }

    async def _token(self, owner: str) -> str | None:
        if self.vault is None:
            return None
        tokens = await github_token.read_all(self.db, self.vault)
        tokens = {k.lower(): v for k, v in tokens.items()}
        return tokens.get(owner.lower()) or tokens.get("")

    async def _github(self, where: dict) -> tuple[object, str | None, str]:
        token = await self._token(where["owner"])
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        private = (
            ""
            if token
            else f"; a private repository needs a GitHub token for {where['owner']}"
            " (Settings → GitHub)"
        )
        async with httpx.AsyncClient(
            transport=self.transport, timeout=READ_TIMEOUT, headers=headers, follow_redirects=True
        ) as http:
            repo = f"{where['owner']}/{where['repo']}"
            url = f"{API}/repos/{repo}/commits/{where['ref']}"
            try:
                r = await http.get(url, headers={"Accept": "application/vnd.github.sha"})
            except httpx.HTTPError as exc:
                raise SourceError(f"could not reach GitHub: {exc}") from None
            if r.status_code in (404, 422):
                raise SourceError(f"no {where['ref']} in github.com/{repo}{private}")
            commit = r.text.strip()
            if not r.is_success or not COMMIT.fullmatch(commit):
                raise SourceError(
                    f"GitHub did not give the commit of {where['ref']}: {r.status_code}"
                )
            base = f"{RAW}/{repo}/{commit}"
            if where["folder"]:
                base += "/" + where["folder"]

            async def get(path: str, limit: int, what: str) -> str:
                url = f"{base}/{path}"
                try:
                    r = await http.get(url)
                except httpx.HTTPError as exc:
                    raise SourceError(f"could not read {url}: {exc}") from None
                if r.status_code == 404:
                    raise SourceError(f"no {what} at {url}")
                if not r.is_success:
                    raise SourceError(f"{what}: {r.status_code} at {url}")
                if len(r.content) > limit:
                    raise SourceError(f"the {what} is over {limit // 1024} KB")
                return r.content.decode("utf-8", errors="replace")

            text = await get(MANIFEST, plugins.MANIFEST_BYTES, MANIFEST)
            manifest = _json(text)
            path = _script_path(manifest) if isinstance(manifest, dict) else None
            script = None
            if path and plugins.PATH.fullmatch(path) and ".." not in path and "//" not in path:
                script = await get(path.lstrip("/"), plugins.SCRIPT_BYTES, "script")
        return manifest, script, commit


def _json(text: str):
    try:
        return json.loads(text)
    except ValueError:
        raise SourceError(f"{MANIFEST} is not JSON") from None


# ---- how often: the owner's setting ---------------------------------------------


async def check_minutes(conn) -> int:
    row = await (
        await conn.execute("SELECT value FROM settings WHERE key = %s", (SETTING,))
    ).fetchone()
    value = row and row["value"]
    return value if type(value) is int and 0 <= value <= MAX_MINUTES else DEFAULT_MINUTES


async def set_check_minutes(conn, minutes) -> int:
    if type(minutes) is not int or not 0 <= minutes <= MAX_MINUTES:
        raise ValueError(f"minutes: a whole number from 0 (never) to {MAX_MINUTES}")
    await conn.execute(
        "INSERT INTO settings (key, value) VALUES (%s, %s)"
        " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
        (SETTING, Jsonb(minutes)),
    )
    return minutes


# ---- checks ---------------------------------------------------------------------


class Watcher:
    """Reads the enabled plugins' sources again when they are due."""

    def __init__(self, db, reader: Reader):
        self.db, self.reader = db, reader
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def shutdown(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _loop(self) -> None:
        while True:
            try:
                await self.check_due()
            except Exception:  # one bad round must not stop the checks
                log.exception("plugin checks failed")
            await asyncio.sleep(LOOP_SECONDS)

    async def check_due(self) -> list[int]:
        """Check the plugins due now; returns their ids."""
        async with self.db.connection() as conn:
            minutes = await check_minutes(conn)
            if not minutes:
                return []
            rows = await (
                await conn.execute(
                    "SELECT id FROM plugins WHERE enabled AND source IS NOT NULL"
                    " AND (checked_at IS NULL OR checked_at <= now() - make_interval(mins => %s))"
                    " ORDER BY id",
                    (minutes,),
                )
            ).fetchall()
        for row in rows:
            await self.check(row["id"])
        return [r["id"] for r in rows]

    async def check(self, plugin_id: int) -> dict | None:
        """Read one plugin's source now. A version that differs from the approved
        one is kept as pending; what went wrong is kept as check_error."""
        async with self.db.connection() as conn:
            row = await (
                await conn.execute("SELECT source FROM plugins WHERE id = %s", (plugin_id,))
            ).fetchone()
        if row is None:
            return None
        if row["source"] is None:
            raise SourceError(
                "this plugin was added by its server's address: add it again from GitHub"
            )
        error = None
        try:
            got = await self.reader.read(row["source"])
            await plugins.found(self.db, plugin_id, got["manifest"], got["script"], got["commit"])
        except plugins.PluginError as exc:
            error = str(exc)
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE plugins SET check_error = %s, checked_at = now() WHERE id = %s",
                (error, plugin_id),
            )
            return await plugins.one(conn, plugin_id)
