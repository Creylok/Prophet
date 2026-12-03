"""Plugins: programs from other repositories that add to Omniscient.

A plugin keeps its files in its own repository. It describes itself in a
manifest, `prophet-plugin.json`:

    {"id": "voice", "name": "Voice", "version": "0.3.0", "api_version": 1,
     "scopes": ["chat"], "script": "/omniscient.js", "connect": "/prophet/connect",
     "settings": {"type": "object", "properties": {...}}}

The owner adds a plugin in Settings → Plugins by its source, a folder in a
GitHub repository (prophet/plugin_sources.py reads the manifest and the
script from there), and the node that installs it; the plugin's server, if
it has one, is the manifest's `server`. The core checks the manifest in code, keeps it with a copy
of the script and its SHA-256, and makes the plugin a client key with the
manifest's scopes. The key is shown once, or handed to the server's
`connect` address by the browser.

The script runs in Omniscient with the owner's rights (owner's choice,
2026-11-02): only the owner adds a plugin, and Omniscient loads the copy
kept here, never the live file. When a check finds a changed manifest or
script at the source, it is kept as pending and the approved copy stays
until the owner approves the new one. Plugins added before sources by their
server's address are still read by the owner's browser there.

The core knows nothing about what a plugin does: only its manifest.
"""

import hashlib
import json
import re
from urllib.parse import urlsplit

import psycopg
from psycopg.types.json import Jsonb

from prophet import clients

API_VERSION = 1  # the newest version of Omniscient's `prophet` API
LIMIT = 30  # plugins at most
MANIFEST_BYTES = 64 * 1024
SCRIPT_BYTES = 2 * 2**20
FIELDS = {
    "id", "name", "version", "api_version", "description", "homepage",
    "scopes", "script", "connect", "settings", "run", "server",
}  # fmt: skip
PATH = re.compile(r"/[A-Za-z0-9._~/-]{0,199}")
SETTING = re.compile(r"[a-z][a-z0-9_]{0,39}")
SETTING_TYPES = {"string", "number", "integer", "boolean"}
SETTING_FIELDS = {
    "type", "title", "description", "default", "enum", "minimum", "maximum", "maxLength",
}  # fmt: skip
SETTINGS_MAX = 30


class PluginError(ValueError):
    pass


def check_address(address: str) -> str:
    """The plugin's address, without a trailing slash: http(s), a host, no more."""
    address = (address or "").strip().rstrip("/")
    try:
        parts = urlsplit(address)
        parts.port  # noqa: B018 - raises on a bad port
    except ValueError as exc:
        raise PluginError("the address is not a URL") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise PluginError("the address is http:// or https:// and a host")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise PluginError("the address has no user, query or fragment")
    if len(address) > 300:
        raise PluginError("the address is too long")
    return address


def _text(manifest: dict, key: str, limit: int, required: bool = False) -> str | None:
    value = manifest.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise PluginError(f"manifest: {key} is text of 1–{limit} characters")
    return value.strip()


def _path(manifest: dict, key: str) -> str | None:
    value = manifest.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not PATH.fullmatch(value) or ".." in value or "//" in value:
        raise PluginError(f"manifest: {key} is a path on the plugin's address, like /{key}.js")
    return value


def _setting(name: str, spec) -> dict:
    where = f"manifest: setting {name}"
    if not SETTING.fullmatch(name):
        raise PluginError(f"{where}: a name is lowercase letters, digits and _")
    if not isinstance(spec, dict) or spec.get("type") not in SETTING_TYPES:
        raise PluginError(f"{where}: type is one of {', '.join(sorted(SETTING_TYPES))}")
    unknown = sorted(set(spec) - SETTING_FIELDS)
    if unknown:
        raise PluginError(f"{where}: unknown {', '.join(unknown)}")
    kind = spec["type"]

    def fits(value) -> bool:
        return value_fits(spec, value)

    for key in ("title", "description"):
        if key in spec and (not isinstance(spec[key], str) or len(spec[key]) > 300):
            raise PluginError(f"{where}: {key} is text up to 300 characters")
    for key in ("minimum", "maximum"):
        if key in spec and (kind not in ("number", "integer") or not fits_number(spec[key])):
            raise PluginError(f"{where}: {key} is a number, for number or integer settings")
    if "maxLength" in spec:
        size = spec["maxLength"]
        if kind != "string" or isinstance(size, bool) or not isinstance(size, int):
            raise PluginError(f"{where}: maxLength is a whole number, for string settings")
        if not 1 <= size <= 2000:
            raise PluginError(f"{where}: maxLength is 1–2000")
    if "enum" in spec:
        options = spec["enum"]
        if not isinstance(options, list) or not 1 <= len(options) <= 50:
            raise PluginError(f"{where}: enum is a list of 1–50 values")
        if kind == "boolean" or not all(fits(v) for v in options):
            raise PluginError(f"{where}: every enum value is a {kind}")
    if "default" in spec:
        if not fits(spec["default"]) or ("enum" in spec and spec["default"] not in spec["enum"]):
            raise PluginError(f"{where}: the default does not fit the setting")
    return {k: spec[k] for k in SETTING_FIELDS if k in spec}


def value_fits(spec: dict, value) -> bool:
    """Whether a value fits a setting of a checked manifest."""
    kind = spec["type"]
    if kind == "string":
        ok = isinstance(value, str) and len(value) <= spec.get("maxLength", 2000)
    elif kind == "boolean":
        ok = isinstance(value, bool)
    elif not fits_number(value) or (kind == "integer" and not float(value).is_integer()):
        ok = False
    else:
        lo, hi = spec.get("minimum"), spec.get("maximum")
        ok = (lo is None or value >= lo) and (hi is None or value <= hi)
    return ok and ("enum" not in spec or value in spec["enum"])


def settings_now(manifest: dict, values: dict) -> dict:
    """The plugin's settings as they are now: the owner's values that still fit
    the approved manifest, else the manifest's defaults. A setting with neither
    is left out."""
    now = {}
    for name, spec in manifest.get("settings", {}).get("properties", {}).items():
        if name in values and value_fits(spec, values[name]):
            now[name] = values[name]
        elif "default" in spec:
            now[name] = spec["default"]
    return now


def fits_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float)


def _settings(manifest: dict) -> dict | None:
    settings = manifest.get("settings")
    if settings is None:
        return None
    if not isinstance(settings, dict) or settings.get("type") != "object":
        raise PluginError('manifest: settings is a JSON Schema with "type": "object"')
    unknown = sorted(set(settings) - {"type", "properties"})
    if unknown:
        raise PluginError(f"manifest: settings has unknown {', '.join(unknown)}")
    properties = settings.get("properties", {})
    if not isinstance(properties, dict) or len(properties) > SETTINGS_MAX:
        raise PluginError(f"manifest: settings.properties is an object of up to {SETTINGS_MAX}")
    return {
        "type": "object",
        "properties": {name: _setting(name, spec) for name, spec in properties.items()},
    }


def _server(manifest: dict) -> str | None:
    """Where the plugin's server listens once a node runs it, such as http://127.0.0.1:8791."""
    if "server" not in manifest:
        return None
    try:
        return check_address(manifest["server"] if isinstance(manifest["server"], str) else "")
    except PluginError as exc:
        raise PluginError(f"manifest: server: {exc}") from None


def _run(manifest: dict) -> dict | None:
    """How a node starts the plugin's server in its clone: {"command", "args"}."""
    if "run" not in manifest:
        return None
    run = manifest["run"]
    if not isinstance(run, dict) or set(run) - {"command", "args"}:
        raise PluginError('manifest: run is {"command": "...", "args": [...]}')
    command, args = run.get("command"), run.get("args", [])
    if not isinstance(command, str) or not 0 < len(command) <= 200 or "\0" in command:
        raise PluginError("manifest: run.command is a program, 1–200 characters")
    if (
        not isinstance(args, list)
        or len(args) > 50
        or not all(isinstance(a, str) and len(a) <= 500 and "\0" not in a for a in args)
    ):
        raise PluginError("manifest: run.args is a list of up to 50 texts")
    return {"command": command, "args": args}


def check_manifest(manifest) -> dict:
    """The manifest as the core keeps it, or PluginError saying what is wrong."""
    if not isinstance(manifest, dict):
        raise PluginError("the manifest is a JSON object")
    if len(json.dumps(manifest)) > MANIFEST_BYTES:
        raise PluginError(f"the manifest is over {MANIFEST_BYTES // 1024} KB")
    unknown = sorted(set(manifest) - FIELDS)
    if unknown:
        raise PluginError(f"manifest: unknown {', '.join(unknown)}")
    name = manifest.get("id")
    if not isinstance(name, str) or not clients.NAME.fullmatch(name):
        raise PluginError("manifest: id is 1–40 lowercase letters, digits and dashes")
    version = manifest.get("api_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise PluginError("manifest: api_version is a whole number from 1")
    if version > API_VERSION:
        raise PluginError(
            f"the plugin needs Omniscient API {version}; this Prophet has {API_VERSION}: update it"
        )
    scopes = manifest.get("scopes", [])
    if not isinstance(scopes, list) or not all(isinstance(s, str) for s in scopes):
        raise PluginError("manifest: scopes is a list")
    unknown = sorted(set(scopes) - set(clients.SCOPES))
    if unknown:
        raise PluginError(f"manifest: unknown scope {', '.join(unknown)}")
    homepage = _text(manifest, "homepage", 300)
    if homepage is not None:
        parts = urlsplit(homepage)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
            raise PluginError("manifest: homepage is an http:// or https:// link")
    kept = {
        "id": name,
        "name": _text(manifest, "name", 60, required=True),
        "version": _text(manifest, "version", 40, required=True),
        "api_version": version,
        "description": _text(manifest, "description", 300),
        "homepage": homepage,
        "scopes": [s for s in clients.SCOPES if s in scopes],
        "script": _path(manifest, "script"),
        "connect": _path(manifest, "connect"),
        "settings": _settings(manifest),
        "run": _run(manifest),
        "server": _server(manifest),
    }
    return {k: v for k, v in kept.items() if v is not None}


def check_script(manifest: dict, script: str | None) -> tuple[str | None, str | None]:
    """The script and its SHA-256, when the manifest names one."""
    if "script" not in manifest:
        if script:
            raise PluginError("the manifest names no script")
        return None, None
    if not isinstance(script, str) or not script.strip():
        raise PluginError(f"the script {manifest['script']} is empty or could not be read")
    if len(script.encode()) > SCRIPT_BYTES:
        raise PluginError(f"the script is over {SCRIPT_BYTES // 2**20} MB")
    return script, hashlib.sha256(script.encode()).hexdigest()


def _changes(old: dict, new: dict, old_sha: str | None, new_sha: str | None) -> dict:
    """What a new version changes, for the owner's approval."""
    return {
        "version": [old.get("version"), new.get("version")],
        "scopes_added": [s for s in new.get("scopes", []) if s not in old.get("scopes", [])],
        "scopes_removed": [s for s in old.get("scopes", []) if s not in new.get("scopes", [])],
        "script_changed": old_sha != new_sha,
        "settings_changed": old.get("settings") != new.get("settings"),
        "run_changed": old.get("run") != new.get("run"),
        "server_changed": old.get("server") != new.get("server"),
    }


def fingerprint(manifest: dict, sha: str | None) -> str:
    """One version of a plugin: its manifest and script together."""
    text = json.dumps(manifest, sort_keys=True) + "|" + (sha or "")
    return hashlib.sha256(text.encode()).hexdigest()


ROW = (
    "id, name, base_url, source, source_commit, install_node, manifest,"
    " script_sha256, client_key_id, enabled, pending_manifest, pending_sha256, pending_commit,"
    " update_seen, checked_at, check_error, settings, created_at, approved_at"
)


def _view(row: dict) -> dict:
    row["settings"] = settings_now(row["manifest"], row["settings"])
    pending = row.pop("pending_manifest")
    pending_sha = row.pop("pending_sha256")
    seen = row.pop("update_seen")
    pending_commit = row.pop("pending_commit")
    mark = pending is not None and fingerprint(pending, pending_sha)
    row["update"] = (
        None
        if pending is None
        else {
            "manifest": pending,
            "script_sha256": pending_sha,
            "fingerprint": mark,
            "later": seen == mark,  # the owner put this version off
            "commit": pending_commit,
            **_changes(row["manifest"], pending, row["script_sha256"], pending_sha),
        }
    )
    return row


async def all_plugins(db) -> list[dict]:
    async with db.connection() as conn:
        rows = await (
            await conn.execute(
                f"SELECT {ROW}, (SELECT k.hint FROM client_keys k"  # noqa: S608
                " WHERE k.id = client_key_id) AS key_hint FROM plugins ORDER BY name"
            )
        ).fetchall()
    return [_view(r) for r in rows]


async def _one(conn, plugin_id: int) -> dict | None:
    return await (
        await conn.execute(f"SELECT {ROW} FROM plugins WHERE id = %s", (plugin_id,))  # noqa: S608
    ).fetchone()


async def one(conn, plugin_id: int) -> dict | None:
    """One plugin as the owner's API shows it."""
    row = await _one(conn, plugin_id)
    return row and _view(row)


async def _key_for(db, name: str, scopes: list[str]) -> dict | None:
    if not scopes:
        return None
    try:
        return await clients.create(db, name, scopes)
    except clients.ClientError as exc:
        raise PluginError(
            f"a client key named {name} exists: revoke it in Settings → Clients first"
            if "exists" in str(exc)
            else str(exc)
        ) from exc


async def add(
    db,
    manifest,
    script: str | None,
    *,
    source: str,
    commit: str,
    install_node: str,
) -> dict:
    """Add an approved plugin read from its GitHub `source` at `commit`, to be
    installed on `install_node`. Its server's address is the manifest's
    `server`, if it has one. Returns {"plugin", "key"}: the key, if the plugin
    has scopes, is shown this once."""
    if not install_node:
        raise PluginError("choose the node that installs the plugin")
    manifest = check_manifest(manifest)
    address = manifest.get("server")
    script, sha = check_script(manifest, script)
    name = manifest["id"]
    async with db.connection() as conn:
        count = (await (await conn.execute("SELECT count(*) AS n FROM plugins")).fetchone())["n"]
        if count >= LIMIT:
            raise PluginError(f"at most {LIMIT} plugins")
        taken = await (
            await conn.execute("SELECT 1 FROM plugins WHERE name = %s", (name,))
        ).fetchone()
        if taken:
            raise PluginError(f"a plugin {name} is added already")
        known = await (
            await conn.execute("SELECT 1 FROM nodes WHERE name = %s", (install_node,))
        ).fetchone()
        if not known:
            raise PluginError(f"there is no node {install_node}")
    key = await _key_for(db, name, manifest["scopes"])
    try:
        async with db.connection() as conn:
            row = await (
                await conn.execute(
                    "INSERT INTO plugins (name, base_url, source, source_commit,"
                    " install_node, manifest, script, script_sha256, client_key_id, checked_at)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, now()) RETURNING id",
                    (
                        name,
                        address,
                        source,
                        commit,
                        install_node,
                        Jsonb(manifest),
                        script,
                        sha,
                        key and key["id"],
                    ),  # fmt: skip
                )
            ).fetchone()
            plugin = await _one(conn, row["id"])
    except psycopg.errors.UniqueViolation as exc:
        if key:
            await clients.revoke(db, key["id"])
        raise PluginError(f"a plugin {name} is added already") from exc
    return {"plugin": _view(plugin), "key": key and key["key"]}


async def found(
    db, plugin_id: int, manifest, script: str | None, commit: str | None = None
) -> dict | None:
    """What a check found at the plugin's source (or the browser at its old
    address) now. The same as the approved one clears any pending update; a
    different one waits for the owner as pending. Returns the plugin, or None
    if there is no such plugin."""
    manifest = check_manifest(manifest)
    script, sha = check_script(manifest, script)
    async with db.connection() as conn:
        plugin = await _one(conn, plugin_id)
        if plugin is None:
            return None
        if manifest["id"] != plugin["name"]:
            raise PluginError(
                f"the plugin there is now {manifest['id']}, not {plugin['name']}:"
                " remove it and add the new one"
            )
        same = manifest == plugin["manifest"] and sha == plugin["script_sha256"]
        await conn.execute(
            "UPDATE plugins SET pending_manifest = %s, pending_script = %s, pending_sha256 = %s,"
            " pending_commit = %s, update_seen = CASE WHEN %s THEN NULL ELSE update_seen END"
            " WHERE id = %s",
            (None if same else Jsonb(manifest), None if same else script,
             None if same else sha, None if same else commit, same, plugin_id),
        )  # fmt: skip
        return _view(await _one(conn, plugin_id))


async def approve(db, plugin_id: int, seen: str) -> dict | None:
    """Make the pending version the approved one. `seen` is the fingerprint of
    the version the owner looked at, so a newer one found meanwhile is not
    approved unseen. Returns {"plugin", "key"} (a key only when one was made now)."""
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT name, manifest, client_key_id, pending_manifest, pending_script,"
                " pending_sha256 FROM plugins WHERE id = %s",
                (plugin_id,),
            )
        ).fetchone()
    if row is None:
        return None
    if row["pending_manifest"] is None:
        raise PluginError("there is no new version to approve")
    if seen != fingerprint(row["pending_manifest"], row["pending_sha256"]):
        raise PluginError("the plugin changed again: look at the new version first")
    new = row["pending_manifest"]
    key, key_id = None, row["client_key_id"]
    if not new["scopes"] and key_id:
        await clients.revoke(db, key_id)
        key_id = None
    elif new["scopes"] and key_id:
        await clients.set_scopes(db, key_id, new["scopes"])
    elif new["scopes"]:
        key = await _key_for(db, row["name"], new["scopes"])
        key_id = key["id"]
    async with db.connection() as conn:
        await conn.execute(
            "UPDATE plugins SET manifest = pending_manifest, script = pending_script,"
            " script_sha256 = pending_sha256, client_key_id = %s, approved_at = now(),"
            " source_commit = coalesce(pending_commit, source_commit),"
            # Its server is where the new manifest says, if it says.
            " base_url = coalesce(pending_manifest->>'server', base_url),"
            " pending_manifest = NULL, pending_script = NULL, pending_sha256 = NULL,"
            " pending_commit = NULL, update_seen = NULL"
            " WHERE id = %s",
            (key_id, plugin_id),
        )
        plugin = await _one(conn, plugin_id)
    return {"plugin": _view(plugin), "key": key and key["key"]}


async def later(db, plugin_id: int, seen: str) -> dict | None:
    """The owner saw the pending version and puts it off: it stops asking for
    attention (the dot by Settings) until another version is found. It can
    still be approved. Returns the plugin, or None if there is no such plugin."""
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT pending_manifest, pending_sha256 FROM plugins WHERE id = %s", (plugin_id,)
            )
        ).fetchone()
        if row is None:
            return None
        if row["pending_manifest"] is None:
            raise PluginError("there is no new version to put off")
        if seen != fingerprint(row["pending_manifest"], row["pending_sha256"]):
            raise PluginError("the plugin changed again: look at the new version first")
        await conn.execute("UPDATE plugins SET update_seen = %s WHERE id = %s", (seen, plugin_id))
        return await one(conn, plugin_id)


async def waiting(conn) -> list[int]:
    """Plugins whose new version waits for the owner and was not put off."""
    rows = await (
        await conn.execute(
            "SELECT id, pending_manifest, pending_sha256, update_seen FROM plugins"
            " WHERE pending_manifest IS NOT NULL ORDER BY id"
        )
    ).fetchall()
    return [
        r["id"]
        for r in rows
        if r["update_seen"] != fingerprint(r["pending_manifest"], r["pending_sha256"])
    ]


async def set_enabled(db, plugin_id: int, enabled: bool) -> bool:
    async with db.connection() as conn:
        cur = await conn.execute(
            "UPDATE plugins SET enabled = %s WHERE id = %s", (enabled, plugin_id)
        )
    return cur.rowcount == 1


async def new_key(db, plugin_id: int) -> dict | None:
    """A new key for a plugin, for when its server never got the first one (it
    was not running yet when the owner added it) or lost it. Returns
    {"key", "plugin": {"name", "base_url", "manifest"}}, or None if there is no such plugin.
    PluginError when the plugin has no key (its manifest asks for no scopes)."""
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT name, base_url, manifest, client_key_id FROM plugins WHERE id = %s",
                (plugin_id,),
            )
        ).fetchone()
    if row is None:
        return None
    if not row["client_key_id"]:
        raise PluginError("this plugin has no key: its manifest asks for no scopes")
    key = await clients.renew(db, row["client_key_id"])
    if key is None:
        raise PluginError("this plugin's key is gone; remove the plugin and add it again")
    return {
        "key": key,
        "plugin": {"name": row["name"], "base_url": row["base_url"], "manifest": row["manifest"]},
    }


async def remove(db, plugin_id: int) -> bool:
    """Remove a plugin and revoke its key."""
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "DELETE FROM plugins WHERE id = %s RETURNING client_key_id", (plugin_id,)
            )
        ).fetchone()
    if row is None:
        return False
    if row["client_key_id"]:
        await clients.revoke(db, row["client_key_id"])
    return True


async def set_settings(db, plugin_id: int, values) -> dict | None:
    """Save the owner's settings; every value is checked against the manifest.
    Returns the settings as they are now, or None if there is no such plugin."""
    if not isinstance(values, dict):
        raise PluginError("settings are an object of name: value")
    async with db.connection() as conn:
        row = await (
            await conn.execute("SELECT manifest FROM plugins WHERE id = %s", (plugin_id,))
        ).fetchone()
        if row is None:
            return None
        specs = row["manifest"].get("settings", {}).get("properties", {})
        unknown = sorted(set(values) - set(specs))
        if unknown:
            raise PluginError(f"the plugin has no setting {', '.join(unknown)}")
        for name, value in values.items():
            if not value_fits(specs[name], value):
                raise PluginError(f"{name}: the value does not fit the setting")
        await conn.execute(
            "UPDATE plugins SET settings = %s WHERE id = %s", (Jsonb(values), plugin_id)
        )
    return settings_now(row["manifest"], values)


async def settings_of_key(db, key_id: int) -> dict | None:
    """The settings of the plugin whose key this is, for the plugin's own server."""
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT name, manifest, settings, enabled FROM plugins WHERE client_key_id = %s",
                (key_id,),
            )
        ).fetchone()
    if row is None:
        return None
    return {
        "plugin": row["name"],
        "enabled": row["enabled"],
        "settings": settings_now(row["manifest"], row["settings"]),
    }


async def script_of(db, name: str) -> tuple[str, str] | None:
    """The approved script of an enabled plugin and its SHA-256."""
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT script, script_sha256 FROM plugins"
                " WHERE name = %s AND enabled AND script IS NOT NULL",
                (name,),
            )
        ).fetchone()
    return (row["script"], row["script_sha256"]) if row else None


LOOPBACK = ("127.0.0.1", "localhost", "::1", "[::1]")


def on_its_node(address: str | None) -> bool:
    """Whether a plugin's server listens only on the machine that runs it
    (http://127.0.0.1:<port>): then Omniscient reaches it through the core and
    that node (`relay`), with no port or tunnel to it."""
    if not address:
        return False
    try:
        host = urlsplit(address).hostname
    except ValueError:
        return False
    return host in LOOPBACK


async def relay_target(db, name: str, hosts: dict[str, list[dict]]) -> tuple[str, str]:
    """(node, address) for passing Omniscient's request to an enabled plugin's
    server: the node online that runs it, its install node first."""
    async with db.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT base_url, install_node FROM plugins WHERE name = %s AND enabled", (name,)
            )
        ).fetchone()
    if row is None:
        raise PluginError("no such plugin on")
    if not on_its_node(row["base_url"]):
        raise PluginError("its server is not on a node's own address: call it directly")
    running = [h["node"] for h in hosts.get(name, []) if h.get("running")]
    if not running:
        raise PluginError("no node online runs its server now")
    node = row["install_node"] if row["install_node"] in running else running[0]
    return node, row["base_url"]
