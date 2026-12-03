"""prophet-node: offers a machine's tools to the Prophet core.

The node keeps one outbound WebSocket to the core, so the machine needs
no open ports. Its tools are its MCP servers, listed in the local config
file, plus a built-in `info` and reading files in folders the owner
granted (`files.py`). Secrets for those servers (a ClickHouse
password, say) stay in this file on this machine and never reach the
core.

Databases (ClickHouse, PostgreSQL) are Sources in the core: the core sends
the connection with each query (`source_query`), so the node's own config
holds no database section.

Config (`~/.config/prophet-node/config.json`, written by `join`):

    {
      "core": "http://192.168.1.10:8770",
      "name": "mac",
      "token": "...",
      "github_tokens": {"acme": "...", "": "..."},  # from the core at join and on each
                                 # connect, by GitHub owner ("" = any other owner)
      "mcp_servers": {
        "clickhouse": {"command": "uvx", "args": ["mcp-clickhouse"], "env": {...}},
        "docs": {"url": "http://127.0.0.1:9000/mcp"}
      },
      "plugins": {  # plugin servers run while the core is there (plugins.py)
        "hello": {"command": "python3", "args": ["examples/plugin/server.py"]}
      }
    }
"""

import asyncio
import base64
import hashlib
import importlib.util
import json
import logging
import os
import platform
import re
import signal
from contextlib import AsyncExitStack, suppress
from importlib import metadata
from pathlib import Path

import httpx
import websockets
from websockets.asyncio.client import connect

from prophet_node import build_id, commands, files, images, metrics, places, update
from prophet_node.plugins import Plugins

log = logging.getLogger("prophet_node")
METRICS_EVERY = 5.0  # seconds between load reports to the core
MAX_REPLY = 8 * 2**20  # bytes; the core accepts WebSocket messages up to 16 MiB
PLUGIN_BODY_MAX = 4 * 2**20  # bytes each way between Omniscient and a plugin's server
PLUGIN_HTTP_TIMEOUT = 50.0  # seconds; the core waits a little longer
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def loopback_url(address, path) -> str:
    """A plugin's address on this machine (http://127.0.0.1:<port>) and a path on it."""
    parts = httpx.URL(address) if isinstance(address, str) else None
    if parts is None or parts.scheme not in ("http", "https") or parts.host not in LOOPBACK:
        raise RuntimeError("a plugin's server is passed on only at a loopback address")
    if parts.path not in ("", "/") or parts.query or parts.userinfo:
        raise RuntimeError("the plugin's address is a scheme, a host and a port")
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        raise RuntimeError("path: starts with one /")
    if any(c in path for c in "#\\\r\n") or len(path) > 2000:
        raise RuntimeError("path: no #, backslash or line breaks, up to 2000 characters")
    return str(address).rstrip("/") + path


NAME = re.compile(r"[^A-Za-z0-9_-]")
SOURCE_KINDS = ("clickhouse", "postgres", "mssql", "files")  # the sources this node can query


def source_kinds() -> list[str]:
    """The kinds this node offers: "files" needs DuckDB, which 32-bit ARM lacks."""
    has_duckdb = importlib.util.find_spec("duckdb") is not None
    return [k for k in SOURCE_KINDS if k != "files" or has_duckdb]


# What the core may write into mcp_servers (`_mcp_set`): a catalog server only.
MCP_NAME = re.compile(r"^[a-z][a-z0-9_]{0,23}$")
CATALOG_SOURCE = re.compile(
    r"^git\+https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+$"
)
SCRIPT = re.compile(r"^[a-z][a-z0-9-]{0,63}$")
ENV_KEY = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def data_dir() -> Path:
    return Path(os.environ.get("PROPHET_NODE_DATA", "~/.local/share/prophet-node")).expanduser()


def config_path() -> Path:
    return Path(
        os.environ.get("PROPHET_NODE_CONFIG", "~/.config/prophet-node/config.json")
    ).expanduser()


def load_config(path: Path | None = None) -> dict:
    path = path or config_path()
    if not path.exists():
        raise SystemExit(f"no {path}: run `prophet-node join <core address> <code>` first")

    def no_repeats(pairs):
        keys = [k for k, _ in pairs]
        if repeated := sorted({k for k in keys if keys.count(k) > 1}):
            # JSON keeps the last of a repeated key, silently losing the first.
            raise SystemExit(f"{path}: the key {repeated[0]!r} appears twice: keep one")
        return dict(pairs)

    try:
        return json.loads(path.read_text(), object_pairs_hook=no_repeats)
    except json.JSONDecodeError as exc:
        # The message names the place, never the content (the file holds tokens).
        raise SystemExit(
            f"{path} is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}."
            " Check with: python3 -m json.tool " + str(path)
        ) from None


def save_config(config: dict, path: Path | None = None) -> None:
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    tmp.chmod(0o600)  # holds the node token and MCP secrets
    tmp.replace(path)


def join(core: str, code: str, path: Path | None = None, transport=None) -> str:
    core = core.rstrip("/")
    path = path or config_path()
    # Read the config before spending the code: the core replaces this machine's
    # token at join, so a join that cannot save the new one locks the node out.
    config = load_config(path) if path.exists() else {"mcp_servers": {}}
    with httpx.Client(transport=transport, timeout=15) as client:
        response = client.post(f"{core}/node/join", json={"code": code})
    if response.status_code != 200:
        raise SystemExit("the code is wrong or expired: create a new one in Omniscient")
    body = response.json()
    config.update(core=core, name=body["name"], token=body["token"])
    # The owner's read-only GitHub tokens from the core, for private MCP servers.
    set_github_tokens(config, tokens_from_core(body))
    save_config(config, path)
    return body["name"]


def tokens_from_core(message: dict) -> dict[str, str]:
    """GitHub tokens by owner from a join answer or a settings message; a core
    from before tokens per owner sends one token for any owner."""
    tokens = message.get("github_tokens")
    if isinstance(tokens, dict):
        return {str(k).lower(): v for k, v in tokens.items() if isinstance(v, str) and v}
    return {"": message["github_token"]} if message.get("github_token") else {}


def github_tokens(config: dict) -> dict[str, str]:
    """This node's GitHub tokens by owner, also from a config written before tokens per owner."""
    if isinstance(config.get("github_tokens"), dict):
        return config["github_tokens"]
    return {"": config["github_token"]} if config.get("github_token") else {}


def set_github_tokens(config: dict, tokens: dict[str, str]) -> None:
    config.pop("github_token", None)
    if tokens:
        config["github_tokens"] = tokens
    else:
        config.pop("github_tokens", None)


GITHUB_OWNER = re.compile(r"github\.com[/:]([A-Za-z0-9][A-Za-z0-9-]*)/")


def github_env(spec: dict, tokens: dict[str, str]) -> dict | None:
    """The env for a stdio MCP server: the spec's own, plus GitHub access for git
    when the server is fetched from github.com (`uvx --from git+https://github.com/<owner>/...`).

    The server gets the token of the owner in its URL, or else the one for any
    owner. It goes to git as an HTTP header for https://github.com/<owner>/ only,
    through git's environment config, so it is never written to disk or put in
    a URL, and never sent to another owner's repositories.
    """
    env = spec.get("env")
    words = [spec.get("command", ""), *spec.get("args", [])]
    owner = next((m.group(1) for w in words if (m := GITHUB_OWNER.search(str(w)))), None)
    token = owner and (tokens.get(owner.lower()) or tokens.get(""))
    if not token:
        return env
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        **(env or {}),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"http.https://github.com/{owner}/.extraheader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {auth}",
        "GIT_TERMINAL_PROMPT": "0",
    }


def _version() -> str:
    """This node's release, without the build id the core's package adds."""
    try:
        return metadata.version("prophet-node").split("+")[0]
    except metadata.PackageNotFoundError:
        return ""


def _info() -> dict:
    return {
        "hostname": platform.node(),
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "addresses": metrics.addresses(),
        "build": build_id(),
        "version": _version(),
        "sandbox": commands.sandbox(),  # None: commands never run here
    }


async def _builtin_info(args: dict) -> dict:
    return _info()


async def _command(args: dict) -> dict:
    try:
        return await commands.run(args)
    except commands.CommandError as exc:
        raise RuntimeError(str(exc)) from None


def _in_thread(work):
    async def run(args: dict) -> dict:
        try:
            return await asyncio.to_thread(work, args)
        except files.FileError as exc:
            raise RuntimeError(str(exc)) from None

    return run


class Node:
    """The tools of this machine and the link to the core."""

    def __init__(self, config: dict, clickhouse_transport=None, config_file: Path | None = None):
        self.config = config
        self.config_file = config_file  # where settings from the core are saved
        self._failed: dict[str, dict] = {}  # MCP servers that did not start, to try again
        self._mcp_errors: dict[str, str] = {}  # why each of them did not start
        self._settings_lock = asyncio.Lock()
        self._settings: asyncio.Task | None = None
        self._plugins_task: asyncio.Task | None = None
        self._clickhouse_transport = clickhouse_transport  # for tests of sources
        self.tools: dict[str, dict] = {}  # name -> {description, parameters, run}
        self._stack = AsyncExitStack()
        self._calls: dict[int, asyncio.Task] = {}
        # Work the core asks for that the model never sees: queries on a data
        # source defined in Omniscient, with its connection sent by the core.
        self.internal = {
            "source_query": self._source_query,
            # Files in folders the owner granted; the core sends the folder with each call.
            "files_stat": _in_thread(files.stat),
            "files_list": _in_thread(files.listing),
            "files_read": _in_thread(files.read),
            "files_search": _in_thread(files.search),
            # Only in folders granted for writing: make folders, create and change text files.
            "files_mkdir": _in_thread(files.make_folder),
            "files_write": _in_thread(files.write),
            # Whole files the core passes on, in pieces (Telegram, both ways).
            "files_put": _in_thread(files.put),
            "files_get": _in_thread(files.get),
            # A picture made small for a model to look at (images.py).
            "files_image": _in_thread(images.image),
            # Shell commands in a granted folder, in the system's sandbox (commands.py).
            "files_run": _command,
            # The owner's Update button: install the core's node package, then restart.
            "node_update": self._update,
            # The owner's form on Nodes: add, change or remove a catalog MCP server.
            "node_mcp_set": self._mcp_set,
            # A file an acting MCP tool would attach (mail_send's `attachments`), from
            # that server's shared folder: on the owner's approval card, to look at first.
            "mcp_attachment": self._attachment,
            # Omniscient's panel of a plugin this node runs, passed on to its server
            # on this machine, so the browser needs no port or tunnel to it.
            "plugin_http": self._plugin_http,
        }
        self._sources: dict[str, object] = {}  # connection digest -> ClickHouse or Postgres
        # Plugin servers: their env is the config's, plus GitHub access for uvx and
        # the core's address (PROPHET_URL), so a plugin needs no setting for it.
        self.plugins = Plugins(
            config.get("plugins"),
            lambda spec: {
                **(github_env(spec, github_tokens(self.config)) or {}),
                "PROPHET_URL": str(self.config.get("core", "")),
            },
            # Cloning a plugin into ~/Prophet/Plugins: the token of its repository's owner.
            lambda repo: github_env({"args": [repo]}, github_tokens(self.config)) or {},
        )

    async def __aenter__(self):
        self.tools["info"] = {
            "description": "About this machine: name, OS, CPUs.",
            "parameters": {"type": "object", "properties": {}, "required": []},
            "run": _builtin_info,
            "reads": True,
        }
        if self.config.get("clickhouse"):
            log.warning(
                "the clickhouse section of the config is no longer used:"
                " add the database in Omniscient, Sources"
            )
        for server, spec in (self.config.get("mcp_servers") or {}).items():
            try:
                await self._add_mcp(server, spec)
            except Exception as exc:  # one broken server must not stop the node
                log.error("MCP server %s failed to start: %s", server, exc)
                self._failed[server] = spec
                self._mcp_errors[server] = f"{type(exc).__name__}: {exc}"[:300]
        return self

    async def apply_settings(self, message: dict, send) -> None:
        """The core's settings, sent on every connect: changed GitHub tokens are
        saved, and servers that failed to start are tried again with them."""
        async with self._settings_lock:
            await self._apply_settings(message, send)

    async def _apply_settings(self, message: dict, send) -> None:
        tokens = tokens_from_core(message)
        if tokens == github_tokens(self.config):
            return
        set_github_tokens(self.config, tokens)
        if self.config_file is not None:
            save_config(self.config, self.config_file)
        log.info(
            "GitHub tokens from the core: %s",
            ", ".join(o or "any owner" for o in sorted(tokens)) or "none",
        )
        if not tokens or not self._failed:
            return
        before = len(self.tools)
        for server, spec in list(self._failed.items()):
            try:
                await self._add_mcp(server, spec)
            except Exception as exc:
                log.error("MCP server %s failed to start: %s", server, exc)
            else:
                del self._failed[server]
                self._mcp_errors.pop(server, None)
                log.info("MCP server %s started", server)
        if len(self.tools) != before:
            try:
                await send(json.dumps(self.hello(), ensure_ascii=False))
            except websockets.ConnectionClosed:
                pass  # the next connect says hello with them anyway

    async def __aexit__(self, *exc):
        await self.plugins.close()
        for ch in self._sources.values():
            await ch.close()
        await self._stack.aclose()

    async def _add_mcp(self, server: str, spec: dict) -> None:
        from mcp import Client, StdioServerParameters

        if "url" in spec:
            target = spec["url"]
        elif "server" in spec:  # an in-process MCPServer, for tests
            target = spec["server"]
        else:
            # The shared folder is ~/Prophet/Files unless the server's env sets its own.
            target = StdioServerParameters(
                command=spec["command"],
                args=spec.get("args", []),
                env={
                    "PROPHET_FILES": str(places.files_dir()),
                    **(github_env(spec, github_tokens(self.config)) or {}),
                },
            )
        client = await self._stack.enter_async_context(Client(target))
        listed = await client.list_tools()
        for tool in listed.tools:
            name = NAME.sub("_", f"{server}_{tool.name}")[:64]

            async def run(args, client=client, tool_name=tool.name):
                result = await client.call_tool(tool_name, args)
                if getattr(result, "is_error", False):
                    raise RuntimeError(_text(result) or "tool error")
                if getattr(result, "structured_content", None) is not None:
                    return result.structured_content
                return _text(result)

            self.tools[name] = {
                "description": tool.description or "",
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
                "run": run,
                "server": server,  # the Nodes page groups a node's tools by it
            }

    def shared_folder(self, tool: str) -> Path:
        """The shared folder of the MCP server that offers `tool`: its PROPHET_FILES,
        or ~/Prophet/Files (which the node gives the servers it starts)."""
        known = self.tools.get(tool) if isinstance(tool, str) else None
        server = known.get("server") if known else None
        spec = (self.config.get("mcp_servers") or {}).get(server) if server else None
        if spec is None:
            raise RuntimeError(f"no MCP server here offers {tool!r}")
        folder = (spec.get("env") or {}).get("PROPHET_FILES")
        return Path(os.path.expanduser(str(folder))) if folder else places.files_dir()

    async def _attachment(self, args: dict) -> dict:
        """One file in an MCP server's shared folder, by a plain name: with `stat`,
        whether it is there, its size and time; else a piece of it (files.get)."""
        name = args.get("name")
        if not isinstance(name, str) or not name.strip() or "/" in name or name in (".", ".."):
            raise RuntimeError("name: a file name in the shared folder")
        root = self.shared_folder(args.get("tool"))
        if args.get("stat"):
            try:
                _, target = files.inside(str(root), name)
            except files.FileError as exc:
                if (root / name).exists() or (root / name).is_symlink():
                    raise RuntimeError(str(exc)) from None
                return {"name": name, "folder": str(root), "exists": False}
            if not target.is_file():
                return {"name": name, "folder": str(root), "exists": False}
            st = target.stat()
            return {
                "name": name,
                "folder": str(root),
                "exists": True,
                "size": st.st_size,
                "modified": int(st.st_mtime),
            }
        piece = {"root": str(root), "path": name, "offset": args.get("offset") or 0}
        try:
            return await asyncio.to_thread(files.get, piece)
        except files.FileError as exc:
            raise RuntimeError(str(exc)) from None

    async def _plugin_http(self, args: dict) -> dict:
        """One request of Omniscient to a plugin's server on this machine.

        Only a plugin this node runs, only at a loopback address, with the core's
        address as the Origin (the one the plugin allows: its PROPHET_URL). The
        body goes both ways as base64 and is never kept or logged."""
        name = args.get("plugin")
        if not isinstance(name, str) or not self.plugins.state().get(name, {}).get("running"):
            raise RuntimeError(f"plugin {name!r} does not run on this node")
        url = loopback_url(args.get("address"), args.get("path"))
        method = str(args.get("method") or "GET").upper()
        if method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
            raise RuntimeError(f"method {method} is not passed on")
        try:
            body = base64.b64decode(args.get("body") or "", validate=True)
        except ValueError:
            raise RuntimeError("body: base64") from None
        if len(body) > PLUGIN_BODY_MAX:
            raise RuntimeError(f"the body is over {PLUGIN_BODY_MAX // 2**20} MB")
        headers = {"Origin": str(self.config.get("core", "")).rstrip("/")}
        if isinstance(args.get("content_type"), str) and args["content_type"]:
            headers["Content-Type"] = args["content_type"][:200]
        async with httpx.AsyncClient(timeout=PLUGIN_HTTP_TIMEOUT, trust_env=False) as client:
            try:
                async with client.stream(method, url, headers=headers, content=body) as r:
                    data = b""
                    async for chunk in r.aiter_bytes():
                        data += chunk
                        if len(data) > PLUGIN_BODY_MAX:
                            raise RuntimeError(
                                f"the plugin's answer is over {PLUGIN_BODY_MAX // 2**20} MB"
                            )
            except httpx.HTTPError as exc:
                raise RuntimeError(f"the plugin's server did not answer: {exc}") from None
        return {
            "status": r.status_code,
            "content_type": r.headers.get("content-type", ""),
            "body": base64.b64encode(data).decode(),
        }

    async def _update(self, args: dict) -> dict:
        try:
            done = await update.install(str(self.config.get("core", "")), args.get("wheel", ""))
        except update.UpdateError as exc:
            raise RuntimeError(str(exc)) from None
        if done["restart"]:
            # Stop as on SIGTERM once the answer is out; the service manager starts the new code.
            loop = asyncio.get_running_loop()
            loop.call_later(1, os.kill, os.getpid(), signal.SIGTERM)
        return done

    async def _mcp_set(self, args: dict) -> dict:
        """Add, change or remove one MCP server in this node's config, then restart.

        Only a server from the core's catalog: `uvx --from git+https://github.com/
        <owner>/<repo>@<tag> <script>`. `env` values: a string sets, "" clears,
        None keeps what the config has (a secret the owner did not type again).
        Nothing of the env goes back: the answer and the hello carry only names.
        """
        name = args.get("name")
        if not isinstance(name, str) or not MCP_NAME.match(name):
            raise RuntimeError("bad server name")
        if self.config_file is None:
            raise RuntimeError("this node has no config file to write")
        servers = self.config.setdefault("mcp_servers", {})
        if args.get("remove"):
            if servers.pop(name, None) is None:
                raise RuntimeError(f"no MCP server {name!r} here")
        else:
            spec = args.get("spec") or {}
            argv = spec.get("args")
            if not (
                spec.get("command") == "uvx"
                and isinstance(argv, list)
                and len(argv) == 3
                and argv[0] == "--from"
                and isinstance(argv[1], str)
                and CATALOG_SOURCE.match(argv[1])
                and isinstance(argv[2], str)
                and SCRIPT.match(argv[2])
            ):
                raise RuntimeError("only a catalog server can be set from the core")
            old = servers.get(name) or {}
            env = dict(old.get("env") or {})
            for key, value in (args.get("env") or {}).items():
                if not isinstance(key, str) or not ENV_KEY.match(key):
                    raise RuntimeError("bad setting name")
                if value is None:
                    continue
                if value == "":
                    env.pop(key, None)
                else:
                    env[key] = str(value)
            servers[name] = {
                "command": "uvx",
                "args": list(argv),
                "env": env,
                "catalog": str(spec.get("catalog") or ""),
            }
        save_config(self.config, self.config_file)
        log.info("MCP server %s %s by the owner", name, "removed" if args.get("remove") else "set")
        restart = update.as_service()
        if restart:
            # As after Update: stop once the answer is out; the service manager starts us again.
            asyncio.get_running_loop().call_later(1, os.kill, os.getpid(), signal.SIGTERM)
        return {
            "saved": True,
            "restart": restart,
            "note": "the node restarts with it"
            if restart
            else "saved; restart prophet-node on this machine to use it",
        }

    def mcp_state(self) -> dict:
        """The MCP servers in the config, for the Nodes page: names only, never values."""
        out = {}
        for name, spec in (self.config.get("mcp_servers") or {}).items():
            if not isinstance(spec, dict):
                continue
            out[name] = {
                "catalog": spec.get("catalog") or None,
                "env": sorted(k for k, v in (spec.get("env") or {}).items() if v),
                "error": self._mcp_errors.get(name),
            }
        return out

    async def _source_query(self, args: dict) -> dict:
        """One query on a source: the connection comes from the core with each call."""
        from prophet_node import clickhouse, filesql, mssql, postgres

        spec = args.get("connection")
        if not isinstance(spec, dict) or spec.get("kind") not in SOURCE_KINDS:
            raise RuntimeError("unknown source kind")
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        ch = self._sources.get(key)
        if ch is None:
            if spec["kind"] == "postgres":
                ch = postgres.Postgres(spec, data_dir() / "results")
            elif spec["kind"] == "files":
                ch = filesql.FileSQL(spec, data_dir() / "results", data_dir() / "filesql")
            elif spec["kind"] == "mssql":
                try:
                    ch = mssql.MSSQL(spec, data_dir() / "results")
                except clickhouse.QueryError as exc:
                    raise RuntimeError(str(exc)) from None
            else:
                ch = clickhouse.ClickHouse(spec, data_dir() / "results", self._clickhouse_transport)
            try:
                await ch.check_readonly()
            except Exception:
                await ch.close()
                raise
            if len(self._sources) >= 8:  # an old connection, for a changed source
                _, old = self._sources.popitem()
                await old.close()
            self._sources[key] = ch
        try:
            return await ch.query({"sql": args.get("sql", "")})
        except clickhouse.QueryError as exc:
            raise RuntimeError(str(exc)) from None

    def hello(self) -> dict:
        return {
            "type": "hello",
            "version": 1,
            "info": {
                **_info(),
                "capabilities": [*sorted(self.internal), *(f"source:{k}" for k in source_kinds())],
                "mcp_servers": self.mcp_state(),
                # Folders this node moved into ~/Prophet: the core moves grants on them.
                "moved": places.moved(),
            },
            # "reads" marks this daemon's own read-only tools; an MCP server's tools
            # never claim it, so the core treats them as acting until the owner says.
            "tools": [
                {
                    "name": n,
                    "description": t["description"],
                    "parameters": t["parameters"],
                    **({"reads": True} if t.get("reads") else {}),
                    **({"server": t["server"]} if t.get("server") else {}),
                }
                for n, t in self.tools.items()
            ],
            "plugins": self.plugins.state(),
        }

    async def handle(self, message: dict, send) -> None:
        if message.get("type") == "call":
            task = asyncio.create_task(self._call(message, send))
            self._calls[message["id"]] = task
            task.add_done_callback(lambda _, i=message["id"]: self._calls.pop(i, None))
        elif message.get("type") == "settings":
            # Starting a server may take a while (uvx fetches it): calls go on meanwhile.
            self._settings = asyncio.create_task(self.apply_settings(message, send))
        elif message.get("type") == "plugins":
            # Which plugins the owner has on; the node runs those it has.
            # Stopping one may take a few seconds: calls go on meanwhile.
            enabled = message.get("enabled") or {}
            self._plugins_task = asyncio.create_task(
                self.plugins.apply(enabled, message.get("installs"))
            )
        elif message.get("type") == "cancel":
            task = self._calls.get(message.get("id"))
            if task is not None:
                task.cancel()

    async def _call(self, message: dict, send) -> None:
        tool = self.tools.get(message.get("tool"))
        if tool is None and message.get("tool") in self.internal:
            tool = {"run": self.internal[message["tool"]]}
        reply = {"type": "result", "id": message["id"]}
        try:
            if tool is None:
                raise RuntimeError(f"no tool {message.get('tool')!r}")
            reply["output"] = await tool["run"](message.get("arguments") or {})
        except asyncio.CancelledError:
            return
        except Exception as exc:
            reply["error"] = f"{type(exc).__name__}: {exc}"
        # The core always gets an answer: a reply it would not accept is
        # replaced by an error, so its call does not wait for nothing.
        try:
            text = json.dumps(reply, ensure_ascii=False, default=str)
        except Exception as exc:
            text = None
            error = f"the result cannot be sent: {type(exc).__name__}: {exc}"
        else:
            error = None
            if len(text.encode()) > MAX_REPLY:
                text = None
                error = f"the result is over {MAX_REPLY // 2**20} MB: ask for a smaller one"
        if text is None:
            text = json.dumps({"type": "result", "id": message["id"], "error": error})
        try:
            await send(text)
        except websockets.ConnectionClosed:
            log.warning("the reply to call %s was lost: the connection closed", message["id"])

    async def report(self, send) -> None:
        """Send this machine's load to the core every METRICS_EVERY seconds."""
        while True:
            try:
                load = await metrics.collect()
                await send(json.dumps({"type": "metrics", **load}))
            except websockets.ConnectionClosed:
                return
            except Exception as exc:  # a broken reading must not stop the node
                log.warning("metrics failed: %s", exc)
            await asyncio.sleep(METRICS_EVERY)

    async def serve(self, ws) -> None:
        await ws.send(json.dumps(self.hello(), ensure_ascii=False))
        reporter = asyncio.create_task(self.report(ws.send))

        async def plugins_changed():
            try:
                await ws.send(json.dumps({"type": "plugin_state", "plugins": self.plugins.state()}))
            except websockets.ConnectionClosed:
                pass

        await self.plugins.connected(plugins_changed)
        try:
            async for raw in ws:
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue
                await self.handle(message, ws.send)
        finally:
            reporter.cancel()
            self.plugins.disconnected()


def ws_url(core: str) -> str:
    return re.sub(r"^http", "ws", core.rstrip("/")) + "/node/ws"


async def run_forever(config: dict, config_file: Path | None = None) -> None:
    backoff = 1
    async with Node(config, config_file=config_file) as node:
        log.info("tools: %s", ", ".join(node.tools))
        while True:
            try:
                async with connect(
                    ws_url(config["core"]),
                    additional_headers={"Authorization": f"Bearer {config['token']}"},
                    ping_interval=20,
                    max_size=16 * 2**20,
                ) as ws:
                    log.info("connected to %s as %s", config["core"], config["name"])
                    backoff = 1
                    await node.serve(ws)
            except websockets.ConnectionClosed as exc:
                if exc.rcvd and exc.rcvd.code == 4401:
                    raise SystemExit("the core rejects the token: join the node again") from None
                log.warning("connection closed: %s", exc)
            except OSError as exc:
                log.warning("cannot reach the core: %s", exc)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


async def run_until_stopped(config: dict, config_file: Path | None = None) -> None:
    """run_forever until SIGTERM (the service manager stopping the node): then the
    node closes as on Ctrl+C, so its plugins' servers stop with it and do not
    keep their ports."""
    task = asyncio.current_task()
    with suppress(NotImplementedError):  # Windows has no signal handlers in asyncio
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await run_forever(config, config_file)
    except asyncio.CancelledError:
        log.info("stopped")


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content if getattr(c, "text", None))


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="prophet-node")
    sub = parser.add_subparsers(dest="command", required=True)
    j = sub.add_parser("join", help="join this machine with a code from Omniscient")
    j.add_argument("core", help="the core, e.g. http://192.168.1.10:8770")
    j.add_argument("code")
    sub.add_parser("run", help="connect and serve tools")
    sub.add_parser("tools", help="list the tools this machine offers")
    svc = sub.add_parser("service", help="run the node as a service of this user")
    svc.add_argument("action", choices=["install", "restart", "remove"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.command == "join":
        name = join(args.core, args.code)
        print(f'this machine joined as "{name}". Now run: prophet-node service install')
    elif args.command == "service":
        from prophet_node.service import service

        print(service(args.action))
    elif args.command == "tools":

        async def show():
            async with Node(load_config()) as node:
                for name, tool in node.tools.items():
                    print(f"{name}: {tool['description']}")

        asyncio.run(show())
    else:
        config = load_config()
        places.move_old()  # ~/prophet-files and ~/plugins of older nodes into ~/Prophet
        asyncio.run(run_until_stopped(config, config_file=config_path()))
