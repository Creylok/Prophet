"""Plugin servers this node runs while it is connected to the core.

A plugin (Settings → Plugins in Omniscient) is a small server of its own. The
owner lists it in the node's config, and the node starts it when it connects
to the core and stops it when the owner switches the plugin off or the core
is gone. So a plugin runs while Prophet runs, without a service of its own.

    "plugins": {
      "voice": {"command": "uvx", "args": ["--from", "git+https://github.com/…", "voice"],
                "env": {"GROQ_API_KEY": "…"}, "cwd": "~/voice"}
    }

The name is the plugin's id in its manifest. Its secrets stay in this config
on this machine; the core sends only which plugins are on (`plugins` message)
and gets back only whether each one runs. A plugin the core does not know yet
runs too, so the owner can add it in Omniscient.

A plugin the owner installs on this node from GitHub (Settings → Plugins,
"Install on node") comes from the core with its repository, the approved
commit and the manifest's `run` command. The node clones it into
~/Prophet/Plugins/<id> (places.py; PROPHET_NODE_PLUGINS to change), with the GitHub token of the
repository's owner, at exactly that commit, and runs `run` there; the config
may still give it `env` (its secrets) or a `command` of its own. The clone
moves only when the core sends another commit (the owner approved a new
version), and is deleted when the owner removes the plugin, but only a folder
this node made itself (it marks it in `.git`).
"""

import asyncio
import logging
import os
import re
import shutil
import signal
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from prophet_node.places import plugins_dir

log = logging.getLogger("prophet_node")
GRACE = 30.0  # seconds without the core before the plugins stop (a core restart is shorter)
STOP_WAIT = 5.0  # seconds a plugin has to exit after SIGTERM
BACKOFF_MAX = 60.0
STEADY = 60.0  # a plugin that ran this long starts again at once after a crash
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
REPO = re.compile(r"https://github\.com/[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100}")
COMMIT = re.compile(r"[0-9a-f]{40}")
MARK = "prophet-node-install"  # in the clone's .git: this node made the folder
GIT_TIMEOUT = 300.0


def plugins_home() -> Path:
    """Where plugins from GitHub are installed: ~/Prophet/Plugins unless set."""
    return plugins_dir()


async def _git(args: list[str], cwd: Path, env: dict, check: bool = True) -> str:
    process = await asyncio.create_subprocess_exec(
        "git", *args, cwd=cwd,
        env={**os.environ, **env, "GIT_TERMINAL_PROMPT": "0"},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    try:
        out, err = await asyncio.wait_for(process.communicate(), GIT_TIMEOUT)
    except TimeoutError:
        process.kill()
        await process.wait()
        raise RuntimeError(f"git {args[0]} took over {int(GIT_TIMEOUT)} s") from None
    if check and process.returncode:
        raise RuntimeError(f"git {args[0]}: {err.decode(errors='replace').strip()[-300:]}")
    return out.decode(errors="replace").strip()


async def install(name: str, repo: str, commit: str, env: dict) -> Path:
    """The plugin's repository in ~/Prophet/Plugins/<name>, at `commit`."""
    dest = plugins_home() / name
    mark = dest / ".git" / MARK
    if dest.exists() and not mark.exists():
        raise RuntimeError(f"{dest} is there and this node did not make it: move it away")
    if not dest.exists():
        dest.mkdir(parents=True)
        await _git(["init", "-q"], dest, env)
        mark.write_text(repo + "\n")
        await _git(["remote", "add", "origin", repo], dest, env)
    else:
        await _git(["remote", "set-url", "origin", repo], dest, env)
    if await _git(["rev-parse", "-q", "--verify", "HEAD"], dest, env, check=False) == commit:
        return dest
    await _git(["fetch", "-q", "--depth", "1", "origin", commit], dest, env)
    await _git(["checkout", "-q", "--detach", "--force", commit], dest, env)
    log.info("plugin %s installed in %s at %s", name, dest, commit[:12])
    return dest


def uninstall(name: str) -> None:
    """Delete ~/Prophet/Plugins/<name>, if this node made it."""
    dest = plugins_home() / name
    if (dest / ".git" / MARK).is_file():
        shutil.rmtree(dest)
        log.info("plugin %s removed from %s", name, dest)


def _installs(value) -> dict:
    """The core's installs for this node, kept to what checks out."""
    out = {}
    for name, item in (value or {}).items() if isinstance(value, dict) else []:
        if not (isinstance(name, str) and NAME.fullmatch(name) and isinstance(item, dict)):
            continue
        repo, commit, run = item.get("repo"), item.get("commit"), item.get("run")
        if not (isinstance(repo, str) and REPO.fullmatch(repo)):
            continue
        if not (isinstance(commit, str) and COMMIT.fullmatch(commit)):
            continue
        ok_run = (
            isinstance(run, dict)
            and isinstance(run.get("command"), str)
            and isinstance(run.get("args", []), list)
        )
        out[name] = {
            "repo": repo,
            "commit": commit,
            "run": {"command": run["command"], "args": [str(a) for a in run.get("args", [])]}
            if ok_run
            else None,
        }
    return out


class Plugin:
    """One plugin server: started, watched and started again while it is wanted."""

    def __init__(self, name: str, spec: dict, env: Callable[[dict], dict], changed: Callable):
        self.name, self.spec = name, spec
        self._env, self._changed = env, changed
        self.process: asyncio.subprocess.Process | None = None
        self.error: str | None = None
        self._task: asyncio.Task | None = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._watch())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await self._end()

    async def _end(self) -> None:
        process, self.process = self.process, None
        if process is None or process.returncode is not None:
            return
        # The plugin runs in a session of its own, so its children (such as the
        # python that `uv run` starts) are in its process group: end them all.
        _signal_group(process, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), STOP_WAIT)
        except TimeoutError:
            _signal_group(process, signal.SIGKILL)
            await process.wait()
        log.info("plugin %s stopped", self.name)
        self._changed()

    async def _watch(self) -> None:
        backoff = 1.0
        try:
            while True:
                began = time.monotonic()
                try:
                    await self._run()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # a command that does not exist, say
                    self.error = str(exc) or type(exc).__name__
                    log.error("plugin %s failed to start: %s", self.name, self.error)
                    self._changed()
                if time.monotonic() - began > STEADY:
                    backoff = 1.0
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX)
        finally:
            await asyncio.shield(self._end())

    async def _run(self) -> None:
        cwd = self.spec.get("cwd")
        self.process = await asyncio.create_subprocess_exec(
            self.spec["command"],
            *[str(a) for a in self.spec.get("args", [])],
            env={**os.environ, **self._env(self.spec)},
            cwd=Path(cwd).expanduser() if cwd else None,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,  # Ctrl+C on the node goes through stop()
        )
        self.error = None
        log.info("plugin %s started (pid %s)", self.name, self.process.pid)
        self._changed()
        async for line in self.process.stdout:
            log.info("plugin %s: %s", self.name, line.decode(errors="replace").rstrip())
        code = await self.process.wait()
        self.process = None
        self.error = f"exited with code {code}"
        log.warning("plugin %s %s", self.name, self.error)
        self._changed()


def _signal_group(process, sig) -> None:
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError):
        try:
            process.send_signal(sig)
        except ProcessLookupError:
            pass


class Plugins:
    """The node's plugins, run while the core is there and wants them."""

    def __init__(
        self,
        specs: dict,
        env: Callable[[dict], dict],
        git_env: Callable[[str], dict] | None = None,
    ):
        self._on_change: Callable[[], Awaitable[None]] | None = None
        self._env = env
        self._git_env = git_env or (lambda repo: {})
        self._config = {
            name: spec for name, spec in (specs or {}).items() if isinstance(spec, dict)
        }
        self.plugins = {
            name: Plugin(name, spec, env, self._changed)
            for name, spec in self._config.items()
            if spec.get("command")
        }
        self._enabled: dict[str, bool] = {}
        self._linked = False
        self._stopping: asyncio.Task | None = None
        self._installed: dict[str, dict] = {}  # name -> what the core asked to install
        self._install_errors: dict[str, str] = {}
        self._lock = asyncio.Lock()

    def state(self) -> dict:
        out = {
            name: {"running": p.running, **({"error": p.error} if p.error else {})}
            for name, p in self.plugins.items()
        }
        for name, item in self._installed.items():
            out.setdefault(name, {"running": False})["installed"] = item["commit"]
        for name, error in self._install_errors.items():
            out.setdefault(name, {"running": False})["error"] = f"install: {error}"
        return out

    def _changed(self) -> None:
        if self._on_change is not None:
            asyncio.ensure_future(self._on_change())

    def wanted(self, name: str) -> bool:
        return self._linked and self._enabled.get(name, True)

    async def apply(self, enabled: dict, installs: dict | None = None) -> None:
        """The core's word on which plugins are on (one it does not know runs) and,
        from a core that installs plugins, which ones this node installs."""
        async with self._lock:
            self._enabled = {str(k): v is True for k, v in (enabled or {}).items()}
            if installs is not None:
                await self._install(_installs(installs))
            await self._sync()

    async def _install(self, wanted: dict) -> None:
        # Clones of plugins removed while this node was away go too.
        home = plugins_home()
        made = (
            [d.name for d in home.iterdir() if (d / ".git" / MARK).is_file()]
            if home.is_dir()
            else []
        )
        for name in made:
            if name not in wanted:
                self._installed.setdefault(name, {})
        for name in [n for n in self._installed if n not in wanted]:
            self._installed.pop(name)
            self._install_errors.pop(name, None)
            plugin = self.plugins.get(name)
            if plugin is not None and not self._config.get(name, {}).get("command"):
                await plugin.stop()
                del self.plugins[name]
            await asyncio.to_thread(uninstall, name)
        for name, item in wanted.items():
            if self._installed.get(name) == item and name not in self._install_errors:
                continue
            old = self.plugins.pop(name, None)
            if old is not None:
                await old.stop()
            try:
                dest = await install(
                    name, item["repo"], item["commit"], self._git_env(item["repo"])
                )
            except Exception as exc:  # git missing, no network, a folder in the way
                self._install_errors[name] = str(exc) or type(exc).__name__
                log.error("plugin %s was not installed: %s", name, self._install_errors[name])
                if old is not None:
                    self.plugins[name] = old  # what ran before keeps running
                continue
            self._install_errors.pop(name, None)
            self._installed[name] = item
            config = self._config.get(name, {})
            if config.get("command"):
                spec = {**config, "cwd": config.get("cwd") or str(dest)}
            elif item["run"]:
                spec = {**item["run"], "cwd": str(dest), "env": config.get("env")}
            else:
                spec = None  # installed only: nothing to run
            if spec is not None:
                self.plugins[name] = Plugin(name, spec, self._env, self._changed)
        self._changed()

    async def connected(self, report: Callable[[], Awaitable[None]]) -> None:
        self._on_change = report
        if self._stopping is not None:
            self._stopping.cancel()
            self._stopping = None
        self._linked = True  # they start once the core says which are on (apply)

    def disconnected(self) -> None:
        self._on_change = None
        if self._linked and self._stopping is None:
            self._stopping = asyncio.create_task(self._stop_later())

    async def _stop_later(self) -> None:
        await asyncio.sleep(GRACE)
        self._linked = False
        self._stopping = None
        await self._sync()

    async def _sync(self) -> None:
        for name, plugin in self.plugins.items():
            if self.wanted(name):
                plugin.start()
            else:
                await plugin.stop()

    async def close(self) -> None:
        if self._stopping is not None:
            self._stopping.cancel()
        for plugin in self.plugins.values():
            await plugin.stop()
