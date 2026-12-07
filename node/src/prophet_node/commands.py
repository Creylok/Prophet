"""Shell commands on this machine for the core, in a sandbox, in a granted folder.

The core sends the granted folder (`root`), the folder to run in (`cwd`, in
the root) and the command; this code checks the folder again (files.inside)
and runs `bash -c <command>` inside the operating system's sandbox:

- macOS: Seatbelt (`sandbox-exec` with a profile made here);
- Linux: bubblewrap (`bwrap`), a new mount, PID and (without network) network
  namespace.

Without a sandbox nothing runs: the node refuses, it never falls back to a
plain shell. In the sandbox the command sees the system (/usr, /etc, /opt...),
the granted folder and the tool folders in the home (~/.local/bin, ~/.cargo,
~/.pyenv...), read only; the rest of the home and other disks are hidden, and
so are the places files.py never gives out, the usual secret folders (~/.aws,
~/.kube, ~/.docker...) and `.env` files, even inside the granted folder.

- `write` false: nothing can be written but a private temporary folder.
- `write` true (the core sends it only for a folder granted for writing and
  after the owner's yes): the granted folder is writable too, except
  `.git/hooks` and `.git/config` (code there would run later outside the
  sandbox). Before the command the node copies the folder into its own data
  (a clone on APFS or a reflink copy where the disk can, a plain copy for a
  small folder), the last SNAPSHOT_KEEP of them, so a change can be undone;
  after it, the node lists the files the command created, changed or deleted.
- `network` false: no network at all.
- Packages: Python's user packages live in this machine's own packages
  folder (`packages()`, ~/.local/share/prophet-packages, PYTHONUSERBASE), read
  only for every command and writable for one with the network, so
  `python3 -m pip install pypdf` (with the network) installs a library once
  and later commands' scripts import it, without wild mode.

The owner sets a mode per node (`mode`):

- "safe": all of the above.
- "normal": the same sandbox, but `.env` files in the granted folder and the
  home's `~/.config` (minus Prophet's own, gh's and gcloud's) can be read, and
  written in a folder granted for writing; the values in those `.env` files are
  replaced by *** in the output, so they never reach the model or the core's
  database. The other secret places stay hidden.
- "wild": no sandbox. `bash -c` runs as this user with its real home and
  environment (minus PROPHET_* variables), anywhere on the machine, with the
  network. The core asks the owner for every command that is not a plain
  read; no snapshot is taken.

In safe and normal the environment is clean: a fixed PATH, HOME in the
temporary folder, no tokens or other variables of this node. There is no input; the command and
everything it starts are killed after `timeout` seconds or when the core
cancels the call. The output (stdout and stderr together) is cut to its start
and end.
"""

import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

from prophet_node import files
from prophet_node.places import plugins_dir

TIMEOUT_DEFAULT = 120  # seconds
TIMEOUT_MAX = 7200  # the core's highest "Longest command" limit
COMMAND_CHARS = 10_000
OUTPUT_HEAD = 15_000  # bytes of output kept from the start
OUTPUT_TAIL = 15_000  # and from the end
SNAPSHOT_BYTES = 500 * 2**20  # a bigger folder is copied only where the disk clones
SNAPSHOT_FILES = 20_000  # files walked to see what a command changed, at most
SNAPSHOT_KEEP = 20
CHANGED_SHOWN = 100
# Secret places in the home a command never sees, besides files.never's.
SECRETS = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    ".docker",
    ".netrc",
    ".pgpass",
    ".password-store",
    ".git-credentials",
    ".config/gh",
    ".config/gcloud",
    "Library/Keychains",
)
# Folders in the home with programs a command may run, read only.
TOOL_DIRS = (
    ".local/bin",
    ".local/share/uv",
    ".local/pipx",
    ".cargo",
    ".rustup",
    ".pyenv",
    ".nvm",
    ".volta",
    ".bun",
    ".deno",
    "go",
)
PATH = (
    "/usr/local/bin",
    "/opt/homebrew/bin",
    "/opt/homebrew/sbin",
    "/usr/bin",
    "/bin",
    "/usr/sbin",
    "/sbin",
)
HOME_BINS = (".local/bin", ".cargo/bin", ".pyenv/shims", ".bun/bin", ".deno/bin", "go/bin")
# What a Linux sandbox sees of the system, read only.
LINUX_SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt")
LINUX_SYSTEM += ("/nix", "/snap", "/var/lib/snapd", "/run/current-system")
PACKAGES = ".local/share/prophet-packages"  # Python's user packages in the sandbox
SANDBOX_TMP = "/tmp"  # noqa: S108  (a fresh tmpfs inside the sandbox, not the host's)
MODES = ("safe", "normal", "wild")
# In normal mode ~/.config can be read, except these (tokens of Prophet, gh, gcloud).
CONFIG_HIDDEN = ("prophet", "gh", "gcloud")
MASK = "***"
SECRET_MIN = 6  # shorter .env values are not masked (true, 8080, dev)
_bwrap_ok: bool | None = None


class CommandError(Exception):
    pass


# ---- the sandbox -----------------------------------------------------------------


def _bwrap() -> str | None:
    global _bwrap_ok
    found = shutil.which("bwrap")
    if found is None:
        return None
    if _bwrap_ok is None:  # it may be installed but not allowed (user namespaces off)
        try:
            done = subprocess.run(  # noqa: S603
                [found, "--ro-bind", "/", "/", "--unshare-net", "--die-with-parent", "true"],
                capture_output=True,
                timeout=10,
                check=False,
            )
            _bwrap_ok = done.returncode == 0
        except (OSError, subprocess.SubprocessError):
            _bwrap_ok = False
    return found if _bwrap_ok else None


def sandbox() -> str | None:
    """The sandbox this machine has: "seatbelt", "bubblewrap" or None."""
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists():
        return "seatbelt"
    if sys.platform.startswith("linux") and _bwrap() is not None:
        return "bubblewrap"
    return None


def _hidden(home: Path) -> list[Path]:
    """The secret places of this machine: never given, whatever the folder."""
    places = [home / s for s in SECRETS]
    places += [files.data_dir(), home / "prophet-backups", home / "Backups" / "Prophet"]
    places.append(plugins_dir().resolve())  # code this node runs: never changed by a command
    config = home / ".config"
    with contextlib.suppress(OSError):
        places += [p for p in config.iterdir() if p.name.startswith("prophet")]
    return places


def _tool_dirs(home: Path) -> list[Path]:
    return [home / d for d in TOOL_DIRS if (home / d).exists()]


def packages(home: Path) -> Path:
    """The packages folder of the sandbox (made when missing)."""
    found = home / PACKAGES
    with contextlib.suppress(OSError):
        found.mkdir(parents=True, exist_ok=True)
    return found


def _quote(text: str) -> str:
    """A string for a Seatbelt profile."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


# Seatbelt's regex is a small dialect: no optional groups or alternation, which
# silently match nothing. Plain patterns only, and the files found in the
# folder are named one by one as well.
ENV_REGEXES = ('#"/\\.env$"', '#"/\\.env\\.[^/]*$"', '#"\\.env$"')


READ_OPS = "file-read* file-read-data file-read-metadata file-read-xattr"
HEREDOC_FILES = ('#"^/private/tmp/sh-thd"', '#"^/private/var/tmp/sh-thd"')


def _deny(paths: list[Path], envs: bool = True) -> str:
    parts = [f"(subpath {_quote(str(p))})" for p in paths]
    return " ".join([*parts, *(f"(regex {r})" for r in ENV_REGEXES if envs)])


def seatbelt_profile(
    root: Path,
    tmp: Path,
    home: Path,
    write: bool,
    network: bool,
    tools: list[Path],
    secrets: list[Path] = (),
    locked: list[Path] = (),
    normal: bool = False,
    pkgs: Path | None = None,
) -> str:
    """The Seatbelt profile: later rules win over earlier ones. `secrets`: .env
    files found in the folder (hidden); `locked`: its .git/hooks and .git/config
    (read only). `normal`: the folder's .env files and ~/.config are open.
    `pkgs`: the packages folder, readable, and writable with the network."""
    hidden = _hidden(home) if normal else [*_hidden(home), *secrets]
    readable = [root, tmp, *tools] + ([home / ".config"] if normal else [])
    readable += [pkgs] if pkgs else []
    hide = sorted({"/Users", "/Volumes", str(home)})
    lines = [
        "(version 1)",
        "(allow default)",
        # The home and other disks: their files and listings are hidden (looking
        # a path up still works, so the tools in the home can start).
        "(deny file-read-data file-read-xattr " + " ".join(f"(subpath {_quote(p)})" for p in hide),
        ")",
        "(allow file-read-data file-read-xattr "
        + " ".join(f"(subpath {_quote(str(p))})" for p in readable)
        + ")",
        # Seatbelt lets a rule for a named operation beat one for a wildcard,
        # whatever their order: the folder's file-read-data allow above wins
        # over a file-read* deny, so the denies name the operations too.
        f"(deny {READ_OPS} file-write* {_deny(hidden, envs=not normal)})",
        "(deny file-write*)",
        "(allow file-write* (subpath "
        + _quote(str(tmp))
        + ') (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty")'
        + ' (literal "/dev/dtracehelper") (regex #"^/dev/fd/"))',
        # macOS's /bin/bash 3.2 writes a here document (<<EOF) to a file of its
        # own in /var/tmp or /tmp whatever TMPDIR says (task #116): only those.
        "(allow file-write* " + " ".join(f"(regex {r})" for r in HEREDOC_FILES) + ")",
    ]
    if network and pkgs:
        lines.append(f"(allow file-write* (subpath {_quote(str(pkgs))}))")
    if write:
        lines += [
            f"(allow file-write* (subpath {_quote(str(root))}))",
            '(deny file-write* (regex #"/\\.git/hooks/") (regex #"/\\.git/config$")'
            + "".join(f" (subpath {_quote(str(p))})" for p in locked)
            + ")",
            f"(deny file-write* {_deny(hidden, envs=not normal)})",
        ]
    if not network:
        lines.append("(deny network*)")
    return "\n".join(lines) + "\n"


def bwrap_args(
    root: Path,
    cwd: Path,
    home: Path,
    write: bool,
    network: bool,
    tools: list[Path],
    masked: list[Path],
    locked: list[Path],
    extra: list[Path] = (),
    pkgs: Path | None = None,
) -> list[str]:
    """bwrap's arguments up to the command. `masked`: secret files and folders
    inside the granted folder (hidden); `locked`: .git/hooks and .git/config
    there (read only); `pkgs`: the packages folder (writable with the network)."""
    args = ["--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc"]
    if not network:
        args.append("--unshare-net")
    for d in LINUX_SYSTEM:
        p = Path(d)
        if p.is_symlink():
            args += ["--symlink", os.readlink(p), d]
        elif p.exists():
            args += ["--ro-bind", d, d]
    if network and Path("/run/systemd/resolve").exists():
        args += ["--ro-bind", "/run/systemd/resolve", "/run/systemd/resolve"]
    args += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        SANDBOX_TMP,
        "--dir",
        SANDBOX_TMP + "/home",
    ]
    args += ["--bind" if write else "--ro-bind", str(root), str(root)]
    for t in [*tools, *extra]:
        args += ["--ro-bind", str(t), str(t)]
    if pkgs is not None:
        args += ["--bind" if network else "--ro-bind", str(pkgs), str(pkgs)]
    for p in locked:
        args += ["--ro-bind", str(p), str(p)]
    for p in masked:
        if p.is_dir():
            args += ["--tmpfs", str(p)]
        else:
            args += ["--ro-bind", "/dev/null", str(p)]
    args += ["--chdir", str(cwd)]
    return args


def _wild_env() -> dict:
    """This user's environment for a wild command, without the node's own variables."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROPHET_")}
    env.update(TERM="dumb", NO_COLOR="1", PAGER="cat", GIT_PAGER="cat", GIT_TERMINAL_PROMPT="0")
    return env


def _secrets(envs: list[Path]) -> list[str]:
    """The values in the folder's .env files, longest first, to mask in the output."""
    found = set()
    for p in envs:
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            value = value.strip().strip("'\"")
            if sep and key and not key.startswith("#") and len(value) >= SECRET_MIN:
                found.add(value)
    return sorted(found, key=len, reverse=True)


def _mask(text: str, secrets: list[str]) -> str:
    for value in secrets:
        text = text.replace(value, MASK)
    return text


def _env(
    home: Path, tmp_home: str, tmp: str, normal: bool = False, pkgs: Path | None = None
) -> dict:
    bins = [str(home / b) for b in HOME_BINS if (home / b).is_dir()]
    bins = ([str(pkgs / "bin")] if pkgs else []) + bins
    lang = os.environ.get("LANG") or ("en_US.UTF-8" if sys.platform == "darwin" else "C.UTF-8")
    return {
        "PATH": ":".join(dict.fromkeys([*bins, *PATH])),
        "HOME": tmp_home,
        "TMPDIR": tmp,
        "LANG": lang,
        "TERM": "dumb",
        "NO_COLOR": "1",
        "PAGER": "cat",
        "GIT_PAGER": "cat",
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        # py_compile writes its .pyc whatever PYTHONDONTWRITEBYTECODE says, and a
        # read-only folder refuses it (task #115): Python's caches go to the
        # command's temporary folder, never into the owner's folders.
        "PYTHONPYCACHEPREFIX": f"{tmp}/pycache",
        **({"XDG_CONFIG_HOME": str(home / ".config")} if normal else {}),
        # pip installs into the packages folder (a user install), Homebrew's and
        # Debian's "externally managed" Python included: the system stays read
        # only. In a virtualenv of its own a command passes --no-user.
        **(
            {"PYTHONUSERBASE": str(pkgs), "PIP_USER": "1", "PIP_BREAK_SYSTEM_PACKAGES": "1"}
            if pkgs
            else {}
        ),
    }


# ---- what is in the folder, before and after ---------------------------------------


def _inside(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def _scan(root: Path) -> tuple[dict, list[Path], list[Path], int, bool]:
    """(path -> (mtime, size), .env files, .git/hooks and config, bytes, all seen)
    of the folder; links are not followed. Files under .git, node_modules and
    the like count for the size but are not listed as changed."""
    seen, envs, git, total, whole = {}, [], [], 0, True
    for folder, dirs, names in os.walk(root, followlinks=False):
        folder = Path(folder)
        if folder.name == ".git":
            git += [folder / n for n in ("hooks", "config") if (folder / n).exists()]
        dirs[:] = [d for d in dirs if files.never(folder / d) is None]
        quiet = any(part in files.SKIP_DIRS for part in folder.relative_to(root).parts)
        for name in names:
            p = folder / name
            if name == ".env" or name.endswith(".env") or name.startswith(".env."):
                envs.append(p)
            try:
                st = p.lstat()
            except OSError:
                continue
            total += st.st_size
            if quiet:
                continue
            if len(seen) >= SNAPSHOT_FILES:
                whole = False
                continue
            seen[str(p.relative_to(root))] = (st.st_mtime_ns, st.st_size)
    return seen, envs, git, total, whole


def _changes(before: dict, after: dict) -> dict:
    created = sorted(set(after) - set(before))
    deleted = sorted(set(before) - set(after))
    changed = sorted(p for p in set(before) & set(after) if before[p] != after[p])
    return {"created": created, "changed": changed, "deleted": deleted}


def _snapshot(root: Path, size: int) -> tuple[str | None, str | None]:
    """Copy the folder into this node's data before a writing command: (where,
    or None and why not)."""
    store = files.data_dir() / "snapshots"
    store.mkdir(parents=True, exist_ok=True)
    when = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    dest = store / f"{when}-{root.name or 'root'}"
    tries = []
    if sys.platform == "darwin":
        tries.append(["cp", "-c", "-R", "-p", str(root), str(dest)])  # APFS clone: no space
    else:
        tries.append(["cp", "-a", "--reflink=always", str(root), str(dest)])
    if size <= SNAPSHOT_BYTES:
        tries.append(["cp", "-R", "-p", str(root), str(dest)])
    for cmd in tries:
        done = subprocess.run(cmd, capture_output=True, check=False)  # noqa: S603
        if done.returncode == 0:
            break
        shutil.rmtree(dest, ignore_errors=True)
    else:
        why = f"the folder is over {SNAPSHOT_BYTES // 2**20} MB and the disk cannot clone it"
        return None, why if size > SNAPSHOT_BYTES else "copying the folder failed"
    kept = sorted(p for p in store.iterdir() if p.is_dir())
    for old in kept[: max(len(kept) - SNAPSHOT_KEEP, 0)]:
        shutil.rmtree(old, ignore_errors=True)
    return str(dest), None


# ---- running -----------------------------------------------------------------------


def _check(args: dict) -> tuple[Path, Path, str, bool, bool, int, str]:
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        raise CommandError("command: the shell command to run")
    if len(command) > COMMAND_CHARS or "\0" in command:
        raise CommandError(f"command: at most {COMMAND_CHARS} characters")
    write, network = args.get("write", False), args.get("network", False)
    if type(write) is not bool or type(network) is not bool:
        raise CommandError("write and network: true or false")
    timeout = args.get("timeout", TIMEOUT_DEFAULT)
    if type(timeout) is not int or not 1 <= timeout <= TIMEOUT_MAX:
        raise CommandError(f"timeout: 1 to {TIMEOUT_MAX} seconds")
    mode = args.get("mode", "safe")
    if mode not in MODES:
        raise CommandError(f"mode: one of {', '.join(MODES)}")
    if mode == "wild":  # anywhere on the machine: the owner said so for this node
        given = args.get("cwd") or args.get("root")
        if not isinstance(given, str) or not given.strip():
            raise CommandError("cwd: the folder to run in, a full path")
        cwd = Path(os.path.expanduser(given.strip()))
        if not cwd.is_absolute():
            raise CommandError("cwd: a full path")
        cwd = cwd.resolve()
        if not cwd.is_dir():
            raise CommandError(f"{cwd} is not a folder: run the command in a folder")
        return cwd, cwd, command, write, network, timeout, mode
    try:
        root, cwd = files.inside(args.get("root"), args.get("cwd"))
    except files.FileError as exc:
        raise CommandError(str(exc)) from None
    if not cwd.is_dir():
        raise CommandError(f"{cwd} is not a folder: run the command in a folder")
    return root, cwd, command, write, network, timeout, mode


async def _read(stream, out: dict) -> None:
    head, tail = bytearray(), deque()
    tail_size = total = 0
    while chunk := await stream.read(65536):
        total += len(chunk)
        if len(head) < OUTPUT_HEAD:
            take = OUTPUT_HEAD - len(head)
            head += chunk[:take]
            chunk = chunk[take:]
        if chunk:
            tail.append(chunk)
            tail_size += len(chunk)
            while tail and tail_size - len(tail[0]) >= OUTPUT_TAIL:
                tail_size -= len(tail.popleft())
        out.update(head=head, tail=b"".join(tail)[-OUTPUT_TAIL:], total=total)


def _kill(proc) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


async def run(args: dict) -> dict:
    """Run one command; see the module's text."""
    root, cwd, command, write, network, timeout, mode = _check(args)
    if mode == "wild":
        bash = shutil.which("bash") or "/bin/sh"
        return await _start([bash, "-c", command], cwd, _wild_env(), timeout, "none", args)
    kind = sandbox()
    if kind is None:
        hint = (
            "install bubblewrap (sudo apt install bubblewrap) and allow it user namespaces"
            if sys.platform.startswith("linux")
            else "this system has no sandbox prophet-node can use"
        )
        raise CommandError(f"no sandbox on this machine, so commands never run here: {hint}")
    home = files._home()
    normal = mode == "normal"
    tools = [t for t in _tool_dirs(home) if not _inside(t, root)]
    pkgs = packages(home)
    pkgs = pkgs if pkgs.is_dir() and not _inside(pkgs, root) and not _inside(root, pkgs) else None
    before, envs, git, size, whole = await asyncio.to_thread(_scan, root)
    secrets = await asyncio.to_thread(_secrets, envs) if normal else []
    snapshot = note = None
    if write:
        snapshot, note = await asyncio.to_thread(_snapshot, root, size)
    tmp = Path(tempfile.mkdtemp(prefix="prophet-cmd-")).resolve()
    bash = shutil.which("bash") or "/bin/sh"
    try:
        if kind == "seatbelt":
            (tmp / "home").mkdir()
            env = _env(home, str(tmp / "home"), str(tmp), normal, pkgs)
            profile = seatbelt_profile(
                root, tmp, home, write, network, tools, envs, git, normal, pkgs
            )
            argv = ["/usr/bin/sandbox-exec", "-p", profile, bash, "-c", command]
        else:
            env = _env(home, SANDBOX_TMP + "/home", SANDBOX_TMP, normal, pkgs)
            config = home / ".config"
            extra = [config] if normal and config.is_dir() and not _inside(config, root) else []
            masked = [
                p
                for p in _hidden(home)
                if p.exists() and any(_inside(p, x) for x in [root, *extra])
            ]
            masked += [] if normal else envs
            argv = [
                _bwrap(),
                *bwrap_args(
                    root,
                    cwd,
                    home,
                    write,
                    network,
                    tools,
                    masked,
                    git if write else [],
                    extra,
                    pkgs,
                ),
                "--clearenv",
                *[a for k, v in env.items() for a in ("--setenv", k, v)],
                bash,
                "-c",
                command,
            ]
        out = await _start(argv, cwd, env, timeout, kind, args, secrets)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if write:
        after = (await asyncio.to_thread(_scan, root))[0]
        changes = _changes(before, after)
        shown, more = {}, 0
        for k, paths in changes.items():
            shown[k] = paths[:CHANGED_SHOWN]
            more += max(len(paths) - CHANGED_SHOWN, 0)
        out["files"] = shown
        if more:
            out["files_not_shown"] = more
        if not whole:
            out["files_note"] = f"only the first {SNAPSHOT_FILES} files were compared"
        out["snapshot"] = snapshot
        if note:
            out["snapshot_note"] = note
    return out


async def _start(
    argv: list[str],
    cwd: Path,
    env: dict,
    timeout: int,
    kind: str,
    args: dict,
    secrets: list[str] = (),
) -> dict:
    """Run argv with no input in its own process group, killed whole after
    timeout seconds; the output cut to its start and end, secrets masked."""
    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,  # its own process group, killed whole
    )
    got: dict = {"head": b"", "tail": b"", "total": 0}
    reader = asyncio.create_task(_read(proc.stdout, got))
    timed_out = False
    try:
        await asyncio.wait_for(proc.wait(), timeout)
    except TimeoutError:
        timed_out = True
    except asyncio.CancelledError:  # the core cancelled the call
        _kill(proc)
        reader.cancel()
        raise
    _kill(proc)  # what it left running in the background goes too
    try:
        await asyncio.wait_for(reader, 5)
    except TimeoutError:
        reader.cancel()
    await proc.wait()
    seconds = round(time.monotonic() - started, 1)
    head, tail, total = got["head"], got["tail"], got["total"]
    cut = total > len(head) + len(tail)
    output = head.decode("utf-8", "replace")
    if cut:
        output += f"\n[... {total - len(head) - len(tail)} bytes cut ...]\n"
    output += tail.decode("utf-8", "replace") if total > len(head) else ""
    out = {
        "exit_code": proc.returncode,
        "output": _mask(output, list(secrets)),
        "output_bytes": total,
        "cut": cut,
        "seconds": seconds,
        "timed_out": timed_out,
        "sandbox": kind,
        "mode": args.get("mode", "safe"),
        "write": args.get("write", False),
        "network": args.get("network", False) or kind == "none",
        "cwd": str(cwd),
    }
    if secrets:
        out["masked"] = "values from the folder's .env files are shown as ***"
    return out
