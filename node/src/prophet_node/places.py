"""Where this node keeps what the owner sees: one folder, ~/Prophet.

    ~/Prophet/Files      the shared folder of the MCP servers (PROPHET_FILES)
    ~/Prophet/Plugins    plugins installed from GitHub, one clone each
    ~/Prophet/Telegram   files sent to the Telegram bot (the core's default)
    ~/Prophet/Uploads    files attached in Omniscient (the core's)

PROPHET_NODE_HOME moves the whole folder; PROPHET_NODE_PLUGINS still moves the
plugins alone. The node's own data (`~/.local/share/prophet-node`: SQL results,
old versions of changed files, snapshots), the sandbox's packages and the config
with its token stay hidden where they are: they are never given out, and
~/Prophet holds folders the owner grants to Prophet.

Older nodes kept ~/prophet-files and ~/plugins in the home folder. On start
(`move_old`) the node moves them into ~/Prophet, merging into a folder that is
already there without overwriting anything, and notes each move in its data
(`moved.json`); the hello names them, so the core moves the owner's grants,
memory folders and command rules on that folder to the new path.
"""

import json
import logging
import os
import shutil
from pathlib import Path

from prophet_node import files

log = logging.getLogger("prophet_node")
MOVED = "moved.json"


def root() -> Path:
    return Path(os.path.expanduser(os.environ.get("PROPHET_NODE_HOME", "~/Prophet")))


def files_dir() -> Path:
    """The MCP servers' shared folder, unless a server's env sets PROPHET_FILES."""
    return root() / "Files"


def plugins_dir() -> Path:
    """Where plugins from GitHub are installed."""
    given = os.environ.get("PROPHET_NODE_PLUGINS")
    return Path(os.path.expanduser(given)) if given else root() / "Plugins"


def _old() -> list[tuple[Path, Path]]:
    """(old folder in the home, its place now) for what older nodes made."""
    home = Path(os.path.expanduser("~"))
    pairs = [(home / "prophet-files", files_dir())]
    if not os.environ.get("PROPHET_NODE_PLUGINS"):  # the owner's own place stays
        pairs.append((home / "plugins", plugins_dir()))
    return pairs


def _merge(old: Path, new: Path) -> list[str]:
    """Move what is in `old` into `new`; a name already in `new` stays in `old`.
    The names left behind."""
    left = []
    for item in sorted(old.iterdir()):
        target = new / item.name
        if target.exists() or target.is_symlink():
            left.append(item.name)
            continue
        shutil.move(str(item), str(target))
    if not left:
        old.rmdir()
    return left


def _plugin_venvs(folder: Path, names: list[str]) -> None:
    """A moved plugin clone's .venv points at its old path: uv makes it again."""
    for name in names:
        clone, venv = folder / name, folder / name / ".venv"
        if (clone / ".git" / "prophet-node-install").is_file() and venv.is_dir():
            shutil.rmtree(venv, ignore_errors=True)


def move_old() -> list[list[str]]:
    """Move ~/prophet-files and ~/plugins into ~/Prophet; the moves made now as
    [old, new] absolute paths (also kept in moved.json for the core)."""
    done = []
    for old, new in _old():
        if old.is_symlink() or not old.is_dir():
            continue
        try:
            same = new.exists() and old.resolve() == new.resolve()
        except OSError:
            same = False
        if same:
            continue
        old_path = str(files.true_names(old.resolve()))
        try:
            names = [p.name for p in old.iterdir()]
            new.parent.mkdir(parents=True, exist_ok=True)
            if not new.exists():
                shutil.move(str(old), str(new))
                left = []
            else:
                left = _merge(old, new)
        except OSError as exc:
            log.warning("could not move %s to %s: %s", old, new, exc)
            continue
        if new == plugins_dir():
            _plugin_venvs(new, [n for n in names if n not in left])
        if left:
            log.warning(
                "moved %s into %s; these were in both and stay in %s: %s",
                old, new, old, ", ".join(left),
            )  # fmt: skip
        else:
            log.info("moved %s to %s", old, new)
        done.append([old_path, str(files.true_names(new.resolve()))])
    if done:
        _remember(done)
    return done


def _remember(pairs: list[list[str]]) -> None:
    path = files.data_dir() / MOVED
    known = moved()
    known += [p for p in pairs if p not in known]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(known, indent=1))
    except OSError as exc:
        log.warning("could not note the moves in %s: %s", path, exc)


def moved() -> list[list[str]]:
    """Every move this node made, [old, new], for the core."""
    try:
        data = json.loads((files.data_dir() / MOVED).read_text())
    except (OSError, ValueError):
        return []
    return [
        [str(p[0]), str(p[1])]
        for p in data
        if isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p)
    ]
