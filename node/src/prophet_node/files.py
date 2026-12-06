"""Files on this machine for the core, in folders the owner granted.

The owner grants folders from Omniscient, for reading or for writing; the
core sends the granted folder (`root`) with each call, and this code checks
every path again here: it must stay inside the root after symlinks are
followed, and it must not be one of the places this node never gives out,
whatever the core asks:

- `~/.ssh`, `~/.gnupg`
- `~/.config/prophet*` (Prophet's and this node's own config, with its token)
- this node's data (`~/.local/share/prophet-node`, with the history below)
- the plugins it runs (`~/Prophet/Plugins`, places.py): their code is the owner's
- any `*.env` file, `.env` or `.env.*`
- Prophet's backups: `~/prophet-backups`, `~/Backups/Prophet`

Files are listed, searched and read; PDF, Word (.docx) and Excel (.xlsx) documents are read
as their text (documents.py). In a folder granted for writing, the
core may also make folders, create text files and change text files: whole
(`replace`) or one exact piece (`edit`). Nothing here deletes, moves or runs a
file, and nothing is written inside `.git`, `.hg` or `.svn`. Before a file is
changed its old text is kept in this node's history
(`~/.local/share/prophet-node/history/<when>/<path>`), the last HISTORY_KEEP of
them, so the owner can take any change back.
"""

import base64
import difflib
import os
import re
import shutil
import tempfile
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from prophet_node import documents

LIST_MAX = 5000  # files in one listing
READ_LINES = 2000  # lines in one read, at most
READ_CHARS = 400_000  # characters in one read, at most
TEXT_MAX = 4 * 2**20  # bytes: a bigger file is listed as too big, not read
SNIFF = 8192  # bytes looked at to tell text from binary
SEARCH_TEXTS = 5  # words or phrases in one search
SEARCH_CHARS = 200  # characters of one of them
SEARCH_HITS = 2000  # lines found in one search, at most
SEARCH_CONTEXT = 3  # lines shown around a hit, at most
HIT_CHARS = 300  # characters of a line shown
WRITE_CHARS = 1_000_000  # characters of one write, at most
CHUNK = 4 * 2**20  # bytes of one piece of a whole file sent through the core, either way
FILE_MAX = 50 * 2**20  # bytes of such a file (Telegram sends bots at most 50 MB)
HISTORY_KEEP = 500  # old versions of changed files kept on this node
NO_WRITE_DIRS = {".git", ".hg", ".svn"}  # a write there could run code (hooks)
SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".idea",
    ".tox",
    "dist",
    "build",
}


class FileError(Exception):
    pass


def _home() -> Path:
    return Path(os.path.expanduser("~")).resolve()


def data_dir() -> Path:
    """This node's own data (the same as the daemon's)."""
    return Path(
        os.path.expanduser(os.environ.get("PROPHET_NODE_DATA", "~/.local/share/prophet-node"))
    ).resolve()


def never(path: Path) -> str | None:
    """Why the node never gives this path out, or None. `path` is resolved."""
    from prophet_node.places import plugins_dir

    home = _home()
    places = {
        home / ".ssh": "~/.ssh",
        home / ".gnupg": "~/.gnupg",
        data_dir(): "this node's own data",
        plugins_dir().resolve(): "the plugins this node runs",
        home / "prophet-backups": "Prophet's backups",
        home / "Backups" / "Prophet": "Prophet's backups",
    }
    for place, why in places.items():
        if path == place or place in path.parents:
            return why
    config = home / ".config"
    for part in [path, *path.parents]:
        if part.parent == config and part.name.startswith("prophet"):
            return "~/.config/prophet"
    if path.name.endswith(".env") or path.name.startswith(".env."):
        return "*.env files"
    return None


def true_names(p: Path) -> Path:
    """An existing absolute path with each name as the disk spells it.

    On a Mac (and Windows) `~/work/projects` opens `~/Work/Projects`, and a
    name typed in NFC opens one stored in NFD; Path.resolve keeps the typed
    spelling. The owner's grant and later paths must compare as the same
    place, so every path is spelled as the folder listing spells it.
    """
    out = Path(p.parts[0])
    for name in p.parts[1:]:
        typed = out / name
        try:
            names = os.listdir(out)
        except OSError:
            out = typed
            continue
        if name not in names:
            key = unicodedata.normalize("NFC", name).casefold()
            for real in names:
                if unicodedata.normalize("NFC", real).casefold() == key:
                    try:
                        if os.path.samefile(out / real, typed):
                            name = real
                            break
                    except OSError:
                        pass
        out = out / name
    return out


def resolve(path: str) -> Path:
    """An absolute path as it really is: `~` expanded, symlinks followed, names
    spelled as on the disk."""
    if not isinstance(path, str) or not path.strip():
        raise FileError("path: a folder or file on this machine")
    p = Path(os.path.expanduser(path.strip()))
    if not p.is_absolute():
        raise FileError("path: a full path, such as /Users/me/Work/project or ~/Work/project")
    try:
        return true_names(p.resolve(strict=True))
    except FileNotFoundError:
        raise FileError(f"{path}: no such file or folder") from None
    except OSError as exc:
        raise FileError(f"{path}: {exc.strerror or exc}") from None


def inside(root: str, path: str | None) -> tuple[Path, Path]:
    """The granted root and a path in it, both resolved and checked."""
    base = resolve(root)
    why = never(base)
    if why:
        raise FileError(f"this node never gives out {why}")
    target = (
        base if not path else resolve(path if path.startswith(("/", "~")) else str(base / path))
    )
    if target != base and base not in target.parents:
        raise FileError(f"{path} is outside the granted folder {base}")
    why = never(target)
    if why:
        raise FileError(f"this node never gives out {why}")
    return base, target


def _text_file(path: Path, size: int) -> bool:
    if size > TEXT_MAX:
        return False
    try:
        with path.open("rb") as f:
            head = f.read(SNIFF)
    except OSError:
        return False
    return b"\0" not in head


# Files that are not read as text, and what to do instead.
PICTURES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}
OLD_OFFICE = {".doc": ".docx", ".xls": ".xlsx", ".ppt": ".pptx"}


def _unread(path: Path, size: int) -> str:
    """Why a file is not read as text, and what may be done instead."""
    suffix = path.suffix.lower()
    if size > TEXT_MAX:
        return f"is over {TEXT_MAX // 2**20} MB: not read as text"
    if suffix in PICTURES:
        return "is a picture: look_at shows it to a model that sees pictures"
    if suffix in OLD_OFFICE:
        return (
            f"is an old Office file ({suffix}): this node reads {OLD_OFFICE[suffix]}"
            " (the owner can save it as one)"
        )
    kind = suffix[1:] if suffix else "binary"
    return f"is a {kind} file, not text: this node reads text, PDF, .docx and .xlsx"


def _content(path: Path, size: int) -> str | None:
    """The text of a text file or a document; None for anything else."""
    if documents.kind(path):
        try:
            return documents.text(path, size)
        except documents.DocumentError:
            return None
    if not _text_file(path, size):
        return None
    return path.read_bytes().decode("utf-8", errors="replace")


def stat(args: dict) -> dict:
    """What a path is, before the owner is asked to grant it. With `new`, the
    path may not exist yet (a file or folder to be made): it is resolved as far
    as it exists."""
    p = _new(args.get("path")) if args.get("new") else resolve(args.get("path"))
    why = never(p)
    if why:
        raise FileError(f"this node never gives out {why}")
    return {"path": str(p), "folder": p.is_dir(), "exists": p.exists()}


def _new(path: str) -> Path:
    """An absolute path that may not exist yet: `~` expanded, the part that
    exists resolved (links followed), the rest plain names."""
    if not isinstance(path, str) or not path.strip():
        raise FileError("path: a folder or file on this machine")
    p = Path(os.path.expanduser(path.strip()))
    if not p.is_absolute():
        raise FileError("path: a full path, such as /Users/me/Work/project or ~/Work/project")
    if ".." in p.parts:
        raise FileError(f"{path}: name the place without ..")
    rest: list[str] = []
    while not p.exists() and not p.is_symlink():
        rest.append(p.name)
        p = p.parent
    if p.is_symlink() and not p.exists():
        raise FileError(f"{path}: a broken link")
    try:
        real = true_names(p.resolve(strict=True))
    except OSError as exc:
        raise FileError(f"{path}: {exc.strerror or exc}") from None
    return real.joinpath(*reversed(rest))


def _walk(base: Path, target: Path, skipped: dict):
    """(relative path, resolved path, size) of each file under `target`, in order.

    Folders such as .git or node_modules, links out of the granted folder and
    the never-given places are left out.
    """
    if target.is_file():
        walk = [(target.parent, [], [target.name])]
    else:
        walk = os.walk(target, followlinks=False)
    for folder, dirs, names in walk:
        folder = Path(folder)
        dirs[:] = sorted(
            d for d in dirs if d not in SKIP_DIRS and never((folder / d).resolve()) is None
        )
        for name in sorted(names):
            p = folder / name
            try:
                real = p.resolve(strict=True)
                if real != base and base not in real.parents:
                    continue  # a link out of the granted folder
                if never(real):
                    skipped["never given"] += 1
                    continue
                size = real.stat().st_size
            except OSError:
                continue
            yield str(p.relative_to(base)), real, size


def listing(args: dict) -> dict:
    """The files under a path in a granted folder: names, sizes and lines.

    Binary and very big files are listed as such and never read.
    """
    base, target = inside(args.get("root"), args.get("path"))
    files, skipped, more = [], {"binary or too big": 0, "never given": 0}, False
    for rel, real, size in _walk(base, target, skipped):
        if len(files) >= LIST_MAX:
            more = True
            break
        entry = {"path": rel, "bytes": size}
        try:
            entry["mtime"] = int(real.stat().st_mtime)  # tells the core's memory a file changed
        except OSError:
            pass
        if documents.kind(real) and size <= documents.DOC_MAX:
            entry["document"] = documents.kind(real)  # its text is taken out when read
        elif _text_file(real, size):
            text = real.read_bytes().decode("utf-8", errors="replace")
            entry.update(chars=len(text), lines=text.count("\n") + (not text.endswith("\n")))
        else:
            entry["text"] = False
            skipped["binary or too big"] += 1
        files.append(entry)
    return {"root": str(base), "files": files, "more": more, "skipped": skipped}


def search(args: dict) -> dict:
    """Lines of the text files under a path in a granted folder that contain any of
    `texts`, ignoring case: plain text, not patterns, so a search cannot hang.

    Each hit has its file, line number and the line itself (cut to HIT_CHARS),
    with up to `context` lines before and after. At most `max_hits` hits.
    """
    base, target = inside(args.get("root"), args.get("path"))
    texts = args.get("texts")
    if (
        not isinstance(texts, list)
        or not texts
        or len(texts) > SEARCH_TEXTS
        or not all(isinstance(t, str) and t.strip() for t in texts)
    ):
        raise FileError(f"texts: 1 to {SEARCH_TEXTS} words or phrases to find")
    needles = [t.strip().casefold()[:SEARCH_CHARS] for t in texts]
    context = args.get("context", 0)
    if type(context) is not int or not 0 <= context <= SEARCH_CONTEXT:
        raise FileError(f"context: 0 to {SEARCH_CONTEXT} lines")
    most = args.get("max_hits", SEARCH_HITS)
    if type(most) is not int or not 1 <= most <= SEARCH_HITS:
        raise FileError(f"max_hits: 1 to {SEARCH_HITS}")
    skipped = {"binary or too big": 0, "never given": 0}
    hits, files, more = [], 0, False
    for rel, real, size in _walk(base, target, skipped):
        content = _content(real, size)
        if content is None:
            skipped["binary or too big"] += 1
            continue
        files += 1
        lines = content.splitlines()
        for n, line in enumerate(lines, start=1):
            low = line.casefold()
            if not any(t in low for t in needles):
                continue
            if len(hits) >= most:
                more = True
                break
            hit = {"path": rel, "line": n, "text": line[:HIT_CHARS]}
            if context:
                hit["before"] = [x[:HIT_CHARS] for x in lines[max(n - 1 - context, 0) : n - 1]]
                hit["after"] = [x[:HIT_CHARS] for x in lines[n : n + context]]
            hits.append(hit)
        if more:
            break
    return {"root": str(base), "hits": hits, "files": files, "more": more, "skipped": skipped}


def read(args: dict) -> dict:
    """Lines of a text file, or of a document's text, in a granted folder, from 1."""
    _, target = inside(args.get("root"), args.get("path"))
    if not target.is_file():
        raise FileError(f"{args.get('path')} is a folder: list it instead")
    size = target.stat().st_size
    if documents.kind(target):
        try:
            text = documents.text(target, size)
        except documents.DocumentError as exc:
            raise FileError(f"{args.get('path')}: {exc}") from None
    elif not _text_file(target, size):
        raise FileError(f"{args.get('path')} {_unread(target, size)}")
    offset = args.get("offset") or 1
    limit = args.get("limit") or READ_LINES
    if type(offset) is not int or offset < 1:
        raise FileError("offset: the first line to read, from 1")
    if type(limit) is not int or limit < 1:
        raise FileError("limit: how many lines to read")
    limit = min(limit, READ_LINES)
    if not documents.kind(target):
        text = target.read_bytes().decode("utf-8", errors="replace")
    lines = text.splitlines()
    out, chars = [], 0
    for n in range(offset, min(offset + limit, len(lines) + 1)):
        line = lines[n - 1]
        if chars + len(line) > READ_CHARS and out:
            break
        out.append(line)
        chars += len(line) + 1
    return {
        "path": str(target),
        "offset": offset,
        "lines": out,
        "total_lines": len(lines),
    }


# ---- writing, in folders granted for writing ---------------------------------------


def _writable(root: str, path: str) -> tuple[Path, Path]:
    """The granted root and a path in it that may not exist yet, both checked."""
    base = resolve(root)
    why = never(base)
    if why:
        raise FileError(f"this node never gives out {why}")
    if not isinstance(path, str) or not path.strip():
        raise FileError("path: a file or folder in the granted folder")
    path = path.strip()
    target = _new(path if path.startswith(("/", "~")) else str(base / path))
    if target != base and base not in target.parents:
        raise FileError(f"{path} is outside the granted folder {base}")
    why = never(target)
    if why:
        raise FileError(f"this node never gives out {why}")
    inner = target.relative_to(base).parts
    if NO_WRITE_DIRS & set(inner) or base.name in NO_WRITE_DIRS:
        raise FileError(f"{path}: nothing is written inside {', '.join(sorted(NO_WRITE_DIRS))}")
    return base, target


def make_folder(args: dict) -> dict:
    """A folder (and the folders above it) in a folder granted for writing."""
    _, target = _writable(args.get("root"), args.get("path"))
    if target.exists():
        if not target.is_dir():
            raise FileError(f"{target} is a file")
        return {"path": str(target), "created": False}
    target.mkdir(parents=True)
    return {"path": str(target), "created": True}


def _old_text(target: Path) -> str:
    if not target.is_file():
        raise FileError(f"{target} is a folder")
    size = target.stat().st_size
    if not _text_file(target, size):
        raise FileError(f"{target} is binary or over {TEXT_MAX // 2**20} MB: not changed")
    try:
        return target.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise FileError(f"{target} is not UTF-8 text: not changed") from None


def _keep(base: Path, target: Path) -> str:
    """Copy a file's old version into this node's history; the oldest go."""
    history = data_dir() / "history"
    when = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    copy = history / when / base.name / target.relative_to(base)
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, copy)
    kept = sorted(p for p in history.iterdir() if p.is_dir())
    for old in kept[: max(len(kept) - HISTORY_KEEP, 0)]:
        shutil.rmtree(old, ignore_errors=True)
    return str(copy)


def _put(target: Path, text: str) -> None:
    """Write a file whole, at once: a new file beside it, then renamed over it,
    so a failure never leaves half a file. The file keeps its permissions."""
    mode = target.stat().st_mode if target.exists() else None
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        if mode is not None:
            os.chmod(tmp, mode & 0o7777)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _summary(target: Path, text: str) -> dict:
    return {
        "path": str(target),
        "lines": text.count("\n") + (bool(text) and not text.endswith("\n")),
        "chars": len(text),
    }


def write(args: dict) -> dict:
    """Create or change a text file in a folder granted for writing.

    `op` "create": a new file (with the folders above it); refused if the file
    exists. "replace": the whole text of an existing text file. "edit": `old`,
    a piece of the file found exactly once, becomes `new` (`_find`: read_file's
    line numbers, spaces at line ends and the indent are forgiven when the piece
    is still found once); the result shows the changed lines, numbered. Before a
    change the old version is kept in this node's history.
    """
    base, target = _writable(args.get("root"), args.get("path"))
    op = args.get("op")
    if op == "create":
        text = args.get("text")
        if not isinstance(text, str) or len(text) > WRITE_CHARS:
            raise FileError(f"text: the file's text, at most {WRITE_CHARS} characters")
        if target.exists() or target.is_symlink():
            raise FileError(
                f"{target} exists: read it and change it with edit_file, or replace it whole"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="") as f:
            f.write(text)
        return {**_summary(target, text), "created": True}
    if op not in ("replace", "edit"):
        raise FileError("op: create, replace or edit")
    if not target.exists():
        raise FileError(f"{target}: no such file: create it instead")
    old_text = _old_text(target)
    if op == "replace":
        text = args.get("text")
        if not isinstance(text, str) or len(text) > WRITE_CHARS:
            raise FileError(f"text: the file's text, at most {WRITE_CHARS} characters")
        if text == old_text:
            return {**_summary(target, text), "changed": False}
        kept = _keep(base, target)
        _put(target, text)
        return {**_summary(target, text), "changed": True, "old_version": kept}
    old, new = args.get("old"), args.get("new")
    if not isinstance(old, str) or not old:
        raise FileError("old: the exact text to change, as it is in the file")
    if not isinstance(new, str) or len(new) > WRITE_CHARS:
        raise FileError(f"new: the text to put in its place, at most {WRITE_CHARS} characters")
    windows = "\r\n" in old_text and "\r\n" not in old
    if windows:  # the file has Windows line ends; the model writes plain ones
        old_text = old_text.replace("\r\n", "\n")
    at, end, new, how = _find(old_text, old, new)
    text = old_text[:at] + new + old_text[end:]
    if len(text) > TEXT_MAX:
        raise FileError(f"the file would be over {TEXT_MAX // 2**20} MB: not changed")
    kept = _keep(base, target)
    _put(target, text.replace("\n", "\r\n") if windows else text)
    first = old_text.count("\n", 0, at) + 1
    out = {
        **_summary(target, text),
        "changed": True,
        "at_line": first,
        "now": _around(text, first, first + new.count("\n")),
        "old_version": kept,
    }
    if how:
        out["matched"] = how
    return out


# ---- finding the piece an edit changes ---------------------------------------------

AROUND = 3  # lines shown before and after a changed piece, or a near miss
NUMBERED = re.compile(r"^\s*\d+[|:-] ?")  # "14| text", as read_file shows lines


def _around(text: str, first: int, last: int) -> str:
    """Lines first..last of text (from 1) with AROUND more on each side, numbered."""
    lines = text.split("\n")
    lo, hi = max(1, first - AROUND), min(len(lines), last + AROUND)
    return "\n".join(f"{n}| {lines[n - 1]}" for n in range(lo, hi + 1))


def _unnumbered(piece: str) -> str | None:
    """`piece` without read_file's line numbers, if every line of it has one."""
    lines = piece.split("\n")
    if not all(NUMBERED.match(x) for x in lines if x.strip()):
        return None
    return "\n".join(NUMBERED.sub("", x, count=1) for x in lines)


def _lines_match(lines: list[str], want: list[str], key) -> list[int]:
    """Where the lines `want` stand in `lines`, compared by `key`: the first index of each."""
    want = [key(x) for x in want]
    keys = [key(x) for x in lines]
    n = len(want)
    return [i for i in range(len(keys) - n + 1) if keys[i : i + n] == want]


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _find(text: str, old: str, new: str) -> tuple[int, int, str, str | None]:
    """(start, end, new, how) of the one piece of `text` that `old` means.

    Exactly first; then, as small models copy a piece, without read_file's line
    numbers, then line by line ignoring spaces at line ends, then ignoring the
    indent (`new` then takes the file's indent). A piece is taken only when it
    is found exactly once; otherwise the error shows the file's nearest lines.
    """
    found = text.count(old)
    if found == 1:
        at = text.index(old)
        return at, at + len(old), new, None
    if found > 1:
        raise FileError(f"old: found {found} times; give more of the text around it")
    plain = _unnumbered(old)
    if plain is not None and plain != old:
        if text.count(plain) == 1:
            at = text.index(plain)
            fixed = _unnumbered(new)
            return at, at + len(plain), new if fixed is None else fixed, "without line numbers"
        old, new = plain, _unnumbered(new) or new
    want = old.strip("\n").split("\n")
    lines = text.split("\n")
    for key, how in ((str.rstrip, "ignoring spaces at line ends"), (str.strip, "ignoring indent")):
        hits = _lines_match(lines, want, key)
        if len(hits) > 1:
            raise FileError(
                f"old: found {len(hits)} times ({how}); give more of the text around it"
            )
        if len(hits) == 1:
            i = hits[0]
            start = sum(len(x) + 1 for x in lines[:i])
            end = start + sum(len(x) + 1 for x in lines[i : i + len(want)]) - 1
            body = new.strip("\n")
            if key is str.strip:
                body = _reindent(body, _indent(want[0]), _indent(lines[i]))
            return start, end, body, how
    raise FileError(
        "old: not found in the file, even ignoring spaces and indent; read it again and copy "
        "the text exactly. The nearest lines in the file:\n" + _nearest(lines, want)
    )


def _reindent(body: str, was: str, now: str) -> str:
    """`body`, its lines moved from the indent `was` to the file's `now`."""
    if was == now:
        return body
    out = []
    for line in body.split("\n"):
        if line.startswith(was):
            out.append(now + line[len(was) :])
        else:
            out.append(line)
    return "\n".join(out)


def _nearest(lines: list[str], want: list[str]) -> str:
    """The file's lines around the one most like the first line of `want`."""
    first = next((x.strip() for x in want if x.strip()), "")
    best, score = 0, -1.0
    for i, line in enumerate(lines):
        ratio = difflib.SequenceMatcher(None, first, line.strip()).ratio()
        if ratio > score:
            best, score = i, ratio
    return _around("\n".join(lines), best + 1, best + 1)


# ---- whole files through the core (Telegram), in pieces --------------------------


def _plain_name(name) -> str:
    """A file name of its own: no folders, no leading dot, nothing hidden."""
    if not isinstance(name, str):
        raise FileError("name: the file's name")
    name = name.replace("\\", "/").rsplit("/", 1)[-1].strip().lstrip(".")
    name = "".join(c for c in name if c.isprintable() and c not in '<>:"|?*')[:200]
    if not name:
        raise FileError("name: the file's name")
    return name


def _free(folder: Path, name: str) -> Path:
    """`name` in `folder`, or name-2, name-3... when it is taken: nothing is overwritten."""
    target = folder / name
    stem, dot, ext = name.rpartition(".")
    if not stem:
        stem, dot, ext = name, "", ""
    n = 1
    while target.exists() or target.is_symlink():
        n += 1
        target = folder / f"{stem}-{n}{dot}{ext}"
    return target


def put(args: dict) -> dict:
    """A whole file the core passes on (one sent to Prophet's Telegram bot) into a
    folder granted for writing, in pieces of CHUNK bytes (base64 in `data`)
    from `offset` up to `total`. The pieces go into a hidden file beside it; the
    last one gives it its name, a free one: nothing is overwritten. Without a
    `name`, only makes sure the folder exists."""
    root = _new(args.get("root"))
    why = never(root)
    if why:
        raise FileError(f"this node never gives out {why}")
    if root.name in NO_WRITE_DIRS or NO_WRITE_DIRS & set(root.parts):
        raise FileError(f"nothing is written inside {', '.join(sorted(NO_WRITE_DIRS))}")
    if root.exists() and not root.is_dir():
        raise FileError(f"{root} is a file")
    root.mkdir(parents=True, exist_ok=True)
    if args.get("name") is None:
        return {"path": str(root)}
    name = _plain_name(args.get("name"))
    offset, total = args.get("offset"), args.get("total")
    if type(total) is not int or not 0 <= total <= FILE_MAX:
        raise FileError(f"total: the file's size, at most {FILE_MAX // 2**20} MB")
    if type(offset) is not int or not 0 <= offset <= total:
        raise FileError("offset: where this piece starts")
    try:
        piece = base64.b64decode(args.get("data") or "", validate=True)
    except (ValueError, TypeError):
        raise FileError("data: the piece, in base64") from None
    if len(piece) > CHUNK or offset + len(piece) > total:
        raise FileError("data: a piece too big")
    part = root / f".{name}.upload"
    if offset == 0:
        mode = "wb"
    else:
        if not part.is_file() or part.stat().st_size != offset:
            raise FileError("the pieces came out of order: send the file again")
        mode = "ab"
    with part.open(mode) as f:
        f.write(piece)
    if offset + len(piece) < total:
        return {"received": offset + len(piece)}
    target = _free(root, name)
    os.replace(part, target)
    return {"path": str(target), "bytes": total}


def get(args: dict) -> dict:
    """A piece of a whole file in a granted folder, for the core to pass on
    (to the owner's Telegram): CHUNK bytes from `offset`, in base64."""
    _, target = inside(args.get("root"), args.get("path"))
    if not target.is_file():
        raise FileError(f"{args.get('path')} is a folder")
    size = target.stat().st_size
    if size > FILE_MAX:
        raise FileError(f"{target.name} is over {FILE_MAX // 2**20} MB")
    offset = args.get("offset") or 0
    if type(offset) is not int or not 0 <= offset <= size:
        raise FileError("offset: where the piece starts")
    with target.open("rb") as f:
        f.seek(offset)
        piece = f.read(CHUNK)
    return {
        "name": target.name,
        "size": size,
        "offset": offset,
        "data": base64.b64encode(piece).decode(),
    }
