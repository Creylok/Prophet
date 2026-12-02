"""Files in memory: folders on nodes the owner marks "in memory", and
Prophet's own help (src/prophet/help).

A marked folder is read through its node like any granted folder
(`Folders.listing` and `Folders.read`, so the grant is checked) every
SCAN_EVERY seconds, and when the owner marks it. Only text files with a
known suffix are taken, and PDF and Word documents, whose text the node
takes out. A file is read again only when its stamp (size,
characters, modification time) changed; a file gone from the folder is
forgotten, and so is the whole folder once it is unmarked or revoked.
Each node call is a traced tool span in a run of the "Memory index" chat.

The help pages ship with the core and are global, confirmed documents: a
page that changes with a release is cut and embedded again.
"""

import hashlib
import html
import re
import time
from datetime import UTC, datetime
from importlib import resources

from psycopg.types.json import Jsonb

from prophet.tools import ToolError

SCAN_EVERY = 600.0  # seconds between two scans of a marked folder
MAX_FILES = 2000  # files of one folder taken into memory
FILE_CHARS = 400_000  # characters of one file taken; the rest is left out
READ_LINES = 2000  # lines per read call, as the node allows
NO_MODEL = "(no model)"

TEXT_SUFFIXES = {
    # documents
    ".md", ".markdown", ".mdx", ".txt", ".text", ".rst", ".adoc", ".org", ".tex",
    ".html", ".htm",
    ".pdf", ".docx", ".xlsx",  # their text, taken out by the node (an older one: binary)
    # code and configuration
    ".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".sql", ".sh", ".go", ".rs", ".java",
    ".kt", ".swift", ".rb", ".php", ".c", ".h", ".cpp", ".hpp", ".cs", ".lua", ".r",
    ".yaml", ".yml", ".toml", ".ini", ".cfg",
}  # fmt: skip

_UPSERT = """
INSERT INTO memory_items (project_id, kind, source, source_id, title, body, trust, hash)
VALUES (%(project)s, 'document', %(source)s, %(id)s, %(title)s, %(body)s, %(trust)s, md5(%(body)s))
ON CONFLICT (source, source_id) DO UPDATE SET
    project_id = excluded.project_id, title = excluded.title, body = excluded.body,
    hash = excluded.hash, happened_at = now(), updated_at = now()
WHERE memory_items.hash <> excluded.hash
   OR memory_items.project_id IS DISTINCT FROM excluded.project_id
"""

# Files of folders no longer in memory (unmarked, revoked), and help pages
# no longer shipped, are forgotten.
FORGET = """
WITH gone AS (
    DELETE FROM memory_files mf
    WHERE mf.folder_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM node_folders f WHERE f.id = mf.folder_id AND f.memory
          AND f.status = 'granted')
    RETURNING id
)
DELETE FROM memory_items WHERE source = 'file' AND source_id IN (SELECT id FROM gone)
"""


def suffix(path: str) -> str:
    name = re.split(r"[\\/]", path)[-1].lower()
    return name[name.rfind(".") :] if "." in name else ""


def taken(path: str) -> bool:
    return suffix(path) in TEXT_SUFFIXES


_DROP = re.compile(r"<(script|style|head)\b.*?</\1\s*>", re.S | re.I)
_BLOCK = re.compile(r"<\s*(br|/p|/div|/li|/tr|/h[1-6]|/section|/article)\b[^>]*>", re.I)
_HEAD = re.compile(r"<h([1-6])\b[^>]*>", re.I)
_INLINE = re.compile(r"</?(a|b|i|u|em|strong|span|code|small|sub|sup|mark|abbr)\b[^>]*>", re.I)


def html_text(text: str) -> str:
    """The readable text of an HTML page, headings kept as Markdown ones."""
    text = _DROP.sub(" ", text)
    text = _HEAD.sub(lambda m: "\n\n" + "#" * int(m[1]) + " ", text)
    text = _BLOCK.sub("\n\n", text)
    text = _INLINE.sub("", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n\n+", "\n\n", text).strip()


def as_text(path: str, text: str) -> str:
    return html_text(text) if suffix(path) in (".html", ".htm") else text


async def _file_id(conn, folder_id, path: str) -> tuple[int, str | None]:
    row = await (
        await conn.execute(
            "SELECT id, stamp FROM memory_files WHERE folder_id IS NOT DISTINCT FROM %s"
            " AND path = %s",
            (folder_id, path),
        )
    ).fetchone()
    if row:
        return row["id"], row["stamp"]
    row = await (
        await conn.execute(
            "INSERT INTO memory_files (folder_id, path, stamp) VALUES (%s, %s, '') RETURNING id",
            (folder_id, path),
        )
    ).fetchone()
    return row["id"], None


async def _store(conn, file_id, stamp, *, project, source, title, body, trust) -> int:
    await conn.execute(
        "UPDATE memory_files SET stamp = %s, read_at = now() WHERE id = %s", (stamp, file_id)
    )
    if not body.strip():
        cur = await conn.execute(
            "DELETE FROM memory_items WHERE source = %s AND source_id = %s", (source, file_id)
        )
        return cur.rowcount
    cur = await conn.execute(
        _UPSERT,
        {
            "project": project,
            "source": source,
            "id": file_id,
            "title": title,
            "body": body,
            "trust": trust,
        },
    )
    return cur.rowcount


# ---- Prophet's own help ----------------------------------------------------------


def help_pages() -> dict[str, str]:
    """name -> text of each page in src/prophet/help."""
    pages = {}
    for entry in resources.files("prophet.help").iterdir():
        if entry.name.endswith(".md"):
            pages[entry.name] = entry.read_text("utf-8")
    return pages


def _page_title(name: str, text: str) -> str:
    first = text.lstrip().split("\n", 1)[0]
    return first.lstrip("# ").strip() if first.startswith("#") else name.removesuffix(".md")


async def sync_help(conn) -> int:
    """Put the help pages into memory; returns how many changed."""
    pages = help_pages()
    changed = 0
    for name, text in sorted(pages.items()):
        stamp = hashlib.sha256(text.encode()).hexdigest()
        file_id, old = await _file_id(conn, None, name)
        if old == stamp:
            continue
        changed += await _store(
            conn,
            file_id,
            stamp,
            project=None,
            source="help",
            title="Prophet help: " + _page_title(name, text),
            body=text,
            trust="confirmed",
        )
    gone = await (
        await conn.execute(
            "DELETE FROM memory_files WHERE folder_id IS NULL AND NOT (path = ANY(%s))"
            " RETURNING id",
            (list(pages),),
        )
    ).fetchall()
    if gone:
        await conn.execute(
            "DELETE FROM memory_items WHERE source = 'help' AND source_id = ANY(%s)",
            ([g["id"] for g in gone],),
        )
    return changed + len(gone)


# ---- folders on nodes ------------------------------------------------------------


def _join(root: str, rel: str) -> str:
    sep = "\\" if "\\" in root and "/" not in root else "/"
    return root.rstrip(sep) + sep + rel


class Scan:
    """One scan of one marked folder, traced in a run of its own."""

    def __init__(self, db, folders, folder: dict, trace):
        self.db = db
        self.folders = folders
        self.folder = folder
        self.trace = trace  # async (conn, run_id, step, kind, name, input, output, ...)
        self.run_id = None
        self.step = 0

    async def _call(self, name: str, args: dict, call):
        """A traced node call; ToolError when it fails (an offline node is not traced)."""
        node = self.folder["node"]
        started, t0 = datetime.now(UTC), time.monotonic()
        output, error = None, None
        try:
            output = await call()
        except ToolError as exc:
            error = str(exc)
            if error.endswith("is offline"):
                raise
        async with self.db.connection() as conn:
            if self.run_id is None:
                self.run_id = (
                    await (
                        await conn.execute(
                            "INSERT INTO runs (conversation_id, status, model, state)"
                            " SELECT (value #>> '{}')::bigint, 'running', %s, %s"
                            " FROM settings WHERE key = 'memory_conversation' RETURNING id",
                            (NO_MODEL, Jsonb({"messages": [], "folder": self.folder["id"]})),
                        )
                    ).fetchone()
                )["id"]
            shown = output
            if name.endswith("files_read") and isinstance(output, dict):
                shown = {k: v for k, v in output.items() if k != "lines"}
                shown["lines_read"] = len(output.get("lines") or [])
            await self.trace(
                conn, self.run_id, self.step, "tool", f"{node}/{name}", {"arguments": args},
                shown, started, t0, error=error, node=node,
            )  # fmt: skip
            self.step += 1
        if error:
            raise ToolError(error)
        return output

    async def _read_all(self, path: str) -> str:
        lines: list[str] = []
        chars, offset = 0, 1
        while chars < FILE_CHARS:
            out = await self._call(
                "files_read",
                {"path": path, "offset": offset, "limit": READ_LINES},
                lambda o=offset: self.folders.read(self.folder["node"], path, o, READ_LINES),
            )
            got = out.get("lines") or []
            lines += got
            chars += sum(len(x) + 1 for x in got)
            offset += len(got)
            if not got or offset > (out.get("total_lines") or 0):
                break
        return "\n".join(lines)[:FILE_CHARS]

    async def run(self) -> dict:
        f = self.folder
        error, read, forgot = None, 0, 0
        try:
            listing = await self._call(
                "files_list",
                {"path": f["path"]},
                lambda: self.folders.listing(f["node"], f["path"]),
            )
            files = [
                e
                for e in listing.get("files") or []
                if e.get("text", True) is not False and taken(e["path"])
            ][:MAX_FILES]
            async with self.db.connection() as conn:
                known = {
                    r["path"]: r
                    for r in await (
                        await conn.execute(
                            "SELECT id, path, stamp FROM memory_files WHERE folder_id = %s",
                            (f["id"],),
                        )
                    ).fetchall()
                }
            seen = set()
            for e in files:
                rel = e["path"]
                seen.add(rel)
                stamp = f"{e.get('bytes')}:{e.get('chars')}:{e.get('mtime', '')}"
                if rel in known and known[rel]["stamp"] == stamp:
                    continue
                text = await self._read_all(_join(f["path"], rel))
                async with self.db.connection() as conn:
                    file_id, _ = await _file_id(conn, f["id"], rel)
                    await _store(
                        conn,
                        file_id,
                        stamp,
                        project=f["memory_project"],
                        source="file",
                        title=f"{rel} ({f['node']}:{f['path']})",
                        body=as_text(rel, text),
                        trust="auto",
                    )
                read += 1
            gone = [r["id"] for p, r in known.items() if p not in seen]
            if gone:
                async with self.db.connection() as conn:
                    await conn.execute(
                        "DELETE FROM memory_items WHERE source = 'file' AND source_id = ANY(%s)",
                        (gone,),
                    )
                    await conn.execute("DELETE FROM memory_files WHERE id = ANY(%s)", (gone,))
                forgot = len(gone)
        except ToolError as exc:
            error = str(exc)
        async with self.db.connection() as conn:
            await conn.execute(
                "UPDATE node_folders SET memory_scanned_at = now(), memory_error = %s"
                " WHERE id = %s",
                (error, f["id"]),
            )
            if self.run_id is not None:
                await conn.execute(
                    "UPDATE runs SET status = %s, error = %s, steps = %s, finished_at = now()"
                    " WHERE id = %s",
                    ("failed" if error else "done", error, self.step, self.run_id),
                )
        return {"read": read, "forgot": forgot, "error": error}


async def due(conn) -> list[dict]:
    """Marked folders whose next scan is due."""
    return await (
        await conn.execute(
            "SELECT f.id, n.name AS node, f.path, f.memory_project FROM node_folders f"
            " JOIN nodes n ON n.id = f.node_id WHERE f.memory AND f.status = 'granted'"
            " AND (f.memory_scanned_at IS NULL"
            "  OR f.memory_scanned_at < now() - make_interval(secs => %s))"
            " ORDER BY f.id",
            (SCAN_EVERY,),
        )
    ).fetchall()


async def node_back(conn, node_id: int) -> int:
    """A node connected again: its marked folders whose last scan failed (it was
    offline, say) lose that error and are read again now, not SCAN_EVERY later.
    Returns how many."""
    cur = await conn.execute(
        "UPDATE node_folders SET memory_scanned_at = NULL, memory_error = NULL"
        " WHERE node_id = %s AND memory"
        " AND status = 'granted' AND memory_error IS NOT NULL",
        (node_id,),
    )
    return cur.rowcount


async def mark(conn, folder_id: int, on: bool, project_id: int | None) -> bool:
    """Put a granted folder into memory (for a project, or everywhere) or take it out."""
    if project_id is not None:
        found = await (
            await conn.execute("SELECT 1 FROM projects WHERE id = %s", (project_id,))
        ).fetchone()
        if found is None:
            raise ValueError("no such project")
    cur = await conn.execute(
        "UPDATE node_folders SET memory = %s, memory_project = %s, memory_scanned_at = NULL,"
        " memory_error = NULL WHERE id = %s AND status = 'granted'",
        (on, project_id if on else None, folder_id),
    )
    if cur.rowcount and on:
        # A folder put into another project's memory: its files move with it.
        await conn.execute(
            "UPDATE memory_items m SET project_id = %s FROM memory_files mf"
            " WHERE m.source = 'file' AND m.source_id = mf.id AND mf.folder_id = %s",
            (project_id, folder_id),
        )
    return cur.rowcount == 1
