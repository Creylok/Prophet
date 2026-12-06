"""Folders on nodes that Prophet may read or write, granted by the owner.

Prophet asks for a folder from a chat (`request_folder`, with `write` for
writing); the node resolves
the path and refuses the places it never gives out. The owner allows or
denies the request on its card in that chat, and the run that asked waits
for the decision and goes on with it (as an agent's approval does). The
owner may revoke a grant on the Nodes page. `list_files`, `search_files`
and `read_file` work only for paths inside a granted folder: checked here, and again on
the node, which follows symlinks and keeps its own list of places it never gives out
(`node/src/prophet_node/files.py`).

A folder granted for writing may also be read. In it `make_folder`,
`write_file` (a new file, or a whole file replaced) and `edit_file` (one exact
piece changed) work; nothing deletes or moves a file, and the node keeps the
old version of every file it changes. In an agent's shadow-mode case these
tools only say what they would have done.

A grant covers every folder under it, however deep: Prophet never asks again
for one of them, a card waiting for a folder above answers a request for one
under it, and allowing a folder closes the cards and drops the grants of the
folders under it that it covers (a grant in memory stays). Paths are compared
as the node spells them, with the disk's names (case and Unicode form on a Mac).

The model never grants anything: a request is a row the owner decides on.
"""

import asyncio
import base64
import logging

from prophet import limits
from prophet.tools import Tool, ToolError

CAPABILITY = "files_read"
SEARCH_CAPABILITY = "files_search"  # nodes from 03.11.2026 on
WRITE_CAPABILITY = "files_write"  # nodes from 04.11.2026 on
PUT_CAPABILITY = "files_put"  # nodes from 07.11.2026 on: whole files in pieces (Telegram)
IMAGE_CAPABILITY = "files_image"  # nodes from 08.11.2026 on: pictures made small for a model
FILES_SHOWN = 300  # files of a listing given to the model; it narrows the path for more
READ_DEFAULT = 400  # lines of a read_file call when the model names no limit
READ_MAX = 2000
WHY_CHARS = 500
HITS_SHOWN = 100  # lines a search_files call gives the model; it narrows for more
SEARCH_HITS = 2000  # lines a search on the node may find, for a task's plan
# run_command (prophet/commands.py) goes with them: it runs only in granted folders.
TOOLS = ("request_folder", "list_files", "search_files", "read_file", "look_at", "run_command")
WRITE_TOOLS = ("make_folder", "write_file", "edit_file")
# What a task's working steps get while a folder is granted: reading only, and
# no request_folder (a task has no chat where the owner would see its card).
READ_TOOLS = ("list_files", "search_files", "read_file", "look_at")
WRITE_CHARS = 1_000_000  # characters of one write, as the node allows
SHADOW_NOTE = "shadow mode: nothing was written"
log = logging.getLogger("prophet.folders")
CHUNK = 3 * 2**20  # bytes of one piece of a whole file on its way to or from a node
POLL = 5.0  # seconds: a decision made elsewhere (another core process) is seen within this


class FolderError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


def within(path: str, root: str) -> bool:
    """`path` is `root` or under it; both as the node resolved them."""
    sep = "\\" if "\\" in root and "/" not in root else "/"
    return path == root or path.startswith(root.rstrip(sep) + sep)


class Folders:
    def __init__(self, db, hub):
        self.db = db
        self.hub = hub
        self._decided: dict[int, asyncio.Event] = {}
        self.listeners: list = []  # async (folder_id): a new request waits (Telegram)

    async def _node(self, conn, name: str) -> dict:
        node = await (
            await conn.execute("SELECT id, name, info FROM nodes WHERE name = %s", (name,))
        ).fetchone()
        if node is None:
            raise ToolError(f"no node {name!r}")
        if CAPABILITY not in ((node["info"] or {}).get("capabilities") or []):
            raise ToolError(f"node {name} cannot read files: update prophet-node there")
        return node

    async def _resolve(self, node: str, path: str, new: bool = False) -> dict:
        """The path as the node sees it; the node refuses the places it never gives.
        With `new` the path may not exist yet (a file or folder to be written)."""
        return await self.hub.call(
            node, "files_stat", {"path": path, **({"new": True} if new else {})}
        )

    async def granted(self, node: str | None = None, write: bool = False) -> list[dict]:
        """Folders granted (for writing only, with `write`)."""
        async with self.db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT f.id, n.name AS node, f.path, f.write FROM node_folders f"
                    " JOIN nodes n ON n.id = f.node_id WHERE f.status = 'granted'"
                    " AND (%s::text IS NULL OR n.name = %s) AND (f.write OR NOT %s)"
                    " ORDER BY n.name, f.path",
                    (node, node, write),
                )
            ).fetchall()

    async def root_for(self, node: str, path: str, write: bool = False) -> tuple[str, str]:
        """The granted folder a path is in, and the path resolved; else ToolError.
        With `write` the folder must be granted for writing, and the path may be new."""
        if write:
            async with self.db.connection() as conn:
                row = await self._node(conn, node)
            if WRITE_CAPABILITY not in ((row["info"] or {}).get("capabilities") or []):
                raise ToolError(f"node {node} cannot write files: update prophet-node there")
        roots = [r["path"] for r in await self.granted(node, write)]
        what = " for writing" if write else ""
        ask = "request_folder with write true" if write else "request_folder"
        if not roots:
            raise ToolError(f"no folder on {node} is granted{what}: ask the owner with {ask} first")
        real = (await self._resolve(node, path, new=write))["path"]
        root = await self._covering(node, real, roots)
        if root is not None:
            return root, real
        raise ToolError(
            f"{real} is not in a folder granted{what} on {node} ("
            + ", ".join(roots)
            + f"): ask the owner with {ask}"
        )

    async def _covering(self, node: str, real: str, roots: list[str]) -> str | None:
        """The granted folder (of `roots`) that `real` is in: a grant covers every
        folder under it, however deep. A grant made before the node spelled names
        as the disk does (~/work for ~/Work on a Mac) is resolved by the node again."""
        for root in sorted(roots, key=len, reverse=True):
            if within(real, root):
                return root
        for root in sorted(roots, key=len, reverse=True):
            try:
                again = (await self._resolve(node, root))["path"]
            except ToolError:
                continue  # the folder is gone or the node refuses it now
            if again != root and within(real, again):
                return root
        return None

    # ---- the owner's side --------------------------------------------------------

    async def ask(
        self,
        node: str,
        path: str,
        why: str,
        run_id: int | None,
        project_id: int | None,
        write: bool = False,
    ) -> dict:
        async with self.db.connection() as conn:
            row = await self._node(conn, node)
        if write and WRITE_CAPABILITY not in ((row["info"] or {}).get("capabilities") or []):
            raise ToolError(f"node {node} cannot write files: update prophet-node there")
        real = await self._resolve(node, path)
        if not real.get("folder"):
            raise ToolError(f"{real['path']} is a file: ask for the folder it is in")
        grants = await self.granted(node, write)
        root = await self._covering(node, real["path"], [g["path"] for g in grants])
        if root is not None:
            g = next(g for g in grants if g["path"] == root)
            return {"status": "granted", "folder": g["path"], "write": g["write"]}
        async with self.db.connection() as conn:
            # A card already waiting for a folder above (writing covers reading)
            # answers this one too: no second card.
            above = await (
                await conn.execute(
                    "SELECT id, path FROM node_folders WHERE node_id = %s"
                    " AND status = 'asked' AND (write OR NOT %s) ORDER BY length(path)",
                    (row["id"], write),
                )
            ).fetchall()
            for a in above:
                if within(real["path"], a["path"]):
                    return {"status": "asked", "request": a["id"], "folder": a["path"]}
            found = await (
                await conn.execute(
                    "SELECT id FROM node_folders WHERE node_id = %s AND path = %s"
                    " AND status = 'asked' AND write = %s",
                    (row["id"], real["path"], write),
                )
            ).fetchone()
            if found is None:
                found = await (
                    await conn.execute(
                        "INSERT INTO node_folders"
                        " (node_id, path, status, why, run_id, project_id, write)"
                        " VALUES (%s, %s, 'asked', %s, %s, %s, %s) RETURNING id",
                        (row["id"], real["path"], why[:WHY_CHARS], run_id, project_id, write),
                    )
                ).fetchone()
                new = found["id"]
            else:
                new = None
        if new is not None:
            await _tell(self.listeners, new)
        return {"status": "asked", "request": found["id"], "folder": real["path"]}

    async def all(self) -> list[dict]:
        """Requests waiting for the owner and folders granted, for Omniscient."""
        async with self.db.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT f.id, n.name AS node, f.path, f.status, f.write, f.why, f.run_id,"
                    " f.project_id, f.created_at, f.decided_at, f.memory, f.memory_project,"
                    " f.memory_scanned_at, f.memory_error,"
                    " (SELECT count(*) FROM memory_files mf WHERE mf.folder_id = f.id)"
                    "  AS memory_files FROM node_folders f"
                    " JOIN nodes n ON n.id = f.node_id"
                    " WHERE f.status IN ('asked', 'granted') ORDER BY f.created_at"
                )
            ).fetchall()

    async def decide(self, folder_id: int, action: str) -> str:
        """allow / deny an asked folder, revoke a granted one, or make a folder
        granted for writing read only (`read_only`)."""
        if action == "read_only":
            async with self.db.connection() as conn:
                row = await (
                    await conn.execute(
                        "UPDATE node_folders SET write = false, decided_at = now()"
                        " WHERE id = %s AND status = 'granted' AND write RETURNING id",
                        (folder_id,),
                    )
                ).fetchone()
            if row is None:
                raise FolderError(409, "not_writable")
            return "granted"
        moves = {"allow": ("asked", "granted"), "deny": ("asked", "denied")}
        moves["revoke"] = ("granted", "revoked")
        if action not in moves:
            raise FolderError(422, "unknown_action")
        before, after = moves[action]
        async with self.db.connection() as conn, conn.transaction():
            row = await (
                await conn.execute(
                    "UPDATE node_folders SET status = %s, decided_at = now()"
                    " WHERE id = %s AND status = %s RETURNING id, node_id, path, write",
                    (after, folder_id, before),
                )
            ).fetchone()
            covered = []
            if row is not None and action == "allow":
                covered = await self._covered(conn, row, folder_id)
        if row is None:
            raise FolderError(409, "not_" + before)
        for fid in [folder_id, *covered]:
            event = self._decided.get(fid)
            if event is not None:
                event.set()
        return after

    async def _covered(self, conn, row: dict, folder_id: int) -> list[int]:
        """A folder just allowed covers the folders under it: their waiting cards
        close (the runs waiting on them go on as allowed), and their grants go
        unless they hold something of their own (in memory, or writing under a
        read grant), so the Nodes page shows one row. Writing covers reading,
        the same folder's read grant included."""
        rows = await (
            await conn.execute(
                "SELECT id, path, status, write, memory FROM node_folders"
                " WHERE node_id = %s AND status IN ('asked', 'granted') AND id <> %s",
                (row["node_id"], folder_id),
            )
        ).fetchall()
        gone = [
            r["id"]
            for r in rows
            if within(r["path"], row["path"])
            and (row["write"] or not r["write"])
            and (r["status"] == "asked" or not r["memory"] or r["path"] == row["path"])
        ]
        if gone:
            await conn.execute(
                "UPDATE node_folders SET status = 'revoked', decided_at = now() WHERE id = ANY(%s)",
                (gone,),
            )
        return [r["id"] for r in rows if r["id"] in gone and r["status"] == "asked"]

    async def _status(self, folder_id: int) -> str:
        """A request's status; 'granted' too when a folder allowed above it
        closed it."""
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT f.status, f.path, f.write, n.name AS node FROM node_folders f"
                    " JOIN nodes n ON n.id = f.node_id WHERE f.id = %s",
                    (folder_id,),
                )
            ).fetchone()
        if row is None:
            return "denied"
        if row["status"] == "revoked":
            grants = await self.granted(row["node"], row["write"])
            if any(within(row["path"], g["path"]) for g in grants):
                return "granted"
        return row["status"]

    async def wait(self, folder_id: int, minutes: int) -> str:
        """The owner's decision on an asked folder; 'asked' if none came in time."""
        event = self._decided.setdefault(folder_id, asyncio.Event())
        loop = asyncio.get_running_loop()
        until = loop.time() + minutes * 60
        try:
            while (status := await self._status(folder_id)) == "asked":
                left = until - loop.time()
                if left <= 0:
                    break
                try:
                    await asyncio.wait_for(event.wait(), min(POLL, left))
                except TimeoutError:
                    pass
        finally:
            self._decided.pop(folder_id, None)
        return status

    # ---- reading -----------------------------------------------------------------

    async def listing(self, node: str, path: str) -> dict:
        root, real = await self.root_for(node, path)
        return await self.hub.call(node, "files_list", {"root": root, "path": real})

    async def search(
        self, node: str, path: str, texts: list[str], context: int = 0, max_hits: int = SEARCH_HITS
    ) -> dict:
        """Lines with any of `texts` (plain text, any case) in files under `path`."""
        async with self.db.connection() as conn:
            row = await self._node(conn, node)
        if SEARCH_CAPABILITY not in ((row["info"] or {}).get("capabilities") or []):
            raise ToolError(f"node {node} cannot search files: update prophet-node there")
        root, real = await self.root_for(node, path)
        return await self.hub.call(
            node,
            "files_search",
            {"root": root, "path": real, "texts": texts, "context": context, "max_hits": max_hits},
        )

    async def read(self, node: str, path: str, offset: int = 1, limit: int = READ_MAX) -> dict:
        root, real = await self.root_for(node, path)
        return await self.hub.call(
            node, "files_read", {"root": root, "path": real, "offset": offset, "limit": limit}
        )

    async def image(
        self, node: str, path: str, side: int | None = None, page: int | None = None
    ) -> dict:
        """A picture in a granted folder, made small on the node: {"path",
        "media_type", "width", "height", "data" (base64)}."""
        async with self.db.connection() as conn:
            row = await self._node(conn, node)
        if IMAGE_CAPABILITY not in ((row["info"] or {}).get("capabilities") or []):
            raise ToolError(f"node {node} cannot show pictures: update prophet-node there")
        root, real = await self.root_for(node, path)
        args = {"root": root, "path": real}
        if side:
            args["side"] = side
        if page:
            args["page"] = page
        return await self.hub.call(node, "files_image", args)

    # ---- writing -----------------------------------------------------------------

    async def would_write(self, node: str, path: str) -> None:
        """For shadow mode, without the node: the path is in a folder granted for
        writing as written (the node would check it again, links followed)."""
        roots = [r["path"] for r in await self.granted(node, write=True)]
        if not any(within(path, root) for root in roots):
            raise ToolError(f"{path} is not in a folder granted for writing on {node}")

    async def make_folder(self, node: str, path: str) -> dict:
        root, real = await self.root_for(node, path, write=True)
        return await self.hub.call(node, "files_mkdir", {"root": root, "path": real})

    async def write(self, node: str, path: str, op: str, **args) -> dict:
        """op create / replace (with `text`) or edit (with `old` and `new`)."""
        root, real = await self.root_for(node, path, write=True)
        return await self.hub.call(
            node, "files_write", {"root": root, "path": real, "op": op, **args}
        )

    # ---- whole files the core passes on (Telegram), never kept here -------------

    async def can_put(self, node: str) -> bool:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute("SELECT info FROM nodes WHERE name = %s", (node,))
            ).fetchone()
        return row is not None and PUT_CAPABILITY in ((row["info"] or {}).get("capabilities") or [])

    async def grant_own(self, node: str, path: str, why: str) -> str:
        """Make `path` on `node` a folder granted for reading and writing, without
        a card: for a folder the owner chose in Settings (Telegram's files). The
        node makes the folder if it is missing. Returns the path as the node spells it."""
        made = await self.hub.call(node, "files_put", {"root": path})
        real = made["path"]
        grants = await self.granted(node, write=True)
        if await self._covering(node, real, [g["path"] for g in grants]) is not None:
            return real
        async with self.db.connection() as conn:
            row = await self._node(conn, node)
            await conn.execute(
                "INSERT INTO node_folders (node_id, path, status, why, write, decided_at)"
                " VALUES (%s, %s, 'granted', %s, true, now())",
                (row["id"], real, why[:WHY_CHARS]),
            )
        return real

    async def put_bytes(self, node: str, root: str, name: str, data: bytes) -> str:
        """Pass a whole file to a folder on the node, in pieces; its path there."""
        offset, out = 0, {}
        while True:
            piece = data[offset : offset + CHUNK]
            out = await self.hub.call(
                node,
                "files_put",
                {
                    "root": root,
                    "name": name,
                    "offset": offset,
                    "total": len(data),
                    "data": base64.b64encode(piece).decode(),
                },
            )
            offset += len(piece)
            if offset >= len(data):
                return out["path"]

    async def get_bytes(self, node: str, path: str) -> tuple[str, bytes]:
        """A whole file from a granted folder, in pieces: its name and bytes."""
        if not await self.can_put(node):
            raise ToolError(f"node {node} cannot send whole files: update prophet-node there")
        root, real = await self.root_for(node, path)
        chunks, offset = [], 0
        while True:
            out = await self.hub.call(
                node, "files_get", {"root": root, "path": real, "offset": offset}
            )
            piece = base64.b64decode(out["data"])
            chunks.append(piece)
            offset += len(piece)
            if not piece or offset >= out["size"]:
                return out["name"], b"".join(chunks)


# ---- the model's tools ---------------------------------------------------------


async def _tell(listeners: list, item_id: int) -> None:
    """A broken listener (Telegram down) must not stop the run that asked."""
    for listener in listeners:
        try:
            await listener(item_id)
        except Exception:
            log.exception("folder request listener failed")


def _text(value, name: str, most: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{name}: required")
    return value.strip()[:most]


async def _shadow(ctx) -> bool:
    """The run is an agent's stage in a shadow-mode case: it must not write."""
    async with ctx.db.connection() as conn:
        run = await (
            await conn.execute(
                "SELECT state->'agent'->>'shadow' AS shadow FROM runs WHERE id = %s",
                (ctx.run_id,),
            )
        ).fetchone()
    return bool(run) and run["shadow"] == "true"


def tools(folders: Folders) -> list[Tool]:
    async def request(args: dict, ctx) -> dict:
        node = _text(args.get("node"), "node", 64)
        path = _text(args.get("path"), "path", 1000)
        why = _text(args.get("why"), "why", WHY_CHARS)
        write = args.get("write", False)
        if type(write) is not bool:
            raise ToolError("write: true to ask for writing, else leave it out")
        async with ctx.db.connection() as conn:
            run = await (
                await conn.execute("SELECT project_id FROM runs WHERE id = %s", (ctx.run_id,))
            ).fetchone()
        out = await folders.ask(
            node, path, why, ctx.run_id, run["project_id"] if run else None, write
        )
        use = (
            "read it and write in it with make_folder, write_file and edit_file"
            if write
            else "read it with list_files and read_file"
        )
        if out["status"] == "granted":
            out["note"] = f"already granted: {use}"
            return out
        minutes = (await limits.read(ctx.db))["approval_minutes"]
        status = await folders.wait(out["request"], minutes)
        if status == "granted":
            return {
                "status": "granted",
                "folder": out["folder"],
                "write": write,
                "note": f"the owner allowed it: {use} now",
            }
        if status == "asked":
            out["note"] = (
                f"no answer within {minutes} min; the card stays in this chat. Tell the "
                "owner what you asked for and why, and stop here."
            )
            return out
        if write:
            raise ToolError(
                f"the owner did not allow writing in {out['folder']}: do not write there"
            )
        raise ToolError(f"the owner did not allow reading {out['folder']}: do not read it")

    async def make_folder(args: dict, ctx) -> dict:
        node = _text(args.get("node"), "node", 64)
        path = _text(args.get("path"), "path", 1000)
        if await _shadow(ctx):
            await folders.would_write(node, path)
            return {"shadow": True, "note": SHADOW_NOTE, "would_make": path}
        return await folders.make_folder(node, path)

    async def write_file(args: dict, ctx) -> dict:
        node = _text(args.get("node"), "node", 64)
        path = _text(args.get("path"), "path", 1000)
        text, replace = args.get("text"), args.get("replace", False)
        if not isinstance(text, str) or len(text) > WRITE_CHARS:
            raise ToolError(f"text: the file's whole text, at most {WRITE_CHARS} characters")
        if type(replace) is not bool:
            raise ToolError("replace: true to replace an existing file whole")
        op = "replace" if replace else "create"
        if await _shadow(ctx):
            await folders.would_write(node, path)
            return {"shadow": True, "note": SHADOW_NOTE, "would_" + op: path, "chars": len(text)}
        out = await folders.write(node, path, op, text=text)
        if out.get("old_version"):
            out["note"] = "the old version is kept on the node"
        return out

    async def edit_file(args: dict, ctx) -> dict:
        node = _text(args.get("node"), "node", 64)
        path = _text(args.get("path"), "path", 1000)
        old, new = args.get("old"), args.get("new")
        if not isinstance(old, str) or not old:
            raise ToolError("old: the exact text to change, copied from the file")
        if not isinstance(new, str) or len(new) > WRITE_CHARS:
            raise ToolError(f"new: the text to put in its place, at most {WRITE_CHARS} characters")
        if await _shadow(ctx):
            await folders.would_write(node, path)
            return {"shadow": True, "note": SHADOW_NOTE, "would_edit": path}
        out = await folders.write(node, path, "edit", old=old, new=new)
        if out.get("old_version"):
            out["note"] = "the old version is kept on the node"
        return out

    async def listing(args: dict, ctx) -> dict:
        node, path = args.get("node"), args.get("path")
        if not node:
            return {
                "granted": [f"{g['node']}:{g['path']}" for g in await folders.granted()],
                "note": "folders you may read; list one with node and path",
            }
        found = await folders.listing(_text(node, "node", 64), _text(path, "path", 1000))
        files = found["files"]
        out = {
            "root": found["root"],
            "files": [
                {
                    "path": f["path"],
                    **({"lines": f["lines"], "chars": f["chars"]} if "lines" in f else {}),
                    **({"text": False, "bytes": f["bytes"]} if f.get("text") is False else {}),
                }
                for f in files[:FILES_SHOWN]
            ],
            "total_files": len(files),
            "skipped": found["skipped"],
        }
        if len(files) > FILES_SHOWN or found.get("more"):
            out["note"] = (
                f"only the first {FILES_SHOWN} files are shown: list a subfolder for the rest"
            )
        return out

    async def read(args: dict, ctx) -> dict:
        offset, limit = args.get("offset", 1), args.get("limit", READ_DEFAULT)
        if type(offset) is not int or offset < 1:
            raise ToolError("offset: the first line, from 1")
        if type(limit) is not int or not 1 <= limit <= READ_MAX:
            raise ToolError(f"limit: from 1 to {READ_MAX} lines")
        got = await folders.read(
            _text(args.get("node"), "node", 64),
            _text(args.get("path"), "path", 1000),
            offset,
            limit,
        )
        lines = got["lines"]
        last = offset + len(lines) - 1
        out = {
            "path": got["path"],
            "lines": f"{offset}-{last} of {got['total_lines']}",
            "text": "\n".join(f"{n}| {line}" for n, line in enumerate(lines, start=offset)),
        }
        if last < got["total_lines"]:
            out["note"] = f"more: read_file with offset {last + 1}"
        return out

    async def search(args: dict, ctx) -> dict:
        texts = [_text(args.get("text"), "text", 200)]
        context = args.get("context", 1)
        if type(context) is not int or not 0 <= context <= 3:
            raise ToolError("context: 0 to 3 lines around each line found")
        found = await folders.search(
            _text(args.get("node"), "node", 64),
            _text(args.get("path"), "path", 1000),
            texts,
            context,
            HITS_SHOWN + 1,
        )
        hits, root = found["hits"], found["root"].rstrip("/\\")
        lines, last = [], None
        for h in hits[:HITS_SHOWN]:
            if h["path"] != last:
                lines.append(f"{root}/{h['path']}")
                last = h["path"]
            first = h["line"] - len(h.get("before", []))
            for n, text in enumerate(h.get("before", []), start=first):
                lines.append(f"  {n}- {text}")
            lines.append(f"  {h['line']}| {h['text']}")
            for n, text in enumerate(h.get("after", []), start=h["line"] + 1):
                lines.append(f"  {n}- {text}")
        out = {
            "root": found["root"],
            "found": f"{min(len(hits), HITS_SHOWN)} lines in {len({h['path'] for h in hits})} "
            f"of {found['files']} text files",
            "text": "\n".join(lines) or "nothing found",
        }
        if len(hits) > HITS_SHOWN or found.get("more"):
            out["note"] = (
                f"only the first {HITS_SHOWN} lines are shown: search a subfolder or for "
                "something more exact"
            )
        return out

    node = {"type": "string", "description": "the machine, as on the Nodes page, e.g. mac"}
    return [
        Tool(
            "request_folder",
            "Ask the owner for access to a folder on a machine, when the owner wants you to "
            "read files there, or (with write true) to make folders and create or change "
            "files there. The owner allows it on a card in this chat, and this call waits "
            "for the answer. Never ask for keys, passwords or backups.",
            {
                "type": "object",
                "properties": {
                    "node": node,
                    "path": {"type": "string", "description": "the folder's full path"},
                    "why": {"type": "string", "description": "what you will read or write"},
                    "write": {
                        "type": "boolean",
                        "description": "true to write there too; leave it out to only read",
                    },
                },
                "required": ["node", "path", "why"],
            },
            request,
        ),
        Tool(
            "list_files",
            "The files in a granted folder with their lines and sizes. Without arguments: "
            "the folders the owner granted.",
            {
                "type": "object",
                "properties": {
                    "node": node,
                    "path": {"type": "string", "description": "a granted folder or a folder in it"},
                },
                "required": [],
            },
            listing,
            concurrent=True,
        ),
        Tool(
            "search_files",
            "Find lines with a word or phrase in the text files and PDF/.docx/.xlsx documents of a "
            "granted folder, like "
            "grep: plain text, any case; call it again for another word. Lines found are "
            'marked "14| text", lines around them "13- text". Search first when the owner '
            "asks to find something, then read what you need with read_file.",
            {
                "type": "object",
                "properties": {
                    "node": node,
                    "path": {"type": "string", "description": "a granted folder or a file in it"},
                    "text": {"type": "string", "description": "the word or phrase to find"},
                    "context": {
                        "type": "integer",
                        "description": "lines shown before and after each line found, 0-3",
                    },
                },
                "required": ["node", "path", "text"],
            },
            search,
            concurrent=True,
        ),
        Tool(
            "read_file",
            "Lines of a text file, or of a PDF/.docx/.xlsx document's text, in a granted folder, "
            'numbered ("14| text"). Cite what you '
            "use with its file and line.",
            {
                "type": "object",
                "properties": {
                    "node": node,
                    "path": {"type": "string", "description": "the file's full path"},
                    "offset": {"type": "integer", "description": "the first line, from 1"},
                    "limit": {"type": "integer", "description": f"lines, at most {READ_MAX}"},
                },
                "required": ["node", "path"],
            },
            read,
            concurrent=True,
        ),
        # Writing: in folders granted for writing only; never deletes or moves.
        Tool(
            "make_folder",
            "Make a folder (and the folders above it) in a folder the owner granted for "
            "writing. A folder that exists is left as it is.",
            {
                "type": "object",
                "properties": {
                    "node": node,
                    "path": {"type": "string", "description": "the new folder's full path"},
                },
                "required": ["node", "path"],
            },
            make_folder,
        ),
        Tool(
            "write_file",
            "Create a text file (UTF-8) in a folder the owner granted for writing, with "
            "the folders above it. An existing file is refused unless replace is true: "
            "then its whole text is replaced, so read it first. To change a part of a "
            "file use edit_file. The node keeps the old version of a file it changes.",
            {
                "type": "object",
                "properties": {
                    "node": node,
                    "path": {"type": "string", "description": "the file's full path"},
                    "text": {"type": "string", "description": "the file's whole text"},
                    "replace": {
                        "type": "boolean",
                        "description": "true to replace an existing file whole",
                    },
                },
                "required": ["node", "path", "text"],
            },
            write_file,
        ),
        Tool(
            "edit_file",
            "Change one piece of a text file in a folder the owner granted for writing: "
            "old, copied from the file (read it first) and found there exactly once, "
            "becomes new. Line numbers copied from read_file, spaces at line ends and a "
            "different indent are forgiven when the piece is still found once. Give a few "
            "lines around the piece if it is found more than once. The result shows the "
            "changed lines with their numbers, so there is no need to read the file again. "
            "The node keeps the old version.",
            {
                "type": "object",
                "properties": {
                    "node": node,
                    "path": {"type": "string", "description": "the file's full path"},
                    "old": {"type": "string", "description": "the exact text to change"},
                    "new": {"type": "string", "description": "the text to put in its place"},
                },
                "required": ["node", "path", "old", "new"],
            },
            edit_file,
        ),
    ]
