"""Telegram channel: the owner talks to Prophet from a private chat with a bot.

The bot is set up in Settings → Telegram: its token (from @BotFather) is
stored encrypted with the vault key, and the owner links their Telegram
account by sending the bot a one-time code from Omniscient. The variables
PROPHET_TELEGRAM_TOKEN and PROPHET_TELEGRAM_OWNER_ID still work; what
Settings holds wins over them.

The core long-polls the Bot API (no open ports). Only messages from the
owner in a private chat are handled; everything else is ignored, except a
valid link code. A message goes into the chat the owner chose with
/projects: the main Prophet chat or a project's chat, the same chats as in
Omniscient. A reply to one of the bot's messages goes to that message's
chat. When a run that started from Telegram ends, its answer (or what went
wrong) is sent back, marked with the project's name.

Questions Prophet asks the owner are sent here too. A reply to a question's
message answers it; so does any message while exactly one question is open.
A voice message, when a model is chosen for Speech to text, is made into
words (`speech.py`), shown back as "🎙 …" and then handled like typed text.
"""

import asyncio
import html
import json
import logging
import re
import secrets
import time

import httpx
from psycopg.types.json import Jsonb

from prophet import answer_sources, goals, reminders, telegram_format
from prophet.agent import MAIN_CONVERSATION, AgentRunner, RunError
from prophet.approvals import DECISIONS, ApprovalError, attachment_names
from prophet.commands import DECISIONS as COMMAND_DECISIONS
from prophet.commands import CommandError, auto_covers
from prophet.folders import FolderError
from prophet.speech import SpeechError
from prophet.tools import Tool, ToolError
from prophet.vault import Vault, VaultError

log = logging.getLogger("prophet.telegram")


class _HideToken(logging.Filter):
    """httpx logs each request's URL, and a Bot API URL holds the bot's token:
    the token is cut out of every such line, whatever the log level."""

    BOT = re.compile(r"(api\.telegram\.org/(?:file/)?bot)[^/\s\"']+")

    def filter(self, record: logging.LogRecord) -> bool:
        text = record.getMessage()
        if "api.telegram.org" in text:
            record.msg, record.args = self.BOT.sub(r"\1<token>", text), None
        return True


logging.getLogger("httpx").addFilter(_HideToken())
LIMIT = 4000  # Telegram allows 4096 characters per message
KEY = "telegram"  # in `settings`: {secret, hint, bot, owner_id}
OFFSET = "telegram_offset"
PLACE = "telegram_project"  # {"id": project id or null}: where the owner's messages go
TAG = re.compile(r"^\[([^\]\n]{1,200})\] ")
QUESTION = re.compile(r"^(?:\[[^\]\n]{1,200}\] )?Question #(\d+)")
TOKEN = re.compile(r"\d{3,15}:[A-Za-z0-9_-]{30,64}")
CODE_SECONDS = 600
RECENT = 2  # messages shown when the owner switches chats
RECENT_CHARS = 300
FILES_PATH = "~/Prophet/Telegram"  # where files sent to the bot go, on a node
FILES_WHY = "Files sent to Prophet's Telegram bot (Settings → Telegram)"
GET_MAX = 20 * 2**20  # Telegram gives bots files up to 20 MB
ALBUM_WAIT = 1.5  # seconds: the photos of an album that come within this go as one message
SEND_MAX = 50 * 2**20  # and takes files up to 50 MB from them
SEND_FILE = "send_file"
LONG_PARTS = 3  # an answer longer than this many messages also comes as a file
FILE_NAME = "answer.html"
ARGS_CHARS = 1500  # of an approval card's arguments
COMMANDS = [
    {"command": "projects", "description": "Choose a chat: Prophet or a project"},
    {"command": "prophet", "description": "Back to the main Prophet chat"},
    {"command": "stop", "description": "Pause the current run after its step"},
    {"command": "resume", "description": "Resume a paused run"},
    {"command": "cancel", "description": "Cancel the current run"},
]


def split(text: str, limit: int = LIMIT) -> list[str]:
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")
    parts.append(text)
    return parts


def _media(message: dict) -> tuple[str, dict] | None:
    """A file the message carries, as (kind, Telegram's object); a photo's biggest size."""
    for kind in ("document", "audio", "video", "voice", "video_note", "animation"):
        if message.get(kind):
            return kind, message[kind]
    if message.get("photo"):
        return "photo", message["photo"][-1]
    return None


def _default_name(kind: str, file_path: str) -> str:
    ext = file_path.rpartition(".")[2] if "." in file_path else "bin"
    when = time.strftime("%Y%m%d-%H%M%S")
    return f"{kind}-{when}.{ext}"


def send_file_tool(gateway: "TelegramGateway") -> Tool:
    async def run(args: dict, ctx) -> dict:
        node, path = args.get("node"), args.get("path")
        if not isinstance(node, str) or not node.strip():
            raise ToolError("node: the machine, as on the Nodes page")
        if not isinstance(path, str) or not path.strip():
            raise ToolError("path: the file's full path in a granted folder")
        caption = args.get("caption") or ""
        if not isinstance(caption, str):
            raise ToolError("caption: a short text under the file")
        return await gateway.send_file(node.strip(), path.strip(), caption)

    return Tool(
        SEND_FILE,
        "Send the owner a file from a granted folder on a machine, to the owner's Telegram "
        "(when the bot is set up). Use it when the owner asks for a file or to get "
        "something you wrote as a file.",
        {
            "type": "object",
            "properties": {
                "node": {"type": "string", "description": "the machine, e.g. mac"},
                "path": {"type": "string", "description": "the file's full path"},
                "caption": {"type": "string", "description": "a short line under the file"},
            },
            "required": ["node", "path"],
        },
        run,
    )


def is_private_key(key: str) -> bool:
    """Settings rows that GET /api/settings must never return."""
    return key == KEY


def _hint(token: str) -> str:
    return f"{token.split(':', 1)[0]}:…{token[-4:]}"


class TelegramError(Exception):
    """What the Bot API answered with ok: false. Never holds the token."""


class TelegramGateway:
    def __init__(
        self,
        runner: AgentRunner,
        db,
        vault: Vault,
        env_token: str | None = None,
        env_owner_id: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        poll_timeout: int = 50,
        approvals=None,
        folders=None,
        commands=None,
        speech=None,
    ):
        self.runner = runner
        self.speech = speech  # voice messages as words, when a speech model is chosen
        self.approvals = approvals
        self.folders = folders
        self.commands = commands
        self.db = db
        self.vault = vault
        self.env_token = env_token
        self.env_owner_id = env_owner_id
        self.poll_timeout = poll_timeout
        self.token: str | None = None
        self.owner_id: int | None = None
        self.source: str | None = None  # "settings", "environment" or None
        self.error: str | None = None  # the last polling failure, until a poll works
        self._code: tuple[str, float] | None = None
        self._task: asyncio.Task | None = None
        # Photos of one album come one by one: kept here until the album is whole.
        self._albums: dict[str, list[dict]] = {}
        self._album_tasks: set[asyncio.Task] = set()
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(poll_timeout + 10, connect=10), transport=transport
        )
        runner.on_finish(self._on_finish)
        runner.on_question(self._on_question)
        if approvals is not None:
            approvals.listeners.append(self._on_approval)
        if folders is not None:
            folders.listeners.append(self._on_folder)
        if commands is not None:
            commands.listeners.append(self._on_command)

    # ---- setup ------------------------------------------------------------------

    async def _stored(self) -> dict:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute("SELECT value FROM settings WHERE key = %s", (KEY,))
            ).fetchone()
        return row["value"] if row else {}

    async def _store(self, value: dict) -> None:
        async with self.db.connection() as conn:
            if value:
                await conn.execute(
                    "INSERT INTO settings (key, value) VALUES (%s, %s)"
                    " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
                    (KEY, Jsonb(value)),
                )
            else:
                await conn.execute("DELETE FROM settings WHERE key = %s", (KEY,))

    async def start(self) -> None:
        """Read the setup and poll if there is a token. Called again after each change."""
        await self.stop()
        stored = await self._stored()
        self.token, self.source, self.error = None, None, None
        if stored.get("secret"):
            try:
                self.token, self.source = self.vault.decrypt(stored["secret"].encode()), "settings"
            except VaultError as exc:
                self.error = str(exc)
        elif self.env_token:
            self.token, self.source = self.env_token, "environment"
        self.owner_id = stored.get("owner_id") or self.env_owner_id
        if self.token:
            self._task = asyncio.create_task(self.run_forever())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def close(self) -> None:
        await self.stop()
        await self._http.aclose()

    async def status(self) -> dict:
        stored = await self._stored()
        place = await self._place()
        return {
            "source": self.source,
            "hint": stored.get("hint") if self.source == "settings" else None,
            "bot": stored.get("bot") if self.source == "settings" else None,
            "env_token": bool(self.env_token),
            "owner": self.owner_id is not None,
            "owner_from": (
                "settings"
                if stored.get("owner_id")
                else ("environment" if self.env_owner_id else None)
            ),
            "polling": self._task is not None and not self._task.done(),
            "error": self.error,
            "chat": place["name"] if place else "Prophet",
            "files": await self.files_place(stored),
            "files_path": stored.get("files_path") or FILES_PATH,
            "file_nodes": [
                n
                for n in sorted(self.folders.hub.online() if self.folders else [])
                if await self.folders.can_put(n)
            ],
        }

    async def set_files(self, node: str, path: str) -> dict:
        """Where files sent to the bot go: a folder on a node, granted for reading
        and writing (the owner chose it here)."""
        path = (path or "").strip() or FILES_PATH
        if self.folders is None or node not in self.folders.hub.online():
            raise ValueError(f"node {node} is not connected")
        if not await self.folders.can_put(node):
            raise ValueError(f"node {node} cannot take files: update prophet-node there")
        try:
            await self.folders.grant_own(node, path, FILES_WHY)
        except Exception as exc:
            raise ValueError(str(exc) or type(exc).__name__) from None
        stored = await self._stored()
        stored.update(files_node=node, files_path=path)
        await self._store(stored)
        return await self.status()

    async def files_place(self, stored: dict | None = None) -> dict | None:
        """The node and folder files from Telegram go to: the one chosen in
        Settings, else ~/Prophet/Telegram on the first connected node that can
        take them. None while no such node is connected. Files attached in
        Omniscient go to the same node (into ~/Prophet/Uploads)."""
        if self.folders is None:
            return None
        stored = stored if stored is not None else await self._stored()
        online = sorted(self.folders.hub.online())
        chosen = stored.get("files_node")
        nodes = [chosen] if chosen in online else []
        nodes += [n for n in online if n != chosen]
        for node in nodes:
            if await self.folders.can_put(node):
                return {
                    "node": node,
                    "path": stored.get("files_path") or FILES_PATH,
                    "chosen": node == chosen,
                }
        return None

    async def _take_media(self, message: dict) -> None:
        """A file or photo from the owner; the photos of an album wait for each other."""
        group = message.get("media_group_id")
        if not group:
            await self._take_files([message])
            return
        self._albums.setdefault(group, []).append(message)
        if len(self._albums[group]) == 1:
            task = asyncio.create_task(self._album(group))
            self._album_tasks.add(task)
            task.add_done_callback(self._album_tasks.discard)

    async def _album(self, group: str) -> None:
        await asyncio.sleep(ALBUM_WAIT)
        try:
            await self._take_files(self._albums.pop(group, []))
        except Exception:
            log.exception("Telegram album failed")

    async def _take_files(self, messages: list[dict]) -> None:
        """Files the owner sent (one, or an album): through the core (never kept
        here) into the Telegram folder on a node, then into the chat as one
        message that names them; the model sees the photos among them."""
        if not messages:
            return
        place = await self.files_place()
        if place is None:
            await self.send(
                "No connected machine can take files: connect one on the Nodes page, with "
                "prophet-node updated."
            )
            return
        files, captions = [], []
        for message in messages:
            kind, media = _media(message)
            caption = (message.get("caption") or "").strip()
            if caption:
                captions.append(caption)
            size = media.get("file_size") or 0
            if size > GET_MAX:
                await self.send(
                    f"This file is {size / 2**20:.0f} MB: Telegram gives bots files up to "
                    f"{GET_MAX // 2**20} MB. Put it in the folder on the node yourself."
                )
                continue
            info = await self._call("getFile", file_id=media["file_id"])
            response = await self._http.get(
                f"https://api.telegram.org/file/bot{self.token}/{info['file_path']}"
            )
            if response.status_code != 200:
                raise TelegramError(f"getFile download: HTTP {response.status_code}")
            name = media.get("file_name") or _default_name(kind, info["file_path"])
            try:
                root = await self.folders.grant_own(place["node"], place["path"], FILES_WHY)
                saved = await self.folders.put_bytes(place["node"], root, name, response.content)
            except Exception as exc:
                await self.send(f"Could not save the file on {place['node']}: {exc}")
                continue
            files.append({"node": place["node"], "path": saved})
        if not files:
            return
        text = "\n\n".join(captions)
        first = messages[0]
        if text or (first.get("reply_to_message") or {}).get("text"):
            question_id = await self._question_for(first)
            if question_id is not None:
                if await self.runner.answer(question_id, text, channel="telegram", files=files):
                    await self.send(f"Answer to question #{question_id} received, continuing.")
                    return
        project = await self._chat_for(first)
        try:
            await self.runner.ask(
                text, channel="telegram", project_id=project["id"] if project else None, files=files
            )
        except RunError as exc:
            await self.send(str(exc))
            return
        await self._call("sendChatAction", chat_id=self.owner_id, action="typing")

    async def send_file(self, node: str, path: str, caption: str = "") -> dict:
        """A file from a granted folder to the owner's Telegram (the send_file tool)."""
        if not self.token or self.owner_id is None:
            raise ToolError("Telegram is not set up: the owner links the bot in Settings")
        if self.folders is None:
            raise ToolError("files are not available")
        name, data = await self.folders.get_bytes(node, path)
        if len(data) > SEND_MAX:
            raise ToolError(f"{name} is over {SEND_MAX // 2**20} MB, more than Telegram takes")
        await self._call(
            "sendDocument",
            files={"document": (name, data, "application/octet-stream")},
            chat_id=str(self.owner_id),
            caption=caption[:1000],
        )
        return {"sent": name, "bytes": len(data), "to": "the owner's Telegram"}

    async def set_token(self, token: str) -> dict:
        """Check the token with Telegram, keep it encrypted and start the bot."""
        token = token.strip()
        if not TOKEN.fullmatch(token):
            raise ValueError("this does not look like a bot token from @BotFather")
        try:
            me = await self._call("getMe", _token=token)
        except TelegramError as exc:
            raise ValueError(f"Telegram did not accept this token: {exc}") from None
        except httpx.HTTPError as exc:
            raise ValueError(f"could not reach Telegram: {type(exc).__name__}") from None
        stored = await self._stored()
        changed = stored.get("secret") is None or self.token != token
        stored.update(
            secret=self.vault.encrypt(token).decode(), hint=_hint(token), bot=me.get("username")
        )
        await self._store(stored)
        if changed:  # offsets belong to a bot
            async with self.db.connection() as conn:
                await conn.execute("DELETE FROM settings WHERE key = %s", (OFFSET,))
        await self.start()
        return await self.status()

    async def clear_token(self) -> dict:
        stored = await self._stored()
        for key in ("secret", "hint", "bot"):
            stored.pop(key, None)
        await self._store(stored)
        self._code = None
        await self.start()
        return await self.status()

    async def link_code(self) -> dict:
        """A one-time code the owner sends the bot to link their Telegram account."""
        if not self.token:
            raise ValueError("set the bot's token first")
        code = secrets.token_urlsafe(9).replace("-", "x").replace("_", "y")
        self._code = (code, time.monotonic() + CODE_SECONDS)
        bot = (await self._stored()).get("bot")
        if bot is None and self.source == "environment":
            try:
                bot = (await self._call("getMe")).get("username")
            except (TelegramError, httpx.HTTPError):
                bot = None
        return {
            "code": code,
            "url": f"https://t.me/{bot}?start={code}" if bot else None,
            "minutes": CODE_SECONDS // 60,
        }

    async def unlink(self) -> dict:
        stored = await self._stored()
        stored.pop("owner_id", None)
        await self._store(stored)
        self.owner_id = self.env_owner_id
        return await self.status()

    async def check(self) -> dict:
        """Ask Telegram who the bot is and greet the owner, to see that both work."""
        if not self.token:
            raise ValueError("no bot token is set")
        try:
            me = await self._call("getMe")
            if self.owner_id is not None:
                await self.send("Prophet is connected. /projects chooses the chat.")
        except TelegramError as exc:
            raise ValueError(str(exc)) from None
        except httpx.HTTPError as exc:
            raise ValueError(f"could not reach Telegram: {type(exc).__name__}") from None
        return {"bot": me.get("username"), "sent": self.owner_id is not None}

    # ---- Bot API ------------------------------------------------------------------

    async def _call(self, method: str, _token: str | None = None, files=None, **params):
        token = _token or self.token
        if not token:
            raise TelegramError("no bot token")
        url = f"https://api.telegram.org/bot{token}/{method}"
        if files:
            response = await self._http.post(url, data=params, files=files)
        else:
            response = await self._http.post(url, json=params)
        body = response.json()
        if not body.get("ok"):
            # Never log or show the URL: it contains the token.
            raise TelegramError(f"{method}: {body.get('description')}")
        return body["result"]

    async def send(self, text: str, **extra) -> None:
        """Send to the owner; nothing happens while no bot or no owner is set."""
        if not self.token or self.owner_id is None:
            return
        for part in split(text or "(empty answer)"):
            await self._call("sendMessage", chat_id=self.owner_id, text=part, **extra)

    async def _send_tagged(self, name: str | None, text: str) -> None:
        """Each part starts with the chat's name, so a reply to any part finds its chat."""
        if not name:
            await self.send(text)
            return
        tag = f"[{name}] "
        for part in split(text or "(empty answer)", LIMIT - len(tag)):
            await self.send(tag + part)

    async def _send_answer(self, name: str | None, text: str, title: str) -> None:
        """An answer, Markdown shown as Telegram formatting. A long one comes as
        its first part and the whole answer as an HTML file."""
        if not self.token or self.owner_id is None:
            return
        tag = html.escape(f"[{name}] ", quote=False) if name else ""
        parts = telegram_format.messages(text, prefix=tag)
        if len(parts) > LONG_PARTS:
            await self._send_html(parts[0] + "\n\n<i>The whole answer is in the file below.</i>")
            page = telegram_format.document(text, title).encode()
            await self._call(
                "sendDocument",
                files={"document": (FILE_NAME, page, "text/html")},
                chat_id=str(self.owner_id),
                caption=f"[{name}] {title}" if name else title,
            )
            return
        for part in parts:
            await self._send_html(part)

    async def _send_html(self, part: str) -> None:
        try:
            await self._call("sendMessage", chat_id=self.owner_id, text=part, parse_mode="HTML")
        except TelegramError as exc:
            if "parse" not in str(exc).lower():
                raise
            # Telegram refused the markup: the same words without it.
            plain = html.unescape(re.sub(r"<[^>]+>", "", part))
            await self._call("sendMessage", chat_id=self.owner_id, text=plain[:4096])

    # ---- polling ------------------------------------------------------------

    async def run_forever(self) -> None:
        try:
            await self._call("setMyCommands", commands=COMMANDS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # only the menu; polling tells what is wrong
            log.info("telegram setMyCommands failed: %s", type(exc).__name__)
        backoff = 1
        while True:
            try:
                await self.poll_once()
                backoff = 1
                self.error = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.error = str(exc) if isinstance(exc, TelegramError) else type(exc).__name__
                log.warning("telegram poll failed: %s", self.error)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def poll_once(self) -> None:
        offset = await self._offset()
        updates = await self._call(
            "getUpdates",
            offset=offset,
            timeout=self.poll_timeout,
            allowed_updates=["message", "callback_query"],
        )
        for update in updates:
            # Save the offset first: a crash skips a message rather than
            # answering it twice.
            await self._save_offset(update["update_id"] + 1)
            try:
                if "callback_query" in update:
                    await self.handle_button(update["callback_query"])
                else:
                    await self.handle(update)
            except (TelegramError, RunError) as exc:
                log.warning("telegram update failed: %s", exc)

    async def handle(self, update: dict) -> None:
        message = update.get("message") or {}
        sender = (message.get("from") or {}).get("id")
        chat = message.get("chat") or {}
        text = (message.get("text") or "").strip()
        if chat.get("type") != "private":
            return
        if sender == self.owner_id and sender is not None and _media(message):
            if message.get("voice") and await self._take_voice(message):
                return
            await self._take_media(message)
            return
        if not text or await self._linking(sender, text):
            return
        if sender != self.owner_id:
            return
        command, _, rest = text.partition(" ")
        command = command.split("@", 1)[0].lower() if command.startswith("/") else ""
        if command in ("/start", "/help"):
            await self.send(await self._help())
            return
        if command == "/projects":
            await self._choose()
            return
        if command == "/prophet":
            await self._switch(None)
            return
        reply = await self.runner.control(command[1:] if command else text)
        if reply is not None:
            await self.send(reply)
            return
        await self._said(message, text)

    async def _said(self, message: dict, text: str) -> None:
        """The owner's words (typed or spoken): an answer to a question, else a message."""
        question_id = await self._question_for(message)
        if question_id is not None:
            if await self.runner.answer(question_id, text, channel="telegram"):
                await self.send(f"Answer to question #{question_id} received, continuing.")
            else:
                await self.send(f"Question #{question_id} is already closed.")
            return
        project = await self._chat_for(message)
        try:
            await self.runner.ask(
                text, channel="telegram", project_id=project["id"] if project else None
            )
        except RunError as exc:
            await self.send(str(exc))
            return
        await self._call("sendChatAction", chat_id=self.owner_id, action="typing")

    async def _take_voice(self, message: dict) -> bool:
        """A voice message as the owner's words, shown back to them first.

        False when there is no speech model: the voice is kept as a file, as
        before. The sound passes through the core and is not kept; when it
        cannot be made into words, the owner is told and it is kept as a file.
        """
        if self.speech is None or await self.speech.model() is None:
            return False
        voice = message["voice"]
        if (voice.get("file_size") or 0) > GET_MAX:
            return False
        await self._call("sendChatAction", chat_id=self.owner_id, action="typing")
        try:
            info = await self._call("getFile", file_id=voice["file_id"])
            response = await self._http.get(
                f"https://api.telegram.org/file/bot{self.token}/{info['file_path']}"
            )
            if response.status_code != 200:
                raise TelegramError(f"getFile download: HTTP {response.status_code}")
            text = await self.speech.transcribe(
                response.content,
                info["file_path"].rpartition("/")[2],
                voice.get("mime_type") or "audio/ogg",
                "telegram",
            )
        except (TelegramError, SpeechError, httpx.HTTPError) as exc:
            await self.send(f"Could not make the voice message into words: {exc}. Kept as a file.")
            return False
        await self._call(
            "sendMessage",
            chat_id=self.owner_id,
            text=f"🎙 {text}"[:4096],
            reply_parameters={"message_id": message["message_id"]},
        )
        await self._said(message, text)
        return True

    async def _linking(self, sender, text: str) -> bool:
        """A valid link code makes its sender the owner. True if `text` was one."""
        code = text.removeprefix("/start").strip()
        if not self._code or not code or sender is None:
            return False
        want, until = self._code
        if time.monotonic() > until or not secrets.compare_digest(code, want):
            return False
        self._code = None
        stored = await self._stored()
        stored["owner_id"] = sender
        await self._store(stored)
        self.owner_id = sender
        await self.send("Linked: this bot now answers you only.\n\n" + await self._help())
        return True

    async def _help(self) -> str:
        place = await self._place()
        where = f"the {place['name']} project's chat" if place else "the main Prophet chat"
        return (
            f"Your messages go to {where}. /projects chooses another chat, /prophet goes back "
            "to the main one. A reply to one of my messages goes to that message's chat. "
            "/stop, /resume and /cancel control the current run."
        )

    # ---- chats ------------------------------------------------------------------

    async def _place(self) -> dict | None:
        """The project the owner's messages go to, or None for the main chat."""
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT p.id, p.name, p.conversation_id FROM settings s"
                    " JOIN projects p ON p.id = (s.value->>'id')::bigint WHERE s.key = %s",
                    (PLACE,),
                )
            ).fetchone()
        return dict(row) if row else None  # a deleted project falls back to the main chat

    async def _project_named(self, name: str) -> dict | None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT id, name, conversation_id FROM projects WHERE name = %s", (name,)
                )
            ).fetchone()
        return dict(row) if row else None

    async def _chat_for(self, message: dict) -> dict | None:
        """A reply to the bot goes to its message's chat; anything else to the chosen one."""
        replied = message.get("reply_to_message") or {}
        if (replied.get("from") or {}).get("is_bot"):
            match = TAG.match(replied.get("text") or "")
            return await self._project_named(match.group(1)) if match else None
        return await self._place()

    async def _choose(self) -> None:
        async with self.db.connection() as conn:
            rows = await (
                await conn.execute("SELECT id, name FROM projects ORDER BY position NULLS LAST, id")
            ).fetchall()
        place = await self._place()
        here = place["id"] if place else None
        mark = lambda name, on: f"• {name}" if on else name  # noqa: E731
        buttons = [[{"text": mark("Prophet", here is None), "callback_data": "chat:main"}]]
        buttons += [
            [{"text": mark(r["name"], r["id"] == here)[:64], "callback_data": f"chat:{r['id']}"}]
            for r in rows
        ]
        await self.send("Choose the chat:", reply_markup={"inline_keyboard": buttons})

    async def handle_button(self, query: dict) -> None:
        if (query.get("from") or {}).get("id") != self.owner_id or self.owner_id is None:
            return
        data = query.get("data") or ""
        if data.startswith(("ap:", "fd:", "cm:")):
            await self._decide(query, data)
            return
        if data.startswith("gp:"):  # a goal's proposal: Applied or Not needed
            await self._call("answerCallbackQuery", callback_query_id=query["id"])
            said = await goals.proposal_answer(self.db, data)
            if said:
                await self.send(said)
            return
        if data.startswith("rm:"):  # a reminder's Done or "In 1 hour" (Prophet_v2#271)
            await self._call("answerCallbackQuery", callback_query_id=query["id"])
            said = await reminders.answer(self.db, data)
            if said:
                await self.send(said)
            return
        await self._call("answerCallbackQuery", callback_query_id=query["id"])
        if not data.startswith("chat:"):
            return
        if data == "chat:main":
            await self._switch(None)
            return
        try:
            project_id = int(data.removeprefix("chat:"))
        except ValueError:
            return
        await self._switch(project_id)

    async def _switch(self, project_id: int | None) -> None:
        async with self.db.connection() as conn:
            project = None
            if project_id is not None:
                project = await (
                    await conn.execute(
                        "SELECT id, name, conversation_id FROM projects WHERE id = %s",
                        (project_id,),
                    )
                ).fetchone()
                if project is None:
                    await self.send("That project no longer exists. /projects lists them.")
                    return
            await conn.execute(
                "INSERT INTO settings (key, value) VALUES (%s, %s)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
                (PLACE, Jsonb({"id": project["id"] if project else None})),
            )
            conversation = project["conversation_id"] if project else MAIN_CONVERSATION
            recent = await (
                await conn.execute(
                    "SELECT role, content FROM messages WHERE conversation_id = %s"
                    " AND channel <> 'stage' AND role IN ('user', 'assistant')"
                    " ORDER BY id DESC LIMIT %s",
                    (conversation, RECENT),
                )
            ).fetchall()
        lines = [f"Now in {'the ' + project['name'] + ' project' if project else 'Prophet'}."]
        for r in reversed(recent):
            text = " ".join(r["content"].split())
            if len(text) > RECENT_CHARS:
                text = text[: RECENT_CHARS - 1] + "…"
            lines.append(f"{'You' if r['role'] == 'user' else 'Prophet'}: {text}")
        await self.send("\n\n".join(lines))

    # ---- decisions: an agent's "ask" call, a folder Prophet asks for -------------

    async def _on_approval(self, approval_id: int) -> None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT ap.tool, ap.arguments, ap.preview, ap.expires_at, ap.agent_id,"
                    " coalesce(a.name, 'Prophet') AS agent, n.name AS node, p.name AS project"
                    " FROM approvals ap JOIN runs r ON r.id = ap.run_id"
                    " LEFT JOIN agents a ON a.id = ap.agent_id JOIN nodes n ON n.id = ap.node_id"
                    " LEFT JOIN projects p ON p.id = coalesce(a.project_id, r.project_id)"
                    " WHERE ap.id = %s",
                    (approval_id,),
                )
            ).fetchone()
        if row is None:
            return
        args = json.dumps(row["arguments"], ensure_ascii=False, indent=1)
        if len(args) > ARGS_CHARS:
            args = args[: ARGS_CHARS - 1] + "…"
        until = row["expires_at"].astimezone().strftime("%d.%m %H:%M")
        text = (
            f"{row['agent']} asks to run {row['node']}/{row['tool']}"
            f" (approval #{approval_id}, waits until {until})."
            + (f"\n\n{row['preview']}" if row["preview"] else "")
            + f"\n\nArguments:\n{args}\n\nTo change the arguments or deny with a note,"
            " use Omniscient."
        )
        buttons = [
            {"text": "Approve", "callback_data": f"ap:{approval_id}:approve"},
            {"text": "Deny", "callback_data": f"ap:{approval_id}:deny"},
        ]
        if row["agent_id"] is not None:  # a chat's call is asked every time
            buttons.append({"text": "Always allow", "callback_data": f"ap:{approval_id}:always"})
        await self._card(row["project"], text, buttons)
        await self._attachments(approval_id, row["arguments"])

    async def _attachments(self, approval_id: int, arguments) -> None:
        """The files the call would attach, sent right after its card so the owner
        sees them before deciding; passed on from the node, kept nowhere."""
        if self.approvals is None or not self.token or self.owner_id is None:
            return
        for index, name in enumerate(attachment_names(arguments)):
            try:
                name, data = await self.approvals.attachment(approval_id, index)
            except ApprovalError as exc:
                await self.send(f"#{approval_id}: {name} cannot be shown ({exc.code}).")
                continue
            if len(data) > SEND_MAX:
                await self.send(f"#{approval_id}: {name} is over {SEND_MAX // 2**20} MB.")
                continue
            try:
                await self._call(
                    "sendDocument",
                    files={"document": (name, data, "application/octet-stream")},
                    chat_id=str(self.owner_id),
                    caption=f"Approval #{approval_id} would attach this file.",
                )
            except TelegramError as exc:
                log.warning("approval #%s: %s not sent: %s", approval_id, name, exc)

    async def _on_folder(self, folder_id: int) -> None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT f.path, f.write, f.why, n.name AS node, p.name AS project"
                    " FROM node_folders f JOIN nodes n ON n.id = f.node_id"
                    " LEFT JOIN projects p ON p.id = f.project_id WHERE f.id = %s",
                    (folder_id,),
                )
            ).fetchone()
        if row is None:
            return
        what = "read and write in" if row["write"] else "read"
        text = (
            f"Prophet asks to {what} {row['node']}:{row['path']}"
            f" (folder request #{folder_id}).\n\nWhy: {row['why']}"
        )
        buttons = [
            {"text": "Allow", "callback_data": f"fd:{folder_id}:allow"},
            {"text": "Deny", "callback_data": f"fd:{folder_id}:deny"},
        ]
        await self._card(row["project"], text, buttons)

    async def _on_command(self, command_id: int) -> None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT c.cwd, c.command, c.why, c.write, c.network, c.mode, n.name AS node,"
                    " p.name AS project, a.name AS agent"
                    " FROM node_commands c JOIN nodes n ON n.id = c.node_id"
                    " LEFT JOIN projects p ON p.id = c.project_id"
                    " LEFT JOIN runs r ON r.id = c.run_id"
                    " LEFT JOIN agents a ON a.id = (r.state->'agent'->>'id')::bigint"
                    " WHERE c.id = %s",
                    (command_id,),
                )
            ).fetchone()
        if row is None:
            return
        command = row["command"]
        if len(command) > ARGS_CHARS:
            command = command[: ARGS_CHARS - 1] + "…"
        wild = row["mode"] == "wild"
        what = "a command that changes files" if row["write"] else "a command"
        if wild:
            what = "a command WITHOUT the sandbox (wild mode: any file, the network)"
        elif row["network"]:
            what += " with the network (it can send what it reads anywhere)"
        text = (
            f"Prophet asks to run {what} in {row['node']}:{row['cwd']}"
            f" (command #{command_id})."
            + (" The machine copies the folder first." if row["write"] and not wild else "")
            + f"\n\n{command}"
            + (f"\n\nWhy: {row['why']}" if row["why"] else "")
            + "\n\nTo deny with a note, use Omniscient."
        )
        buttons = [
            {"text": "Run", "callback_data": f"cm:{command_id}:approve"},
            {"text": "Deny", "callback_data": f"cm:{command_id}:deny"},
        ]
        if wild or not row["network"]:  # the network is decided command by command
            buttons.append({"text": "Always like this", "callback_data": f"cm:{command_id}:always"})
        if row["agent"] and row["network"] and not wild:  # ... or for one agent
            buttons.append(
                {"text": f"Always for {row['agent']}", "callback_data": f"cm:{command_id}:agent"}
            )
        if not row["agent"] and not wild and (not row["network"] or auto_covers(row["command"])):
            buttons.append({"text": "Auto in this chat", "callback_data": f"cm:{command_id}:auto"})
        await self._card(row["project"], text, buttons)

    async def _card(self, project: str | None, text: str, buttons: list[dict]) -> None:
        if project:
            text = f"[{project}] {text}"
        if len(text) > LIMIT:
            text = text[: LIMIT - 1] + "…"
        await self.send(text, reply_markup={"inline_keyboard": [buttons]})

    async def _decide(self, query: dict, data: str) -> None:
        """The owner pressed a card's button: the same decision as on its card in Omniscient."""
        kind, _, rest = data.partition(":")
        item, _, action = rest.partition(":")
        try:
            item_id = int(item)
        except ValueError:
            return
        done = {
            "approve": "Approved",
            "always": "Approved, and allowed from now on",
            "agent": "Approved, and allowed for this agent from now on",
            "auto": "Approved; this chat is in Auto: its commands run without asking",
            "deny": "Denied",
            "allow": "Allowed",
        }
        try:
            if kind == "ap" and self.approvals is not None and action in DECISIONS:
                await self.approvals.decide(item_id, action)
            elif kind == "fd" and self.folders is not None and action in ("allow", "deny"):
                await self.folders.decide(item_id, action)
            elif kind == "cm" and self.commands is not None and action in COMMAND_DECISIONS:
                await self.commands.decide(item_id, action)
            else:
                return
            result = done[action]
        except CommandError as exc:
            result = {
                "no_rule_for_this_command": "No rule can be made for this command: approve it once",
                "no_auto_for_this_command": "Not for this command: approve it once",
                "not_an_agents_command": "Not an agent's command: approve it once",
            }.get(exc.code, "Already decided or no longer waiting")
        except (ApprovalError, FolderError):
            result = "Already decided or no longer waiting"
        await self._call("answerCallbackQuery", callback_query_id=query["id"], text=result)
        message = query.get("message") or {}
        if message.get("message_id") is not None:
            await self._call(
                "editMessageText",
                chat_id=(message.get("chat") or {}).get("id", self.owner_id),
                message_id=message["message_id"],
                text=f"{message.get('text') or ''}\n\n→ {result}."[:LIMIT],
            )

    # ---- questions to the owner -------------------------------------------------

    async def _question_for(self, message: dict) -> int | None:
        """The question this message answers: the one replied to, or the only open one."""
        replied = (message.get("reply_to_message") or {}).get("text") or ""
        match = QUESTION.match(replied)
        if match:
            return int(match.group(1))
        open_ = await self.runner.open_questions(everywhere=True)
        return open_[0]["id"] if len(open_) == 1 else None

    async def _on_question(self, question_id: int) -> None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT m.content, p.name AS project FROM messages m"
                    " LEFT JOIN projects p ON p.conversation_id = m.conversation_id"
                    " WHERE m.role = 'assistant' AND m.content LIKE %s"
                    " ORDER BY m.id DESC LIMIT 1",
                    (f"Question #{question_id} %",),
                )
            ).fetchone()
        if row is not None:
            await self._send_tagged(
                row["project"], row["content"] + "\n\nReply to this message and I will continue."
            )

    # ---- answers --------------------------------------------------------------

    async def _on_finish(self, run_id: int) -> None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT r.status, r.error, p.name AS project,"
                    " (SELECT channel FROM messages WHERE run_id = r.id AND role = 'user'"
                    "  ORDER BY id LIMIT 1) AS channel,"
                    " (SELECT content FROM messages WHERE run_id = r.id AND role = 'assistant'"
                    "  ORDER BY id DESC LIMIT 1) AS answer, r.state -> 'sources' AS sources"
                    " FROM runs r LEFT JOIN projects p ON p.id = r.project_id WHERE r.id = %s",
                    (run_id,),
                )
            ).fetchone()
        if row is None or row["channel"] != "telegram":
            return
        if row["status"] == "done":
            title = f"Answer, run #{run_id}"
            # Where it comes from (Prophet_v2#284), one line at the end.
            line = answer_sources.telegram_line(row["sources"])
            answer = f"{row['answer']}\n\n{line}" if line else row["answer"]
            await self._send_answer(row["project"], answer, title)
        elif row["status"] == "failed":
            await self._send_tagged(row["project"], f"Failed (run #{run_id}): {row['error']}")
        elif row["status"] == "paused":
            await self._send_tagged(
                row["project"], f'Run #{run_id} is paused. Write "resume" to continue.'
            )

    # ---- offset -----------------------------------------------------------------

    async def _offset(self) -> int | None:
        async with self.db.connection() as conn:
            row = await (
                await conn.execute("SELECT value FROM settings WHERE key = %s", (OFFSET,))
            ).fetchone()
        return row["value"] if row else None

    async def _save_offset(self, offset: int) -> None:
        async with self.db.connection() as conn:
            await conn.execute(
                "INSERT INTO settings (key, value) VALUES (%s, %s)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
                (OFFSET, Jsonb(offset)),
            )
