import asyncio
import json
import time

import httpx
import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_agent import wait_for_chats, wait_status
from test_speech import SOUND as VOICE
from test_speech import with_whisper

from prophet.chat_cli import Chat
from prophet.telegram import split
from prophet.telegram_format import blocks, document, messages

OWNER = 4242


class FakeTelegram:
    def __init__(self):
        self.updates: list[dict] = []
        self.sent: list[dict] = []
        self.next_id = 100
        self.tokens: set[str] = set()
        self.files: dict[str, bytes] = {}  # file_path's name -> bytes, for downloads

    def message(self, text, sender=OWNER, chat_type="private", reply_to=None, to_bot=False):
        self.next_id += 1
        message = {
            "text": text,
            "from": {"id": sender},
            "chat": {"id": sender, "type": chat_type},
        }
        if reply_to is not None:
            message["reply_to_message"] = {"text": reply_to, "from": {"is_bot": to_bot}}
        self.updates.append({"update_id": self.next_id, "message": message})

    def file(self, data: bytes, name=None, caption=None, sender=OWNER):
        self.next_id += 1
        file_id = f"f{self.next_id}"
        self.files[f"{file_id}.pdf"] = data
        doc = {"file_id": file_id, "file_size": len(data)}
        if name:
            doc["file_name"] = name
        message = {"from": {"id": sender}, "chat": {"id": sender, "type": "private"}}
        message["document"] = doc
        if caption:
            message["caption"] = caption
        self.updates.append({"update_id": self.next_id, "message": message})

    def voice(self, data: bytes, sender=OWNER):
        """A voice message, as Telegram sends it: Ogg Opus named .oga."""
        self.next_id += 1
        file_id = f"v{self.next_id}"
        self.files[f"{file_id}.oga"] = data
        voice = {"file_id": file_id, "file_size": len(data), "mime_type": "audio/ogg"}
        message = {"message_id": self.next_id, "from": {"id": sender}, "voice": voice}
        message["chat"] = {"id": sender, "type": "private"}
        self.updates.append({"update_id": self.next_id, "message": message})

    def photo(self, data: bytes, caption=None, album=None, sender=OWNER):
        """A photo as Telegram sends it: several sizes, the biggest last."""
        self.next_id += 1
        file_id = f"p{self.next_id}"
        self.files[f"{file_id}.jpg"] = data
        sizes = [
            {"file_id": "small", "file_size": 10},
            {"file_id": file_id, "file_size": len(data)},
        ]
        message = {
            "from": {"id": sender},
            "chat": {"id": sender, "type": "private"},
            "photo": sizes,
        }
        if caption:
            message["caption"] = caption
        if album:
            message["media_group_id"] = album
        self.updates.append({"update_id": self.next_id, "message": message})

    def press(self, data, sender=OWNER, message=None):
        self.next_id += 1
        query = {"id": str(self.next_id), "from": {"id": sender}, "data": data}
        if message is not None:
            query["message"] = message
        self.updates.append({"update_id": self.next_id, "callback_query": query})

    async def handler(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        if request.url.path.startswith("/file/"):
            return httpx.Response(200, content=self.files[request.url.path.rsplit("/", 1)[-1]])
        if method == "getFile":
            body = json.loads(request.content)
            name = next(k for k in self.files if k.startswith(f"{body['file_id']}."))
            return httpx.Response(200, json={"ok": True, "result": {"file_path": f"docs/{name}"}})
        if request.headers.get("content-type", "").startswith("multipart/"):
            self.sent.append({"method": method, "raw": request.read()})
            return httpx.Response(200, json={"ok": True, "result": {}})
        body = json.loads(request.content)
        if body.get("parse_mode") == "HTML" and "&lt;broken" in body.get("text", ""):
            return httpx.Response(
                400, json={"ok": False, "description": "Bad Request: can't parse entities"}
            )
        if method == "getUpdates":
            offset = body.get("offset") or 0
            ready = [u for u in self.updates if u["update_id"] >= offset]
            if not ready:
                await asyncio.sleep(0.05)
            return httpx.Response(200, json={"ok": True, "result": ready})
        self.tokens.add(request.url.path.split("/")[1])
        if method == "getMe":
            if "bad" in request.url.path:
                return httpx.Response(401, json={"ok": False, "description": "Unauthorized"})
            return httpx.Response(200, json={"ok": True, "result": {"username": "test_bot"}})
        self.sent.append({"method": method, **body})
        return httpx.Response(200, json={"ok": True, "result": {}})

    def buttons(self):
        last = [s for s in self.sent if s.get("reply_markup")][-1]
        return [row[0] for row in last["reply_markup"]["inline_keyboard"]]

    def texts(self):
        return [s["text"] for s in self.sent if s["method"] == "sendMessage"]


@pytest.fixture
def telegram_client(database_url, make_client):
    """A client whose app also runs the Telegram gateway against FakeTelegram."""
    from fastapi.testclient import TestClient

    from prophet.app import create_app
    from prophet.config import Settings

    def build(fake_ollama, env=True):
        make_client(fake_ollama).__exit__(None, None, None)  # migrate, password, node, model
        tg = FakeTelegram()
        settings = Settings(database_url=database_url)
        if env:
            settings = Settings(
                database_url=database_url, telegram_token="t0k3n", telegram_owner_id=OWNER
            )
        app = create_app(
            settings,
            llm_transport=fake_ollama.transport(),
            telegram_transport=httpx.MockTransport(tg.handler),
        )
        client = TestClient(app)
        client.__enter__()
        client.post("/api/login", json={"password": "correct horse"})
        built.append(client)
        return client, tg

    built = []
    yield build
    for c in built:
        c.__exit__(None, None, None)


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def test_telegram_question_is_answered_in_telegram_and_shared(telegram_client):
    client, tg = telegram_client(FakeOllama(replies=[call("current_time"), say("Morning.")]))
    tg.message("What time is it?")
    wait_until(lambda: "Morning." in tg.texts())
    messages = client.get("/api/messages").json()
    assert [(m["role"], m["channel"]) for m in messages] == [
        ("user", "telegram"),
        ("assistant", "prophet"),
    ]
    assert any(s["method"] == "sendChatAction" for s in tg.sent)


def test_telegram_ignores_strangers_and_groups(telegram_client):
    client, tg = telegram_client(FakeOllama(replies=[say("for the owner")]))
    tg.message("hi", sender=666)
    tg.message("hi", chat_type="group")
    tg.message("I am the owner")
    wait_until(lambda: "for the owner" in tg.texts())
    assert [m["content"] for m in client.get("/api/messages").json()] == [
        "I am the owner",
        "for the owner",
    ]


def test_web_answers_are_not_sent_to_telegram(telegram_client):
    client, tg = telegram_client(FakeOllama(replies=[say("to the web")]))
    run_id = client.post("/api/messages", json={"text": "x"}).json()["run_id"]
    wait_status(client, run_id)
    time.sleep(0.2)
    assert tg.texts() == []


def test_stop_word_in_telegram_pauses_the_run(telegram_client):
    fake = FakeOllama(replies=["gate", call("current_time"), say("done")])
    client, tg = telegram_client(fake)
    tg.message("a long job")
    wait_for_chats(fake, 1)
    tg.message("Stop")
    wait_until(lambda: any("will stop" in t for t in tg.texts()))
    fake.gate.set()
    wait_until(lambda: any("is paused" in t for t in tg.texts()))
    tg.message("resume")
    wait_until(lambda: "done" in tg.texts())


def test_control_word_with_nothing_running(make_client):
    client = make_client(FakeOllama())
    assert client.post("/api/messages", json={"text": "cancel"}).json() == {
        "control": "Nothing to cancel."
    }
    assert client.get("/api/messages").json() == []


def test_long_answers_are_split():
    text = ("line\n" * 1000).strip()
    parts = split(text, limit=100)
    assert all(len(p) <= 100 for p in parts)
    assert "\n".join(parts) == text


def test_cli_chat_prints_tools_and_answer(make_client):
    client = make_client(FakeOllama(replies=[call("current_time"), say("Noon.")]))
    out = []
    chat = Chat(client, out=out.append, sleep=lambda _: time.sleep(0.02))
    chat.say("What time is it?")
    assert out == ["  · current_time", "Noon."]
    chat.say("stop")
    assert out[-1] == "Nothing is running now."


GOOD_TOKEN = "123456:" + "A" * 35


def test_bot_set_in_settings_links_the_owner_by_code(telegram_client):
    client, tg = telegram_client(FakeOllama(replies=[say("hello owner")]), env=False)
    status = client.get("/api/settings/telegram").json()
    assert status["source"] is None and not status["owner"]
    assert client.post("/api/settings/telegram/link").status_code == 422  # no token yet
    bad = client.put("/api/settings/telegram", json={"token": "123456:" + "bad" * 12})
    assert bad.status_code == 422 and "Unauthorized" in bad.json()["detail"]
    assert client.put("/api/settings/telegram", json={"token": "nope"}).status_code == 422
    status = client.put("/api/settings/telegram", json={"token": GOOD_TOKEN}).json()
    assert status["source"] == "settings" and status["bot"] == "test_bot"
    assert status["hint"] == "123456:…AAAA" and status["polling"]
    # The token never comes back, not even through the raw settings.
    assert GOOD_TOKEN not in client.get("/api/settings").text
    assert "telegram" not in client.get("/api/settings").json()

    tg.message("hi", sender=OWNER)  # not linked yet: ignored
    link = client.post("/api/settings/telegram/link").json()
    assert link["url"] == f"https://t.me/test_bot?start={link['code']}"
    tg.message("/start wrong-code", sender=OWNER)
    tg.message(f"/start {link['code']}", sender=OWNER)
    wait_until(lambda: any(t.startswith("Linked") for t in tg.texts()))
    assert client.get("/api/settings/telegram").json()["owner_from"] == "settings"
    tg.message(link["code"], sender=666)  # a used code links nobody else
    tg.message("I am linked")
    wait_until(lambda: "hello owner" in tg.texts())
    assert [m["content"] for m in client.get("/api/messages").json()] == [
        "I am linked",
        "hello owner",
    ]
    assert client.post("/api/settings/telegram/check").json() == {"bot": "test_bot", "sent": True}

    unlinked = client.delete("/api/settings/telegram/owner").json()
    assert not unlinked["owner"]
    cleared = client.delete("/api/settings/telegram").json()
    assert cleared["source"] is None and not cleared["polling"]


def test_projects_command_switches_the_chat_and_tags_answers(telegram_client):
    fake = FakeOllama(replies=[say("site answer"), say("main answer"), say("site again")])
    client, tg = telegram_client(fake)
    site = client.post("/api/projects", json={"name": "Website"}).json()["project_id"]
    client.post("/api/projects", json={"name": "Shop"})
    tg.message("/projects")
    wait_until(lambda: any(s.get("reply_markup") for s in tg.sent))
    assert [b["text"] for b in tg.buttons()] == ["• Prophet", "Website", "Shop"]
    tg.press(f"chat:{site}")
    wait_until(lambda: any(t.startswith("Now in the Website project") for t in tg.texts()))
    assert any(s["method"] == "answerCallbackQuery" for s in tg.sent)
    assert client.get("/api/settings/telegram").json()["chat"] == "Website"

    tg.message("how is the site?")
    wait_until(lambda: "[Website] site answer" in tg.texts())
    in_site = client.get(f"/api/messages?project_id={site}").json()
    assert [m["content"] for m in in_site] == ["how is the site?", "site answer"]
    assert client.get("/api/messages").json() == []

    # A reply to an untagged bot message goes to the main chat, once.
    tg.message("and in general?", reply_to="Linked: …", to_bot=True)
    wait_until(lambda: "main answer" in tg.texts())
    assert [m["content"] for m in client.get("/api/messages").json()][0] == "and in general?"
    # A reply to a tagged one goes to that project, wherever the owner is now.
    tg.message("/prophet")
    wait_until(lambda: any(t.startswith("Now in Prophet") for t in tg.texts()))
    tg.message("more", reply_to="[Website] site answer", to_bot=True)
    wait_until(lambda: "[Website] site again" in tg.texts())
    switched = [t for t in tg.texts() if t.startswith("Now in Prophet")][0]
    assert "You: and in general?" in switched and "Prophet: main answer" in switched

    tg.press("chat:999999")
    wait_until(lambda: any("no longer exists" in t for t in tg.texts()))
    tg.press(f"chat:{site}", sender=666)  # strangers' buttons do nothing
    tg.message("/stop")
    wait_until(lambda: "Nothing is running now." in tg.texts())


def cards(tg):
    return [s for s in tg.sent if s["method"] == "sendMessage" and s.get("reply_markup")]


def answered(tg):
    return [s.get("text") for s in tg.sent if s["method"] == "answerCallbackQuery"]


def test_an_agents_ask_call_is_approved_from_telegram(telegram_client, database_url):
    from test_approvals import live_atlas, start, waiting
    from test_cases import wait_case

    fake = FakeOllama(replies=[call("mac__mail_send", to="vendor"), say("Result: sent.")])
    client, tg = telegram_client(fake)
    agent_id, calls = live_atlas(client, database_url)
    case_id = start(client, agent_id)
    [approval] = waiting(client)
    wait_until(lambda: cards(tg))
    card = cards(tg)[-1]
    assert card["text"].startswith(
        f"[acme] Atlas asks to run mac/mail_send (approval #{approval['id']}"
    )
    assert '"to": "vendor"' in card["text"]
    data = [b["callback_data"] for b in card["reply_markup"]["inline_keyboard"][0]]
    assert data == [f"ap:{approval['id']}:{d}" for d in ("approve", "deny", "always")]
    assert calls == []

    tg.press(f"ap:{approval['id']}:approve", sender=666)  # a stranger's press does nothing
    message = {"message_id": 7, "chat": {"id": OWNER}, "text": card["text"]}
    tg.press(f"ap:{approval['id']}:approve", message=message)
    assert wait_case(client, case_id)["status"] == "done"
    assert calls == [("mac", "mail_send", {"to": "vendor"})]
    wait_until(lambda: "Approved" in answered(tg))
    edited = [s for s in tg.sent if s["method"] == "editMessageText"][-1]
    assert edited["message_id"] == 7 and edited["text"].endswith("→ Approved.")
    assert "reply_markup" not in edited  # the buttons are gone
    tg.press(f"ap:{approval['id']}:deny")
    wait_until(lambda: "Already decided or no longer waiting" in answered(tg))


def test_a_folder_request_is_allowed_from_telegram(telegram_client, database_url):
    client, tg = telegram_client(FakeOllama())
    site = client.post("/api/projects", json={"name": "Website"}).json()["project_id"]
    with psycopg.connect(database_url, autocommit=True) as conn:
        node = conn.execute(
            "INSERT INTO nodes (name, token_hash) VALUES ('mac', 'x') RETURNING id"
        ).fetchone()[0]
        folder = conn.execute(
            "INSERT INTO node_folders (node_id, path, status, why, project_id, write)"
            " VALUES (%s, '/Users/me/site', 'asked', 'to read the code', %s, true)"
            " RETURNING id",
            (node, site),
        ).fetchone()[0]
    gateway = client.app.state.telegram
    client.portal.call(gateway._on_folder, folder)
    card = cards(tg)[-1]
    assert card["text"] == (
        f"[Website] Prophet asks to read and write in mac:/Users/me/site"
        f" (folder request #{folder}).\n\nWhy: to read the code"
    )
    tg.press(f"fd:{folder}:allow")
    wait_until(lambda: "Allowed" in answered(tg))
    assert client.get("/api/folders").json()[0]["status"] == "granted"
    tg.press(f"fd:{folder}:deny")
    wait_until(lambda: "Already decided or no longer waiting" in answered(tg))


def test_a_command_is_run_denied_or_always_allowed_from_telegram(telegram_client, database_url):
    client, tg = telegram_client(FakeOllama())
    with psycopg.connect(database_url, autocommit=True) as conn:
        node = conn.execute(
            "INSERT INTO nodes (name, token_hash) VALUES ('mac', 'x') RETURNING id"
        ).fetchone()[0]
        ids = [
            conn.execute(
                "INSERT INTO node_commands (node_id, root, cwd, command, write, status)"
                " VALUES (%s, '/Users/me/site', '/Users/me/site', %s, true, 'asked')"
                " RETURNING id",
                (node, command),
            ).fetchone()[0]
            for command in ("make build", "rm -rf dist", "npm test")
        ]
    run, deny, always = ids
    gateway = client.app.state.telegram
    client.portal.call(gateway._on_command, run)
    card = cards(tg)[-1]
    data = [b["callback_data"] for b in card["reply_markup"]["inline_keyboard"][0]]
    assert data == [f"cm:{run}:{d}" for d in ("approve", "deny", "always", "auto")]

    def status(command_id):
        with psycopg.connect(database_url) as conn:
            return conn.execute(
                "SELECT status, decided_by FROM node_commands WHERE id = %s", (command_id,)
            ).fetchone()

    tg.press(f"cm:{run}:approve", sender=666)  # a stranger's press does nothing
    message = {"message_id": 9, "chat": {"id": OWNER}, "text": card["text"]}
    tg.press(f"cm:{run}:approve", message=message)
    wait_until(lambda: "Approved" in answered(tg))
    assert status(run) == ("approved", "owner")
    edited = [s for s in tg.sent if s["method"] == "editMessageText"][-1]
    assert edited["message_id"] == 9 and edited["text"].endswith("→ Approved.")

    tg.press(f"cm:{deny}:deny")
    wait_until(lambda: "Denied" in answered(tg))
    assert status(deny) == ("denied", "owner")

    tg.press(f"cm:{always}:always")
    wait_until(lambda: "Approved, and allowed from now on" in answered(tg))
    assert status(always) == ("approved", "always")
    with psycopg.connect(database_url) as conn:
        assert conn.execute("SELECT prefix FROM command_rules").fetchall() == [("npm test",)]

    tg.press(f"cm:{run}:deny")
    wait_until(lambda: "Already decided or no longer waiting" in answered(tg))


def test_markdown_becomes_telegram_html():
    text = (
        "# Sales\n\nThe **total** is `42` & rising, see [the report](https://example.com/r?a=1&b=2)."
        "\n\n- one\n  - two\n1. first\n\n> quoted\n\n"
        "| Region | Sum |\n|---|--:|\n| North | 1 200 |\n| South-West | 7 |\n\n"
        "```sql\nSELECT a < b FROM t\n```\n<script>x</script> *it* snake_case_name"
    )
    [html_text] = messages(text)
    assert "<b>Sales</b>" in html_text
    assert "The <b>total</b> is <code>42</code> &amp; rising" in html_text
    assert '<a href="https://example.com/r?a=1&amp;b=2">the report</a>' in html_text
    assert "• one\n  • two\n1. first" in html_text
    assert "<blockquote>quoted</blockquote>" in html_text
    assert (
        "<pre>Region      Sum\n----------  -----\nNorth       1 200\nSouth-West  7</pre>"
        in html_text
    )
    assert "<pre>SELECT a &lt; b FROM t</pre>" in html_text
    assert "&lt;script&gt;x&lt;/script&gt; <i>it</i> snake_case_name" in html_text
    assert [k for k, _ in blocks(text)].count("pre") == 2


def test_long_markdown_is_cut_between_blocks_and_never_inside_a_tag():
    code = "\n".join(f"line {i} <x>" for i in range(400))
    text = "Intro **bold**.\n\n```\n" + code + "\n```\n\n" + ("word " * 2000)
    parts = messages(text, limit=1000, prefix="[P] ")
    assert len(parts) > 5
    for part in parts:
        assert len(part) <= 1000 and part.startswith("[P] ")
        assert part.count("<pre>") == part.count("</pre>")
        assert part.count("<b>") == part.count("</b>")
    page = document(text, "Answer")
    assert page.startswith("<!doctype html>") and "line 399 &lt;x&gt;" in page


def test_a_long_answer_comes_as_a_file_and_bad_markup_as_plain_text(telegram_client):
    long = "\n\n".join(f"Paragraph {i}: " + "text " * 150 for i in range(20))
    fake = FakeOllama(replies=[say(long), say("**ok** <broken")])
    client, tg = telegram_client(fake)
    tg.message("tell me everything")
    wait_until(lambda: any(s["method"] == "sendDocument" for s in tg.sent))
    first = [s for s in tg.sent if s["method"] == "sendMessage" and s.get("parse_mode")][0]
    assert first["text"].startswith("Paragraph 0")
    assert "whole answer is in the file" in first["text"]
    doc = next(s for s in tg.sent if s["method"] == "sendDocument")["raw"]
    assert b'filename="answer.html"' in doc and b"Paragraph 19" in doc
    tg.message("and now?")
    wait_until(lambda: "ok <broken" in tg.texts())


@pytest.fixture
def node_files(tmp_path, monkeypatch):
    """A node `mac` whose file calls run the real node code in a made-up home."""
    from prophet_node import files, images

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(files, "CHUNK", 5)  # many pieces even for a small file
    monkeypatch.setattr("prophet.folders.CHUNK", 4)
    ops = {
        "files_put": files.put,
        "files_get": files.get,
        "files_image": images.image,
        "files_stat": files.stat,
        "files_read": files.read,
    }

    def connect(client, database_url):
        caps = json.dumps({"capabilities": [*ops, "files_write"]})
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute(
                "INSERT INTO nodes (name, token_hash, info) VALUES ('mac', 'x', %s)", (caps,)
            )

        async def call(node, tool, arguments, timeout=None):
            try:
                return ops[tool](arguments)
            except files.FileError as exc:
                raise RuntimeError(str(exc)) from None

        hub = client.app.state.hub
        hub._conns["mac"] = None
        hub.call = call

    connect.home = home
    return connect


def test_files_sent_to_the_bot_go_to_the_telegram_folder_and_back(
    telegram_client, database_url, node_files
):
    fake = FakeOllama(
        replies=[
            say("Got the invoice."),
            say("Got the photo."),
            call("send_file", node="mac", path="~/Prophet/Telegram/invoice.pdf", caption="here"),
            say("Sent."),
        ]
    )
    client, tg = telegram_client(fake)
    tg.file(b"no node yet")
    wait_until(lambda: any("No connected machine" in t for t in tg.texts()))
    node_files(client, database_url)
    status = client.get("/api/settings/telegram").json()
    assert status["files"] == {"node": "mac", "path": "~/Prophet/Telegram", "chosen": False}

    tg.file(b"%PDF-1.4 invoice bytes", name="invoice.pdf", caption="pay this")
    wait_until(lambda: "Got the invoice." in tg.texts())
    folder = node_files.home / "Prophet" / "Telegram"
    assert (folder / "invoice.pdf").read_bytes() == b"%PDF-1.4 invoice bytes"
    asked = client.get("/api/messages").json()[-2]["content"]
    assert asked == (f"pay this\n\n(Attached: mac:{folder}/invoice.pdf. Read them with read_file.)")
    # The folder is granted for reading and writing, with no card.
    [grant] = client.get("/api/folders").json()
    assert (grant["path"], grant["status"], grant["write"]) == (str(folder), "granted", True)

    tg.file(b"second", name="invoice.pdf")  # a name taken: nothing is overwritten
    wait_until(lambda: "Got the photo." in tg.texts())
    assert (folder / "invoice-2.pdf").read_bytes() == b"second"
    assert len(client.get("/api/folders").json()) == 1

    tg.message("send me the invoice")
    wait_until(lambda: "Sent." in tg.texts())
    doc = [s for s in tg.sent if s["method"] == "sendDocument"][-1]["raw"]
    assert b'filename="invoice.pdf"' in doc and b"%PDF-1.4 invoice bytes" in doc
    assert b"here" in doc


def test_the_telegram_folder_can_be_moved_in_settings(telegram_client, database_url, node_files):
    client, tg = telegram_client(FakeOllama())
    assert (
        client.put(
            "/api/settings/telegram/files", json={"node": "mac", "path": "~/Inbox"}
        ).status_code
        == 422
    )  # not connected yet
    node_files(client, database_url)
    status = client.put(
        "/api/settings/telegram/files", json={"node": "mac", "path": "~/Inbox"}
    ).json()
    assert status["files"] == {"node": "mac", "path": "~/Inbox", "chosen": True}
    assert (node_files.home / "Inbox").is_dir()
    bad = client.put("/api/settings/telegram/files", json={"node": "mac", "path": "~/.ssh"})
    assert bad.status_code == 422 and "never gives out" in bad.json()["detail"]


def test_the_bot_token_never_reaches_the_log(caplog):
    import logging

    import prophet.telegram  # noqa: F401  (adds the filter)

    with caplog.at_level(logging.INFO, logger="httpx"):
        logging.getLogger("httpx").info(
            'HTTP Request: %s %s "%s"',
            "POST",
            "https://api.telegram.org/bot123456:AAEsecret-Token_x/getUpdates",
            "HTTP/1.1 409 Conflict",
        )
        logging.getLogger("httpx").info("GET https://api.telegram.org/file/bot1:abc/docs/x.pdf")
    text = caplog.text
    assert "AAEsecret" not in text and "1:abc" not in text
    assert "api.telegram.org/bot<token>/getUpdates" in text
    assert "api.telegram.org/file/bot<token>/docs/x.pdf" in text


def test_a_telegram_voice_message_is_answered_as_words(telegram_client):
    fake = FakeOllama(models=("qwen:27b", "whisper-1"), replies=[say("Здравствуйте.")])
    client, tg = telegram_client(fake)
    with_whisper(client)
    tg.voice(VOICE)
    wait_until(lambda: "Здравствуйте." in tg.texts())
    echo = next(s for s in tg.sent if s.get("text", "").startswith("🎙"))
    assert echo["text"] == "🎙 Привет, Пророк."
    assert echo["reply_parameters"] == {"message_id": tg.updates[-1]["message"]["message_id"]}
    assert b'filename="v' in fake.transcribed[-1] and b'.ogg"' in fake.transcribed[-1]
    asked = client.get("/api/messages").json()[0]
    assert (asked["content"], asked["channel"]) == ("Привет, Пророк.", "telegram")


def test_a_voice_message_that_cannot_be_heard_is_kept_as_a_file(
    telegram_client, database_url, node_files
):
    fake = FakeOllama(models=("qwen:27b", "whisper-1"), replies=[say("Got a file.")])
    client, tg = telegram_client(fake)
    client.put("/api/settings/speech", json={"model": "whisper-1"})  # but no server for it
    node_files(client, database_url)
    tg.voice(VOICE)
    wait_until(lambda: "Got a file." in tg.texts())
    assert any("Could not make the voice message into words" in t for t in tg.texts())
    [kept] = (node_files.home / "Prophet" / "Telegram").iterdir()
    assert kept.read_bytes() == VOICE and kept.suffix == ".oga"
