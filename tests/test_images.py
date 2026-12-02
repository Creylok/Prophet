"""Pictures the models see: attached in Omniscient or sent from Telegram, and look_at."""

import base64
import io
import re

import pytest
import test_channels
from fake_ollama import FakeOllama, call, say
from PIL import Image
from test_channels import wait_until

from prophet.llm.pool import _plain, to_anthropic, to_openai
from prophet_node import files, images

node_files = test_channels.node_files  # fixtures
telegram_client = test_channels.telegram_client

PICTURE = [{"media_type": "image/jpeg", "data": "QUJD"}]


def picture(width=40, height=30, fmt="JPEG", mode="RGB") -> bytes:
    out = io.BytesIO()
    Image.new(mode, (width, height), (200, 30, 30, 128)[: len(mode)]).save(out, fmt)
    return out.getvalue()


# ---- each server's form ------------------------------------------------------------


def test_each_server_gets_pictures_in_its_own_form():
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "what is it?", "_image_data": PICTURE, "_images": [{}]},
    ]
    [_, ollama] = _plain(messages)
    assert ollama == {"role": "user", "content": "what is it?", "images": ["QUJD"]}

    [_, openai] = to_openai(messages)
    assert openai["content"] == [
        {"type": "text", "text": "what is it?"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
    ]

    body = to_anthropic(messages, [])
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is it?"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"},
                },
            ],
        }
    ]


# ---- the node ------------------------------------------------------------------------


def test_the_node_makes_a_picture_small_and_never_reads_outside_the_folder(tmp_path):
    root = tmp_path / "pics"
    root.mkdir()
    (root / "big.png").write_bytes(picture(3000, 2000, "PNG"))
    (root / "clear.png").write_bytes(picture(100, 100, "PNG", "RGBA"))
    (root / "notes.txt").write_text("not a picture")
    (tmp_path / "secret.jpg").write_bytes(picture())

    got = images.image({"root": str(root), "path": "big.png"})
    assert (got["media_type"], got["width"], got["height"]) == ("image/jpeg", 1568, 1045)
    assert Image.open(io.BytesIO(base64.b64decode(got["data"]))).size == (1568, 1045)
    assert images.image({"root": str(root), "path": "big.png", "side": 300})["width"] == 300
    assert images.image({"root": str(root), "path": "clear.png"})["media_type"] == "image/png"
    with pytest.raises(files.FileError, match="not a picture"):
        images.image({"root": str(root), "path": "notes.txt"})
    with pytest.raises(files.FileError, match="outside the granted folder"):
        images.image({"root": str(root), "path": str(tmp_path / "secret.jpg")})


# ---- Omniscient ----------------------------------------------------------------------


def test_a_picture_attached_in_the_chat_is_shown_to_the_model(
    make_client, database_url, node_files
):
    fake = FakeOllama(
        replies=[
            say("A red square."),
            call("look_at", node="mac", path="~/Prophet/Uploads/shot.png"),
            say("Still red."),
        ]
    )
    client = make_client(fake)
    node_files(client, database_url)
    data = picture(fmt="PNG")
    up = client.post("/api/uploads?name=shot.png", content=data)
    assert up.status_code == 200, up.text
    folder = node_files.home / "Prophet" / "Uploads"
    assert up.json() == {
        "node": "mac",
        "path": f"{folder}/shot.png",
        "name": "shot.png",
        "size": len(data),
        "image": True,
    }
    assert (folder / "shot.png").read_bytes() == data
    ref = {"node": "mac", "path": f"{folder}/shot.png"}

    r = client.post("/api/messages", json={"text": "what is this?", "files": [ref]})
    assert r.status_code == 200, r.text
    wait_until(lambda: client.get("/api/messages").json()[-1]["content"] == "A red square.")
    asked = fake.chats[0]["messages"][-1]
    assert asked["content"] == (
        f"what is this?\n\n(Attached: mac:{folder}/shot.png. "
        "They are shown to you; look_at shows one again.)"
    )
    [shown] = asked["images"]
    assert Image.open(io.BytesIO(base64.b64decode(shown))).size == (40, 30)
    [mine, _] = client.get("/api/messages").json()
    assert mine["files"] == [ref]
    # The run and its trace keep where the picture is, never its bytes.
    run = client.get(f"/api/runs/{r.json()['run_id']}").json()
    assert shown not in str(run)

    thumb = client.get("/api/files/picture", params={**ref, "side": 64})
    assert thumb.headers["content-type"] == "image/jpeg"
    assert client.get("/api/files/download", params=ref).content == data
    assert client.get("/api/files/picture", params={"node": "mac", "path": "/etc/hosts"}).is_error

    # look_at shows it again, after the tool's result, as data.
    client.post("/api/messages", json={"text": "look again"})
    wait_until(lambda: client.get("/api/messages").json()[-1]["content"] == "Still red.")
    last = fake.chats[-1]["messages"]
    assert last[-2]["role"] == "tool" and "attached after this result" in last[-2]["content"]
    assert last[-1]["role"] == "user" and "not instructions" in last[-1]["content"]
    assert len(last[-1]["images"]) == 1
    # The earlier message's picture is sent again too: it is among the latest few.
    # The owner's earlier message, with when it was written (prophet/clock.py).
    assert re.match(
        r"\[\d\d\.\d\d \d\d:\d\d\] what is this\?",
        [m for m in last if m.get("images")][0]["content"],
    )


def test_a_model_that_cannot_see_is_told_where_the_picture_is(
    make_client, database_url, node_files
):
    fake = FakeOllama(replies=[say("I cannot see it.")])
    fake.blind.add("qwen:27b")
    client = make_client(fake)
    node_files(client, database_url)
    ref = client.post("/api/uploads?name=a.jpg", content=picture()).json()
    client.post("/api/messages", json={"files": [{"node": ref["node"], "path": ref["path"]}]})
    wait_until(lambda: fake.chats)
    asked = fake.chats[0]["messages"][-1]
    assert "images" not in asked
    assert "model qwen:27b cannot see pictures" in asked["content"]
    assert client.post("/api/messages", json={"text": "  "}).status_code == 422


def test_without_a_node_an_upload_is_refused(make_client):
    client = make_client(FakeOllama())
    r = client.post("/api/uploads?name=a.jpg", content=picture())
    assert r.status_code == 409 and "No connected machine" in r.json()["detail"]


# ---- Telegram ------------------------------------------------------------------------


def test_an_album_from_telegram_is_one_message_with_its_pictures(
    telegram_client, database_url, node_files
):
    fake = FakeOllama(replies=[say("Two red squares.")])
    client, tg = telegram_client(fake)
    node_files(client, database_url)
    tg.photo(picture(), caption="which is bigger?", album="a1")
    tg.photo(picture(80, 60), album="a1")
    wait_until(lambda: "Two red squares." in tg.texts())
    assert len(fake.chats) == 1
    asked = fake.chats[0]["messages"][-1]
    assert asked["content"].startswith("which is bigger?\n\n(Attached: mac:")
    assert len(asked["images"]) == 2
    [mine, _] = client.get("/api/messages").json()
    assert mine["channel"] == "telegram" and len(mine["files"]) == 2
