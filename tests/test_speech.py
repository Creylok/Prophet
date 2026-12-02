"""Speech to text: the chat's microphone and Telegram voice messages as words."""

import psycopg
from fake_ollama import FakeOllama

from prophet.speech import file_name

SOUND = b"OggS fake opus sound"

# Telegram voice messages: tests/test_channels.py.


def with_whisper(client):
    """An OpenAI-compatible server (speaches, whisper.cpp) with whisper-1 as the role's model."""
    server = {"name": "speaches", "base_url": "http://speech:8000", "kind": "openai"}
    assert client.post("/api/llm-nodes", json=server).is_success
    assert client.put("/api/settings/speech", json={"model": "whisper-1"}).json() == {
        "model": "whisper-1"
    }


def test_names_carry_an_extension_the_server_knows():
    assert file_name("file_7.oga", "audio/ogg") == "file_7.ogg"
    assert file_name("voice", "audio/mp4;codecs=mp4a") == "voice.m4a"
    assert file_name(None, None) == "voice.webm"
    assert file_name("talk.WAV", None) == "talk.wav"


def test_the_microphone_needs_a_speech_model(make_client):
    client = make_client(FakeOllama())
    assert client.get("/api/settings/speech").json() == {"model": None}
    r = client.post("/api/transcribe", content=SOUND, headers={"Content-Type": "audio/webm"})
    assert r.status_code == 422 and "Speech to text in Settings" in r.json()["detail"]


def test_the_microphone_gives_words_and_keeps_no_sound(make_client, database_url):
    fake = FakeOllama(models=("qwen:27b", "whisper-1"))
    client = make_client(fake)
    with_whisper(client)
    r = client.post(
        "/api/transcribe?name=voice.webm",
        content=SOUND,
        headers={"Content-Type": "audio/webm;codecs=opus"},
    )
    assert r.json() == {"text": "Привет, Пророк."}
    sent = fake.transcribed[-1]
    assert b'filename="voice.webm"' in sent and SOUND in sent and b"whisper-1" in sent
    # Nothing goes to the chat by itself: the owner reads the words and sends them.
    assert client.get("/api/messages").json() == []
    # Traced as a background run of its own, named for what it did.
    [run] = [r for r in client.get("/api/runs").json() if r["background"] == "Speech to text"]
    spans = client.get(f"/api/runs/{run['id']}").json()["spans"]
    assert [(s["name"], s["node"], s["output"]) for s in spans] == [
        ("transcribe", "speaches", {"text": "Привет, Пророк."})
    ]
    assert spans[0]["input"]["bytes"] == len(SOUND)
    with psycopg.connect(database_url) as conn:  # the sound itself is nowhere
        assert not conn.execute(
            "SELECT 1 FROM trace_spans WHERE input::text LIKE '%OggS%'"
        ).fetchone()
    # Switched off again: no microphone.
    assert client.put("/api/settings/speech", json={"model": ""}).json() == {"model": None}


def test_only_an_openai_compatible_server_transcribes(make_client):
    fake = FakeOllama(models=("qwen:27b", "whisper-1"))  # Ollama has it, but has no speech API
    client = make_client(fake)
    client.put("/api/settings/speech", json={"model": "whisper-1"})
    r = client.post("/api/transcribe", content=SOUND, headers={"Content-Type": "audio/webm"})
    assert r.status_code == 422 and "OpenAI-compatible" in r.json()["detail"]
    assert fake.transcribed == []
    [run] = [r for r in client.get("/api/runs").json() if r["background"] == "Speech to text"]
    assert run["status"] == "failed"
