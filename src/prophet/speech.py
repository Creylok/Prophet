"""Speech to text: the owner's voice, from the chat's microphone or a Telegram
voice message, turned into words.

The model of the role "Speech to text" (Settings → Models) runs on an
OpenAI-compatible model server (`llm.pool.transcribe`), such as speaches
(faster-whisper) or whisper.cpp's server. The sound only passes through the
core: it is never stored, and no chat model hears it; the owner's words go on
as an ordinary message. Each transcription is a run with one traced span in
the hidden background conversation, so Traces and Live name it "Speech to
text". Without a model there is no microphone, and Telegram voice messages
are kept as files, as before.
"""

import time
from datetime import UTC, datetime

from psycopg.types.json import Jsonb

from prophet.llm.pool import LLMError, NoNodeAvailable

SETTING = "speech_model"
MAX_BYTES = 25 * 2**20  # one recording; the OpenAI API takes no bigger file
# Extensions servers know; Telegram's voice comes as .oga, which is Ogg.
KNOWN = ("flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm")
RENAMED = {"oga": "ogg", "opus": "ogg", "weba": "webm", "aac": "m4a"}
BY_TYPE = {
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/flac": "flac",
    "video/webm": "webm",
    "video/mp4": "mp4",
}


class SpeechError(Exception):
    """Why the words could not be had; shown to the owner."""


async def model(conn) -> str | None:
    """The model of the "Speech to text" role, or None: no voice input."""
    row = await (
        await conn.execute("SELECT value FROM settings WHERE key = %s", (SETTING,))
    ).fetchone()
    value = row["value"] if row else None
    return value.strip() if isinstance(value, str) and value.strip() else None


async def set_model(conn, name: str) -> str | None:
    """Store the role's model; an empty name switches voice input off."""
    if not isinstance(name, str) or len(name.strip()) > 200:
        raise ValueError("speech: a model name")
    name = name.strip()
    if name:
        await conn.execute(
            "INSERT INTO settings (key, value) VALUES (%s, %s)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()",
            (SETTING, Jsonb(name)),
        )
    else:
        await conn.execute("DELETE FROM settings WHERE key = %s", (SETTING,))
    return name or None


def file_name(name: str | None, mime: str | None) -> str:
    """A name whose extension a speech server knows (it reads the format from it)."""
    stem, dot, ext = (name or "").rpartition(".")
    ext = RENAMED.get(ext.lower(), ext.lower()) if dot else ""
    if ext not in KNOWN:
        ext = BY_TYPE.get((mime or "").split(";")[0].strip().lower(), "webm")
    return f"{(stem if dot else name) or 'voice'}.{ext}"


class Speech:
    def __init__(self, db, llm):
        self.db = db
        self.llm = llm

    async def model(self) -> str | None:
        async with self.db.connection() as conn:
            return await model(conn)

    async def transcribe(
        self, audio: bytes, name: str | None, mime: str | None, source: str
    ) -> str:
        """The words in `audio`; SpeechError says why there are none.

        `source` ("chat", "telegram") is kept in the trace.
        """
        if not audio:
            raise SpeechError("the recording is empty")
        if len(audio) > MAX_BYTES:
            raise SpeechError(f"a recording up to {MAX_BYTES // 2**20} MB")
        chosen = await self.model()
        if chosen is None:
            raise SpeechError("no speech model: choose one for Speech to text in Settings → Models")
        name = file_name(name, mime)
        mime = (mime or "").split(";")[0].strip() or "application/octet-stream"
        started, t0 = datetime.now(UTC), time.monotonic()
        result, error = None, None
        try:
            result = await self.llm.transcribe(chosen, audio, name, mime)
        except (NoNodeAvailable, LLMError) as exc:
            error = str(exc)
        async with self.db.connection() as conn:
            run_id = (
                await (
                    await conn.execute(
                        "INSERT INTO runs (conversation_id, status, model, state, error, steps,"
                        " finished_at) SELECT (value #>> '{}')::bigint, %s, %s, %s, %s, 1, now()"
                        " FROM settings WHERE key = 'memory_conversation' RETURNING id",
                        (
                            "failed" if error else "done",
                            chosen,
                            Jsonb({"messages": [], "speech": {"source": source}}),
                            error,
                        ),
                    )
                ).fetchone()
            )["id"]
            await conn.execute(
                "INSERT INTO trace_spans (run_id, step, kind, name, input, output, error, node,"
                " model, started_at, duration_ms) VALUES (%s, 0, 'llm', 'transcribe', %s, %s,"
                " %s, %s, %s, %s, %s)",
                (
                    run_id,
                    Jsonb({"model": chosen, "file": name, "bytes": len(audio), "from": source}),
                    Jsonb({"text": result.text}) if result else None,
                    error,
                    result.node if result else None,
                    chosen,
                    started,
                    int((time.monotonic() - t0) * 1000),
                ),
            )
        if error:
            raise SpeechError(error)
        if not result.text:
            raise SpeechError("no words were heard")
        return result.text
