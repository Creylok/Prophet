"""NUL (U+0000) in text never fails a step: Postgres text and jsonb cannot hold
it, and tool, command and file output can carry it (a PDF printed to the
terminal)."""

import psycopg
from fake_ollama import FakeOllama, say
from psycopg.types.json import Jsonb
from test_agent import wait_status

from prophet.commands import binary
from prophet.db import json_text


def test_nul_is_dropped_from_text_and_json_on_the_way_in(database_url):
    import prophet.db  # noqa: F401  (installs the dumpers)

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE TABLE t (s text, j jsonb, k jsonb)")
        conn.execute(
            "INSERT INTO t VALUES (%s, %s, %s)",
            (
                "a\x00b",
                Jsonb({"out\x00": ["x\x00y", {"z": "\x00"}], "n": 1}),
                json_text({"q": "1\x002"}, ensure_ascii=False),
            ),
        )
        assert conn.execute("SELECT s, j, k FROM t").fetchone() == (
            "ab",
            {"out": ["xy", {"z": ""}], "n": 1},
            {"q": "12"},
        )
        # A backslash and "u0000" typed as text are kept as they are.
        conn.execute("INSERT INTO t (j) VALUES (%s)", (Jsonb({"code": "\\u0000"}),))
        got = conn.execute("SELECT j FROM t WHERE s IS NULL").fetchone()[0]
        assert got == {"code": "\\u0000"}


def test_a_step_with_nul_in_its_text_still_finishes(make_client):
    fake = FakeOllama(replies=[say("The invoice: %PDF\x00\x01� done.")])
    client = make_client(fake)
    run_id = client.post("/api/messages", json={"text": "make\x00 an invoice"}).json()["run_id"]
    run = wait_status(client, run_id)
    assert run["status"] == "done", run
    messages = [(m["role"], m["content"]) for m in client.get("/api/messages").json()]
    assert messages == [
        ("user", "make an invoice"),
        ("assistant", "The invoice: %PDF\x01� done."),
    ]


PDF = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Length 9 /Filter /FlateDecode >>\nstream\n"
PDF += bytes(range(256)) * 4 + b"\nendstream\n"


def test_binary_command_output_is_told_apart_from_text():
    assert binary(PDF.decode("utf-8", "replace"))
    assert binary(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01\x00".decode("utf-8", "replace"))
    assert not binary("total 8\n-rw-r--r-- 1 me me 120 a.txt\n\x1b[32mok\x1b[0m\n")
    assert not binary("Привет, мир: 30 строк\tвсего\n")
    assert not binary("one stray � in a long line of ordinary text output")
    assert not binary("")
    assert not binary(None)
