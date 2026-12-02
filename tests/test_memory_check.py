"""The search check: questions with known answers, counted at several thresholds."""

import psycopg
import pytest
from fake_ollama import FakeOllama
from psycopg.rows import dict_row
from test_memory import a_run

from prophet import memory, memory_check, memory_files


@pytest.fixture(autouse=True)
def no_help(monkeypatch):
    monkeypatch.setattr(memory_files, "help_pages", dict)


def connect(database_url):
    return psycopg.connect(database_url, row_factory=dict_row, autocommit=True)


def a_fake():
    fake = FakeOllama(models=("qwen:27b", "bge-m3"))
    fake.meaning = {"счета": 3, "инвойсы": 3, "уходят": 5, "отправляем": 5}
    return fake


def test_the_check_counts_found_answers_and_the_owner_picks_a_threshold(make_client, database_url):
    fake = a_fake()
    client = make_client(fake)
    runner, indexer = client.app.state.runner, client.app.state.indexer
    assert client.post("/api/memory-checks/run").status_code == 422  # no questions yet
    assert (
        client.post("/api/memory-checks", json={"question": " ", "expect": "x"}).status_code == 422
    )
    bad = {"question": "q", "expect": "x", "project_id": 999}
    assert client.post("/api/memory-checks", json=bad).status_code == 422
    assert client.put("/api/settings/embed", json={"model": "bge-m3"}).is_success
    fact = client.post(
        "/api/facts",
        json={
            "text": "Счета клиентам уходят первого числа каждого месяца,"
            " бухгалтерия проверяет суммы.",
            "project_id": None,
        },
    ).json()["id"]
    client.post("/api/facts", json={"text": "Склад закрыт по воскресеньям.", "project_id": None})
    client.portal.call(indexer.run_pass)
    by_meaning = client.post(
        "/api/memory-checks",
        json={
            "question": "когда отправляем инвойсы",
            "expect": "первого  числа",
            "project_id": None,
        },
    ).json()["id"]
    client.post("/api/memory-checks", json={"question": "склад", "expect": "воскресеньям"})
    client.post("/api/memory-checks", json={"question": "пароль от почты", "expect": "nowhere"})
    embeds = len(fake.embeds)

    out = client.post("/api/memory-checks/run").json()
    assert len(fake.embeds) == embeds + 3  # each question embedded once
    assert out["of"] == 3 and out["top"] == 5 and out["current"] == memory.MAX_DISTANCE
    assert out["words_only"] == 1  # "склад" by words; the invoices only by meaning
    found = {t["max_distance"]: t["found"] for t in out["thresholds"]}
    assert list(found) == list(memory_check.THRESHOLDS)
    # The invoices are about 0.45 away in the fake's meaning; "nowhere" is never found.
    assert found[0.4] == 1 and found[0.45] == found[0.7] == 2
    assert out["best"] == 0.45  # the strictest of those that find the most
    ranks = {q["id"]: q["ranks"] for q in out["questions"]}
    assert ranks[by_meaning]["words"] is None and ranks[by_meaning]["0.7"] == 1

    # Kept for the page and traced in the Memory index chat.
    page = client.get("/api/memory-checks").json()
    assert page["last"]["best"] == out["best"] and len(page["checks"]) == 3
    with connect(database_url) as conn:
        spans = conn.execute(
            "SELECT kind, name FROM trace_spans WHERE run_id = %s ORDER BY step", (out["run_id"],)
        ).fetchall()
        status = conn.execute("SELECT status FROM runs WHERE id = %s", (out["run_id"],)).fetchone()
        run = a_run(conn, None)
    assert [s["name"] for s in spans] == ["embed", "embed", "embed", "memory_check"]
    assert status["status"] == "done"

    # The owner's threshold is what search uses.
    for wrong in (2, "0.4", 0.01):
        assert client.put("/api/settings/memory-distance", json={"value": wrong}).status_code == 422
    assert client.put("/api/settings/memory-distance", json={"value": 0.3}).json() == {
        "current": 0.3
    }
    search = client.portal.call(
        memory.search, runner.db, runner.llm, run, "когда отправляем инвойсы"
    )
    assert search["found"] == []
    client.put("/api/settings/memory-distance", json={"value": out["best"]})
    search = client.portal.call(
        memory.search, runner.db, runner.llm, run, "когда отправляем инвойсы"
    )
    assert search["found"][0]["from"] == f"fact #{fact} (confirmed by the owner)"
    assert client.put("/api/settings/memory-distance", json={"value": None}).json() == {
        "current": memory.MAX_DISTANCE
    }
    assert client.delete(f"/api/memory-checks/{by_meaning}").is_success
    assert client.delete(f"/api/memory-checks/{by_meaning}").status_code == 404


def test_without_an_embeddings_model_the_check_counts_words_only(make_client, database_url):
    client = make_client(a_fake())
    client.post("/api/facts", json={"text": "Склад закрыт по воскресеньям.", "project_id": None})
    client.portal.call(client.app.state.indexer.run_pass)
    client.post("/api/memory-checks", json={"question": "склад", "expect": "Воскресеньям"})
    out = client.post("/api/memory-checks/run").json()
    assert out["thresholds"] == [] and out["best"] is None and out["words_only"] == 1
    assert "no Embeddings model" in out["note"]
