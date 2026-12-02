"""Tidying facts: repeats proposed as one fact, contradictions shown to the owner."""

import json
from datetime import datetime

import psycopg
import pytest
from fake_ollama import FakeOllama, say
from psycopg.rows import dict_row

from prophet import memory, memory_files, tidy


@pytest.fixture(autouse=True)
def no_help(monkeypatch):
    monkeypatch.setattr(memory_files, "help_pages", dict)


def connect(database_url):
    return psycopg.connect(database_url, row_factory=dict_row, autocommit=True)


def test_an_answer_is_checked_in_code():
    answer = json.dumps(
        {
            "merge": [
                {"text": " Склад  закрыт. ", "facts": [1, "#2", 99]},
                {"text": "one", "facts": [1]},  # one fact is no merge
                {"text": "x" * 400, "facts": [1, 2]},
            ],
            "conflicts": [{"facts": [1, 3], "note": "open or closed"}, {"facts": [3, 1]}],
        }
    )
    assert tidy.parse(answer, {1, 2, 3}) == {
        "merge": [{"text": "Склад закрыт.", "facts": [1, 2]}],
        "conflicts": [{"facts": [1, 3], "note": "open or closed"}],
    }
    assert tidy.parse("no JSON", {1}) == {"merge": [], "conflicts": []}


def test_tidy_proposes_merges_and_the_owner_settles_contradictions(make_client, database_url):
    fake = FakeOllama(models=("qwen:27b", "bge-m3"))
    client = make_client(fake)
    indexer = client.app.state.indexer

    def add(text):
        return client.post("/api/facts", json={"text": text, "project_id": None}).json()["id"]

    a = add("Склад закрыт по воскресеньям.")
    b = add("По воскресеньям склад закрыт.")
    c = add("Склад открыт по воскресеньям.")
    add("Счета уходят первого числа.")
    client.portal.call(indexer.run_pass)
    assert "not set up" in client.post("/api/facts/tidy").json()["note"]  # no Embeddings yet

    assert client.put("/api/settings/embed", json={"model": "bge-m3"}).is_success
    client.portal.call(indexer.run_pass)  # vectors; the switch is off, so no tidy
    calls = len(fake.chats)
    assert calls == 0
    fake.replies.append(
        say(
            json.dumps(
                {
                    "merge": [{"text": "Склад закрыт по воскресеньям.", "facts": [a, b]}],
                    "conflicts": [{"facts": [a, c, 999], "note": "closed or open"}],
                }
            )
        )
    )
    out = client.post("/api/facts/tidy").json()
    assert (out["groups"], out["merges"], out["conflicts"]) == (1, 1, 1)
    assert len(fake.chats) == 1  # one group: the far fact needs no question
    asked = fake.chats[0]["messages"]
    assert "tidy" in asked[0]["content"] and f"#{c}: Склад открыт" in asked[1]["content"]

    listed = client.get("/api/facts").json()
    [merged] = [f for f in listed["facts"] if f["status"] == "proposed"]
    assert merged["merges_text"] == [
        "Склад закрыт по воскресеньям.",
        "По воскресеньям склад закрыт.",
    ]
    assert merged["origin"] == f"tidy of facts #{a}, #{b}"
    [conflict] = listed["conflicts"]
    assert [f["id"] for f in conflict["facts"]] == [a, c] and conflict["note"] == "closed or open"
    assert client.get("/api/facts/count").json() == {"proposed": 2}
    with connect(database_url) as conn:
        span = conn.execute(
            "SELECT name, output FROM trace_spans WHERE run_id = %s", (out["run_id"],)
        ).fetchone()
    assert span["name"] == "tidy" and span["output"]["merge"][0]["facts"] == [a, b]

    # Read facts are not asked again; the same contradiction is not offered twice.
    again = client.post("/api/facts/tidy").json()
    assert again["groups"] == 0 and len(fake.chats) == 1

    # The owner keeps one fact, then confirms the merge: the repeats are gone.
    bad = client.post(f"/api/conflicts/{conflict['id']}", json={"keep": 12345})
    assert bad.status_code == 422
    assert client.post(f"/api/conflicts/{conflict['id']}", json={"keep": c}).json() == {
        "status": "kept"
    }
    assert client.post(f"/api/conflicts/{conflict['id']}", json={"keep": None}).status_code == 404
    assert client.post(f"/api/facts/{merged['id']}/confirm").is_success
    texts = sorted(f["text"] for f in client.get("/api/facts").json()["facts"])
    assert texts == [
        "Склад закрыт по воскресеньям.",
        "Склад открыт по воскресеньям.",
        "Счета уходят первого числа.",
    ]
    assert client.get("/api/facts").json()["conflicts"] == []


def test_with_auto_memory_a_merge_is_confirmed_and_a_contradiction_waits(make_client):
    fake = FakeOllama(models=("qwen:27b", "bge-m3"))
    client = make_client(fake)
    indexer = client.app.state.indexer

    def add(text):
        return client.post("/api/facts", json={"text": text, "project_id": None}).json()["id"]

    a = add("Склад закрыт по воскресеньям.")
    b = add("По воскресеньям склад закрыт.")
    c = add("Склад открыт по воскресеньям.")
    assert client.put("/api/settings/embed", json={"model": "bge-m3"}).is_success
    assert client.put("/api/settings/memory-auto", json={"on": True}).is_success
    client.portal.call(indexer.run_pass)
    fake.replies.append(
        say(
            json.dumps(
                {
                    "merge": [{"text": "Склад не работает по воскресеньям.", "facts": [a, b]}],
                    "conflicts": [{"facts": [a, c], "note": "closed or open"}],
                }
            )
        )
    )
    out = client.post("/api/facts/tidy").json()
    assert (out["merges"], out["conflicts"]) == (1, 1)
    listed = client.get("/api/facts").json()
    assert sorted((f["text"], f["status"]) for f in listed["facts"]) == [
        ("Склад не работает по воскресеньям.", "confirmed"),
        ("Склад открыт по воскресеньям.", "confirmed"),
    ]
    # The contradiction's fact a is replaced by the merge, so it no longer shows;
    # a contradiction itself is never settled without the owner.
    assert client.get("/api/facts/count").json() == {"proposed": 0}


def test_tidy_runs_at_night_only_with_the_switch_on(make_client):
    client = make_client(FakeOllama())
    tidier = tidy.Tidy(client.app.state.runner.db, client.app.state.runner.llm, memory.trace)
    night, noon = datetime(2026, 11, 4, 3), datetime(2026, 11, 4, 12)
    assert client.portal.call(tidier.due, night) is False
    assert client.put("/api/settings/memory-tidy", json={"on": "yes"}).status_code == 422
    assert client.put("/api/settings/memory-tidy", json={"on": True}).json() == {"tidying": True}
    assert client.portal.call(tidier.due, night) is True
    assert client.portal.call(tidier.due, noon) is False
    assert client.get("/api/facts").json()["tidying"] is True


def test_same_things_in_an_answer_are_checked_in_code():
    answer = json.dumps({"same": [[1, "#2", 99], [3], [4, 5], [2, 6], [6, 7]]})
    # 4 and 5 are both known: a set needs a new thing; 2 is in one set only.
    assert tidy.parse_same(answer, {1, 2, 3, 4, 5, 6, 7}, {1, 3, 6}) == [[1, 2], [6, 7]]
    assert tidy.parse_same("no JSON", {1}, {1}) == []


def test_tidy_merges_things_that_are_one_and_the_owner_can_undo(make_client, database_url):
    from test_past import project

    fake = FakeOllama()
    client = make_client(fake)
    with connect(database_url) as conn:
        prod = project(conn, "acme")

        def fact(text, project_id):
            return conn.execute(
                "INSERT INTO memory_facts (project_id, text, status, origin)"
                " VALUES (%s, %s, 'confirmed', 'owner') RETURNING id",
                (project_id, text),
            ).fetchone()["id"]

        def thing(name, project_id, label="", aliases=()):
            return conn.execute(
                "INSERT INTO memory_entities (project_id, name, label, aliases)"
                " VALUES (%s, %s, %s, %s) RETURNING id",
                (project_id, name, label, list(aliases)),
            ).fetchone()["id"]

        f1 = fact("ANI is checked against the CID list.", None)
        f2 = fact("Исходящий номер берётся из CID-пула.", prod)
        ani = thing("ANI", None, "term", ["calling number"])
        out_no = thing("исходящий номер", prod, "термин")
        cid = thing("CID", None, "term")
        thing("Склад", prod)
        for f, e in ((f1, ani), (f1, cid), (f2, out_no), (f2, cid)):
            conn.execute("INSERT INTO memory_mentions (fact_id, entity_id) VALUES (%s, %s)", (f, e))
        conn.execute(
            "INSERT INTO memory_links (fact_id, subject_id, relation, object_id) VALUES"
            " (%s, %s, 'checked against', %s), (%s, %s, 'берётся из', %s),"
            " (%s, %s, 'is', %s)",
            (f1, ani, cid, f2, out_no, cid, f2, out_no, ani),
        )

    # Facts need Embeddings, things do not. Things of every place are read together:
    # a thing two places name is one thing.
    fake.replies.append(say(json.dumps({"same": [[out_no, ani]]})))
    out = client.post("/api/facts/tidy").json()
    assert (out["thing_groups"], out["things"]) == (1, 1)
    assert "not set up" in out["note"]  # facts were not read
    [first] = (c["messages"] for c in fake.chats)
    assert "one and the same thing" in first[0]["content"]
    assert f"#{ani}: ANI (term); also calling number" in first[1]["content"]
    assert f"#{out_no}: исходящий номер (термин)" in first[1]["content"]
    assert "Склад" in first[1]["content"]

    things = {t["name"]: t for t in client.get("/api/entities").json()}
    assert set(things) == {"ANI", "CID", "Склад"}  # into the one that holds everywhere
    assert sorted(things["ANI"]["aliases"]) == ["calling number", "исходящий номер"]
    assert things["ANI"]["facts"] == 2
    assert {lk["text"] for lk in things["ANI"]["links"]} == {
        "ANI — checked against — CID",
        "ANI — берётся из — CID",
    }
    [merged] = things["ANI"]["merged"]
    assert merged["name"] == "исходящий номер" and merged["run_id"] == out["run_id"]
    with connect(database_url) as conn:
        span = conn.execute(
            "SELECT name, output FROM trace_spans WHERE run_id = %s ORDER BY step DESC",
            (out["run_id"],),
        ).fetchone()
    assert span["name"] == "tidy things"
    assert span["output"]["merged"] == [{"thing": "исходящий номер", "into": "ANI"}]

    # Nothing new: no question.
    assert client.post("/api/facts/tidy").json()["thing_groups"] == 0 and len(fake.chats) == 1

    # The owner undoes it: the thing is back with its facts and links, and stays apart.
    back = client.post(f"/api/entity-merges/{merged['id']}/undo").json()["id"]
    assert client.post(f"/api/entity-merges/{merged['id']}/undo").status_code == 404
    things = {t["name"]: t for t in client.get("/api/entities").json()}
    assert things["ANI"]["aliases"] == ["calling number"] and things["ANI"]["merged"] == []
    assert things["ANI"]["facts"] == 1
    restored = things["исходящий номер"]
    assert restored["id"] == back and restored["label"] == "термин" and restored["facts"] == 1
    assert {lk["text"] for lk in restored["links"]} == {
        "исходящий номер — берётся из — CID",
        "исходящий номер — is — ANI",
    }
    with connect(database_url) as conn:
        conn.execute("UPDATE memory_entities SET tidied_at = NULL WHERE id = %s", (back,))
    fake.replies.append(say(json.dumps({"same": [[back, ani]]})))
    again = client.post("/api/facts/tidy").json()
    assert again["thing_groups"] == 1 and again["things"] == 0
    assert "исходящий номер" in {t["name"] for t in client.get("/api/entities").json()}
