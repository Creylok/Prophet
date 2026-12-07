"""Links in memory: things confirmed facts are about, found by any of their names."""

import psycopg
import pytest
from fake_ollama import FakeOllama, say
from psycopg.rows import dict_row
from test_memory import a_run
from test_past import project

from prophet import links, memory, memory_files


@pytest.fixture(autouse=True)
def no_help(monkeypatch):
    monkeypatch.setattr(memory_files, "help_pages", dict)


def connect(database_url):
    return psycopg.connect(database_url, row_factory=dict_row, autocommit=True)


def test_things_and_links_are_checked_in_code():
    answer = (
        '{"things": [{"name": " VOXA ", "label": "supplier", "aliases": ["Voxa AB", "voxa"],'
        ' "known": "#4"}, {"name": "acme", "known": 99}, {"name": "voxa"}, {"name": ""},'
        ' {"name": "' + "x" * 90 + '"}],'
        ' "links": [{"from": "Voxa AB", "relation": "supplier in", "to": "ACME"},'
        ' {"from": "VOXA", "relation": "supplier in", "to": "acme"},'
        ' {"from": "acme", "relation": "self", "to": "acme"},'
        ' {"from": "nobody", "relation": "x", "to": "acme"}]}'
    )
    assert links.parse(answer, {4}) == {
        "things": [
            {"name": "VOXA", "label": "supplier", "aliases": ["Voxa AB"], "known": 4},
            {"name": "acme", "label": "", "aliases": [], "known": None},
        ],
        "links": [{"from": 0, "relation": "supplier in", "to": 1}],
    }
    assert links.parse("nothing", set()) == {"things": [], "links": []}


def test_confirmed_facts_become_things_found_by_any_name(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    runner, indexer = client.app.state.runner, client.app.state.indexer
    db, llm = runner.db, runner.llm
    with connect(database_url) as conn:
        prod = project(conn, "acme")
        run = a_run(conn, prod)
    first = client.post(
        "/api/facts", json={"text": "Sam Rivera owns gpubox.", "project_id": None}
    ).json()["id"]
    client.portal.call(indexer.run_pass)
    calls = len(fake.chats)
    assert client.get("/api/entities").json() == []  # off by default: no calls

    # Each reply is queued before the request that pokes the indexer: the background
    # pass it starts may be the one that reads the fact (run_pass then waits for it).
    fake.replies.append(
        say(
            '{"things": [{"name": "Sam Rivera", "label": "person", "aliases": ["Sam"]},'
            ' {"name": "gpubox", "label": "machine"}],'
            ' "links": [{"from": "Sam", "relation": "owns", "to": "gpubox"}]}'
        )
    )
    assert client.put("/api/settings/memory-links", json={"on": True}).is_success
    assert client.get("/api/facts").json()["linking"] is True
    client.portal.call(indexer.run_pass)
    assert len(fake.chats) == calls + 1
    assert "Known things:\n(none)" in fake.chats[-1]["messages"][1]["content"]
    things = {t["name"]: t for t in client.get("/api/entities").json()}
    assert things["Sam Rivera"]["aliases"] == ["Sam"]
    assert things["gpubox"]["links"] == [
        {
            "text": "Sam Rivera — owns — gpubox",
            "fact_id": first,
            "fact": "Sam Rivera owns gpubox.",
        }
    ]
    # The Memory page shows each fact's things, so the owner goes from one to the other.
    [fact] = client.get("/api/facts").json()["facts"]
    assert [t["name"] for t in fact["things"]] == ["gpubox", "Sam Rivera"]

    # A second fact names Sam by another name: the model is shown him and says so.
    sam = things["Sam Rivera"]["id"]
    fake.replies.append(
        say(
            '{"things": [{"name": "Ваня", "known": '
            + str(sam)
            + '}, {"name": "acme", "label": "project"}],'
            ' "links": [{"from": "Ваня", "relation": "решает о покупках для", "to": "acme"}]}'
        )
    )
    second = client.post(
        "/api/facts", json={"text": "Ваня решает, что покупать для acme.", "project_id": prod}
    ).json()["id"]
    client.portal.call(indexer.run_pass)
    assert f"#{sam}: Sam Rivera (person); also Sam" in fake.chats[-1]["messages"][1]["content"]
    things = {t["name"]: t for t in client.get("/api/entities").json()}
    assert sorted(things["Sam Rivera"]["aliases"]) == ["Sam", "Ваня"]
    assert things["acme"]["project"] == "acme" and things["Sam Rivera"]["facts"] == 2
    with connect(database_url) as conn:
        span = conn.execute(
            "SELECT s.name, s.model, s.output FROM trace_spans s JOIN runs r ON r.id = s.run_id"
            " WHERE r.state->>'links' = 'true' ORDER BY s.id DESC LIMIT 1"
        ).fetchone()
    assert (span["name"], span["model"]) == ("links", "qwen:27b")

    # search_memory by another name: everything about him, though no fact says "Ваня" twice.
    client.portal.call(indexer.run_pass)
    out = client.portal.call(memory.search, db, llm, run, "что известно про Ваня?")
    about, near = out["things"]  # and acme, which the fact found by "Ваня" is about
    assert near["name"] == "acme" and near["via"] == f"fact #{second}"
    assert about["name"] == "Sam Rivera" and about["label"] == "person"
    assert set(about["links"]) == {
        "Sam Rivera — owns — gpubox",
        "Sam Rivera — решает о покупках для — acme",
    }
    assert set(about["facts"]) == {
        "Sam Rivera owns gpubox.",
        "Ваня решает, что покупать для acme.",
    }

    # A question that names no thing: the fact it finds brings the things it is about,
    # with their links and the other facts about them (one step along the links).
    out = client.portal.call(memory.search, db, llm, run, "кто решает, что покупать")
    assert [f["from"] for f in out["found"]] == [f"fact #{second} (confirmed by the owner)"]
    near = {t["name"]: t for t in out["things"]}
    assert set(near) == {"Sam Rivera", "acme"}
    assert {t["via"] for t in near.values()} == {f"fact #{second}"}
    assert "Sam Rivera owns gpubox." in near["Sam Rivera"]["facts"]
    # Named in the question too: shown once, without "via".
    out = client.portal.call(memory.search, db, llm, run, "Ваня решает, что покупать")
    assert [t["name"] for t in out["things"]] == ["Sam Rivera", "acme"]
    assert "via" not in out["things"][0] and out["things"][1]["via"] == f"fact #{second}"

    # The owner edits, merges and deletes things; an edited fact is read again.
    gpu = things["gpubox"]["id"]
    bad = {"name": "", "label": "", "aliases": []}
    assert client.put(f"/api/entities/{gpu}", json=bad).status_code == 422
    clash = {"name": "Sam Rivera", "label": "", "aliases": []}
    assert client.put(f"/api/entities/{gpu}", json=clash).status_code == 422
    renamed = {"name": "GPU 4090", "label": "machine", "aliases": ["gpubox", "4090"]}
    assert client.put(f"/api/entities/{gpu}", json=renamed).is_success
    av = things["acme"]["id"]
    assert client.post(f"/api/entities/{av}/merge", json={"into": av}).status_code == 422
    assert client.post(f"/api/entities/{av}/merge", json={"into": gpu}).is_success
    merged = {t["name"]: t for t in client.get("/api/entities").json()}
    assert set(merged) == {"Sam Rivera", "GPU 4090"}
    assert "acme" in merged["GPU 4090"]["aliases"] and merged["GPU 4090"]["facts"] == 2

    fake.replies.append(say('{"things": [], "links": []}'))
    edit = {"text": "Sam Rivera sold gpubox.", "project_id": None}
    assert client.put(f"/api/facts/{first}", json=edit).is_success
    client.portal.call(indexer.run_pass)
    merged = {t["name"]: t for t in client.get("/api/entities").json()}
    assert [lk["fact_id"] for lk in merged["GPU 4090"]["links"]] == [second]

    # A deleted fact takes its links; a thing nothing mentions is gone.
    assert client.delete(f"/api/facts/{second}").is_success
    client.portal.call(indexer.run_pass)
    assert client.get("/api/entities").json() == []
    assert client.delete(f"/api/entities/{gpu}").status_code == 404


def test_long_relations_are_statements_not_links():
    answer = (
        '{"things": [{"name": "madloba"}, {"name": "CITO"}],'
        ' "links": [{"from": "madloba", "relation": "gives review pages in HTML without'
        ' any dates", "to": "CITO"}, {"from": "madloba", "relation": "reviews", "to": "CITO"}]}'
    )
    assert links.parse(answer, set())["links"] == [{"from": 0, "relation": "reviews", "to": 1}]
    owner = '{"things": [{"name": "Sam", "known": "owner"}, {"name": "x", "known": "#Owner"}]}'
    assert [t["known"] for t in links.parse(owner, set())["things"]] == ["owner", "owner"]


def test_the_owner_is_one_thing_and_a_name_belongs_to_one_thing(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    indexer = client.app.state.indexer
    with connect(database_url) as conn:
        a, b = project(conn, "Shop"), project(conn, "Clinic")
    assert client.put("/api/settings/memory-links", json={"on": True}).is_success

    def linked(text, project_id, answer):
        fake.replies.append(say(answer))
        fact = client.post("/api/facts", json={"text": text, "project_id": project_id}).json()
        client.portal.call(indexer.run_pass)
        return fact["id"], fake.chats[-1]["messages"][1]["content"]

    # A friend's chat once gave him "владелец" as another name.
    _, asked = linked(
        "Toto, владелец Patos, ведёт учёт сам.",
        None,
        '{"things": [{"name": "Toto", "label": "person", "aliases": ["владелец"]},'
        ' {"name": "Patos", "label": "company"}],'
        ' "links": [{"from": "Toto", "relation": "владеет", "to": "Patos"}]}',
    )
    assert "The owner:\n#owner: not in memory yet" in asked
    # The owner's fact: the model gives the owner, who takes the name; Toto gives it up.
    _, asked = linked(
        "Владелец решил добавить автосохранение в Prophet.",
        a,
        '{"things": [{"name": "владелец", "known": "owner"}, {"name": "Prophet"}],'
        ' "links": [{"from": "владелец", "relation": "решил улучшить", "to": "Prophet"}]}',
    )
    things = {t["name"]: t for t in client.get("/api/entities").json()}
    me = things["Owner"]
    assert me["owner"] is True and me["project_id"] is None and me["aliases"] == ["владелец"]
    assert things["Toto"]["aliases"] == [] and things["Toto"]["owner"] is False
    assert {lk["text"] for lk in me["links"]} == {"Owner — решил улучшить — Prophet"}

    # The owner renames the thing; it is shown apart with every fact, and stays the owner's.
    renamed = {"name": "Sam", "label": "owner", "aliases": ["владелец", "acme"]}
    assert client.put(f"/api/entities/{me['id']}", json=renamed).is_success
    # Another thing may not take the owner's name; Prophet, named in two places, is one thing.
    _, asked = linked(
        "Toto не пользуется Prophet регулярно.",
        b,
        '{"things": [{"name": "Toto", "aliases": ["acme"]}, {"name": "Prophet"}],'
        ' "links": [{"from": "Toto", "relation": "не пользуется", "to": "Prophet"}]}',
    )
    assert f"The owner:\n#{me['id']}: Sam (owner); also владелец, acme" in asked
    assert f"#{me['id']}:" not in asked.split("Known things:")[1]
    things = {t["name"]: t for t in client.get("/api/entities").json()}
    assert things["Toto"]["aliases"] == []
    assert things["Prophet"]["project_id"] is None and things["Prophet"]["facts"] == 2

    # A merge keeps the owner's mark under the other name.
    me = things["Sam"]
    assert client.post(f"/api/entities/{me['id']}/merge", json={"into": things["Toto"]["id"]})
    things = {t["name"]: t for t in client.get("/api/entities").json()}
    assert things["Toto"]["owner"] is True and "Sam" in things["Toto"]["aliases"]


def test_the_memory_page_reads_things_a_page_at_a_time(make_client, database_url):
    client = make_client(FakeOllama())
    fact = client.post("/api/facts", json={"text": "Hub links to all.", "project_id": None}).json()
    # One transaction, and every thing mentioned by the fact: the background pass the new
    # fact starts deletes things that nothing mentions or links (links.ORPHANS).
    with connect(database_url) as conn, conn.transaction():
        ids = [
            conn.execute(
                "INSERT INTO memory_entities (name, label, aliases)"
                " VALUES (%s, %s, %s) RETURNING id",
                (f"Thing {i:02}", "machine" if i % 5 == 0 else "", ["box_alias"] if i == 7 else []),
            ).fetchone()["id"]
            for i in range(30)
        ]
        hub = ids[29]
        for one in ids:
            conn.execute(
                "INSERT INTO memory_mentions (fact_id, entity_id) VALUES (%s, %s)",
                (fact["id"], one),
            )
        for other in ids[:3]:
            conn.execute(
                "INSERT INTO memory_links (fact_id, subject_id, relation, object_id)"
                " VALUES (%s, %s, 'links to', %s)",
                (fact["id"], hub, other),
            )
    first = client.get("/api/entities/page").json()
    assert first["total"] == 30 and len(first["things"]) == 20 and first["next"] == 20
    # Most facts first, then by name; each with its own links only.
    assert [t["name"] for t in first["things"][:4]] == [
        "Thing 00",
        "Thing 01",
        "Thing 02",
        "Thing 03",
    ]
    assert [lk["text"] for lk in first["things"][0]["links"]] == ["Thing 29 — links to — Thing 00"]
    rest = client.get("/api/entities/page", params={"offset": 20}).json()
    assert len(rest["things"]) == 10 and rest["next"] is None
    [last] = [t for t in rest["things"] if t["id"] == hub]
    assert len(last["links"]) == 3 and last["merged"] == []
    # By name, label or another name; _ is a plain character.
    assert client.get("/api/entities/page", params={"q": "thing 1"}).json()["total"] == 10
    assert client.get("/api/entities/page", params={"q": "MACHINE"}).json()["total"] == 6
    assert [
        t["id"] for t in client.get("/api/entities/page", params={"q": "box_a"}).json()["things"]
    ] == [ids[7]]
    assert client.get("/api/entities/page", params={"q": "thing_"}).json()["total"] == 0
    # The whole listing (Soul) is the same as before.
    things = {t["name"]: t for t in client.get("/api/entities").json()}
    assert len(things) == 30 and len(things["Thing 29"]["links"]) == 3


def test_the_owner_draws_edits_and_erases_links_on_a_things_card(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    indexer = client.app.state.indexer
    assert client.put("/api/settings/memory-links", json={"on": True}).is_success
    fake.replies.append(
        say(
            '{"things": [{"name": "Anna", "label": "person"}, {"name": "Acme"}],'
            ' "links": [{"from": "Anna", "relation": "works at", "to": "Acme"}]}'
        )
    )
    read = client.post("/api/facts", json={"text": "Anna works at Acme.", "project_id": None})
    client.portal.call(indexer.run_pass)
    things = {t["name"]: t for t in client.get("/api/entities").json()}
    anna, acme = things["Anna"]["id"], things["Acme"]["id"]

    # To a thing known, and to a new one by name: each is a confirmed fact of the owner's.
    drawn = client.post(
        "/api/links", json={"subject_id": acme, "relation": "is sued by", "object_id": anna}
    ).json()
    new = client.post(
        "/api/links",
        json={
            "subject_id": anna,
            "relation": "drives",
            "object_name": "Old Volvo",
            "object_label": "car",
        },
    ).json()
    again = {"subject_id": anna, "relation": "DRIVES", "object_name": "old volvo"}
    assert client.post("/api/links", json=again).json()["detail"] == "this link is already there"
    bad = {"subject_id": anna, "relation": "is", "object_id": anna}
    assert client.post("/api/links", json=bad).status_code == 422
    assert (
        client.post("/api/links", json={**bad, "relation": " ", "object_id": acme}).status_code
        == 422
    )
    assert client.post("/api/links", json={**bad, "subject_id": 9999}).status_code == 422

    card = client.get(f"/api/entities/{anna}").json()
    assert {(lk["subject"], lk["relation"], lk["object"]) for lk in card["links"]} == {
        ("Anna", "works at", "Acme"),
        ("Acme", "is sued by", "Anna"),
        ("Anna", "drives", "Old Volvo"),
    }
    texts = {f["text"]: f for f in card["facts_about"]}
    assert texts["Anna drives Old Volvo."]["owner_link"] is True
    assert texts["Anna works at Acme."]["owner_link"] is False
    volvo = client.get(f"/api/entities/{new['object_id']}").json()
    assert (volvo["name"], volvo["label"], volvo["facts"]) == ("Old Volvo", "car", 1)
    assert client.get("/api/entities/9999").status_code == 404

    # The Memory role never reads the owner's links again, even once edited.
    assert client.put(f"/api/links/{drawn['id']}", json={"relation": "sues"}).is_success
    calls = len(fake.chats)
    client.portal.call(indexer.run_pass)
    assert len(fake.chats) == calls
    card = client.get(f"/api/entities/{acme}").json()
    assert "Acme sues Anna." in {f["text"] for f in card["facts_about"]}
    assert ("Acme", "sues", "Anna") in {
        (lk["subject"], lk["relation"], lk["object"]) for lk in card["links"]
    }

    # Erasing a drawn link takes its fact; a read link goes alone, its fact stays.
    assert client.delete(f"/api/links/{drawn['id']}").is_success
    assert drawn["fact_id"] not in {f["id"] for f in client.get("/api/facts").json()["facts"]}
    [read_link] = [
        lk
        for lk in client.get(f"/api/entities/{anna}").json()["links"]
        if lk["relation"] == "works at"
    ]
    assert client.delete(f"/api/links/{read_link['id']}").is_success
    assert read.json()["id"] in {f["id"] for f in client.get("/api/facts").json()["facts"]}
    assert client.delete(f"/api/links/{read_link['id']}").status_code == 404

    # A fact written on the card is about the thing at once.
    fid = client.post(
        f"/api/entities/{acme}/facts", json={"text": "Acme pays late.", "project_id": None}
    ).json()["id"]
    assert fid in {f["id"] for f in client.get(f"/api/entities/{acme}").json()["facts_about"]}
    assert (
        client.post(
            f"/api/entities/{acme}/facts", json={"text": " ", "project_id": None}
        ).status_code
        == 422
    )


def test_a_new_thing_may_be_the_subject_of_a_drawn_link(make_client, database_url):
    client = make_client(FakeOllama())
    with connect(database_url) as conn:
        acme = conn.execute(
            "INSERT INTO memory_entities (name) VALUES ('Acme') RETURNING id"
        ).fetchone()["id"]
    out = client.post(
        "/api/links",
        json={"subject_id": acme, "relation": "audits", "object_name": "Bob", "reverse": True},
    ).json()
    assert out["object_id"] == acme
    [link] = client.get(f"/api/entities/{acme}").json()["links"]
    assert (link["subject"], link["relation"], link["object"]) == ("Bob", "audits", "Acme")
    [fact] = client.get("/api/facts").json()["facts"]
    assert fact["text"] == "Bob audits Acme." and fact["status"] == "confirmed"


def test_the_mark_of_things_and_links_changes_with_them(make_client, database_url):
    client = make_client(FakeOllama())
    db = client.app.state.runner.db

    async def mark():
        async with db.connection() as conn:
            return await links.mark(conn)

    empty = client.portal.call(mark)
    with connect(database_url) as conn:
        thing = conn.execute(
            "INSERT INTO memory_entities (name) VALUES ('A') RETURNING id"
        ).fetchone()
    added = client.portal.call(mark)
    assert added != empty and client.portal.call(mark) == added
    assert client.put(
        f"/api/entities/{thing['id']}", json={"name": "B", "label": "", "aliases": []}
    )
    assert client.portal.call(mark) != added
