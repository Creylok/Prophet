"""Facts in memory: the owner's own, and those the Memory role proposes."""

from datetime import date, timedelta

import psycopg
import pytest
from fake_ollama import FakeOllama, say
from psycopg.rows import dict_row
from test_memory import a_run, chat_pair
from test_past import project

from prophet import facts, memory, memory_files


@pytest.fixture(autouse=True)
def no_help(monkeypatch):
    monkeypatch.setattr(memory_files, "help_pages", dict)


def connect(database_url):
    return psycopg.connect(database_url, row_factory=dict_row, autocommit=True)


NO_DAYS = {"remind_on": None, "holds_until": None}


def test_a_proposal_is_checked_in_code():
    answer = (
        'Facts: {"facts": [{"text": "  Anna  ships releases on Fridays. ", "replaces": "#7"},'
        ' {"text": "x" , "replaces": 99}, {"text": "' + "y" * 400 + '"}, {"text": 5},'
        ' {"text": "anna ships releases on fridays."}, {"text": "b"}, {"text": "c"}]}'
    )
    assert facts.parse(answer, {7: "Anna ships releases on Mondays."}) == [
        {"text": "Anna ships releases on Fridays.", "replaces": 7, **NO_DAYS},
        {"text": "x", "replaces": None, **NO_DAYS},  # 99 is not a known fact
        {"text": "b", "replaces": None, **NO_DAYS},
    ]
    assert facts.parse("no JSON at all", {}) == []
    assert facts.parse('{"facts": "none"}', {}) == []


def test_a_fact_that_adds_to_a_known_one_does_not_replace_it():
    group = (
        "Globex is the owner's telephony group: opensips on switch1 and switch2, CDR,"
        " channels ALLCLEAR and AMERA; members: Valera, Maxim, Sasha, Andrey."
    )
    longer = group[:-1] + ", Victor (network alerts on the switches)."
    answer = (
        '{"facts": [{"text": "Victor also takes part in Globex and sends network alerts.",'
        ' "replaces": 3}, {"text": "' + longer + '", "replaces": 3},'
        ' {"text": "' + "z" * 700 + '", "replaces": 3}]}'
    )
    assert len(longer) <= facts.FACT_CHARS * 2
    assert facts.parse(answer, {3: group}) == [
        # Confirming it as a replacement would lose the group's description.
        {
            "text": "Victor also takes part in Globex and sends network alerts.",
            "replaces": None,
            **NO_DAYS,
        },
        # The known fact with the addition replaces it.
        {"text": longer, "replaces": 3, **NO_DAYS},
    ]
    # A correction replaces the fact it corrects, even when it says less.
    assert facts.keeps("Ollama is on rig.", "Ollama is on tower, 10.0.0.100.")
    assert facts.keeps("Globex: opensips on switch3.", group) is False


def test_the_owner_adds_edits_and_deletes_facts_and_search_finds_them(make_client, database_url):
    client = make_client(FakeOllama())
    runner, indexer = client.app.state.runner, client.app.state.indexer
    db, llm = runner.db, runner.llm
    with connect(database_url) as conn:
        prod = project(conn, "acme")
        run = a_run(conn, prod)
    assert client.post("/api/facts", json={"text": "  ", "project_id": None}).status_code == 422
    assert client.post("/api/facts", json={"text": "x", "project_id": 999}).status_code == 422
    fid = client.post(
        "/api/facts", json={"text": "CID — номер, который видит абонент.", "project_id": prod}
    ).json()["id"]
    fixed = {"text": "CID - номер, который видит абонент.", "project_id": prod}
    assert client.put(f"/api/facts/{fid}", json=fixed).is_success
    listed = client.get("/api/facts").json()
    assert listed["proposing"] is False and listed["model"] == "qwen:27b"
    [fact] = listed["facts"]
    assert (fact["status"], fact["origin"], fact["project"]) == ("confirmed", "the owner", "acme")

    client.portal.call(indexer.run_pass)
    found = client.portal.call(memory.search, db, llm, run, "номер абонент")["found"]
    assert found[0]["from"] == f"fact #{fid} (confirmed by the owner)"
    assert found[0]["trust"] == "confirmed" and found[0]["kind"] == "fact"

    assert client.delete(f"/api/facts/{fid}").is_success
    client.portal.call(indexer.run_pass)
    assert client.portal.call(memory.search, db, llm, run, "номер абонент")["found"] == []


def test_fact_dates_list_only_confirmed_facts_ids_and_dates(make_client, database_url):
    client = make_client(FakeOllama())
    kept = client.post("/api/facts", json={"text": "Invoices go out monthly.", "project_id": None})
    gone = client.post("/api/facts", json={"text": "The office is in Paris.", "project_id": None})
    assert client.delete(f"/api/facts/{gone.json()['id']}").is_success
    [fact] = client.get("/api/facts/dates").json()["facts"]
    assert set(fact) == {"id", "at"}
    assert fact["id"] == kept.json()["id"]
    assert date.fromisoformat(fact["at"][:10])


def test_the_memory_page_reads_facts_a_page_at_a_time(make_client, database_url):
    client = make_client(FakeOllama())
    with connect(database_url) as conn:
        prod = project(conn, "acme")
    ids = [
        client.post(
            "/api/facts",
            json={
                "text": f"Fact number {i} about 100% of {'acme' if i % 2 else 'all'}.",
                "project_id": prod if i % 2 else None,
            },
        ).json()["id"]
        for i in range(25)
    ]
    first = client.get("/api/facts/page").json()
    assert [f["id"] for f in first["confirmed"]] == ids[::-1][:20]
    assert first["confirmed_total"] == 25 and first["waiting"] == []
    assert first["next"] == ids[5] and first["proposing"] is False
    rest = client.get("/api/facts/page", params={"before": first["next"]}).json()
    assert [f["id"] for f in rest["confirmed"]] == ids[4::-1] and rest["next"] is None

    # The filter runs in SQL: words (% and _ are plain text), a project, everywhere, one fact.
    assert len(client.get("/api/facts/page", params={"q": "number 1"}).json()["confirmed"]) == 11
    assert client.get("/api/facts/page", params={"q": "100%"}).json()["confirmed_total"] == 25
    assert client.get("/api/facts/page", params={"q": "100_"}).json()["confirmed_total"] == 0
    assert client.get("/api/facts/page", params={"scope": prod}).json()["confirmed_total"] == 12
    assert (
        client.get("/api/facts/page", params={"scope": "everywhere"}).json()["confirmed_total"]
        == 13
    )
    [one] = client.get("/api/facts/page", params={"fact": ids[3]}).json()["confirmed"]
    assert one["id"] == ids[3] and one["project"] == "acme"
    assert client.get("/api/facts/page", params={"scope": "nowhere"}).status_code == 422
    assert len(client.get("/api/facts/page", params={"limit": 3}).json()["confirmed"]) == 3
    # A reminder whose day has come waits for the owner above the pages, in full.
    due = client.post(
        "/api/facts",
        json={
            "text": "Pay the rent.",
            "project_id": None,
            "remind_on": (date.today() - timedelta(days=1)).isoformat(),
        },
    ).json()["id"]
    page = client.get("/api/facts/page").json()
    assert [f["id"] for f in page["waiting"]] == [due] and page["waiting"][0]["due"] is True
    assert page["confirmed_total"] == 25 and due not in [f["id"] for f in page["confirmed"]]


def test_the_memory_role_proposes_and_the_owner_decides(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    indexer = client.app.state.indexer
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Где Ollama?", "Старый ответ: на Mac.")
    client.portal.call(indexer.run_pass)
    assert client.put("/api/settings/memory-propose", json={"on": "yes"}).status_code == 422
    assert client.put("/api/settings/memory-propose", json={"on": True}).is_success
    calls = len(fake.chats)

    # Only answers from now on are read; the model proposes, nothing is confirmed.
    fake.replies.append(say('{"facts": [{"text": "Ollama стоит на tower, 10.0.0.100."}]}'))
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Где теперь Ollama?", "Ollama стоит на tower (10.0.0.100).")
    client.portal.call(indexer.run_pass)
    assert len(fake.chats) == calls + 1
    asked = fake.chats[-1]["messages"]
    assert "long-term memory" in asked[0]["content"]
    assert "Known facts:\n(none)" in asked[1]["content"]
    [first] = client.get("/api/facts?status=proposed").json()["facts"]
    assert first["text"] == "Ollama стоит на tower, 10.0.0.100."
    assert first["origin"].startswith("chat prophet message #")
    assert client.get("/api/facts/count").json() == {"proposed": 1}
    with connect(database_url) as conn:
        item = conn.execute(
            "SELECT trust FROM memory_items WHERE source = 'fact' AND source_id = %s",
            (first["id"],),
        ).fetchone()
        span = conn.execute(
            "SELECT s.kind, s.name, s.model, s.output FROM trace_spans s"
            " JOIN runs r ON r.id = s.run_id WHERE r.id = %s",
            (first["run_id"],),
        ).fetchone()
    assert item["trust"] == "proposed"
    assert (span["kind"], span["name"], span["model"]) == ("llm", "memory", "qwen:27b")
    assert span["output"]["facts"] == [{"text": first["text"], "replaces": None, **NO_DAYS}]
    assert client.post(f"/api/facts/{first['id']}/confirm").json() == {"status": "confirmed"}
    assert client.post(f"/api/facts/{first['id']}/confirm").status_code == 409

    # A newer fact replaces it once confirmed; a rejected one is not proposed again.
    fake.replies.append(
        say(
            '{"facts": [{"text": "Ollama стоит на rig.", "replaces": '
            + str(first["id"])
            + '}, {"text": "Владелец любит краткие ответы."}]}'
        )
    )
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Ollama переехала?", "Да, Ollama стоит на rig.")
    client.portal.call(indexer.run_pass)
    assert f"#{first['id']}: Ollama стоит на tower" in fake.chats[-1]["messages"][1]["content"]
    newer, likes = sorted(
        client.get("/api/facts?status=proposed").json()["facts"], key=lambda f: f["id"]
    )
    assert newer["replaces"] == first["id"] and newer["replaces_text"] == first["text"]
    assert client.post(f"/api/facts/{newer['id']}/confirm").is_success
    assert client.post(f"/api/facts/{likes['id']}/reject").is_success
    texts = [f["text"] for f in client.get("/api/facts").json()["facts"]]
    assert texts == ["Ollama стоит на rig."]  # replaced and rejected ones are gone
    client.portal.call(indexer.run_pass)
    with connect(database_url) as conn:
        kept = conn.execute("SELECT body FROM memory_items WHERE source = 'fact'").fetchall()
    assert [k["body"] for k in kept] == ["Ollama стоит на rig."]

    fake.replies.append(say('{"facts": [{"text": "Владелец любит краткие ответы."}]}'))
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Коротко?", "Да.")
    client.portal.call(indexer.run_pass)
    assert client.get("/api/facts/count").json() == {"proposed": 0}

    # Switched off: no more calls.
    assert client.put("/api/settings/memory-propose", json={"on": False}).is_success
    calls = len(fake.chats)
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Ещё?", "Нет.")
    client.portal.call(indexer.run_pass)
    assert len(fake.chats) == calls


def test_auto_memory_confirms_waiting_and_new_proposals(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    indexer = client.app.state.indexer
    client.portal.call(indexer.run_pass)
    assert client.put("/api/settings/memory-propose", json={"on": True}).is_success
    assert client.get("/api/facts").json()["auto"] is False

    # Off: proposals wait for the owner.
    fake.replies.append(
        say('{"facts": [{"text": "Ollama стоит на tower."}, {"text": "Отчёты по пятницам."}]}')
    )
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Где Ollama?", "На tower, отчёты по пятницам.")
    client.portal.call(indexer.run_pass)
    old, friday = sorted(
        client.get("/api/facts?status=proposed").json()["facts"], key=lambda f: f["id"]
    )

    # Switched on, every waiting proposal is confirmed at once.
    assert client.put("/api/settings/memory-auto", json={"on": "yes"}).status_code == 422
    assert client.put("/api/settings/memory-auto", json={"on": True}).json() == {
        "auto": True,
        "confirmed": 2,
    }
    listed = client.get("/api/facts").json()
    assert listed["auto"] is True
    assert {f["status"] for f in listed["facts"]} == {"confirmed"}
    assert client.get("/api/facts/count").json() == {"proposed": 0}

    # A new proposal is confirmed as it is made, and replaces what it replaces.
    fake.replies.append(
        say('{"facts": [{"text": "Ollama стоит на rig.", "replaces": ' + str(old["id"]) + "}]}")
    )
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Ollama переехала?", "Да, на rig.")
    client.portal.call(indexer.run_pass)
    facts_now = client.get("/api/facts").json()["facts"]
    assert sorted((f["text"], f["status"]) for f in facts_now) == [
        ("Ollama стоит на rig.", "confirmed"),
        (friday["text"], "confirmed"),
    ]
    with connect(database_url) as conn:
        newer = conn.execute(
            "SELECT decided_at FROM memory_facts WHERE text = 'Ollama стоит на rig.'"
        ).fetchone()
    assert newer["decided_at"] is not None

    # Switched off: proposals wait again.
    assert client.put("/api/settings/memory-auto", json={"on": False}).json() == {
        "auto": False,
        "confirmed": 0,
    }
    fake.replies.append(say('{"facts": [{"text": "Владелец любит краткие ответы."}]}'))
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Коротко?", "Да.")
    client.portal.call(indexer.run_pass)
    assert client.get("/api/facts/count").json() == {"proposed": 1}


def test_a_day_is_checked_in_code():
    today = date.today()
    soon = (today + timedelta(days=3)).isoformat()
    assert facts.a_date(soon, "remind_on") == today + timedelta(days=3)
    assert facts.a_date("", "remind_on") is None and facts.a_date(None, "x") is None
    for wrong in ("tomorrow", "2026-13-01", (today - timedelta(days=400)).isoformat(), 5):
        with pytest.raises(facts.FactError):
            facts.a_date(wrong, "remind_on")
        assert facts.a_date(wrong, "remind_on", strict=False) is None
    answer = (
        '{"facts": [{"text": "Send the report.", "remind_on": "' + soon + '",'
        ' "holds_until": "someday"}]}'
    )
    assert facts.parse(answer, {}) == [
        {
            "text": "Send the report.",
            "replaces": None,
            "remind_on": today + timedelta(days=3),
            "holds_until": None,
        }
    ]


def test_reminders_and_facts_that_stop_holding(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    runner, indexer = client.app.state.runner, client.app.state.indexer
    told = []

    async def notify(text, **_):
        told.append(text)

    reminders = client.app.state.reminders
    client.portal.call(reminders.shutdown)  # this test ticks it itself
    reminders.notify = notify
    today = date.today()
    with connect(database_url) as conn:
        run = a_run(conn, None)
    bad = {"text": "x", "project_id": None, "remind_on": "soon"}
    assert client.post("/api/facts", json=bad).status_code == 422
    later = client.post(
        "/api/facts",
        json={
            "text": "Renew the domain.",
            "project_id": None,
            "remind_on": (today + timedelta(days=5)).isoformat(),
        },
    ).json()["id"]
    now = client.post(
        "/api/facts",
        json={"text": "Pay the hosting bill.", "project_id": None, "remind_on": today.isoformat()},
    ).json()["id"]
    gone = client.post(
        "/api/facts",
        json={
            "text": "The supplier discount is 10 percent.",
            "project_id": None,
            "holds_until": (today - timedelta(days=1)).isoformat(),
        },
    ).json()["id"]
    holds = client.post(
        "/api/facts",
        json={
            "text": "The supplier ships on Mondays.",
            "project_id": None,
            "holds_until": (today + timedelta(days=30)).isoformat(),
        },
    ).json()["id"]

    # Due today: told once, in Telegram and on the Memory page, until the owner says done.
    client.portal.call(indexer.run_pass)
    client.portal.call(reminders.tick)
    client.portal.call(reminders.tick)
    assert told == [f"Reminder from memory (fact #{now}): Pay the hosting bill."]
    assert client.get("/api/facts/count").json() == {"proposed": 1}
    listed = {f["id"]: f for f in client.get("/api/facts").json()["facts"]}
    assert listed[now]["due"] is True and listed[later]["due"] is False
    assert listed[gone]["past"] is True and listed[holds]["past"] is False
    assert client.post(f"/api/facts/{now}/done").json() == {"status": "done"}
    assert client.post(f"/api/facts/{now}/done").status_code == 409
    assert client.get("/api/facts/count").json() == {"proposed": 0}

    # A new day for the reminder is told again.
    again = {"text": "Renew the domain.", "project_id": None, "remind_on": today.isoformat()}
    assert client.put(f"/api/facts/{later}", json=again).is_success
    client.portal.call(indexer.run_pass)
    client.portal.call(reminders.tick)
    assert told[-1] == f"Reminder from memory (fact #{later}): Renew the domain."

    # A fact past its day is no longer found; one that still holds carries its day.
    found = client.portal.call(memory.search, runner.db, runner.llm, run, "supplier")["found"]
    assert [f["from"] for f in found] == [f"fact #{holds} (confirmed by the owner)"]
    assert "(holds until " + (today + timedelta(days=30)).isoformat() + ")" in found[0]["text"]
    with connect(database_url) as conn:
        kept = conn.execute(
            "SELECT source_id FROM memory_items WHERE source = 'fact' ORDER BY source_id"
        ).fetchall()
    assert gone not in [k["source_id"] for k in kept]


def test_the_memory_role_reads_the_day_of_the_text(make_client, database_url):
    fake = FakeOllama()
    client = make_client(fake)
    indexer = client.app.state.indexer
    assert client.put("/api/settings/memory-propose", json={"on": True}).is_success
    soon = (date.today() + timedelta(days=2)).isoformat()
    fake.replies.append(
        say('{"facts": [{"text": "Отправить отчёт Анне.", "remind_on": "' + soon + '"}]}')
    )
    with connect(database_url) as conn:
        chat_pair(conn, 1, "Напомни отправить отчёт Анне послезавтра", "Хорошо.")
    client.portal.call(indexer.run_pass)
    assert date.today().isoformat() + ")" in fake.chats[-1]["messages"][1]["content"]
    [fact] = client.get("/api/facts?status=proposed").json()["facts"]
    assert fact["remind_on"] == soon
    # A proposal is not a reminder until the owner confirms it.
    assert client.get("/api/facts/count").json() == {"proposed": 1}
