"""Where a chat answer comes from: sources from the trace, quotes checked (Prophet_v2#284)."""

from fake_ollama import FakeOllama, call, say
from test_agent import wait_status
from test_memory import chat_pair, connect, with_embeddings

from prophet import answer_sources

TOTO = (
    "Hi! Quick update: the shipment leaves Batumi on the 18th, so it should be with you "
    "by the 20th. I will send the tracking number once the courier picks it up."
)


def memory_span(*found):
    return {"name": "search_memory", "node": None, "output": {"found": list(found)}}


def piece(source, text, date="2026-11-12T14:05+04:00"):
    return {"from": source, "kind": "episode", "date": date, "text": text, "section": None}


def test_a_piece_the_answer_draws_on_is_a_source_and_others_are_counted():
    answer = "Toto wrote that the shipment leaves Batumi on the 18th, tracking number later."
    found = answer_sources.collect(
        answer,
        [
            memory_span(
                piece("telegram message #7", TOTO),
                piece("fact #128 (confirmed by the owner)", "Kazbegi Avenue 15 is the office"),
            )
        ],
        [],
        ["what did Toto write?"],
    )
    assert found["looked"] and found["more"] == 1 and found["missing"] == []
    [item] = found["items"]
    assert item["kind"] == "message" and item["label"] == "Telegram"
    assert item["detail"] == "2026-11-12 14:05"
    a, b = item["mark"]
    assert "shipment leaves Batumi" in item["peek"][a:b]


def test_a_quote_not_in_any_tool_result_is_named():
    answer = (
        'He said "the shipment leaves Batumi on the 18th" and also '
        '"we will pay half up front" about the shipment.'
    )
    found = answer_sources.collect(
        answer, [memory_span(piece("telegram message #7", TOTO))], [], []
    )
    assert found["missing"] == ["we will pay half up front"]
    item = found["items"][0]
    a, b = item["mark"]
    assert item["peek"][a:b].casefold() == "the shipment leaves batumi on the 18th"


def test_the_owners_own_words_may_be_quoted():
    answer = (
        'You asked "find the delivery date for Toto" and the shipment leaves Batumi on the 18th.'
    )
    spans = [memory_span(piece("telegram message #7", TOTO))]
    found = answer_sources.collect(answer, spans, [], ["find the delivery date for Toto"])
    assert found["missing"] == []


def test_an_answer_that_looked_nothing_up_has_no_sources_and_no_quote_check():
    answer = 'As they say, "to be or not to be, that is the question".'
    spans = [{"name": "current_time", "node": None, "output": {"local": "2026-11-14T15:00"}}]
    found = answer_sources.collect(answer, spans, [], [])
    assert found == {"items": [], "more": 0, "missing": [], "looked": False}
    assert answer_sources.telegram_line(found) == ""


def test_facts_files_queries_and_web_pages():
    answer = (
        "Kazbegi Avenue office opens at nine; orders grew 9 percent in November "
        "per example.com notes."
    )
    spans = [
        memory_span(
            piece("fact #128 (confirmed by the owner)", "The Kazbegi Avenue office opens at nine")
        ),
        {
            "name": "read_file",
            "node": "mac",
            "output": {
                "path": "/Users/o/notes/office.md",
                "lines": "1-3 of 3",
                "text": "1| # Office\n2| Hours\n3| The Kazbegi Avenue office opens at nine",
            },
        },
        {
            "name": "web_search",
            "node": "gpu",
            "output": {
                "results": [
                    {
                        "title": "Orders grew in November",
                        "url": "https://www.example.com/n",
                        "snippet": "Orders grew 9 percent in November",
                    }
                ]
            },
        },
        {"name": "query_sales", "node": "mac", "output": {"query_id": 31, "rows": [[214]]}},
    ]
    queries = [
        {
            "id": 31,
            "source": "sales",
            "tool": "sql",
            "sql": "SELECT count(*) FROM orders",
            "row_count": 1,
        }
    ]
    found = answer_sources.collect(answer, spans, queries, [])
    kinds = {i["kind"]: i for i in found["items"]}
    assert kinds["fact"]["ref"] == {"fact": 128} and kinds["fact"]["label"] == "fact #128"
    assert kinds["file"]["label"] == "office.md" and kinds["file"]["detail"] == "line 3 · mac"
    assert kinds["web"]["ref"] == {"url": "https://www.example.com/n"}
    assert kinds["web"]["detail"] == "example.com"
    assert kinds["query"]["label"] == "query #31" and kinds["query"]["detail"] == "sales"
    line = answer_sources.telegram_line(found)
    assert line.startswith("_Sources: fact #128") and "query #31 (sales)" in line


def test_the_chat_shows_where_an_answer_comes_from(make_client, database_url):
    fake = with_embeddings()
    client = make_client(fake)
    client.put("/api/settings/embed", json={"model": "bge-m3"})
    with connect(database_url) as conn:
        chat_pair(
            conn, 1, "Где стоит Ollama?", "Ollama стоит на машине tower по адресу 10.0.0.100."
        )
    client.portal.call(client.app.state.indexer.run_pass)
    fake.replies.extend(
        [
            call("search_memory", text="Ollama"),
            say('Ollama стоит на машине tower. Ты писал "Ollama стоит на машине Mac".'),
        ]
    )
    run_id = client.post("/api/messages", json={"text": "где Ollama?"}).json()["run_id"]
    assert wait_status(client, run_id)["status"] == "done"
    answer = client.get("/api/messages").json()[-1]
    assert answer["sources"] == {"n": 1, "missing": 1, "looked": True}
    found = client.get(f"/api/messages/{answer['id']}/sources").json()
    assert found["items"][0]["kind"] == "message"
    assert found["missing"] == ["Ollama стоит на машине Mac"]
    assert client.get("/api/messages/999999/sources").status_code == 404


def test_a_plain_answer_says_it_looked_nothing_up(make_client):
    client = make_client(FakeOllama(replies=[say("Two to three days.")]))
    run_id = client.post("/api/messages", json={"text": "how long is delivery?"}).json()["run_id"]
    assert wait_status(client, run_id)["status"] == "done"
    question, answer = client.get("/api/messages").json()
    assert question["sources"] is None
    assert answer["sources"] == {"n": 0, "missing": 0, "looked": False}
