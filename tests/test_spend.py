"""What paid models cost, and a monthly limit on them (Prophet_v2#269)."""

import psycopg
from fake_ollama import FakeOllama, say
from test_agent import wait_status
from test_llm_anthropic import CLAUDE

from prophet import spend

# The fake Anthropic API reports 4 input tokens, 5 read from the cache, 1 written
# to it and 5 written out: at $4 / $20 per million that is $0.000123.
ONE_CALL = 0.000123


def test_prices_are_known_for_claude_and_set_by_the_owner_elsewhere():
    assert spend.price({}, "anthropic", "claude-opus-5-5") == (4.0, 20.0)
    assert spend.price({}, "anthropic", "claude-opus-5") == (5.0, 25.0)
    assert spend.price({}, "anthropic", "claude-sonnet-4-6") == (3.0, 15.0)
    assert spend.price({}, "ollama", "qwen:27b") is None  # local: free
    own = {"m": {"in": 1, "out": 2}, "free": {"in": 0, "out": 0}}
    assert spend.price(own, "openai", "m") == (1.0, 2.0)
    assert spend.price(own, "anthropic", "free") is None  # the owner made it free
    assert spend.cost((4.0, 20.0), 4, 5, 5, 1) == ONE_CALL
    assert spend.cost(None, 100, 100) is None


def _claude(make_client, replies, model="claude-opus-5-5"):
    fake = FakeOllama(models=("claude-opus-5-5", "qwen:27b"), replies=replies)
    client = make_client(fake, model=None, nodes=())
    assert client.post("/api/llm-nodes", json=CLAUDE).is_success
    assert client.put("/api/settings/model", json={"model": model}).is_success
    return fake, client


def _ask(client, text="hi"):
    return wait_status(client, client.post("/api/messages", json={"text": text}).json()["run_id"])


def test_spend_is_counted_from_the_usage_of_each_call(make_client, database_url):
    _, client = _claude(make_client, [say("Paid answer.")])
    assert _ask(client)["status"] == "done"
    with psycopg.connect(database_url) as conn:
        (cost,) = conn.execute("SELECT cost FROM trace_spans WHERE kind = 'llm'").fetchone()
    assert float(cost) == ONE_CALL
    paid = client.get("/api/spend").json()
    assert paid["today"] == paid["month"] == ONE_CALL and paid["limit"] is None
    assert [(m["model"], m["cost"]) for m in paid["by_model"]] == [("claude-opus-5-5", ONE_CALL)]
    assert [w["what"] for w in paid["by_what"]] == ["Chats"]
    # The Models page shows the known price; the owner can set another.
    [server] = client.get("/api/llm-nodes").json()
    assert server["prices"]["claude-opus-5-5"] == {"in": 4.0, "out": 20.0, "own": False}
    node_id = server["id"]
    price = {"model": "claude-opus-5-5", "price_in": 1, "price_out": 2}
    assert client.put(f"/api/llm-nodes/{node_id}/price", json=price).is_success
    [server] = client.get("/api/llm-nodes").json()
    assert server["prices"]["claude-opus-5-5"] == {"in": 1.0, "out": 2.0, "own": True}
    reset = {"model": "claude-opus-5-5", "reset": True}
    assert client.put(f"/api/llm-nodes/{node_id}/price", json=reset).is_success
    assert client.get("/api/llm-nodes").json()[0]["prices"]["claude-opus-5-5"]["own"] is False
    assert client.get("/api/live").json()["spend"]["month"] == ONE_CALL


def test_at_the_limit_a_chain_skips_the_paid_model_and_says_why(make_client):
    fake, client = _claude(
        make_client, [say("Paid."), say("From the free one.")], model="claude-opus-5-5, qwen:27b"
    )
    # The fake server lists qwen:27b too: with no price it is free there.
    assert _ask(client)["status"] == "done"
    assert client.put("/api/settings/spend-limit", json={"monthly": 0.0001}).is_success
    run = _ask(client)
    assert run["status"] == "done"
    assert fake.chats[-1]["model"] == "qwen:27b"
    skipped = run["spans"][-1]["input"]["fallback"][0]
    assert skipped["model"] == "claude-opus-5-5" and "monthly limit reached" in skipped["why"]
    # With no free model in the choice the call fails, saying why.
    assert client.put("/api/settings/model", json={"model": "claude-opus-5-5"}).is_success
    run = _ask(client)
    assert run["status"] == "failed" and "monthly limit reached" in run["error"]
    # No limit: paid models answer again.
    assert client.put("/api/settings/spend-limit", json={"monthly": None}).is_success
    fake.replies.append(say("Paid again."))
    assert _ask(client)["status"] == "done"


def test_past_80_percent_the_owner_is_told_once(make_client):
    _, client = _claude(make_client, [say("One."), say("Two."), say("Three.")])
    told = []

    async def notify(text):
        told.append(text)

    client.app.state.spend.notify = notify
    assert client.put("/api/settings/spend-limit", json={"monthly": 0.0003}).is_success
    assert _ask(client)["status"] == "done"  # 41%
    assert told == [] and not _spend_need(client)
    assert _ask(client)["status"] == "done"  # 82%
    assert told == [
        "Paid models have spent $0.0002 of the $0.0003 monthly limit (82%)."
        " At the limit Prophet skips paid models until the month ends (Settings → Limits)."
    ]
    assert _spend_need(client)
    assert _ask(client)["status"] == "done"  # 123%: not told again
    assert len(told) == 1
    assert client.post("/api/spend/seen").is_success
    assert not _spend_need(client)


def _spend_need(client):
    return [n for n in client.get("/api/needs-you").json()["items"] if n["kind"] == "spend"]
