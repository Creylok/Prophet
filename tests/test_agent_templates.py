"""Agent templates (Prophet_v2#279): descriptions for the Agent builder and their tools."""

import re

from fake_ollama import FakeOllama

from prophet import agent_templates, mcp_catalog


def test_templates_are_universal_and_name_catalog_tools(make_client):
    client = make_client(FakeOllama())
    got = client.get("/api/agent-templates").json()
    assert [t["id"] for t in got] == [t.id for t in agent_templates.TEMPLATES]
    assert len(got) >= 5
    for t in got:
        assert t["title"] and t["about"] and len(t["request"]) >= 40
        for need in t["needs"]:
            assert need["catalog"] in mcp_catalog.CATALOG and need["state"] == "missing"
        assert t["ready"] is (not t["needs"])
    # Nothing about one company or one field (CLAUDE.md, universality).
    words = re.compile(r"cdr|carrier|telephon|av\d|cid\b|refusal", re.I)
    assert not any(words.search(t["request"] + t["about"]) for t in got)


def test_a_tool_a_node_has_but_has_not_allowed_is_named_off(make_client, database_url):
    import psycopg

    client = make_client(FakeOllama())
    with psycopg.connect(database_url, autocommit=True) as conn:
        node = conn.execute(
            "INSERT INTO nodes (name, token_hash) VALUES ('mac', 'x') RETURNING id"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO node_tools (node_id, name, parameters, enabled)"
            " VALUES (%s, 'web_web_read', '{}', false), (%s, 'web_web_search', '{}', true)",
            (node, node),
        )
    news = next(t for t in client.get("/api/agent-templates").json() if t["id"] == "news")
    assert {n["tool"]: n["state"] for n in news["needs"]} == {
        "web_search": "on",
        "web_read": "off",
    }
    assert news["ready"] is False
