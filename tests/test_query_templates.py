"""Query templates: checked SQL with typed values, saved with a source; the model
names a template and its values, the code writes the SQL."""

import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)
from test_sources import SOURCE, FakeClickHouse, use_fake_clickhouse

from prophet import query_templates as qt
from prophet.tools import ToolError

SQL = (
    "SELECT day, count() AS n FROM t\n"
    "WHERE has({groups}, g) AND d >= {d_from} AND d < {d_to} AND h IN {hours} AND x > {least}\n"
    "GROUP BY day"
)
PARAMS = [
    {"name": "groups", "type": "text_list", "description": "which groups"},
    {"name": "d_from", "type": "date"},
    {"name": "d_to", "type": "date"},
    {"name": "hours", "type": "integer_list", "default": []},
    {"name": "least", "type": "number", "default": 0.5},
]
TEMPLATE = {"name": "by_day", "description": "Rows per day.", "sql": SQL, "params": PARAMS}


def test_the_sql_and_its_parameters_must_fit_each_other():
    assert [p["name"] for p in qt.check(SQL, PARAMS)] == [
        "groups",
        "d_from",
        "d_to",
        "hours",
        "least",
    ]
    with pytest.raises(qt.TemplateError, match="not listed"):
        qt.check(SQL, PARAMS[:-1])
    with pytest.raises(qt.TemplateError, match="never uses"):
        qt.check(SQL, [*PARAMS, {"name": "extra", "type": "integer"}])
    with pytest.raises(qt.TemplateError, match="one SELECT"):
        qt.check("DROP TABLE t", [])
    with pytest.raises(qt.TemplateError, match="type must be"):
        qt.check("SELECT {a}", [{"name": "a", "type": "json"}])
    with pytest.raises(qt.TemplateError, match="default"):
        qt.check("SELECT {a}", [{"name": "a", "type": "date", "default": "yesterday"}])
    with pytest.raises(qt.TemplateError, match="twice"):
        qt.check("SELECT {a}", [{"name": "a", "type": "date"}, {"name": "a", "type": "date"}])
    # A comment first is fine; a ClickHouse {name:Type} parameter is not a placeholder.
    assert qt.check("-- note\nSELECT {a:UInt8}", []) == []


def test_values_are_checked_and_written_as_literals_for_each_kind():
    t = {"sql": SQL, "params": qt.check(SQL, PARAMS)}
    values = {"groups": ["a1", "b 2"], "d_from": "2026-11-02", "d_to": "2026-11-09"}
    assert qt.render("clickhouse", t, values) == (
        "SELECT day, count() AS n FROM t\n"
        "WHERE has(['a1', 'b 2'], g) AND d >= '2026-11-02' AND d < '2026-11-09'"
        " AND h IN CAST([], 'Array(Int64)') AND x > 0.5\nGROUP BY day"
    )
    sql = qt.render("postgres", t, {**values, "hours": [9, 10], "least": 2})
    assert "ARRAY['a1', 'b 2']::text[]" in sql and "ARRAY[9, 10]::bigint[]" in sql
    assert "x > 2" in sql
    assert "h IN (NULL)" in qt.render("mssql", t, values)
    assert "CAST([] AS BIGINT[])" in qt.render("files", t, values)

    for bad, why in (
        ({**values, "groups": ["x'); DROP TABLE t; --"]}, "without quotes"),
        ({**values, "groups": ["a\\"]}, "without quotes"),
        ({**values, "groups": "a1"}, "must be a list"),
        ({**values, "d_from": "2026-13-01"}, "not a date"),
        ({**values, "d_from": "02.11.2026"}, "YYYY-MM-DD"),
        ({**values, "hours": [True]}, "whole number"),
        ({**values, "least": "1"}, "must be a number"),
        ({**values, "other": 1}, "unknown values"),
        ({"groups": []}, "missing value: d_from"),
    ):
        with pytest.raises(ToolError, match=why):
            qt.render("clickhouse", t, bad)


def test_choices_limit_a_value():
    t = {
        "sql": "SELECT {kind}",
        "params": qt.check(
            "SELECT {kind}",
            [{"name": "kind", "type": "text", "choices": ["peak", "off"], "default": "peak"}],
        ),
    }
    assert qt.render("clickhouse", t, {}) == "SELECT 'peak'"
    with pytest.raises(ToolError, match="one of"):
        qt.render("clickhouse", t, {"kind": "night"})


def test_the_owner_keeps_templates_with_a_source(make_client):
    client = make_client(FakeOllama())
    source_id = client.post("/api/sources", json=SOURCE).json()["id"]
    made = client.post(f"/api/sources/{source_id}/templates", json=TEMPLATE)
    template_id = made.json()["id"]
    assert client.post(f"/api/sources/{source_id}/templates", json=TEMPLATE).status_code == 422
    bad = {**TEMPLATE, "name": "other", "params": PARAMS[:2]}
    refused = client.post(f"/api/sources/{source_id}/templates", json=bad)
    assert refused.status_code == 422 and "not listed" in refused.json()["detail"]
    assert client.post("/api/sources/999/templates", json=TEMPLATE).status_code == 404

    [s] = client.get("/api/sources").json()
    [t] = s["templates"]
    assert s["template_tool"] == "template_cdr"
    assert t["name"] == "by_day" and t["checked_at"] is None and t["params"][3]["default"] == []

    # Checked, then a new description keeps the mark; new SQL takes it off.
    assert client.put(
        f"/api/query-templates/{template_id}/checked", json={"checked": True}
    ).is_success
    client.put(f"/api/query-templates/{template_id}", json={**TEMPLATE, "description": "Per day."})
    [t] = client.get("/api/sources").json()[0]["templates"]
    assert t["checked_at"] is not None and t["description"] == "Per day."
    client.put(
        f"/api/query-templates/{template_id}", json={**TEMPLATE, "sql": SQL + " ORDER BY day"}
    )
    [t] = client.get("/api/sources").json()[0]["templates"]
    assert t["checked_at"] is None

    tried = client.post(f"/api/query-templates/{template_id}/try", json={"values": {}}).json()
    assert tried == {"ok": False, "error": "missing value: groups (text_list)"}
    assert client.delete(f"/api/query-templates/{template_id}").json() == {"ok": True}
    assert client.delete(f"/api/query-templates/{template_id}").status_code == 404


def test_the_model_runs_a_template_and_the_query_is_kept(live, tmp_path, monkeypatch, database_url):  # noqa: F811
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    ch = FakeClickHouse()
    use_fake_clickhouse(monkeypatch, ch)
    values = {"groups": ["a1"], "d_from": "2026-11-02", "d_to": "2026-11-09"}
    fake = FakeOllama(
        replies=[
            call("template_cdr", template="nope", values=values),
            call("template_cdr", template="by_day", values={**values, "groups": ["a'1"]}),
            call("template_cdr", template="by_day", values=values),
            say("2 rows (query #1)."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    source_id = core.http.post("/api/sources", json={**SOURCE, "node_id": node["id"]}).json()["id"]
    core.http.post(f"/api/sources/{source_id}/templates", json=TEMPLATE)

    run_id = core.http.post("/api/messages", json={"text": "Rows per day?"}).json()["run_id"]
    run = wait_until(
        lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
    )
    offered = {t["function"]["name"]: t["function"] for t in fake.chats[0]["tools"]}
    assert "query_cdr" in offered
    about = offered["template_cdr"]["description"]
    assert "- by_day (not checked yet): Rows per day." in about
    assert "hours: integer_list = []" in about
    errors = [s["error"] for s in run["spans"] if s["kind"] == "tool"]
    assert "no template 'nope'" in errors[0] and "without quotes" in errors[1] and errors[2] is None

    rendered = ch.seen[-1][1]
    assert "has(['a1'], g) AND d >= '2026-11-02'" in rendered and "{" not in rendered
    [q] = core.http.get("/api/queries", params={"run_id": run_id}).json()
    full = core.http.get(f"/api/queries/{q['id']}").json()
    assert full["sql"] == rendered and full["source"] == "cdr"
    assert full["arguments"]["template"] == "by_day"
    assert core.http.post(f"/api/queries/{q['id']}/recheck").json()["matched"] is True

    # The owner tries it from the Sources page; code runs it without a model.
    tried = core.http.post("/api/query-templates/1/try", json={"values": values}).json()
    assert tried["ok"] is True and tried["rows"] == [[2]] and tried["sql"] == rendered
    with psycopg.connect(database_url) as conn:
        assert conn.execute("SELECT count(*) FROM query_templates").fetchone()[0] == 1
