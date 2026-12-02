"""compute: exact arithmetic over saved query results, with no eval()."""

from decimal import Decimal

import pytest
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet.compute import evaluate, number
from prophet.evidence import record
from prophet.tools import ToolError
from prophet_node.clickhouse import digest

D = Decimal


@pytest.mark.parametrize(
    ("formula", "values", "expected"),
    [
        ("round(a / b * 100, 2)", {"a": D(1256647), "b": D(7447107)}, D("16.87")),
        ("(b - a) / a", {"a": D(4), "b": D(5)}, D("0.25")),
        ("-a + abs(-3) + max(1, 2, 3) - min(4, 5)", {"a": D(1)}, D(1)),
        ("0.1 + 0.2", {}, D("0.3")),
    ],
)
def test_evaluates_exactly(formula, values, expected):
    assert evaluate(formula, values) == expected


@pytest.mark.parametrize(
    "formula",
    [
        "__import__('os').system('id')",
        "a.real",
        "a ** 1000000",
        "[1, 2]",
        "lambda: 1",
        "'1' + '2'",
        "open('x')",
        "round(a, k=2)",
        "a if a else b",
        "x",
        "1 / 0",
        "",
        "1 +",
        "1" + " + 1" * 300,
    ],
)
def test_refuses_anything_but_arithmetic(formula):
    with pytest.raises(ToolError):
        evaluate(formula, {"a": D(1), "b": D(2)})


def test_errors_say_how_to_write_the_formula():
    with pytest.raises(ToolError, match="through inputs"):
        evaluate("'calls' / 2", {})
    with pytest.raises(ToolError, match="comparisons"):
        evaluate("1 > 2", {})


def test_division_keeps_28_digits():
    assert str(evaluate("a / b * 100", {"a": D(1256647), "b": D(7447107)})).startswith(
        "16.87429762993871311"
    )


def test_numbers_from_results():
    assert number("1256647") == D(1256647) and number(12.5) == D("12.5")
    for bad in (True, None, "abc", "nan", "inf", [1]):
        with pytest.raises(ToolError):
            number(bad)


COLUMNS = [{"name": "day", "type": "Date"}, {"name": "calls", "type": "UInt64"}]
ROWS = [["2026-10-22", "1500"], ["2026-10-23", "1200"]]


def test_the_agent_computes_from_a_saved_query(make_client):
    fake = FakeOllama()
    client = make_client(fake)
    db = client.app.state.runner.db
    sql_result = {
        "kind": "sql_result",
        "sql": "SELECT day, calls",
        "columns": COLUMNS,
        "rows": ROWS,
        "row_count": 2,
        "sha256": digest(COLUMNS, ROWS),
    }
    qid = client.portal.call(record, db, None, None, "mac", "clickhouse_query", {}, sql_result)[
        "query_id"
    ]
    fake.replies.extend(
        [
            call(
                "compute",
                formula="round((b - a) / a * 100, 1)",
                inputs={
                    "a": {"query_id": qid, "row": 0, "column": "calls"},
                    "b": {"query_id": qid, "row": 1, "column": "calls"},
                },
            ),
            call("compute", formula="a / 0", inputs={"a": 1}),
            call(
                "compute", formula="a", inputs={"a": {"query_id": qid, "row": 9, "column": "calls"}}
            ),
            say("Minus 20 %."),
        ]
    )
    run = wait_status(client, client.post("/api/messages", json={"text": "?"}).json()["run_id"])
    spans = [s for s in run["spans"] if s["kind"] == "tool"]
    assert spans[0]["output"]["value"] == "-20"
    assert spans[0]["output"]["inputs"]["a"] == {
        "value": "1500",
        "query_id": qid,
        "row": 0,
        "column": "calls",
    }
    assert "division by zero" in spans[1]["error"]
    assert "has no row 9" in spans[2]["error"]
    assert run["status"] == "done"
