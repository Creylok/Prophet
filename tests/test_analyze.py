"""analyze: statistics over saved query results, computed by code."""

import math

import pytest
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet.analyze import Rows, run_method, t_quantile, t_two_sided, z_two_sided
from prophet.evidence import record
from prophet.tools import ToolError
from prophet_node.clickhouse import digest


@pytest.mark.parametrize(
    ("t", "df", "p"),
    [
        (2.0, 5, 0.10193947883),
        (2.228138852, 10, 0.05),
        (3.5, 30, 0.00147680744),
        (0.3, 1, 1 - 2 / math.pi * math.atan(0.3)),  # Cauchy, exact
    ],
)
def test_student_t_tail(t, df, p):
    assert t_two_sided(t, df) == pytest.approx(p, rel=1e-8)


def test_t_quantiles_and_normal():
    assert t_quantile(0.975, 1) == pytest.approx(12.7062047, rel=1e-7)
    assert t_quantile(0.975, 30) == pytest.approx(2.0422725, rel=1e-7)
    assert z_two_sided(1.959963985) == pytest.approx(0.05, rel=1e-8)


def rows(columns, data):
    return Rows(7, [{"name": c} for c in columns], data)


def test_correlation_and_regression():
    r = rows(["x", "y"], [[1, 2], [2, 4], [3, 5], [4, 4], [5, 5], [None, 9]])
    out = run_method(r, {"method": "correlation", "x": "x", "y": "y"})
    assert out["n"] == 5  # the NULL row is left out
    assert out["pearson_r"] == pytest.approx(0.7745967, rel=1e-6)
    assert out["p"] == pytest.approx(t_two_sided(2.1213203, 3), rel=1e-6)
    assert out["r_ci95"][0] < 0 < out["pearson_r"] < out["r_ci95"][1] < 1
    line = rows(["x", "y"], [[str(x), 1 + 2 * x + (0.1 if x % 2 else -0.1)] for x in range(10)])
    fit = run_method(line, {"method": "regression", "x": "x", "y": "y"})
    assert fit["slope"] == pytest.approx(2, abs=0.05) and fit["r2"] > 0.99
    assert fit["slope_ci95"][0] < 2 < fit["slope_ci95"][1] and fit["p"] < 1e-10


def test_comparisons():
    days = [["test", v] for v in (10.1, 11.2, 9.8, 10.5, 10.9)]
    days += [["control", v] for v in (8.9, 9.4, 9.1, 8.7, 9.6, 9.0)]
    r = rows(["arm", "share"], days)
    out = run_method(
        r, {"method": "compare_means", "x": "share", "group": "arm", "a": "test", "b": "control"}
    )
    assert out["n_a"] == 5 and out["n_b"] == 6
    assert out["diff"] == pytest.approx(10.5 - 9.1166667, rel=1e-6)
    assert out["p"] < 0.01 and out["diff_ci95"][0] > 0
    with pytest.raises(ToolError, match="values: \\['control', 'test'\\]"):
        run_method(r, {"method": "compare_means", "x": "share", "group": "arm", "a": "x", "b": "y"})

    paired = rows(["test", "control"], [[5, 4], [6, 5.5], [7, 6], [5.5, 5], [6.5, 6]])
    out = run_method(paired, {"method": "compare_paired", "x": "test", "y": "control"})
    assert out["diff"] == pytest.approx(0.7) and out["df"] == 4 and out["p"] < 0.05

    counts = rows(["arm", "ok", "all"], [[1, 20, 50], [1, 25, 50], [0, 30, 100]])
    out = run_method(
        counts,
        {
            "method": "compare_proportions",
            "x": "ok",
            "total": "all",
            "group": "arm",
            "a": 1,
            "b": 0,
        },
    )
    assert (out["successes_a"], out["total_a"], out["share_a"]) == (45, 100, 0.45)
    assert out["z"] == pytest.approx(2.1908902, rel=1e-6)
    assert out["p"] == pytest.approx(0.0284597, rel=1e-5)


def test_summary_and_bad_input():
    out = run_method(rows(["x"], [[1], [2], [3], [4]]), {"method": "summary", "x": "x"})
    assert out == {
        "n": 4,
        "mean": 2.5,
        "min": 1,
        "max": 4,
        "sd": pytest.approx(1.2909944),
        "q1": 1.75,
        "median": 2.5,
        "q3": 3.25,
    }
    with pytest.raises(ToolError, match="row 1: 'abc' is not a number"):
        run_method(rows(["x"], [[1], ["abc"]]), {"method": "summary", "x": "x"})
    with pytest.raises(ToolError, match="no column 'z'"):
        run_method(rows(["x"], [[1]]), {"method": "summary", "x": "z"})
    with pytest.raises(ToolError, match="missing: y"):
        run_method(rows(["x"], [[1]]), {"method": "correlation", "x": "x"})


def saved(client, columns, data, row_count=None):
    cols = [{"name": c, "type": "String"} for c in columns]
    result = {
        "kind": "sql_result",
        "sql": "SELECT",
        "columns": cols,
        "rows": data,
        "row_count": len(data) if row_count is None else row_count,
        "sha256": digest(cols, data),
    }
    db = client.app.state.runner.db
    return client.portal.call(record, db, None, None, "mac", "query_cdr", {}, result)["query_id"]


def test_the_agent_tests_significance_on_a_saved_query(make_client):
    fake = FakeOllama()
    client = make_client(fake)
    data = [
        ["2026-10-0" + str(d), str(t), str(c)] for d, t, c in ((1, 5, 4), (2, 6, 5.5), (3, 7, 6))
    ]
    data += [["2026-10-04", "5.5", "5"], ["2026-10-05", "6.5", "6"]]
    qid = saved(client, ["day", "test", "control"], data)
    big = saved(client, ["day", "x"], [["d", "1"]], row_count=900)
    fake.replies.extend(
        [
            call("analyze", query_id=qid, method="compare_paired", x="test", y="control", tests=2),
            call("analyze", query_id=qid, method="compare_paired", x="test", y="control", tests=20),
            call("analyze", query_id=big, method="summary", x="x"),
            say("Significant at 0.025."),
        ]
    )
    run = wait_status(client, client.post("/api/messages", json={"text": "?"}).json()["run_id"])
    two, twenty, cut = [s for s in run["spans"] if s["kind"] == "tool"]
    assert two["output"]["query_id"] == qid and two["output"]["alpha"] == 0.025
    assert two["output"]["significant"] is True
    assert twenty["output"]["p"] == two["output"]["p"]
    assert twenty["output"]["significant"] is False
    assert "aggregate in SQL first" in cut["error"]
    assert run["status"] == "done"
