"""A goal's hypothesis checked by code over a query template: weeks of search,
the last week as judge, daily tests, LOND levels; no model runs."""

import json
import re
from datetime import date, timedelta

import httpx
import psycopg
import pytest
from fake_ollama import FakeOllama, say
from test_goals import plan
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)
from test_sources import SOURCE, use_fake_clickhouse

from prophet import goals_check as gc

SQL = (
    "SELECT day, grp, sum(ok) AS ok, sum(n) AS n FROM t\n"
    "WHERE region IN {regions} AND d >= {d_from} AND d < {d_to} GROUP BY day, grp"
)
TEMPLATE = {
    "name": "by_group",
    "description": "Successes per day and group.",
    "sql": SQL,
    "params": [
        {"name": "regions", "type": "text_list"},
        {"name": "d_from", "type": "date"},
        {"name": "d_to", "type": "date"},
    ],
}
CHECK = {
    "source": "cdr",
    "template": "by_group",
    "values": {"regions": ["north"]},
    "a": {"grp": "x"},
    "b": {"grp": "y"},
    "count": "ok",
    "total": "n",
    "min_diff": 0.03,
}
TEMPLATES = {("cdr", "by_group"): {**TEMPLATE, "source": "cdr", "kind": "clickhouse"}}


def per_day(shares: list[tuple[float, float]], n=1000) -> dict:
    return {
        f"d{i}": {"a": [a * n, n, 0.0], "b": [b * n, n, 0.0]} for i, (a, b) in enumerate(shares)
    }


def test_a_check_is_cleaned_against_the_templates():
    c = gc.clean(CHECK, TEMPLATES)
    assert c["period"] == ["d_from", "d_to"] and c["day"] == "day" and c["min_total"] == 300
    assert c["a"] == {"grp": ["x"]} and c["direction"] == "higher"
    assert "the share ok/n of A (grp = x) is above B's (grp = y) by at least 0.03" in gc.describe(c)
    for bad, why in (
        ({**CHECK, "template": "nope"}, "no template cdr/nope; there are: cdr/by_group"),
        ({**CHECK, "values": {"regions": "north"}}, "regions must be a list"),
        ({**CHECK, "values": {"regions": ["n"], "d_from": "2026-01-01"}}, "without the period"),
        ({**CHECK, "a": {}}, "a must be an object"),
        ({**CHECK, "min_diff": 0}, "min_diff"),
        ({**CHECK, "direction": "up"}, "direction"),
        ({**CHECK, "period": ["regions", "d_to"]}, "two date values"),
        ({k: v for k, v in CHECK.items() if k != "count"}, "count and total"),
    ):
        with pytest.raises(gc.CheckError, match=re.escape(why)):
            gc.clean(bad, TEMPLATES)


def test_a_and_b_differ_in_one_column_and_share_the_rest_as_a_filter():
    both = {**CHECK, "a": {"grp": "x", "kind": [1, 2]}, "b": {"grp": "y", "kind": [2, 1]}}
    c = gc.clean(both, TEMPLATES)
    assert c["a"] == {"grp": ["x"]} and c["b"] == {"grp": ["y"]}
    assert c["where"] == {"kind": [1, 2]}
    # Written with the shared column in where, it is the same check.
    plain = gc.clean({**CHECK, "where": {"kind": [2, 1]}}, TEMPLATES)
    assert gc.key(plain) == gc.key(c)
    for bad, why in (
        ({**CHECK, "a": {"route": "x"}}, "A and B name different columns"),
        (
            {**CHECK, "a": {"grp": "x", "kind": 1}, "b": {"grp": "y", "kind": 2}},
            "A and B differ in ['grp', 'kind']",
        ),
        ({**CHECK, "b": {"grp": "x"}}, "A and B differ in nothing"),
        (
            {**both, "where": {"kind": 3}},
            "where.kind and A's and B's kind do not agree",
        ),
    ):
        with pytest.raises(gc.CheckError, match=re.escape(why)):
            gc.clean(bad, TEMPLATES)


def test_a_ratio_is_compared_relative_to_bs_and_its_size_is_an_upper_bound():
    cheaper = {**CHECK, "measure": "ratio", "direction": "lower", "min_diff": 0.1}
    c = gc.clean(cheaper, TEMPLATES)
    assert c["measure"] == "ratio" and "ok per n of A" in gc.describe(c)
    assert gc.key(c) != gc.key(gc.clean({**cheaper, "measure": "share"}, TEMPLATES))
    assert "measure" not in gc.clean({**CHECK, "measure": "share"}, TEMPLATES)
    # Cost per answered: A 0.40, B 0.50 a unit, 1000 units a day each.
    week = {f"d{i}": {"a": [400.0 + i, 1000, 0.0], "b": [500.0, 1000, 0.0]} for i in range(7)}
    said, r = gc.judge(c, week, 0.01)
    assert said == "confirmed" and 0.19 < r["week"]["diff"] < 0.2  # 20% below B's
    assert "per n of 7,000" in gc.summary(c, r["week"]) and "+19.4%" in gc.summary(c, r["week"])
    gain = gc.gain_per_day(c, r["week"], 7)
    assert 96 < gain < 98  # (0.5 - 0.403) a unit x 1000 units a day
    text = gc.gain_text(c, gain)
    assert text.startswith("; at most about 97 fewer ok a day") and "upper bound" in text
    assert gc.judge({**c, "min_diff": 0.25}, week, 0.01)[0] == "refuted"
    # A ratio may differ by more than 100%; a share may not.
    assert gc.clean({**cheaper, "min_diff": 2}, TEMPLATES)["min_diff"] == 2
    for bad, why in (
        ({**CHECK, "min_diff": 2}, "min_diff"),
        ({**CHECK, "measure": "mean"}, "measure: share"),
    ):
        with pytest.raises(gc.CheckError, match=re.escape(why)):
            gc.clean(bad, TEMPLATES)
    # A day where B's ratio is zero has no relative difference: it is left out.
    zero = {**week, "d9": {"a": [1.0, 1000, 0.0], "b": [0.0, 1000, 0.0]}}
    assert gc.compare(c, zero)["days"] == 7


def test_levels_fall_with_each_test_and_rise_with_each_confirmation():
    assert gc.level(1, 0) > gc.level(2, 0) > gc.level(10, 0) > gc.level(100, 0) > 0
    assert gc.level(10, 2) == pytest.approx(3 * gc.level(10, 0))
    assert sum(gc.gamma(k) for k in range(1, 100_000)) < 1  # the budget is never overspent
    assert 0.02 < gc.level(1, 0) < 0.05  # the first tests get a level a fortnight can reach


def test_the_search_wants_the_whole_period_most_weeks_and_no_single_week():
    c = gc.clean(CHECK, TEMPLATES)
    steady = [per_day([(0.60 + 0.002 * i, 0.55) for i in range(5)]) for _ in range(4)]
    said, r = gc.search(c, steady)
    assert said == "supported" and r["holding_weeks"] == 4 and r["whole"]["p"] < 0.001

    # One week makes the whole difference: not supported.
    flat = [per_day([(0.55, 0.55 + 0.001 * i) for i in range(5)]) for _ in range(3)]
    said, r = gc.search(c, [*flat, per_day([(0.95, 0.40)] * 5)])
    assert said == "not supported" and r["holding_weeks"] == 1

    # The other way round from the prediction.
    said, _ = gc.search(c, [per_day([(0.50, 0.60 + 0.001 * i) for i in range(5)])] * 4)
    assert said == "not supported"

    small = [per_day([(0.6, 0.5)] * 5, n=10)] * 4
    assert gc.search(c, small)[0] == "cannot test"


def test_the_judge_holds_the_week_to_the_level():
    c = gc.clean(CHECK, TEMPLATES)
    week = per_day([(0.60 + 0.003 * i, 0.55) for i in range(5)])
    assert gc.judge(c, week, 0.01)[0] == "confirmed"
    said, r = gc.judge(c, week, 1e-12)  # there, but not at this level: too few days
    assert said == "cannot test" and "too few for the level" in r["why"]
    assert gc.judge(c, per_day([(0.56, 0.55 + 0.001 * i) for i in range(5)]), 0.05)[0] == "refuted"


def test_rows_are_read_by_column_names_and_missing_ones_are_named():
    c = gc.clean({**CHECK, "where": {"kind": "live"}}, TEMPLATES)
    cols = [{"name": n} for n in ("day", "grp", "kind", "ok", "n")]
    rows = [
        ["2026-11-02", "x", "live", 6, 10],
        ["2026-11-02", "x", "test", 9, 10],
        ["2026-11-02", "y", "live", "5", 10],
    ]
    assert gc.days(c, cols, rows) == {"2026-11-02": {"a": [6.0, 10.0, 0.0], "b": [5.0, 10.0, 0.0]}}
    with pytest.raises(gc.CheckError, match=r"no columns \['kind'\]"):
        gc.days(c, cols[:2] + cols[3:], [])


def test_weeks_end_the_day_before_today():
    held, search = gc.weeks(date(2026, 11, 18))
    assert held[0] == (date(2026, 11, 4), date(2026, 11, 10))
    assert held[1] == (date(2026, 11, 11), date(2026, 11, 17))
    assert search[0] == (date(2026, 10, 7), date(2026, 10, 13))
    assert search[-1] == (date(2026, 10, 28), date(2026, 11, 3))
    assert gc.last_week(date(2026, 11, 18)) == held[-1]
    assert gc.values_for(gc.clean(CHECK, TEMPLATES), *held[-1])["d_to"] == "2026-11-18"


class GroupsClickHouse:
    """Answers a template run with one row per day and group: x a little above y."""

    def __init__(self):
        self.seen = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        sql = request.content.decode()
        if "FROM system.settings WHERE name = 'readonly'" in sql:
            return httpx.Response(200, json={"meta": [], "data": [["2"]]})
        self.seen.append(sql)
        a, b = re.findall(r"d >= '([\d-]+)' AND d < '([\d-]+)'", sql)[0]
        day, end, data = date.fromisoformat(a), date.fromisoformat(b), []
        while day < end:
            i = day.toordinal() % 5
            data += [[day.isoformat(), "x", 600 + 3 * i, 1000], [day.isoformat(), "y", 550, 1000]]
            day += timedelta(days=1)
        meta = [{"name": n, "type": "String"} for n in ("day", "grp", "ok", "n")]
        return httpx.Response(200, json={"meta": meta, "data": data, "statistics": {}})


class WideClickHouse(GroupsClickHouse):
    """As GroupsClickHouse, with 600 more rows of other groups unless summed."""

    def handler(self, request):
        got = super().handler(request)
        if "checked_rows" in request.content.decode() or "data" not in (
            body := json.loads(got.content)
        ):
            return got
        body["data"] += [["2026-01-01", f"z{i}", 1, 1] for i in range(600)]
        return type(got)(200, json=body)


def test_a_hypothesis_is_checked_by_code_on_the_last_weeks(
    live,  # noqa: F811
    tmp_path,
    monkeypatch,
    database_url,
):
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    ch = WideClickHouse()
    use_fake_clickhouse(monkeypatch, ch)
    fake = FakeOllama(
        replies=[plan("Volumes"), say("Result: 5."), say("Result: ok."), say("Passport.")]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    source_id = core.http.post("/api/sources", json={**SOURCE, "node_id": node["id"]}).json()["id"]
    assert core.http.post(f"/api/sources/{source_id}/templates", json=TEMPLATE).is_success
    project_id = core.http.post("/api/projects", json={"name": "north"}).json()["project_id"]
    goal = {
        "project_id": project_id,
        "goal": "Which route answers more often",
        "search": "01–10.09.2026",
        "holdout": "11–20.09.2026",
    }
    goal_id = core.http.post("/api/goals", json=goal).json()["goal_id"]

    bad = core.http.post(
        f"/api/goals/{goal_id}/hypotheses",
        json={"statement": "Route x answers more", "check": {**CHECK, "template": "nope"}},
    )
    assert bad.status_code == 409 and "no template cdr/nope" in bad.json()["detail"]
    h_id = core.http.post(
        f"/api/goals/{goal_id}/hypotheses",
        json={"statement": "Route x answers more", "check": CHECK},
    ).json()["hypothesis_id"]
    asked = len(fake.chats)
    assert core.http.post(f"/api/hypotheses/{h_id}/check").json() == {"task_id": None}

    def decided():
        g = core.http.get(f"/api/goals/{goal_id}").json()
        h = next(x for x in g["hypotheses"] if x["id"] == h_id)
        return h if h["status"] not in ("queued", "searching", "judging") else None

    h = wait_until(decided, timeout=30)
    assert h["status"] == "confirmed", h["verdict"]
    assert h["test_number"] == 1 and h["alpha"] == pytest.approx(gc.level(1, 0))
    assert h["prediction"].startswith("cdr/by_group {'regions': ['north']}")
    assert (
        "Judge" in h["verdict"] and "Search" in h["verdict"] and "query #" in h["verdict"].lower()
    )
    assert len(fake.chats) - asked <= 3  # no model checked it (only the passport's calls)

    # Six template runs: four search weeks, then the last two weeks; none reaches today.
    # The first one, too wide to reach the core, learns the columns and runs again
    # summed by day and group; the rest are summed at once.
    assert len(ch.seen) == 7 and all("region IN ['north']" in s for s in ch.seen)
    assert "checked_rows" not in ch.seen[0] and all("checked_rows" in s for s in ch.seen[1:])
    ends = [re.findall(r"d < '([\d-]+)'", s)[0] for s in ch.seen]
    assert ends == sorted(ends) and ends[-1] <= date.today().isoformat()
    run = core.http.get(f"/api/runs/{h['check_run_id']}").json()
    assert run["status"] == "done" and [s["name"] for s in run["spans"]] == ["template_cdr"] * 6
    queries = core.http.get("/api/queries", params={"run_id": run["id"]}).json()
    assert len(queries) == 7
    full = core.http.get(f"/api/queries/{queries[-1]['id']}").json()
    assert full["source"] == "cdr" and full["arguments"]["template"] == "by_group"
    assert "summed" not in full["arguments"]

    # A check on a column the template does not give fails with that, before any run.
    seen = len(ch.seen)
    wrong = core.http.post(
        f"/api/goals/{goal_id}/hypotheses",
        json={
            "statement": "Route x by its name",
            "check": {**CHECK, "a": {"route": "x"}, "b": {"route": "y"}},
        },
    ).json()["hypothesis_id"]
    core.http.post(f"/api/hypotheses/{wrong}/check")
    w = wait_until(
        lambda: (
            (
                x := next(
                    y
                    for y in core.http.get(f"/api/goals/{goal_id}").json()["hypotheses"]
                    if y["id"] == wrong
                )
            )["status"]
            == "error"
            and x
        ),
        timeout=30,
    )
    assert "has no columns ['route']" in w["verdict"] and len(ch.seen) == seen
    with psycopg.connect(database_url) as conn:
        result = conn.execute("SELECT result FROM hypotheses WHERE id = %s", (h_id,)).fetchone()[0]
    assert result["judge"]["week"]["diff"] > 0.03 and len(result["search"]["weeks"]) == 4
    assert json.dumps(result)  # plain numbers and text


def test_a_check_reads_the_template_summed_by_day_and_its_groups():
    c = gc.clean({**CHECK, "where": {"region": "north"}, "cost": "spent"}, TEMPLATES)
    sql = gc.summed("clickhouse", "SELECT 1;", c)
    assert sql == (
        'SELECT checked_rows."day" AS "day", checked_rows."region" AS "region",'
        ' checked_rows."grp" AS "grp", SUM(checked_rows."ok") AS "ok",'
        ' SUM(checked_rows."n") AS "n", SUM(checked_rows."spent") AS "spent"\n'
        "FROM (\nSELECT 1\n) AS checked_rows\n"
        'GROUP BY checked_rows."day", checked_rows."region", checked_rows."grp"'
    )
    # SQL Server takes no ORDER BY in a subquery; odd names are left alone.
    assert gc.summed("mssql", "SELECT 1", c) == "SELECT 1"
    assert gc.summed("clickhouse", "SELECT 1", {**c, "a": {'g"x': ["1"]}}) == "SELECT 1"
