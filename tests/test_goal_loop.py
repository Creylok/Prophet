"""The loop over a goal: checks by code run on their own, the generator is asked
for more, a repeated check is refused, a confirmed one is a proposal to the
owner and is checked again each week until it no longer holds."""

import json

import psycopg
import pytest
from fake_ollama import FakeOllama, say
from test_goal_checks import CHECK, TEMPLATE, TEMPLATES, GroupsClickHouse
from test_goals import plan
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)
from test_sources import SOURCE, use_fake_clickhouse

from prophet import goals
from prophet import goals_check as gc


def test_one_comparison_has_one_key_however_it_is_written():
    c = gc.clean({**CHECK, "values": {"regions": ["north", "south"]}}, TEMPLATES)
    swapped = gc.clean(
        {
            **CHECK,
            "values": {"regions": ["south", "north"]},
            "a": CHECK["b"],
            "b": CHECK["a"],
            "direction": "lower",
            "min_diff": 0.05,  # a threshold is not the comparison
        },
        TEMPLATES,
    )
    assert gc.key(c) == gc.key(swapped)
    assert gc.key(c) != gc.key({**c, "b": {"grp": ["z"]}})
    assert "cdr/by_group" in gc.brief(c)


class Turning(GroupsClickHouse):
    """x above y until turned, then y above x."""

    turned = False

    def handler(self, request):
        got = super().handler(request)
        if self.turned and "data" in (body := json.loads(got.content)) and body["meta"]:
            for row in body["data"]:
                row[2] = 650 if row[1] == "y" else 550
            return type(got)(200, json=body)
        return got


def test_the_loop_checks_proposes_and_watches(live, tmp_path, monkeypatch, database_url):  # noqa: F811
    monkeypatch.setattr(goals, "LOOP_ON", True)
    monkeypatch.setattr(goals, "LOOP_TICK", 0.2)
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path))
    ch = Turning()
    use_fake_clickhouse(monkeypatch, ch)
    # The same comparison as the owner's, written the other way round.
    again = {**CHECK, "a": CHECK["b"], "b": CHECK["a"], "direction": "lower"}
    generated = {"hypotheses": [{"statement": "y answers less", "prediction": "", "check": again}]}
    fake = FakeOllama(
        replies=[
            plan("Volumes"),
            say("Result: 5."),
            say("Result: ok."),
            say("Passport."),
            say(json.dumps(generated)),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    source_id = core.http.post("/api/sources", json={**SOURCE, "node_id": node["id"]}).json()["id"]
    project_id = core.http.post("/api/projects", json={"name": "north"}).json()["project_id"]
    goal = {"project_id": project_id, "goal": "Which route answers more often"}
    goal |= {"search": "01–10.09.2026", "holdout": "11–20.09.2026"}
    goal_id = core.http.post("/api/goals", json=goal).json()["goal_id"]
    # Without templates the loop leaves the goal alone; paused, it waits.
    assert core.http.put(f"/api/goals/{goal_id}/status", json={"status": "paused"}).is_success
    assert core.http.post(f"/api/sources/{source_id}/templates", json=TEMPLATE).is_success
    h_id = core.http.post(
        f"/api/goals/{goal_id}/hypotheses",
        json={"statement": "Route x answers more", "check": CHECK},
    ).json()["hypothesis_id"]
    wait_until(lambda: core.http.get(f"/api/goals/{goal_id}").json()["passport"], timeout=30)
    assert not ch.seen and core.http.get(f"/api/goals/{goal_id}").json()["loop"] is False
    assert core.http.put(f"/api/goals/{goal_id}/status", json={"status": "active"}).is_success

    def board():
        return core.http.get(f"/api/goals/{goal_id}").json()

    def hyp():
        return next(h for h in board()["hypotheses"] if h["id"] == h_id)

    # The owner's theory is checked first, by code, and proposed.
    h = wait_until(lambda: (x := hyp())["status"] == "confirmed" and x, timeout=30)
    assert h["proposal"] == "open"
    needs = core.http.get("/api/needs-you").json()["items"]
    assert [(n["kind"], n["id"], n["goal_id"]) for n in needs] == [("proposal", h_id, goal_id)]

    # Then the generator: its check is the same comparison, so it is refused,
    # and the next round waits.
    g = wait_until(lambda: (x := board())["next_round_at"] and x, timeout=30)
    assert g["loop"] is True and len(g["hypotheses"]) == 1
    with psycopg.connect(database_url) as conn:
        said = conn.execute(
            "SELECT content FROM messages WHERE content LIKE %s", ("%generator queued%",)
        ).fetchone()[0]
    assert "queued 0" in said and f"on the board already: #{h_id}" in said
    again_by_owner = core.http.post(
        f"/api/goals/{goal_id}/hypotheses",
        json={"statement": "The same comparison", "check": again},
    )
    assert again_by_owner.status_code == 409

    # The owner applied it: off the list, and watched each week.
    assert core.http.put(
        f"/api/hypotheses/{h_id}/proposal", json={"decision": "applied"}
    ).is_success
    assert core.http.get("/api/needs-you").json()["items"] == []
    runs = len(ch.seen)

    def a_week_passes():
        with psycopg.connect(database_url) as conn:
            conn.execute("UPDATE hypotheses SET watched_to = watched_to - 7 WHERE id = %s", (h_id,))

    a_week_passes()
    h = wait_until(lambda: len((x := hyp())["watch"] or []) == 1 and x, timeout=30)
    assert h["watch"][0]["said"] == "confirmed" and h["status"] == "confirmed"
    assert len(ch.seen) == runs + 1

    # A day later the newest week overlaps the one just checked: not again yet.
    with psycopg.connect(database_url) as conn:
        conn.execute("UPDATE hypotheses SET watched_to = watched_to - 1 WHERE id = %s", (h_id,))
    with pytest.raises(AssertionError):
        wait_until(lambda: len(ch.seen) > runs + 1, timeout=1.5)
    with psycopg.connect(database_url) as conn:
        conn.execute("UPDATE hypotheses SET watched_to = watched_to + 1 WHERE id = %s", (h_id,))

    # The difference turns: two weeks in a row, and it no longer holds.
    ch.turned = True
    a_week_passes()
    h = wait_until(lambda: len((x := hyp())["watch"] or []) == 2 and x, timeout=30)
    assert h["status"] == "confirmed" and h["misses"] == 1
    a_week_passes()
    h = wait_until(lambda: (x := hyp())["status"] == "faded" and x, timeout=30)
    assert [w["said"] for w in h["watch"]] == ["confirmed", "refuted", "refuted"]

    def said_no_longer_holds():
        # The status turns faded first and the message is written right after it.
        with psycopg.connect(database_url) as conn:
            return conn.execute(
                "SELECT count(*) FROM messages WHERE content LIKE %s", ("%no longer holds%",)
            ).fetchone()[0]

    wait_until(lambda: said_no_longer_holds() >= 1, timeout=30)
    assert said_no_longer_holds() == 1
    runs = len(ch.seen)
    a_week_passes()  # a faded check is not watched any more
    with pytest.raises(AssertionError):
        wait_until(lambda: len(ch.seen) > runs, timeout=1.5)

    # The owner may ask again for a check that no longer holds; it is a new hypothesis.
    asked = core.http.post(
        f"/api/goals/{goal_id}/hypotheses",
        json={"statement": "Route x answers more, again", "check": CHECK},
    )
    assert asked.is_success and asked.json()["hypothesis_id"] != h_id
