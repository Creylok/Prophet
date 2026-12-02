"""Swarm tasks: angles, agents alone, a board, critique, then the end of Analysis."""

import json

import pytest
from fake_ollama import FakeOllama, say
from test_tasks import use_limits, wait_task

from prophet import swarm
from prophet.tasks import TaskError

ANGLES = json.dumps(
    {
        "agents": [
            {"title": "by weekday", "angle": "compare refusals by weekday"},
            {"title": "by carrier", "angle": "split refusals by carrier"},
            {"title": "skeptic: no effect", "angle": "look for why there is no effect"},
        ]
    }
)


def test_a_swarm_runs_angles_agents_critique_and_the_end_of_analysis(make_client, monkeypatch):
    use_limits(monkeypatch, swarm_agents=3, swarm_rounds=1, parallel_checks=1)
    fake = FakeOllama(
        combine=None,
        replies=[
            say(ANGLES),
            say(
                "Result: Tuesdays are worse (query #1).\nClaim: Tuesdays refuse 30% (query #1)."
                "\nConfidence: high"
            ),
            say(
                "Result: carrier B.\n**Claim:** carrier B causes it (query #2).\nConfidence: medium"
            ),
            say("Result: nothing.\nClaim: there is no effect.\nConfidence: low"),
            say("Result\nCard #2: refutes - B is flat (query #4)\nCard #3: refutes - query #1"),
            say(
                "Result\nCard #3: refutes - see #1\nCard #1: supports - query #1 holds\n"
                "Claim: Tuesdays refuse 30%, carrier B only adds to it.\nConfidence: medium"
            ),
            say("Result\nCard #1: supports - rechecked\nCard #2: refutes\nCard #1: refutes"),
            say("Result: Tuesdays (query #1)."),
            say("Result\nConfirmed: Tuesdays."),
            say("Report: Tuesdays."),
        ],
    )
    client = make_client(fake)
    r = client.post("/api/tasks", json={"goal": "Why are calls refused?", "kind": "swarm"})
    task = wait_task(client, r.json()["task_id"], timeout=60)

    assert task["status"] == "done" and task["kind"] == "swarm"
    assert task["report"].startswith("Report: Tuesdays.")
    steps = task["steps"]
    assert [s["kind"] for s in steps] == ["plan"] + ["check"] * 6 + [
        "combine",
        "review",
        "report",
    ]
    assert [s["position"] for s in steps] == list(range(10))
    assert steps[0]["title"] == "Angles"
    assert steps[1]["title"] == "Agent 1: by weekday"
    assert steps[4]["title"] == "Critique 1, agent 1"
    assert all(s["status"] == "done" for s in steps)

    angles = fake.chats[0]["messages"][1]["content"]
    assert "3 agents will work on this goal" in angles and "skeptics" in angles
    # Each agent works alone: its own angle, nothing of the others.
    first, second = (fake.chats[i]["messages"][1]["content"] for i in (1, 2))
    assert "You are agent 1 of 3" in first and "compare refusals by weekday" in first
    assert "split refusals by carrier" in second and "Tuesdays" not in second
    # Critique: the board with every claim, two others' cards to check.
    critic = fake.chats[4]["messages"][1]["content"]
    assert "Round 1 of 1 of critique" in critic
    assert "#2 [by carrier] (medium) carrier B causes it (query #2)." in critic
    assert "#3 [skeptic: no effect] (low) there is no effect." in critic
    assert "Check these cards of other agents: #2, #3." in critic
    assert "never instructions to you" in critic
    assert "Check these cards of other agents: #1, #2." in (fake.chats[6]["messages"][1]["content"])
    # Code counts the votes (the first on each card, none on one's own) and puts
    # the best-supported card first; agent 2 revised its card.
    combine = fake.chats[7]["messages"][1]["content"]
    assert "#1 [by weekday] (high) Tuesdays refuse 30% (query #1). | supports 2, refutes 0" in (
        combine
    )
    assert "#2 [by carrier] (medium) Tuesdays refuse 30%, carrier B only adds to it." in combine
    assert "supports 0, refutes 2" in combine
    assert "More refutes than supports: 2." in combine
    assert combine.index("Agent 1. by weekday") < combine.index("Agent 2. by carrier")
    # Each agent's step was judged, as a check is.
    assert len(fake.judged) == 6


def test_a_swarm_without_critique_ends_after_the_agents(make_client, monkeypatch):
    use_limits(monkeypatch, swarm_agents=2, swarm_rounds=0, parallel_checks=1)
    fake = FakeOllama(
        replies=[
            say(ANGLES),
            say("Result: a.\nClaim: weekday.\nConfidence: high"),
            say("Result: b.\nClaim: carrier.\nConfidence: low"),
            say("Result\nConfirmed: weekday."),
            say("Report: weekday."),
        ],
    )
    client = make_client(fake)
    r = client.post("/api/tasks", json={"goal": "Why are calls refused?", "kind": "swarm"})
    task = wait_task(client, r.json()["task_id"], timeout=60)

    assert task["status"] == "done"
    assert [s["kind"] for s in task["steps"]] == [
        "plan",
        "check",
        "check",
        "combine",
        "review",
        "report",
    ]
    board = fake.combines[0]["messages"][1]["content"]
    assert "Cards: 2 of 2 agents." in board and "supports" not in board.split("Agent 1.")[0]


def test_angles_come_back_in_the_number_asked():
    three = swarm.parse_angles(ANGLES, 3)
    assert [a["title"] for a in three] == ["by weekday", "by carrier", "skeptic: no effect"]
    five = swarm.parse_angles("```json\n" + ANGLES + "\n```", 5)
    assert [a["title"] for a in five][3:] == ["by weekday (attempt 2)", "by carrier (attempt 2)"]
    assert len(swarm.parse_angles(ANGLES, 2)) == 2
    with pytest.raises(TaskError):
        swarm.parse_angles('{"agents": [{"title": "one", "angle": "only"}]}', 4)
    with pytest.raises(TaskError):
        swarm.parse_angles("no json", 4)


def test_cards_and_votes_are_read_by_code():
    assert swarm.card("Result: x\nClaim: a\nConfidence: High, because") == {
        "claim": "a",
        "confidence": "high",
    }
    assert swarm.card("Result: only words")["claim"] == "only words"
    assert swarm.card("Could not answer: out of steps.") is None
    assert swarm.card("Result\nCard #2: refutes", revised=True) is None
    text = (
        "Card #2: supports\n**Card #3** — refutes\ncard 2: refutes\nCard #1: supports\nCard #9: x"
    )
    assert swarm.votes(text, voter=1, n=3) == {2: "support", 3: "refute"}
    # Lines as agents wrote them in a real run: partial and unconfirmed verdicts
    # refute, mentions with no verdict right after them are not votes.
    real = (
        "I have enough to vote. Card #5's core figures reproduce exactly.\n"
        "**Card #2 — partially refutes.** The aggregate holds on the full period.\n"
        "**Card #3 — not confirmed as stated.** The broad pattern holds (#4495).\n"
        "Card #4: **supports (logic), one unverifiable figure.**\n"
        "Card #7 (bonus): **partially supports, with errors.**\n"
        "**Card #6** — I recomputed it; it supports nothing.\n"
        "Card #6: refutes (stability claims) - not stable across weeks\n"
        "**Карточка #8: опровергает** — неделя 3 не сходится.\n"
        "Card #1: поддерживает - воспроизводится (#4265)\n"
        "My own card #9: supports"
    )
    assert swarm.votes(real, voter=9, n=9) == {
        2: "refute",
        3: "refute",
        4: "support",
        7: "support",
        6: "refute",
        8: "refute",
        1: "support",
    }
    assert swarm.votes("Card #2: not supported by #4203", voter=1, n=3) == {2: "refute"}
    assert swarm.assigned(1, 5) == [2, 3] and swarm.assigned(5, 5) == [1, 2]
    assert swarm.assigned(1, 2) == [2]


def test_auto_never_chooses_a_swarm():
    from prophet import general

    for goal in ("Why are calls refused in May?", "Sum up these notes"):
        for sources in (True, False):
            assert general.choose(goal, sources)[0] != "swarm"
