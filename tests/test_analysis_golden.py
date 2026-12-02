"""The Analysis task kind must keep working as it does now.

A fixed task runs against the fake Ollama, and everything the model is sent
(each call's messages and the tools it is offered) is compared with a saved
copy in tests/golden/analysis.json. Any change to the Analysis prompts,
checks or tools fails this test. When such a change is meant, rewrite the
copy with PROPHET_GOLDEN_WRITE=1 and review the diff of the JSON in the PR.
"""

import json
import os
import re
from pathlib import Path

from fake_ollama import FakeOllama, call, say
from test_tasks import wait_task

GOLDEN = Path(__file__).parent / "golden" / "analysis.json"

PLAN = {
    "checks": [
        {
            "title": "Base numbers",
            "instructions": "count refusals by day, 01.10-07.10",
            "after": [],
            "skills": ["analyst"],
        },
        {"title": "By carrier", "instructions": "refusal share by carrier", "after": [1]},
        {"title": "By hour", "instructions": "refusal share by hour", "after": [1]},
    ]
}

# Values that differ between runs: the time and date of the run.
_TIME = r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?([+-]\d{2}:?\d{2}|Z)?"
_VOLATILE = [
    # The owner's "now" ends every prompt (prophet/clock.py); its zone is the machine's here.
    (re.compile(r"Now: \w+ \d\d\.\d\d\.\d{4} \d\d:\d\d \([^)]*\)"), "Now: <NOW>"),
    (re.compile(r'"time_zone": "[^"]*"'), '"time_zone": "<ZONE>"'),
    (re.compile(_TIME), "<TIME>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "<DATE>"),
    (re.compile(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b"), "<DAY>"),
]


def _norm(text: str) -> str:
    for pattern, sub in _VOLATILE:
        text = pattern.sub(sub, text)
    return text


def _call(kind: str, body: dict) -> dict:
    return {
        "kind": kind,
        "messages": [
            {"role": m["role"], "content": _norm(m.get("content") or "")} for m in body["messages"]
        ],
        "tools": sorted(
            (
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "parameters": t["function"].get("parameters", {}),
                }
                for t in body.get("tools") or []
            ),
            key=lambda t: t["name"],
        ),
    }


def record(make_client) -> list[dict]:
    fake = FakeOllama(
        replies=[
            call("current_time"),
            say(json.dumps(PLAN)),
            say("Result: 1200 refusals in 7 days (query #1)."),
            # The two main steps run side by side and may take either reply.
            say("Result: carrier A refuses 40% of legs (query #2)."),
            say("Result: carrier A refuses 40% of legs (query #2)."),
            say("Result\n**Confirmed:**\n- 1200 refusals (query #1)\n**Questions:**\n- none"),
            say("Report: 1200 refusals in 7 days; carrier A refuses 40% of legs."),
        ]
    )
    client = make_client(fake)
    goal = "Why are calls refused in 01.10-07.10? Is carrier A worse than others?"
    task_id = client.post("/api/tasks", json={"goal": goal}).json()["task_id"]
    task = wait_task(client, task_id)
    assert task["status"] == "done", task
    # The checks run side by side, so their calls come in any order: sort them
    # by the step they belong to, keep the rest in the order they were made.
    calls = [_call("step", c) for c in fake.chats]
    calls += [_call("judge", c) for c in fake.judged]
    calls += [_call("combine", c) for c in fake.combines]
    return sorted(calls, key=lambda c: (c["kind"], json.dumps(c["messages"])))


def test_analysis_sends_the_model_what_it_did_before(make_client):
    got = record(make_client)
    if os.environ.get("PROPHET_GOLDEN_WRITE"):
        GOLDEN.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n")
    want = json.loads(GOLDEN.read_text())
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        assert g == w, f"call {i} ({w['kind']}) changed"
