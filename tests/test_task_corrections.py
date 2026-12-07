"""The owner corrects a running task (Prophet_v2#278): steps that start later read it."""

from fake_ollama import FakeOllama, say
from test_tasks import PLAN, wait_task
from test_wait_stages import until


def test_a_correction_reaches_the_steps_that_start_after_it(make_client):
    fake = FakeOllama(
        combine=None,
        replies=[
            "gate",  # the planner waits while the owner corrects the task
            say("Here is the plan:\n" + PLAN),
            say("Result: 603 grows in November (query #1)."),
            say("Result: carriers have no effect (query #2)."),
            say("Result: combined."),
            say("Result: no errors."),
            say("Report: November only."),
        ],
    )
    client = make_client(fake)
    task_id = client.post("/api/tasks", json={"goal": "Find early signs"}).json()["task_id"]
    until(lambda: fake.chats)  # the plan step has started
    r = client.post(f"/api/tasks/{task_id}/correct", json={"text": "Count only November."})
    assert r.is_success, r.text
    assert [c["text"] for c in r.json()["corrections"]] == ["Count only November."]
    assert client.post(f"/api/tasks/{task_id}/correct", json={"text": "  "}).status_code == 422
    fake.gate.set()

    task = wait_task(client, task_id)
    assert task["status"] == "done"
    assert task["corrections"][0]["text"] == "Count only November." and task["corrections"][0]["at"]
    # The plan had started before it; every later step reads it.
    assert "Count only November" not in fake.chats[0]["messages"][1]["content"]
    for chat in fake.chats[1:]:
        prompt = chat["messages"][1]["content"]
        assert "The owner corrected this task" in prompt and "- Count only November." in prompt
    # A local model's answer always streams (#19), unwatched for a task's steps;
    # one answer is capped at three quarters of the context.
    assert fake.streamed >= len(fake.chats)  # the step judge's calls too
    assert all(
        1024 <= c["options"]["num_predict"] <= c["options"]["num_ctx"] * 3 // 4 for c in fake.chats
    )

    # A task that has ended takes no more corrections.
    late = client.post(f"/api/tasks/{task_id}/correct", json={"text": "Also October."})
    assert late.status_code == 409 and late.json()["detail"] == "task_not_running"
    assert client.post("/api/tasks/99999/correct", json={"text": "x"}).status_code == 404
