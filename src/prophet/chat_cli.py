"""`prophet chat`: the conversation with Prophet in a terminal.

Talks to the core over its HTTP API with the owner's password, so the
history is the same as in Omniscient and Telegram. Ctrl+C while Prophet
is working cancels the run; Ctrl+C at the prompt exits.
"""

import getpass
import time

import httpx

FINAL = {"done", "failed", "cancelled", "paused"}


class Chat:
    def __init__(self, client: httpx.Client, out=print, sleep=time.sleep):
        self.client = client
        self.out = out
        self.sleep = sleep

    def login(self, password: str) -> bool:
        return self.client.post("/api/login", json={"password": password}).status_code == 200

    def say(self, text: str) -> None:
        response = self.client.post("/api/messages", json={"text": text})
        if response.status_code != 200:
            self.out(f"! {response.json().get('detail', response.status_code)}")
            return
        body = response.json()
        if "control" in body:
            self.out(body["control"])
            return
        try:
            self.follow(body["run_id"])
        except KeyboardInterrupt:
            self.client.post(f"/api/runs/{body['run_id']}/cancel")
            self.out("(cancelled)")

    def follow(self, run_id: int) -> None:
        seen = 0
        while True:
            run = self.client.get(f"/api/runs/{run_id}").json()
            for span in run["spans"][seen:]:
                if span["kind"] == "tool":
                    mark = " — error" if span["error"] else ""
                    self.out(f"  · {span['name']}{mark}")
            seen = len(run["spans"])
            if run["status"] in FINAL:
                break
            self.sleep(0.5)
        if run["status"] == "done":
            messages = self.client.get("/api/messages", params={"limit": 20}).json()
            answers = [m for m in messages if m["run_id"] == run_id and m["role"] == "assistant"]
            self.out(answers[-1]["content"] if answers else "(no answer)")
        elif run["status"] == "paused":
            self.out(f'(run #{run_id} is paused, write "resume")')
        else:
            self.out(f"! {run['status']}: {run.get('error') or ''}")


def run(url: str) -> None:
    with httpx.Client(base_url=url, timeout=30) as client:
        chat = Chat(client)
        if not chat.login(getpass.getpass("Omniscient password: ")):
            raise SystemExit("wrong password")
        print("Prophet is listening. Ctrl+C quits, or cancels while he is working.")
        while True:
            try:
                text = input("› ").strip()
            except (KeyboardInterrupt, EOFError):
                print()
                return
            if text:
                chat.say(text)
