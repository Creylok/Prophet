"""Ask Prophet real questions and check the numbers in its answers.

Each question in the JSON file has a reference SQL. The runner computes
the expected value itself with that SQL, asks Prophet the question in
plain words, and checks whether the answer contains the expected number
and cites a query.

Prophet may ask the owner mid-run (ask_owner). The runner answers for the
owner: with the first of the suite's "answers" whose "if" (a regex) matches
the question, or else with "the owner is not available, decide yourself".
Every question and the answer given are in the report.

A suite with "project" puts its notes into that project's memory (the
general notes stay empty) and asks every question in the project's chat.

Everything runs on a throwaway setup: a new database (dropped at the end),
a core on a free local port, an in-process node, and a source `cdr` in
that core for the ClickHouse in a JSON file: {"url", "user", "password"},
or an older node config with such a "clickhouse" section. The file is read
in memory only; nothing from it is printed or written anywhere.

    uv run python evals/run.py evals/example.json \\
        --admin-url postgresql://postgres:postgres@localhost:5432/postgres \\
        --ollama http://192.168.1.20:11434 --model qwen3.8:27b \\
        --clickhouse ~/.config/prophet-evals/clickhouse.json --out evals/report.md
"""

import argparse
import asyncio
import json
import re
import secrets
import socket
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx
import psycopg
import uvicorn
from psycopg.conninfo import make_conninfo

from prophet import agent, tasks
from prophet.app import create_app
from prophet.auth import set_password
from prophet.config import Settings
from prophet.migrate import migrate
from prophet.questions import NO_ANSWER
from prophet_node.clickhouse import ClickHouse
from prophet_node.daemon import join, run_forever

VERDICT = {True: "yes", False: "no", None: "—"}
FINAL = {"done", "failed", "cancelled", "paused"}
NUMBER = re.compile(r"-?\d[\d    ]*(?:[.,]\d+)?")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait(predicate, timeout, step=0.5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    return None


def numbers(text: str) -> list[float]:
    """Numbers as a person writes them: 1 256 647, 12,5, 12.5."""
    out = []
    for raw in NUMBER.findall(text):
        clean = re.sub(r"[    ]", "", raw).replace(",", ".")
        try:
            out.append(float(clean))
        except ValueError:
            continue
    return out


def matches(expected, answer: str, tolerance: float) -> bool | None:
    if expected is None:  # an open task: no reference, read the report
        return None
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return any(abs(n - float(expected)) <= tolerance for n in numbers(answer))
    try:
        return any(abs(n - float(expected)) <= tolerance for n in numbers(answer))
    except (TypeError, ValueError):
        return str(expected) in answer


class Setup:
    def __init__(self, args):
        self.args = args
        self.tmp = Path(tempfile.mkdtemp(prefix="prophet-eval-"))
        self.db_name = f"prophet_eval_{uuid.uuid4().hex[:10]}"
        self.db_url = make_conninfo(args.admin_url, dbname=self.db_name)
        given = json.loads(Path(args.clickhouse).expanduser().read_text())
        self.clickhouse = given.get("clickhouse", given)  # in memory only
        if not self.clickhouse.get("url") or not self.clickhouse.get("user"):
            raise SystemExit("the --clickhouse file needs url and user")
        self.answers: list[dict] = []  # the suite's scripted answers for the owner
        self.project_id: int | None = None  # the suite's project, if it has one
        self.asked: list[dict] = []  # questions Prophet asked during the current question
        self.loop = None

    def __enter__(self):
        with psycopg.connect(self.args.admin_url, autocommit=True) as admin:
            admin.execute(f'CREATE DATABASE "{self.db_name}"')
        migrate(self.db_url)
        password = secrets.token_urlsafe(24)
        set_password(self.db_url, password)
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        self.server = uvicorn.Server(
            uvicorn.Config(
                create_app(Settings(database_url=self.db_url)),
                host="127.0.0.1",
                port=port,
                log_level="warning",
            )
        )
        threading.Thread(target=self.server.run, daemon=True).start()
        if not wait(lambda: self.server.started, 20, 0.1):
            raise SystemExit("the core did not start")
        self.http = httpx.Client(base_url=self.url, timeout=30)
        self.http.post("/api/login", json={"password": password}).raise_for_status()
        self.http.post(
            "/api/llm-nodes",
            json={"name": "eval-gpu", "base_url": self.args.ollama, "num_ctx": self.args.num_ctx},
        ).raise_for_status()
        self.http.put("/api/settings/model", json={"model": self.args.model}).raise_for_status()

        code = self.http.post("/api/nodes/join-codes", json={"name": "eval"}).json()["code"]
        node_file = self.tmp / "node.json"
        join(self.url, code, path=node_file)
        config = json.loads(node_file.read_text())
        import os

        os.environ["PROPHET_NODE_DATA"] = str(self.tmp / "node-data")
        self.loop = asyncio.new_event_loop()
        self.node_task = self.loop.create_task(run_forever(config))
        threading.Thread(target=self._run_node, daemon=True).start()

        def online():
            for node in self.http.get("/api/nodes").json():
                if node["online"]:
                    return node["id"]
            return None

        node_id = wait(online, 30)
        if node_id is None:
            raise SystemExit("the node did not connect")
        # The database is a source in the core, queried through the node.
        ch = self.clickhouse
        settings = {k: ch[k] for k in ("max_execution_time", "max_result_rows") if k in ch}
        source = self.http.post(
            "/api/sources",
            json={
                "name": "cdr",
                "kind": "clickhouse",
                "node_id": node_id,
                "url": ch["url"],
                "username": ch["user"],
                "password": ch.get("password", ""),
                "settings": settings,
            },
        )
        source.raise_for_status()
        test = self.http.post(f"/api/sources/{source.json()['id']}/test").json()
        if not test.get("ok"):
            raise SystemExit(f"the source does not work: {test.get('error')}")
        return self

    def _run_node(self):
        try:
            self.loop.run_until_complete(self.node_task)
        except (asyncio.CancelledError, SystemExit):
            pass

    def __exit__(self, *exc):
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self.node_task.cancel)
        self.http.close()
        self.server.should_exit = True
        time.sleep(1)
        with psycopg.connect(self.args.admin_url, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{self.db_name}" WITH (FORCE)')

    def set_notes(self, notes: str):
        self.http.put("/api/settings/notes", json={"notes": notes}).raise_for_status()

    def make_project(self, name: str, notes: str):
        r = self.http.post("/api/projects", json={"name": name})
        r.raise_for_status()
        self.project_id = r.json()["project_id"]
        self.http.put(f"/api/projects/{self.project_id}", json={"notes": notes}).raise_for_status()

    def fresh_conversation(self):
        # Each question starts clean, so one answer cannot leak into the next.
        with psycopg.connect(self.db_url) as conn:
            conn.execute("DELETE FROM messages")

    def expected(self, sql: str):
        async def go():
            ch = ClickHouse(self.clickhouse, self.tmp / "reference")
            try:
                return await ch.query({"sql": sql})
            finally:
                await ch.close()

        result = asyncio.run(go())
        return result["rows"][0][0] if result["rows"] else None

    def answer_questions(self) -> bool:
        """Answer Prophet's open questions for the owner. Always False, for wait()."""
        for q in self.http.get("/api/questions").json():
            reply = next(
                (a["answer"] for a in self.answers if re.search(a["if"], q["question"], re.I)),
                NO_ANSWER,
            )
            self.http.post(f"/api/questions/{q['id']}/answer", json={"text": reply})
            self.asked.append({"id": q["id"], "question": q["question"], "answer": reply})
        return False

    def ask(self, text: str, timeout: float) -> dict:
        t0 = time.monotonic()
        self.asked = []
        body = {"text": text, "project_id": self.project_id}
        run_id = self.http.post("/api/messages", json=body).json()["run_id"]
        run = wait(
            lambda: (
                self.answer_questions()
                or ((r := self.http.get(f"/api/runs/{run_id}").json())["status"] in FINAL and r)
            ),
            timeout,
            1,
        )
        if run is None:
            self.http.post(f"/api/runs/{run_id}/cancel")
            run = self.http.get(f"/api/runs/{run_id}").json()
        answer = next(
            (
                m["content"]
                for m in reversed(
                    self.http.get(
                        "/api/messages",
                        params={"project_id": self.project_id} if self.project_id else {},
                    ).json()
                )
                if m["role"] == "assistant" and m["run_id"] == run_id
            ),
            "",
        )
        queries = [
            self.http.get(f"/api/queries/{q['id']}").json()
            for q in reversed(self.http.get("/api/queries", params={"run_id": run_id}).json())
        ]
        return {
            "run_id": run_id,
            "status": run["status"],
            "error": run.get("error"),
            "steps": run["steps"],
            "tokens": sum((s["tokens_in"] or 0) + (s["tokens_out"] or 0) for s in run["spans"]),
            "seconds": round(time.monotonic() - t0, 1),
            "answer": answer,
            "queries": [
                {"id": q["id"], "sql": q["sql"], "rows": q["rows"][:5], "row_count": q["row_count"]}
                for q in queries
            ],
            "tool_errors": [s["error"] for s in run["spans"] if s["kind"] == "tool" and s["error"]],
            "asked": self.asked,
        }

    def task(self, goal: str, timeout: float) -> dict:
        """Run a goal as a task: plan, checks, review, report."""
        t0 = time.monotonic()
        self.asked = []
        body = {"goal": goal, "project_id": self.project_id}
        task_id = self.http.post("/api/tasks", json=body).json()["task_id"]
        task = wait(
            lambda: (
                self.answer_questions()
                or (
                    (t := self.http.get(f"/api/tasks/{task_id}").json())["status"] != "running"
                    and t
                )
            ),
            timeout,
            2,
        )
        if task is None:
            self.http.post(f"/api/tasks/{task_id}/cancel")
            task = self.http.get(f"/api/tasks/{task_id}").json()
        runs = [
            self.http.get(f"/api/runs/{s['run_id']}").json() for s in task["steps"] if s["run_id"]
        ]
        queries = [
            self.http.get(f"/api/queries/{q}").json()
            for s in task["steps"]
            for q in (s["queries"] or [])
        ]
        spans = [s for r in runs for s in r["spans"]]
        steps_text = "\n\n".join(
            f"[{s['kind']}] {s['title']} ({s['status']}, trace #{s['run_id']})\n"
            + (s["instructions"] + "\n" if s["instructions"] else "")
            + (s["result"] or "(no result)")
            for s in task["steps"]
        )
        return {
            "run_id": f"task #{task_id}",
            "status": task["status"],
            "error": task["error"],
            "steps": sum(r["steps"] for r in runs),
            "tokens": sum((s["tokens_in"] or 0) + (s["tokens_out"] or 0) for s in spans),
            "seconds": round(time.monotonic() - t0, 1),
            "answer": (task["report"] or "") + "\n\n---\nTask steps:\n\n" + steps_text,
            "queries": [
                {"id": q["id"], "sql": q["sql"], "rows": q["rows"][:5], "row_count": q["row_count"]}
                for q in queries
            ],
            "tool_errors": [s["error"] for s in spans if s["kind"] == "tool" and s["error"]],
            "asked": self.asked,
        }


def report(suite: dict, results: list[dict], args) -> str:
    passed = sum(r["ok"] is True for r in results)
    lines = [
        f"# Eval: {suite.get('name', 'questions')}",
        "",
        f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC · model {args.model} · "
        f"{'without notes' if args.no_notes else 'with notes'} · "
        f"correct {passed} of {len(results)}",
        "",
        "| # | Question | Expected | Correct | Cites a query | Steps | Time, s | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(results, 1):
        lines.append(
            f"| {i} | {r['question']} | {r['expected']} | {VERDICT[r['ok']]} | "
            f"{'yes' if r['cited'] else 'no'} | {r['steps']} | {r['seconds']} | {r['status']} |"
        )
    for i, r in enumerate(results, 1):
        lines += [
            "",
            f"## {i}. {r['question']}",
            "",
            f"Expected: **{r['expected']}** (reference: `{r['reference_sql']}`)"
            if r["reference_sql"]
            else "Open task: no reference; read the answer and the queries.",
            "",
            f"Answer ({r['status']}{', ' + r['error'] if r['error'] else ''}):",
            "",
            "> " + (r["answer"] or "(no answer)").replace("\n", "\n> "),
            "",
            f"Steps {r['steps']}, tokens {r['tokens']}, {r['seconds']} s.",
        ]
        for q in r["queries"]:
            lines += [
                "",
                f"Query #{q['id']} ({q['row_count']} rows):",
                "",
                "```sql",
                q["sql"],
                "```",
            ]
            if q["rows"]:
                lines.append(f"First rows: `{json.dumps(q['rows'], ensure_ascii=False)}`")
        if r.get("asked"):
            lines += ["", "Prophet's questions for the owner (answered by the runner):"]
            for a in r["asked"]:
                lines += [f"- #{a['id']}: {a['question']}", f"  - answer: {a['answer']}"]
        if r["tool_errors"]:
            lines += ["", "Tool errors:"]
            lines += [f"- {e[:300]}" for e in r["tool_errors"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions")
    parser.add_argument(
        "--admin-url", required=True, help="Postgres where a throwaway DB may be made"
    )
    parser.add_argument("--ollama", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument(
        "--clickhouse", "--node-config", required=True, help="JSON with url, user, password"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout", type=float, default=900, help="seconds per question")
    parser.add_argument("--only", type=int, nargs="*", help="question numbers to run")
    parser.add_argument("--max-steps", type=int, help="override the agent's step limit")
    parser.add_argument(
        "--no-notes", action="store_true", help="ask without the owner notes (schema discovery)"
    )
    args = parser.parse_args()

    suite = json.loads(Path(args.questions).read_text())
    if args.max_steps:
        agent.MAX_STEPS = args.max_steps  # the core runs in this process
        tasks.TASK_STEPS = args.max_steps
    results = []
    with Setup(args) as setup:
        notes = "" if args.no_notes else suite.get("notes", "")
        if suite.get("project"):
            setup.set_notes("")
            setup.make_project(suite["project"], notes)
        else:
            setup.set_notes(notes)
        setup.answers = suite.get("answers", [])
        for i, q in enumerate(suite["questions"], 1):
            if args.only and i not in args.only:
                continue
            expected = setup.expected(q["sql"]) if q.get("sql") else None
            setup.fresh_conversation()
            print(f"[{i}] {q['question']}  (expected {expected})", flush=True)
            if q.get("task"):
                r = setup.task(q["question"], args.timeout)
            else:
                r = setup.ask(q["question"], args.timeout)
            r.update(
                question=q["question"],
                expected=expected,
                reference_sql=q.get("sql"),
                ok=matches(expected, r["answer"], q.get("tolerance", 0))
                if r["status"] == "done"
                else False,
                cited=bool(re.search(r"(?:query|запрос[а-я]*) #\d+", r["answer"], re.I)),
            )
            print(
                f"    {VERDICT[r['ok']]:3} {r['status']} {r['steps']} steps "
                f"{r['seconds']} s: {r['answer'][:200]!r}",
                flush=True,
            )
            results.append(r)
            Path(args.out).write_text(report(suite, results, args))  # keep partial results
    print(f"done: {sum(r['ok'] is True for r in results)} of {len(results)}, report {args.out}")


if __name__ == "__main__":
    main()
