# Changelog

Each release has a section, newest first. Its heading is the version in
`pyproject.toml` and `node/pyproject.toml` (a test checks that all three
agree). "Migrations" and "After updating" say what a server and its nodes
need. Work merged since the last release goes under Unreleased; a release
renames that heading to its version.

## Unreleased

- Chat: an answer that cites a query (query #94, запрос #95) that no run of this chat made, and that neither the owner nor a tool's output named, goes back to the model once: call the source's query tool and answer from its result, or say there is no result yet. An answer with three or more result numbers and no tool call at all goes back once too (a project chat gave a whole made-up overview of bank statements, "queries #94–#99" included, with no call).

Migrations: none.

## 1.2.13

- Skills: two standard role skills for Development steps and fixes. developer: learn the machine first (system, tool versions), keep the logic apart from the interface so tests run without it, code in files and not in printf / -c one-liners, one change and one run at a time, fix one broken line in place. debugger: the smallest failing input, read the error and stack before changing anything, no output at all means a loop or a wait, print values in between with flush, one hypothesis at a time. Role skills can now have the task kind Development.

Migrations: 0092 (a skill's task kind may be development).
After updating: Skills → Add standard skills, to get developer and debugger.

## 1.2.12

- Models: a picture's data no longer counts as text in the guess of a prompt's size. A chat that held one picture looked past any context, so a local model got only 1024 tokens to answer and start_task was cut mid-arguments three times.
- A call cut by the answer's length limit is told so (call again, think less, tighter arguments) instead of only "arguments must be an object".
- Chat: "Задача запущена — номер #125" with no task behind it goes back to the model, as "task #125" already did; an ask_owner question about a task that does not exist or has ended is refused too.
- Tasks: a step's run cancelled on its own (not the task) ends the task as failed with that reason, instead of leaving it running for good (task #124).

Migrations: none.
After updating: nothing more (the core only).

## 1.2.11

- Development tasks: their runs no longer get the owner's general notes (lamps, remotes), only the project's memory: noise for code.

Migrations: none.
After updating: nothing more (the core only).

## 1.2.10

- Development tasks: the plan says how, not only what. It starts with a design (files,
  functions and their arguments, data structures, the algorithm with what must always hold,
  known traps), and each step's instructions give the way, the edge cases and a small example
  to try. Every step, the review and the fixes see the design. A plan, design or way of doing
  it given in the goal is the owner's: the planner keeps it and adds only what it leaves open.

- Development tasks: their runs get short code rules instead of the chat's SQL and memory
  rules (citing query numbers, compute, search_memory), which were noise on every step.

- Commands: one stopped at its timeout with no output at all is told it most likely loops
  or waits, and to try a small input, print progress or limit its loops, instead of "give a
  longer timeout" (task #120 sat 300 s silent on an endless loop).

Migrations: none.

After updating: nothing more (the core only).

## 1.2.9

- Runs: a file changed by write_file or edit_file starts the "failed 3 times the same way"
  count again, so editing code and re-running the same failing check is no longer stopped as
  stuck (task #120). Repeating a failing call with nothing changed still stops.

Migrations: none.

After updating: nothing more (the core only).

## 1.2.8

- Commands on a Mac node: a here document (`python3 - <<'EOF'`) works in the sandbox. macOS's
  /bin/bash 3.2 writes it to a file of its own in /var/tmp or /tmp, whatever TMPDIR says;
  the sandbox now lets it write only those files (`sh-thd…`) (task #116). Nodes need Update.

- Chat: an answer that says a task is running while it has ended (done, failed, cancelled)
  goes back to the model once, like one that names a task that does not exist (the TestDev
  chat called the cancelled #116 running and started nothing).

- Tasks: a goal that names a Development task ("задачу Development", "a Development task")
  with a folder is a Development task, from As task too (#117 ran as General). A folder's
  hidden files (.DS_Store, .git) are not a task's material, and a folder with nothing to read
  no longer fails the task; files left out are named with their folder.

Migrations: none.

After updating: Nodes → Update on every Mac node.

## 1.2.7

- Runs keep their prompt the same from call to call, so llama.cpp, Ollama and vLLM reuse
  the prompt they read last time and Claude's prompt cache applies: a long run's history is
  cut only when it no longer fits, and then far (to 60% of the room) in one go, instead of
  one more old result on every step; a command's output is cut against a steady room; the
  run's plan joins the instructions only at the start, after a cut and in a new generation
  (between those it is the plan tool's result). A Development task re-read ~27k tokens on
  every step (task #116). No migration; nodes need no update.

Migrations: none.

After updating: nothing more (nodes need no update).

## 1.2.6

- Commands on a node: Python's caches go to the command's temporary folder
  (PYTHONPYCACHEPREFIX), so `python3 -m py_compile` and imports work in a read-only folder,
  a Development check included, and no __pycache__ is left in the owner's folders (task
  #115). Development's plan prompt no longer gives py_compile as an example check. No
  migration; nodes need Update.

Migrations: none.

After updating: Nodes → Update on every node (the command change is in the node).

## 1.2.5

- Runs that write files: an answer cut off by its length keeps the tools, and the model is
  told to think less and make one small change at a time with edit_file (task #114: the fix
  step thought until it was cut, then wrote a result without editing anything). The owner's
  chat does this once it has written a file. No migration.

- Models: a local model's answer takes at most what the prompt leaves of the context (and
  still at most three quarters of it), so a long prompt and a long answer no longer
  overflow it. No migration.

- Development: a step that shows its check is broken ends with "Check broken:"; the plan's
  model (Development: plan) looks at the check once and may give a corrected one, which the
  code runs at once; the report names the replaced check (task #114: `seq 30>s` in a
  read-only check). The plan checks every measurable requirement of the goal (speed, memory,
  size, format) on an input of that size. No migration.

Migrations: none.

After updating: nothing more (no node changes).

## 1.2.4

- Models: every call to a local model (Ollama, OpenAI-compatible) streams, so a call waits
  at most 5 minutes for the next piece instead of 10 for the whole answer, and one answer
  stops at three quarters of the context (49152 tokens at 64k): a runaway answer comes back cut
  and the run asks for a shorter one (#19, task #114). No migration.

Migrations: none.

After updating: nothing more (no node changes).

## 1.2.3

- Development: the review ends with a verdict; on "Verdict: fix" one more step fixes what
  the review found and the code runs the test of the whole work again before the report
  (task #111 ended with the review's problems unfixed). No migration.

Migrations: none.

After updating: nothing more (no node changes).

## 1.2.2

- run_command: a call without `node` takes the machine whose granted folder holds the path
  (or "mac:/path" taken apart); otherwise the error names the granted folders (#16). No
  migration.

- Development: a step whose check fails for a reason in the check itself or its sandbox says
  so and stops, instead of trying to get around the sandbox (#15). No migration.

Migrations: none.

After updating: nothing more (no node changes).

## 1.2.1

- Development: the plan's checks write test output only under `$TMPDIR` by name (a bare
  `mktemp` on macOS picks the user's temp folder, which a read-only check cannot write, and
  a working step was marked failed, task #111). No migration.

- Settings, Version: **Check now** looks for a new release at once instead of waiting for
  the hourly check (it starts the server's `prophet-release-check.service`; the core still
  never goes out itself). No migration.

- Tests: the Memory page test no longer loses its things to the background tidy of
  things nothing mentions (it failed now and then on `main`).

Migrations: none.

After updating: nothing more (no node changes).

## 1.2.0

- Tasks: a new kind, **Development**: a script or a change to code in one folder granted
  for writing. A plan of steps with check commands; steps one by one; the code runs each
  check read-only (a failed one sends the step back) and a test of the whole work; a review
  and a report with every check's output. Four model roles of its own (Development: plan,
  steps, review, report), falling back to Plan, Checks, Review, Report. Migration 0091
  (the task kinds' CHECK).

- Plan: a run may keep its own list of things to do (the `plan` tool, every run); the model
  sees it at the end of its instructions on every call and in a new generation, and the
  run's Live card shows "plan 2/5" with the items in its tooltip. No migration.

- Writing code: an answer after a program file was written or edited and never run since
  goes back to the model once, to run it or say why it cannot. edit_file forgives line
  numbers copied from read_file, spaces at line ends and a different indent when the piece is
  still found once, shows the file's nearest lines when it is not, and returns the changed
  lines numbered. No migration; nodes need the Update.

- Chat: a long answer (a script written, run and fixed) no longer ends at "Steps per answer":
  it hands a legacy to a fresh generation, as a task's step does, up to "Generations per
  check". A legacy after work on files names the files, what works and the last error. The
  same call failing the same way three times stops a run as "stuck" (chats, agents and task
  steps). "продолжай" after an answer out of steps or stuck goes on with fresh steps. A shell
  command's output is shortened for the model to its share of the context, mostly its end.
  No migration.

- Omniscient: "X ready" under the menu opens Settings at Version; a list item wrapped over
  several lines (release notes) stays one item.

- Releases: publishing a Release on GitHub moves the `release` branch to its tag
  (`.github/workflows/release.yml`), after checking the version, `main` and that it is newer.

Migrations: 0091 (the task kinds' CHECK, for Development).

After updating: Update the nodes (Nodes, or Update by Nodes in the menu).

## 1.1.0

- Plugins: a plugin's panel in Omniscient reaches its server on another machine with no
  port or tunnel. A server at `127.0.0.1` is called through the core and the node that runs
  it (`prophet.plugin.fetch` in the plugin API; **New key** goes the same way); the body is
  in transit only, never kept or logged. No migration; nodes need the Update.

Migrations: none.

After updating: Update the nodes (Nodes, or Update by Nodes in the menu).

## 1.0.0

The first public release: everything built in Prophet_v2 before it, in one version.

- Chats in Omniscient, projects with their own chat, memory and tasks; the
  terminal chat and the owner's Telegram bot.
- Tasks of kinds Analysis, General and Swarm: plans, checks, a step judge,
  combined reports with checked quotes; Goals (experimental).
- Agents with stages, cases, schedules, webhooks, approvals and links; the
  Agent builder drafts and changes them.
- Long-term memory: notes, tasks and chat answers by meaning and by words;
  facts with days and reminders, things and links, the Soul graph.
- Nodes: MCP servers from a catalog (prophet-mcp v0.6.1, every library pinned),
  SQL sources (ClickHouse, PostgreSQL, MS SQL Server, a folder of files), granted
  folders to read and write, commands in a sandbox (Safe, Normal, Wild), the
  Update button.
- Models: Ollama, OpenAI-compatible servers and the Claude API per role,
  with fallbacks; speech to text.
- Plugins, client keys, the HTTP API and the MCP server at `/mcp`.
- Releases: one version for the core and the node, shown in Omniscient and on
  Nodes. A server installed by `deploy/setup.sh` (any Ubuntu or Debian machine;
  Postgres and the core's memory sized by RAM) shows a newer release within an
  hour, and the owner's **Update** in Settings, Version takes it: a backup when
  there are migrations, migrate, restart, back to the old code if the new one
  does not start. `setup.sh --restore` moves Prophet to a new machine with its
  data, after `prophet check-key` has checked the key. docs/server.md has it all.
- Telemetry: with a key from Settings, `/metrics` gives Prometheus the load of
  every machine (CPU, RAM, swap, load, disks, network, GPUs with power) and of
  the model servers; `deploy/monitoring/up.sh` installs Prometheus and Grafana
  as user services with a "Machines" dashboard.
- Apache License 2.0, `SECURITY.md`.

Migrations: `0090_baseline.sql`, the whole schema. A database built by
Prophet_v2's 90 migrations counts it as applied and keeps all its data; an
older one must first be updated with Prophet_v2's last commit.
After updating from Prophet_v2: point the clone at this repository
(`git remote set-url origin https://github.com/Creylok/Prophet`), fetch, run
`deploy/update.sh` once, and Update every node (Update by Nodes in the menu).
