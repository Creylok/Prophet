# Changelog

Each release has a section, newest first. Its heading is the version in
`pyproject.toml` and `node/pyproject.toml` (a test checks that all three
agree). "Migrations" and "After updating" say what a server and its nodes
need. Work merged since the last release goes under Unreleased; a release
renames that heading to its version.

## Unreleased

- Settings, Version: a server installed by `deploy/` shows a newer release (a timer
  looks every hour) with its notes, and the owner's **Update** takes it: backup when
  there are migrations, migrate, restart, back to the old code if the new one does not
  start. The footer of the menu says when one is ready.
- Servers: `deploy/setup.sh` replaces `pi-setup.sh` for any Ubuntu or Debian machine.
  It sizes Postgres and the core's memory cap by RAM (`PROPHET_MEMORY_MAX`), and
  `--restore <backup>` moves Prophet to a new machine with its data. The key is
  checked by the new `prophet check-key` before the core starts. The database pool
  is 10 connections (`PROPHET_DB_POOL`). docs/server.md has the procedure.
- `prophet restore` works as a database user who is not a superuser: the dump's
  extensions are skipped, and the vector extension must be in the target already.
- Settings, Telemetry: with a key, `/metrics` gives Prometheus the load of every machine
  (CPU, RAM, swap, load, disks, network, GPUs with power) and of the model servers.
  `deploy/monitoring/up.sh` installs Prometheus and Grafana as services of the server's
  user, with a "Machines" dashboard; other targets go in `~/.config/monitoring/targets` (docs/server.md).
- Ready for the new repository Creylok/Prophet: issues and PRs of Prophet_v2 are cited
  as `Prophet_v2#NNN`, clone commands name Creylok/Prophet, the name "Prophet
  v2" is now "Prophet".
- Public: Apache License 2.0 (`LICENSE`, both packages), `SECURITY.md`, a README that
  says what Prophet does, made-up names in tests and examples, and one example eval
  suite instead of the old ones.
- Migrations: the 90 migrations become one, `0090_baseline.sql`, the schema of 1.0.0.
  A new install gets only the general skills (analyst, the analysis roles,
  clickhouse-sql), no telephony ones. A database the old migrations built counts the
  baseline as applied and keeps all its data and skills; one older than migration 90
  must be updated with the last Prophet_v2 release first.
- CI runs on GitHub's own runners; the self-hosted runner setup (`deploy/ci-runner.sh`)
  is gone.
- The MCP catalog on Nodes installs prophet-mcp v0.6.1, which pins every library it
  runs with, so a server installs the same on every node.

After updating: run `deploy/update.sh` once by hand (or `git pull`) so the new timer
and the update service are installed.
Then update the nodes (Update by Nodes in the menu) so they send swap, load, disks,
network and GPU power; older nodes still send CPU, RAM and GPUs.

## 1.0.0

The first numbered release: everything built before it, in one version.

- Chats in Omniscient, projects with their own chat, memory and tasks; the
  terminal chat and the owner's Telegram bot.
- Tasks of kinds Analysis, General and Swarm: plans, checks, a step judge,
  combined reports with checked quotes; Goals (experimental).
- Agents with stages, cases, schedules, webhooks, approvals and links; the
  Agent builder drafts and changes them.
- Long-term memory: notes, tasks and chat answers by meaning and by words;
  facts with days and reminders, things and links, the Soul graph.
- Nodes: MCP servers from a catalog, SQL sources (ClickHouse, PostgreSQL,
  MS SQL Server, a folder of files), granted folders to read and write,
  commands in a sandbox (Safe, Normal, Wild), the Update button.
- Models: Ollama, OpenAI-compatible servers and the Claude API per role,
  with fallbacks; speech to text.
- Plugins, client keys, the HTTP API and the MCP server at `/mcp`.
- Releases: one version for the core and the node, shown in Omniscient and
  on Nodes; a deploy backs the database up before it applies migrations.

Migrations: 1–90.
After updating: Update every node (Nodes, or Update by Nodes in the menu).
