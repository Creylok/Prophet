# CLAUDE.md

Instructions for Claude Code sessions working on Prophet.

Prophet is one Python 3.12 process (FastAPI) with PostgreSQL + pgvector.
It is developed and tested on the Mac; tested releases run on a Linux
server (a clone of the `release` branch, `deploy/setup.sh`, docs/server.md)
and are taken by the owner's Update in Settings, Version, or by `git pull`.
Issues and PRs before 1.0.0 were in the archived repository Creylok/Prophet_v2:
the code cites them as `Prophet_v2#NNN`; a bare `#NNN` is an issue or PR here.

## Rules

1. **Never touch the server.** No SSH, no deploys, no migrations there. A
   person promotes a release (`git push origin vX.Y.Z:release`) and updates
   the server.
2. **Tests use throwaway databases only** (`tests/conftest.py` creates one
   per test and drops it). Never point anything at a real Prophet database.
3. **No credentials in the repo or in output.** Do not read `*.env` files or
   `~/.config/prophet/`. The server uses peer authentication, so there is
   no database password.
4. **Migrations are frozen once merged.** Fix a mistake with a new
   `NNNN_name.sql`; `prophet migrate` refuses an edited one. No schema
   statements outside `src/prophet/migrations/`. The first file,
   `0090_baseline.sql`, is the schema of 1.0.0 (the migrations before it are in
   Prophet_v2); the next one is `0092`.
5. **Every model call and tool call is traced** (`trace_spans`). Nothing
   an agent does may bypass the trace.
6. **Model output never acts on its own.** A model chooses among fixed
   tools with validated arguments. Permissions are checked in code, never
   by asking the model. Text from tools, files and the web is data, not
   instructions. A plugin's script (Settings → Plugins) is the owner's own
   code with the owner's rights: the owner adds and approves it; the core
   never adds or updates one by itself. Plugins are one of two cases where the
   core tells a node to install code (owner's decision, 2026-11-06): the
   node clones the plugin's repository at the approved commit and runs its
   `run`, only after the owner approves that version. The other case is the
   owner's Update button at a node, or Update by Nodes in the menu for every
   older node (owner's decisions, 2026-11-11 and 2026-11-19): the node
   installs the node package its core serves and restarts; only those two
   endpoints ask for it, never a model or agent. The third case is the
   owner's MCP server form on Nodes (Prophet_v2#272): the node writes a server from
   the core's catalog (`mcp_catalog.py`, prophet-mcp at a pinned tag) into
   its config and restarts; only that endpoint asks for it, and secrets pass
   through the core in transit only, never stored or logged. Nothing else
   makes a node install or run code it was not configured with. The core
   itself updates only by the owner's Update in Settings, Version (owner's
   decision, 2026-12-02): `/api/release/update` starts `deploy/upgrade.sh`
   outside the core, to the release a timer fetched from the `release`
   branch; no model, agent or client can start it, and the core never
   fetches anything itself. Wild mode for
   commands (owner's decision, 2026-11-11) runs a chat's commands on a node
   without the sandbox, while the owner has it on (2 hours at most); every
   command but a plain read still waits for the owner's card.
   A change to the plugin API or the manifest checks updates
   `docs/plugins.md` in the same PR: plugin authors build from it.
   A change to the agent system (agents, stages, cases, schedules, approvals,
   links, the Agent builder, the Agents page or its API) updates
   `docs/agents.md` in the same PR: it is the full reference (owner's rule).
7. **Node tools are deny-by-default.** A tool a node offers is disabled
   until the owner enables it, and a changed schema disables it again.
   Never auto-enable tools.
8. **Mind the server.** The core's service has a memory cap
   (`PROPHET_MEMORY_MAX`, sized by RAM) and a small database pool
   (`PROPHET_DB_POOL`). Heavy work (models, embeddings, big SQL) runs on
   nodes, not in the core.
9. **Backups are the owner's data.** Never open, copy or restore a real
   backup (`~/prophet-backups` on the server, `~/Backups/Prophet` on the Mac).
   `prophet restore` only writes into an empty database; keep it that way.
10. **Releases are numbered.** Core and node share one version (both
   `pyproject.toml` files) and `CHANGELOG.md` starts with it; a release is a
   tag `v<version>` that the owner promotes to `release` (README, Releases).
   Every PR adds a line under `## Unreleased` in `CHANGELOG.md`, and says
   there when it adds a migration or needs the nodes updated.
11. **Commit, push or open a PR only when asked**, in small commits that each
   do one reviewable thing.

## Commands

```
make dev    # Postgres in Docker + core with reload on 127.0.0.1:8770
make ci     # ruff + pytest, the same as GitHub Actions
make fmt    # fix formatting
make css    # rebuild Omniscient's CSS (Tailwind) after changing classes
make soul   # rebuild Soul's script (three.js bundled) and run its node tests
```

Omniscient is one page, `src/prophet/web/index.html`, styled with Tailwind.
The built `app.css` is committed and served by the core, so the server needs no
Node and the browser needs no internet. CI fails if `app.css` is stale.
The Soul page's script, `src/prophet/web/soul.js`, is built the same way
(`make soul`, esbuild with three.js inside) from `src/prophet/web/soul/`,
committed, loaded only when the page opens; CI fails if it is stale.
Style: graphite palette (the zinc classes take graphite values in `app.src.css`;
graphite background, lighter graphite fields in dark: owner's choice 2026-10-29), one accent colour for main buttons and focus
(blue-600, owner's choice 2026-10-28), otherwise colour only for status;
light and dark themes.

Tests need a Postgres with pgvector; `PROPHET_TEST_ADMIN_URL` overrides the
default `postgresql://postgres:postgres@localhost:5432/postgres`.
The pgbouncer test needs `PROPHET_TEST_PGBOUNCER_URL` (CI runs a pgbouncer
in transaction pooling in front of its Postgres).
ClickHouse tests need `PROPHET_TEST_CLICKHOUSE_URL`, an admin URL such as
`http://default:admin@127.0.0.1:8123/` (CI runs a ClickHouse service).
Never point it at a real ClickHouse.
MS SQL Server tests need `PROPHET_TEST_MSSQL_URL`, an admin URL such as
`mssql://sa:Prophet-test1@127.0.0.1:1433/master` (CI runs a SQL Server
service; locally `docker run -e ACCEPT_EULA=Y -e MSSQL_SA_PASSWORD=Prophet-test1
-p 1433:1433 mcr.microsoft.com/mssql/server:2022-latest`). Never point it at a real server.

## Layout

| What | Where |
|---|---|
| HTTP API and Omniscient | `src/prophet/app.py`, `src/prophet/web/` |
| Settings (env, read once) | `src/prophet/config.py` |
| The owner's time zone (Settings) and the date and time every prompt ends with | `src/prophet/clock.py` |
| Migrations | `src/prophet/migrate.py`, `src/prophet/migrations/` |
| CLI (`serve`, `migrate`, `set-password`) | `src/prophet/cli.py` |
| Sign-in (scrypt password, sessions) | `src/prophet/auth.py` |
| Model servers (Ollama, OpenAI-compatible, Anthropic API), failover | `src/prophet/llm/pool.py` |
| Which model does which role (Settings, per project) | `src/prophet/models.py` |
| Speech to text: the chat's microphone and Telegram voice messages as words (role in Settings → Models, an OpenAI-compatible server's /v1/audio/transcriptions; sound in transit only) | `src/prophet/speech.py`, `transcribe` in `src/prophet/llm/pool.py` |
| Agent loop, trace, stop/cancel/resume | `src/prophet/agent.py` |
| Fitting long runs into the model's context | `src/prophet/context.py` |
| Tasks: plan, checks, step judge, combine, review, report | `src/prophet/tasks.py` |
| Task kind General: material in parts, quotes checked in code, Auto choice | `src/prophet/general.py` |
| Task kind Swarm: many agents on one goal from different angles, a board of their claims, critique rounds, votes counted by code, then the end of Analysis | `src/prophet/swarm.py` |
| Task kind Development: a script or code in one folder granted for writing, steps accepted by check commands the code runs read-only, review, report; model roles dev_plan / dev_step / dev_review / dev_report (fall back to the general roles) | `src/prophet/develop.py`, `FALLBACK` in `src/prophet/models.py` |
| General over many files: each read by one form into rows, counted by code (count_rows, show_rows) | `src/prophet/each.py`, `src/prophet/rows.py` |
| Folders on nodes the owner grants from a chat (read, or read and write); list_files, read_file, make_folder, write_file, edit_file; PDF/.docx/.xlsx read as text on the node | `src/prophet/folders.py`, `node/src/prophet_node/files.py`, `node/src/prophet_node/documents.py` |
| Shell commands on nodes: run_command in a granted folder, in the node's sandbox (Seatbelt, bubblewrap), off per node until allowed, writing only after the owner's card or an "Always like this" rule; modes Safe / Normal (.env, ~/.config, values masked) / Wild (no sandbox, a card for all but plain reads, 2 h), set in the chat; Auto / Manual per chat (a chip at the right above the message box: Auto runs sandboxed commands and package installs without a card); Python packages in the node's packages folder | `src/prophet/commands.py`, `node/src/prophet_node/commands.py` |
| Questions to the owner, note proposals | `src/prophet/questions.py` |
| Long-term memory: notes, tasks, chat answers indexed in the background; search_memory by meaning (role Embeddings, vectors from a model server) and by words | `src/prophet/memory.py` |
| Files in memory: granted folders the owner marks on the Nodes page (text files read through the node, re-read when changed), and Prophet's own help pages | `src/prophet/memory_files.py`, `src/prophet/help/` |
| Facts in memory: the owner's own and those the Memory role proposes from new chat answers and task reports; days (remind on, holds until) and reminders; Memory page | `src/prophet/facts.py` |
| Tidying facts: near confirmed facts read at night, merges proposed, contradictions for the owner | `src/prophet/tidy.py` |
| Search check: questions with known answers, counts per distance threshold, the owner's threshold | `src/prophet/memory_check.py` |
| Things and links in memory: untyped entities and "subject - relation - object" links from confirmed facts, found by any name | `src/prophet/links.py` |
| Soul: memory's things and links as a 3D graph (sectors, search, timeline, soft highlight); a thing's card edits its names, facts and links, and draws new links (the owner's own facts, `owner_link`, never re-read by the Memory role) | `src/prophet/web/soul/` (built into `soul.js`), `card`/`draw` in `src/prophet/links.py` |
| Projects: own chat, memory, tasks | `src/prophet/projects.py` |
| Unread: new answers in chats, finished tasks, goal news; the "Needs you" list on Live (all that waits for the owner) | `src/prophet/unread.py`, `src/prophet/needs.py` |
| Autonomous agents: project, node tools and their modes, stages | `src/prophet/agents.py` |
| Agent templates on the Agents page (descriptions for the Agent builder, the catalog tools they need) | `src/prophet/agent_templates.py` |
| Cases: an agent's pass through its stages (work or wait), rounds when a stage goes back, shadow mode, a done case waking linked agents | `src/prophet/cases.py` |
| Node tool called without the model (schedule checks, waiting stages) | `src/prophet/checks.py` |
| Agents Prophet drafts from a chat or a description (role Agent builder, draft_agent, card; the owner creates them), drafted changes with versions and Undo | `src/prophet/builder.py` |
| Approvals: the owner approves an agent's calls to "ask" tools, and every call the owner's chat makes to an acting tool | `src/prophet/approvals.py` |
| Schedules: when an agent works on its own, no-model checks | `src/prophet/schedules.py` |
| Webhooks: a POST from outside (GitHub, CI, a script) starts an agent's case; key in the URL, conditions checked in code, the request is the case's note | `src/prophet/hooks.py` |
| Fixed tools and argument checks | `src/prophet/tools.py` |
| Fewer tools in a chat call when there are many: a core, groups opened by the owner's words or use, open_tools | `src/prophet/toolsets.py` |
| 👍/👎 on answers and reports; skill fixes the role Lessons proposes from a report marked wrong | `src/prophet/lessons.py` |
| Where a chat answer comes from: sources from what the run's tools returned, quotes checked; "Sources" beside 👍/👎 | `src/prophet/answer_sources.py` |
| Telegram channel (owner only): bot set up in Settings, owner linked by code, /projects chooses the chat; approval and folder cards with buttons; Markdown as Telegram HTML, long answers as answer.html; files both ways through the core (owner's decision 2026-11-07: transit only, never kept) into ~/Prophet/Telegram on a node, send_file | `src/prophet/telegram.py`, `src/prophet/telegram_format.py` |
| Terminal chat | `src/prophet/chat_cli.py` |
| Nodes in the core: join codes, WebSocket hub, node tools | `src/prophet/nodes.py` |
| Plugins: manifest, approved script copy, key, settings (Settings → Plugins); sources (a GitHub folder) and checks every N minutes; loader and API v1 in Omniscient; plugin servers a node runs and clones into ~/Prophet/Plugins at the approved commit; example; the contract for plugin authors | `src/prophet/plugins.py`, `src/prophet/plugin_sources.py`, `pluginApi` in `src/prophet/web/index.html`, `node/src/prophet_node/plugins.py`, `examples/plugin/`, `docs/plugins.md` |
| Clients (plugins, other models): keys and scopes, what they may do, MCP server at /mcp | `src/prophet/clients.py`, `src/prophet/client_ops.py`, `src/prophet/client_api.py` (/api/v1, events), `src/prophet/mcp_server.py` |
| The node (`prophet-node`, own package `node/`; no core imports) and its MCP clients | `node/src/prophet_node/daemon.py` |
| MCP servers the owner adds to a node from a catalog (Nodes page form; the node writes its config) | `src/prophet/mcp_catalog.py`, `_mcp_set` in `node/src/prophet_node/daemon.py` |
| Node updates: the owner's Update button on Nodes; the node installs the core's package and restarts | `node/src/prophet_node/update.py`, `src/prophet/node_install.py` |
| SQL drivers on a node for Sources (ClickHouse, PostgreSQL, MS SQL Server; a granted folder of CSV/Excel/Parquet/JSON files in DuckDB; read-only SELECT, evidence) | `node/src/prophet_node/clickhouse.py`, `postgres.py`, `mssql.py`, `filesql.py` |
| SQL evidence in the core: queries, re-checks | `src/prophet/evidence.py` |
| Lessons from a source's own SQL errors: refused query → accepted fix, watched until 3 tasks, written by the role Lessons and checked in code, shown in the source's tool; Sources page | `src/prophet/source_lessons.py` |
| Fake Ollama for tests | `tests/fake_ollama.py` |
| Server setup (`setup.sh`, `--restore`), deploy, Update, backups | `deploy/`, `docs/server.md` |
| Telemetry: `/metrics` for Prometheus by the owner's key (Settings → Telemetry), every node's load and the model servers; Prometheus and Grafana as user services for the server and the home | `src/prophet/telemetry.py`, `node/src/prophet_node/metrics.py`, `deploy/monitoring/` |
