# Prophet

A goal-driven multi-agent system for local models. You talk to one agent,
Prophet, in plain text; it turns a goal into a plan and runs agents defined
by skills, on the machines (nodes) you register. Settings and skills are
managed in the Omniscient web UI, which the core serves itself.

One Python process, PostgreSQL with pgvector, fast CI, and numbered
releases that a server takes with the owner's Update button.

**What it does**

- **Chat and tasks.** One main chat and a chat per project, in Omniscient,
  Telegram or the terminal. A bigger question becomes a task: a plan of
  steps that run side by side, checks of every number against the query
  that produced it, a review and a report.
- **Your models.** Ollama, any OpenAI-compatible server (llama.cpp, vLLM)
  or the Anthropic API, with a model per role and failover between servers.
- **Nodes.** Any machine lends its tools to the core: MCP servers, SQL
  sources (ClickHouse, PostgreSQL, MS SQL Server, a folder of CSV and Excel
  files), folders the owner grants, and shell commands in a sandbox. Every
  tool is off until the owner enables it.
- **Long-term memory.** Notes, facts, things and the links between them,
  searched by meaning and by words, proposed from chats and tidied at night.
- **Autonomous agents.** Agents with stages, schedules, webhooks and
  approvals, drafted from a description in the chat.
- **Every step traced.** Each model call and tool call is under Traces, and
  every action waits for the owner's approval unless the owner said
  otherwise.

Running it for real is in [docs/server.md](docs/server.md); how to report
a security problem is in [SECURITY.md](SECURITY.md). Prophet is under the
[Apache License 2.0](LICENSE).

## Develop on the Mac

Needs [uv](https://docs.astral.sh/uv/) and Docker.

```
make dev      # Postgres in Docker, migrations, core on http://127.0.0.1:8770
make test     # throwaway databases, one per test
make ci       # lint + tests, the same as GitHub Actions
make css      # rebuild Omniscient's CSS after changing the page (needs Node)
```

Before the first sign-in, set the Omniscient password:

```
PROPHET_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/prophet uv run prophet set-password
```

After 5 wrong passwords in a minute an address must wait a minute, and after
20 in a quarter of an hour, a quarter of an hour (`prophet/auth.py`; a
restart forgets the count). The session cookie is `Secure` when Prophet is
reached over HTTPS (directly, or through a proxy that sends
`X-Forwarded-Proto: https`), and no page of Prophet's may be framed by
another site.

Then open Omniscient, add an Ollama server under Models (for example
`http://<gpu-machine>:11434`), pick the model under Settings and talk
to Prophet. Every step of every answer is under Traces.

Prophet has one main conversation, shared by every channel, and each
project has its own chat in Omniscient. Prophet answers in the language
you write in. The channels:

- **Omniscient** in the browser.
- **Terminal:** `uv run prophet chat` (or `--url http://<server>:8770`).
- **Telegram:** create a bot with @BotFather, paste its token in
  Settings → Telegram and press **Link my Telegram**: the bot answers only
  the account that sent it the code, only in a private chat. In the bot,
  /projects chooses the chat your messages go to (Prophet or a project).
  `PROPHET_TELEGRAM_TOKEN` and `PROPHET_TELEGRAM_OWNER_ID` (your numeric id)
  in the environment still work; what Settings holds wins over them.

In any channel, "stop" pauses the current task after its current step,
"resume" resumes it and "cancel" cancels it (the Russian words work too).

## Run on a server

A server runs tested releases from the `release` branch: one Linux machine
(Ubuntu Server 24.04 or Debian) with the core, Omniscient and PostgreSQL.
First-time setup is one script, `deploy/setup.sh`; moving Prophet with its
data to a new machine is `deploy/setup.sh --restore <backup>`. The whole
procedure, sizes and logs: [docs/server.md](docs/server.md).

After that a server takes new releases with Update in Settings, Version
(below), or by hand: `cd ~/prophet && git pull` runs `deploy/update.sh`
through a git hook (dependencies, migrations, restart, `/health`).

Settings, Telemetry gives Prometheus the load of every machine at
`/metrics`; `deploy/monitoring/up.sh` sets up Prometheus and Grafana on the
server (docs/server.md, Monitoring).

## Releases

A release is a version in `pyproject.toml` and `node/pyproject.toml` (the
same number in both), a section at the top of `CHANGELOG.md` with that
number, and a tag `v<version>` on the commit. Versions follow SemVer:
`1.0.1` fixes, `1.1.0` adds, `2.0.0` changes what a server or a node must do.

1. In a PR: raise the version in both files and rename `## Unreleased` in
   the CHANGELOG to it (add Migrations and After updating lines, and a new
   empty `## Unreleased` above). `make ci` checks they agree.
2. After the merge, with CI green on `main`: on GitHub, Releases, **Draft a
   new release**, tag `v1.1.0` (the version) on `main`, the CHANGELOG
   section as its notes, **Publish**. The `release` workflow checks that the
   tag is the version in both files, is on `main` and is newer than
   `release`, then moves the `release` branch to it. A pre-release does
   not move it. By hand, the same is
   `git tag v1.1.0 && git push origin v1.1.0 && git push origin v1.1.0:release`.
3. On the server: Settings, Version shows the new release within an hour
   (the `prophet-release-check` timer fetches the `release` branch; the core
   itself never goes out) with its CHANGELOG, and **Update to …** takes it.
   That runs `deploy/upgrade.sh` as `prophet-update.service`: the release,
   then `deploy/update.sh` (dependencies; when there are new migrations, a
   backup into `~/prophet-backups` first; migrations; restart; `/health`).
   If the new code does not start and the release added no migrations, it
   goes back to the old code by itself; with new migrations it stays and
   says so, and going back is the steps below. `git pull` in the clone does
   the same deploy by hand. Its log: `~/.local/state/prophet/update.log`.
4. Update the nodes: Nodes, or Update by Nodes in the menu.

The version shows at the bottom of the menu in Omniscient (with the schema
number) and on each machine on the Nodes page.

### Going back to the previous release

Code goes back by its tag; the database goes back by the backup made before
the migrations, because migrations only go forward.

```
systemctl --user stop prophet
git -C ~/prophet checkout v1.0.0          # the previous tag
# only if the newer release applied migrations:
createdb prophet_back
uv run prophet restore ~/prophet-backups/prophet-<time>.dump --into postgresql:///prophet_back?host=/var/run/postgresql
#   then point PROPHET_DATABASE_URL in ~/.config/prophet/env at prophet_back
deploy/update.sh
git -C ~/prophet checkout release         # later, to take the next release again
```

Leave the newer database in place until the older release works; delete it
by hand afterwards.

## Backups

The server backs up its database every night at 03:30 into `~/prophet-backups`
and keeps the newest 14 (`prophet-backup.timer`, installed on deploy). Each
backup is a `pg_dump` file with a `.sha256` beside it, checked before it is
kept. Run one by hand: `systemctl --user start prophet-backup`.

Copies go to the Mac, which pulls them (the server needs no access to the
Mac). Once, on the Mac, with key-based SSH to the server working:

```
deploy/mac-backup-install.sh <server-ssh-host>
```

From then on launchd copies new backups every day at 09:00 (or when the Mac
wakes, if it slept through it) into `~/Backups/Prophet`, checks every
checksum, and keeps the newest 60. Log: `~/Library/Logs/prophet-backup-pull.log`.

Restore into a new, empty database only (it refuses any other). On the
Mac this needs the PostgreSQL client tools (`brew install libpq`, then add
its `bin` to `PATH`) and the dev Postgres from `make db`:

```
docker compose -f compose.dev.yaml exec postgres createdb -U postgres prophet_restored
uv run prophet restore ~/Backups/Prophet/prophet-<time>.dump \
  --into postgresql://postgres:postgres@localhost:5432/prophet_restored
```

## Nodes: machines that lend their tools

A node is a machine that runs `prophet-node` and offers tools to agents:
its MCP servers plus a built-in `info`, it runs the queries of the
Sources (databases) assigned to it and reads files in folders you grant. The
node dials out to the core over a WebSocket, so it needs no open port.

The node is its own package, `prophet-node` in `node/`, which imports
nothing from the core. The core serves the package it runs itself, so a
machine needs no clone of this repository and no access to GitHub:

1. In Omniscient, Nodes → Connect a machine, give it a name. You get a
   one-time code valid for 15 minutes and the commands to run.
2. On the machine (macOS or Linux), as the user the node should run as
   (not root): `curl -fsSL http://<core>:8770/node/install | sh -s -- <code>`.
   It installs `uv` if it is missing, installs prophet-node as a uv tool,
   adds uv's tool folder to the shell's PATH (open a new terminal to use
   `prophet-node` there), joins the machine and runs the node as a service
   of that user (`prophet-node service install`):
   - macOS: a launchd agent, which starts at login. Log:
     `~/Library/Logs/prophet-node.log`.
   - Linux: a systemd user service. It starts at boot when "linger" is on;
     install tries `loginctl enable-linger`, and if that needs root it says
     to run `sudo loginctl enable-linger <user>`. Log:
     `journalctl --user -u prophet-node -f`.

   Both restart the node after a crash. `prophet-node service remove`
   takes the service away. A clone still works for development:
   `uv run prophet-node join …` and `uv run prophet-node run`.
3. Add MCP servers to `~/.config/prophet-node/config.json` under
   `mcp_servers` (`{"command": ..., "args": [...], "env": {...}}` or
   `{"url": ...}`) and restart the node. Their secrets stay in that file.
   Our own servers come from GitHub pinned to a tag, for example
   `{"command": "uvx", "args": ["--from", "git+https://github.com/<owner>/<repo>@v1", "<server>"]}`.
   For private repositories, add read-only GitHub tokens in Settings →
   GitHub, one per owner (the user or organization in
   `github.com/<owner>/repo`; a fine-grained token belongs to one owner),
   or one with no owner for every other owner. Each is a fine-grained
   token whose Repository access lists those repositories, with Contents:
   Read-only (GitHub answers "Write access to repository not granted" when
   a repository is missing from the list). Tick the machines that get each
   token: a new token goes to none until you do, so a leak on one machine
   exposes only what that machine needed (a token set before this choice
   existed still goes to every machine until you change it). The core keeps
   them encrypted and hands each machine its tokens when it joins, every
   time it connects and at once when you change them; a machine you untick
   drops the token. Servers that failed without one start then. A server gets only the
   token of its own owner, as a git header for `https://github.com/<owner>/`.
4. Every new tool arrives disabled. Enable it in Omniscient; if a tool's
   schema changes later, it is disabled again until you look at it.

### Reading files on a node

A node reads files only in folders you grant, and only reads. Ask in a
chat ("read ~/Work/notes on mac and sum it up"): Prophet asks for the
folder with `request_folder`, and a card in that chat shows the folder as
the node resolved it and why. Allow reading, or Deny: the answer waits
for you (up to Settings → Limits "Wait for a folder answer") and goes on
reading as soon as you allow. The Nodes page lists the granted folders of
each machine with Revoke. Prophet's chat may `list_files`, `search_files`
(lines with a word, like grep: plain text, any case) and `read_file` only
in granted folders, and a General task takes
them as material (`files`: `["mac:/Users/me/Work/notes"]`, also in New
task → Files to read, or written in the text of a chat's As task): each text file becomes a part (big ones are split
by lines) that one step reads, and quotes are checked against the file.
When the goal asks to find something ("where do we call X", "every note
about Y"), the plan may first name up to 3 words to search for: code
searches the files on their node, keeps only the parts with a line found
and shows each step those lines; the report lists what was left out. So
a folder too big to read whole can still be searched; a node from before
03.11.2026 cannot search: update it.

The node checks every path again: it must stay inside the granted folder
after links are followed, and the node never gives out `~/.ssh`,
`~/.gnupg`, `~/.config/prophet*` (with its own token), `*.env` / `.env.*`
files or Prophet's backups, whatever it is asked. Binary files and files
over 4 MB are listed but not read. Older nodes cannot read files: update
them (below).

### Pictures and attached files

Attach pictures or files to a chat message with the paperclip, Ctrl+V
(Cmd+V) of a screenshot or a copied file, or by dropping them on the
chat. They go through the core (never kept there) into `~/Prophet/Uploads`
on the files node (the one chosen in Settings → Telegram, else the first
connected node that can take files), a folder granted for reading and
writing with no card, up to 50 MB each. Photos and files sent to the
Telegram bot go to `~/Prophet/Telegram` the same way; an album is one
message. As task takes the attached files as the task's files.

The model sees the pictures of a message: the node makes each one small
(longer side 1568 px, JPEG or PNG; HEIC with pillow-heif) and the core
sends it with the model call, to Ollama, an OpenAI-compatible server or
the Claude API, whichever the role's model is on. The latest 4 pictures
of a run are shown; older ones are named, and `look_at` shows any picture
in a granted folder again (chats, tasks and agents with Read files). A model
Ollama does not list with "vision" (`ollama show`) gets only the paths.
Runs, the chat and the trace keep where a picture is, never its bytes.
Nodes from before 08.11.2026 cannot show pictures: update them.

### Writing files on a node

Writing needs its own grant. Ask in a chat ("make a folder reports in
~/Work/notes on mac and write the summary there"): Prophet asks with
`request_folder` and `write`, and the card says **Prophet asks to write in
a folder**; Allow writing or Deny. A folder granted for writing may be
read too. In it Prophet's chat may `make_folder`, `write_file` (a new
text file; an existing one only with `replace`, whole) and `edit_file`
(one exact piece of a file, found exactly once, becomes another). Nothing
deletes or moves a file, and nothing is written inside `.git`, `.hg` or
`.svn`. Before a file is changed the node keeps its old version in
`~/.local/share/prophet-node/history/<when>/` (the last 500), so any change
can be taken back by hand. The Nodes page shows each folder as "read" or
"read and write", with Read only and Revoke. An agent writes only with
Edit agent → "Write files on nodes"; in a shadow-mode case it writes
nothing. Every call is in the run's trace. Nodes from before 04.11.2026
cannot write: update them.

### Folders in memory

On the Nodes page a granted folder has a memory choice: **Not in memory**,
**Memory: everywhere** or **Memory: <project>**. A folder in memory has the
text of its files copied into Prophet's memory (in the core's database), so
`search_memory` finds them by meaning and by words, like notes and chat
answers. Only text files are taken (Markdown, plain text, reStructuredText,
HTML read as text, code and configuration) and PDF and Word (.docx)
documents, whose text the node takes out (pypdf; a .docx is parsed for its
paragraphs and table rows, no OCR); chats and General tasks read documents
the same way. Other binary files, secrets and
everything the node never gives out are left out, as for any read. The
folder is read again every 10 minutes and when you change the choice; a
file is read again only when it changed, a file gone from the folder is
forgotten, and so is the whole folder once you take it out of memory or
revoke it. Each read is in the trace of the "Memory index" chat; the row
shows how many files are in memory and when they were read. Memory: <project>
keeps them to that project's chats and tasks (the main chat sees them too).
Nodes from before 04.11.2026 report no change times, so a file whose size
stays the same is not read again: update them. PDF and Word files are not
read yet.

Prophet's own help (`src/prophet/help/`, shipped with the core) is always
in memory, global and confirmed, so a chat can answer "how do I connect a
machine?" from it.

### Facts in memory

**Memory** (menu, under Knowledge) keeps short lasting facts, one sentence
each, for everywhere or one project. Add your own (confirmed at once, or
"remember …" in a chat: the `remember` tool, only in the owner's chats; `forget_fact`
undoes it). With **Memory** on (one switch for proposals, links and the night
tidy; on unless the owner switches it off): after each new chat answer, each
finished task and each new text a client sends as news (scope `memory`), the model of the role **Memory: proposes facts** (Settings →
Models; the default model if none) reads it with the known facts near it and
proposes new ones. Nothing proposed counts until you confirm it; you may edit
or reject it first, and a proposal may replace an older fact. Code checks
every proposal (one sentence, at most 300 characters, at most 3 per text, a
replaced fact must be one it was shown) and never proposes a rejected fact
again. Each call is in the trace of the "Memory index" chat; `search_memory`
ranks confirmed facts higher and marks proposed ones.

A fact may carry two days. **Remind on**: on that day the indexer tells the
owner once in Telegram and the Memory page lists it under Reminders until the
owner presses Done (a new day is told again). **Holds until**: after that
day `search_memory` no longer finds the fact. The Memory role may fill both
when the text names a day, counted from the text's date; code accepts only
YYYY-MM-DD from a year back to ten years ahead.

### Tidying facts

With **Memory** on (the switch on the Memory page, on by default; also **Tidy now**),
the Memory role reads each confirmed fact not read yet with up to five
confirmed facts within cosine distance 0.3 of it, in the same place
(`tidy.py`). Repeats come back as one proposed fact that replaces all of
them once confirmed (`merges`); contradictions wait under Contradictions
until the owner keeps one fact or says both hold. Code checks the answer
(only the group's numbers, at most two merges and two contradictions per
group) and never offers the same contradiction twice. Night is 2–6 o'clock
in the owner's time zone (Settings → Time zone); every call is traced in the "Memory index" chat.

### Search check

The Memory page's **Search check** holds questions with a piece of text the
right result must contain. A run (`memory_check.py`) embeds each question
once and searches with it at thresholds 0.30–0.70 of search by meaning,
counting the questions whose text is among the first five results; it also
shows what words alone find. The owner picks the threshold from the counts
(`PUT /api/settings/memory-distance`, default 0.5) and search uses it. Runs
are traced in the "Memory index" chat.

### Things and links in memory

With **Memory** on (Memory page), the Memory role
reads each confirmed fact and names the things it is about and the links it
states, for example "Acme — supplier of — Northwind". Nothing is typed in code:
a thing is a name, other names and a free label, a link three short texts;
code checks the answer (at most 6 things and 6 links per fact, a known thing
only by a number it was shown) and keeps a link only while its fact is
confirmed. A question that names a thing by any of its names gets its links
and facts from `search_memory` under `things`. Under **Things** you rename,
give other names, merge or delete.

The **Soul** page shows them as a 3D graph: things tied more to each other
than to the rest form sectors (keys 1–9 fly to one, 0 shows all), search by
any name (`/`), free flight (drag, wheel, WASD, Q/E), a soft highlight on
hover that fades step by step along the links, and a timeline that plays
memory growing. **View** sets the labels on screen, highlight levels, flight
speed and idle spin, kept in that browser. It only reads memory. Its script
(three.js inside, `src/prophet/web/soul.js`) is built by `make soul` and
loaded only when the page opens.

### Plugin servers on a node

A plugin's server (Settings → Plugins) can run on a node instead of on its
own. List it in the node's config under `plugins`, by the plugin's id, and
restart the node:

```json
"plugins": {
  "hello": {"command": "python3", "args": ["/path/to/Prophet/examples/plugin/server.py"]},
  "voice": {"command": "uvx", "args": ["--from", "git+https://github.com/<owner>/voice@v1", "voice"],
            "env": {"GROQ_API_KEY": "…"}, "cwd": "~/voice"}
}
```

The node starts these servers when it connects to the core and stops them
when the owner switches the plugin off in Omniscient, or 30 seconds after
the core is gone (a restart of the core is shorter). A server that exits is
started again, waiting up to a minute between tries. A plugin the core does
not know yet runs too, so the owner can add it; to stop one
for good, take it out of the config. The server gets the core's address in
`PROPHET_URL` and the GitHub token of its repository's owner, as MCP
servers do; its secrets stay in the node's config. Its output goes to the
node's log. Settings → Plugins shows which node runs it (`server on mac`).
The node can be the same machine as the core. Stopping a plugin, or the
node itself (`prophet-node service restart`), ends the server's whole process
group, so a child such as the python of `uv run` does not keep its port.
A server that was not running when you added the plugin missed its key:
press **New key** there once it runs.

### Updating a node

A node whose code differs from the core's is amber on Live and shows "An
older prophet-node runs here" under Nodes. On that machine run
`curl -fsSL http://<core>:8770/node/install | sh` (no code): it installs
the core's version and restarts the service. A node new enough has an
**Update** button there instead: pressing it makes the node install the
package this core serves and restart (as a service; run by hand, restart
it yourself). The core never updates a node by itself, and no model or
agent can press Update.

### The node's folder: ~/Prophet

What a node keeps for the owner to see is in one folder, `~/Prophet`
(`PROPHET_NODE_HOME` to move it): `Files` (the MCP servers' shared folder;
the node gives every server it starts `PROPHET_FILES` pointing there unless
the server's env sets its own), `Plugins` (clones of plugins from GitHub;
never given out by the file tools or writable by a command, since the node
runs them), `Telegram` and `Uploads` (the core's defaults), and `SearXNG` for
a self-hosted search engine. Older nodes used `~/prophet-files` and
`~/plugins`: on start the node moves them in (into a folder already there,
nothing overwritten; a name in both stays behind), deletes the moved plugin
clones' `.venv` (uv makes it again), and lists the moves in its hello, so the
core rewrites the grants and command rules on those paths. The node's own
data (`~/.local/share/prophet-node`), the sandbox's packages and the config
stay hidden where they were.

### Moving a node from a clone to the package

A machine that ran `prophet-node` from a clone of this repository (in a
terminal, tmux or a hand-made systemd unit):

1. Stop the old node: Ctrl+C in its terminal, or
   `sudo systemctl disable --now prophet-node` for a system unit (the
   install refuses to add a second node next to a running system unit).
2. In Omniscient, Nodes → Connect a machine with the **same name** (for
   example `gpu`). Joining again under the same name keeps the node's
   tools and which of them are allowed; only its token changes.
3. On the machine, as the user that owns `~/.config/prophet-node/`:
   `curl -fsSL http://<core>:8770/node/install | sh -s -- <code>`. The
   config keeps its `mcp_servers`. Delete an old `clickhouse` section:
   databases are Sources now.
4. Check Nodes: online, no "older prophet-node". The clone can then go.

## ClickHouse: SQL with evidence

A ClickHouse source gives the agents a tool `query_<name>`: one
`SELECT` per call. Every query and its result are kept in the core
(Queries in Omniscient): the SQL, the columns, up to 500 rows and a
SHA-256 of the whole result. The model sees the first 25 rows and the
query number, and cites it in the answer ("query #12"), which links to
the evidence. Re-check runs the same SQL on the same node again
and says whether the result is still the same.

Read-only is enforced by ClickHouse, not by the model or the node. Create
a user for Prophet once, as a ClickHouse admin (adjust the database list):

```sql
CREATE SETTINGS PROFILE prophet_ro SETTINGS
    readonly = 2 CONST,                       -- reads only; the node may set limits
    max_execution_time = 120 MAX 600,         -- seconds per query
    max_result_rows = 10000 MAX 100000;       -- more rows is an error, not a cut
CREATE USER prophet_ro IDENTIFIED BY '<a long random password>'
    SETTINGS PROFILE prophet_ro;
GRANT SELECT ON analytics.* TO prophet_ro;
```

Then add it as a source in Omniscient (Sources → Add a source): a name
(`cdr`), what it holds, the address, the user, the password and the node
that runs its queries (the machine that can reach ClickHouse). The agents
get a tool `query_<name>`; Test checks that the node reaches it as a
read-only user. The password is stored in the core encrypted with a key
in `~/.config/prophet/secret.key` (`PROPHET_KEY_FILE`), which the core
creates on first use: the database and its backups hold only
ciphertext. Move this file with the core, or enter the passwords again.
For each query the core sends the connection to the node, which keeps it
in memory only.

The node asks ClickHouse for the user's `readonly` setting (from
`system.settings`, so old servers such as 19.17 work too) before the
first query and refuses unless it is 2, so a user that can write never
runs one. Full results are kept on the node in
`~/.local/share/prophet-node/results/`. (A `clickhouse` section in the
node's own config, the older way, is no longer used: add the database as
a source and delete the section.)

## PostgreSQL

A PostgreSQL database can be a source too (Sources → Add a source, type
PostgreSQL). The address is `postgresql://host:5432/database`, with the
user and the password in their own fields, never in the address. Create a
role that can only read, as a PostgreSQL admin (adjust the schemas):

```sql
CREATE ROLE prophet_ro LOGIN PASSWORD '<a long random password>';
GRANT CONNECT ON DATABASE billing TO prophet_ro;
GRANT USAGE ON SCHEMA public TO prophet_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO prophet_ro;
```

Before the first query the node refuses a superuser, a role that may use
server files or programs, and a role that may INSERT, UPDATE, DELETE or
TRUNCATE any table. Every query is one unnamed statement in a read-only
transaction that is rolled back, with `statement_timeout` set to the
source's max time by `SET LOCAL`. Nothing depends on session state, so a
server behind pgbouncer in transaction pooling works too. The node needs prophet-node from this release or
later; an older one answers "cannot run postgres queries: update
prophet-node".

## Files in a folder

A folder of CSV, Excel (.xlsx), Parquet or JSON files on a node can be a
source (Sources → Add a source, type Files in a folder). The folder must be
granted to Prophet for reading (from a chat); the address is its path, such
as `~/Data/sales`, and there is no user or password. Each file, and each
file one folder down, is a table in schema `main` named from the file;
each Excel sheet is a table; `main._files` lists them and the files that
could not be read. The node loads them into a DuckDB database of its own
(`~/.local/share/prophet-node/filesql/`), again whenever a file changes,
and runs every query on it read-only with file access off and the
configuration locked, so a query reads nothing else and writes nothing.
DuckDB has no wheel for 32-bit ARM; such a node does not offer this type.

## MS SQL Server

A Microsoft SQL Server database (2008 R2 or later) can be a source too
(Sources → Add a source, type MS SQL Server). The address is
`mssql://host:1433/database`, or `mssql://host/INSTANCE/database` for a
named instance that SQL Server Browser announces; the user and the
password go in their own fields. The node talks to the server with
pymssql, whose wheel carries FreeTDS: nothing else to install. If the
login fails on TLS (an old server, such as 2008 R2 without updates, and
the node's newer OpenSSL), add `?encryption=off` on a trusted network;
`?encryption=require` asks for encryption always.

Create a login and a user that can only read, as an admin (adjust the
database):

```sql
CREATE LOGIN prophet_ro WITH PASSWORD = '<a long random password>', CHECK_POLICY = ON;
USE billing;
CREATE USER prophet_ro FOR LOGIN prophet_ro;
EXEC sp_addrolemember 'db_datareader', 'prophet_ro';  -- or GRANT SELECT ON SCHEMA::dbo
```

The server must allow SQL Server logins (mixed authentication) and TCP.
Before the first query the node refuses a sysadmin or CONTROL SERVER
login, a db_owner and a user that may ALTER, INSERT, UPDATE or DELETE in
the database or in any table or view. SQL Server has no read-only
transaction and runs several statements in one batch without `;`, so
the node also checks the text: one SELECT or WITH ... SELECT, no `;`, and
outside strings, comments and `[names]` no word that writes, runs code or
ends the transaction (INSERT, EXEC, INTO, SET, DECLARE, COMMIT, ...); a
column with such a name goes in brackets. Every query runs in a
transaction that is rolled back, with the source's max time as the query
timeout and `LOCK_TIMEOUT`. A second result set is an error.

## Skills

A skill is the method an agent follows, as short rules in its prompt. It
never changes what an agent may do: tools and permissions stay in code.
Skills are edited under Skills in Omniscient, and every save of the text
is a new version that can be put back in use.

There are three kinds:

- **Knowledge**, a tree from general to specific (analyst → sales
  analyst → the sales database → one shop's analyst), at most four levels. A step gets
  the skill and every skill above it. The planner picks the skills for each
  check from the catalog: one, or two from different fields when a step
  needs both (calls and finance); a skill two branches share comes once. A
  project can set up to two skills of its own, used when the plan names none.
- **How to do a step**, one for each kind: plan, check, helper, review,
  report, and for one kind of task (Analysis or General) or both. The
  first ones are `planner-analyst`, `checker-analyst`, `reviewer-analyst`
  and `report-writer-analyst`.
- **How to use a source**, given to steps that may query a source of that
  kind (ClickHouse, PostgreSQL, MS SQL Server).

A skill can be limited to one project. Facts about the data belong in the
project memory, which wins over a skill. Long help goes in a skill's
reference, which an agent opens with `read_skill` only when it needs it.
Each task step records the skills and versions it got.

Prophet ships standard skills as files in `src/prophet/standard_skills/`:
knowledge (assistant, researcher → conversation-review, writer, operator,
monitor, analyst → events-over-time and text-analyst, code-reader), the
SQL dialects (clickhouse-sql, postgres-sql, mssql-sql) and the step skills of both
task kinds. Skills → Add standard skills adds the ones this install does
not have, by name; a skill with the same name is never changed, so your
edits stay. None of them is about one company or field.

Your own skills come in the same way: drop skill files, or folders of them,
on the Skills page (or use Import files). A skill file is the format of the
standard skills: `name`, `axis`, `parent`, `role`, `source_kind`,
`task_kind` and `summary` between `---` lines, then the method. An Agent
Skills folder works too: its `SKILL.md` (with `name` and `description`)
is the skill and the other text files in the folder become its reference.
A name that is here already is never changed; the page lists what was not
added and why. A skill added by any of these ways is marked new until you
open it.

## Task kinds

A task is **Analysis** or **General**; Settings → Task kinds shows both.

- **Analysis** answers questions about numbers and periods from the data
  sources: a plan of checks, SQL with saved queries, the step judge, a
  review and a report. Code re-checks the numbers.
- **General** works over text given in the goal (meetings, notes, a
  document). Code cuts the text into parts, sizes each step to the model's
  context, lets a step read only its own parts, checks every quote word for
  word and lists under the report what no step looked at.
- **Auto** lets code choose: Analysis when the project has data sources and
  the goal asks about numbers or periods, General otherwise.

A project's Edit sets the kind its new tasks get (Analysis until changed);
New task can name another, and a finished task can be restarted as the
other kind. The API, MCP and Prophet's `start_task` take an optional `kind`.

A restart of the core leaves a running task **interrupted**: Resume drives it
again (finished steps are kept, the working step goes on from its last saved
model step); Cancel ends it with every run it still has, helpers included.

## Goals

A goal is a long question in a project, such as "what predicts that a
customer leaves this month". Start one on the Goals page with two periods: the search
period and the period held out for the judge. One goal is open at a time, and
only you close it.

1. A passport task over the search period collects the tables, volumes, base
   rates and the event's definition. Checks start once it is ready.
2. Hypotheses are your theories ("Add theory") or the generator's ("Generate
   hypotheses"). Each has its prediction fixed before any check.
3. "Check" starts a search task over the search period. A query whose dates
   reach the held-out days is refused in code. The report ends with
   `Outcome: supported`, `not supported` or `cannot test`.
4. Only a supported hypothesis is judged: a task that tests the same
   prediction once on the held-out days. Its level is 0.05 divided by the
   goal's number of tests so far, counted in code.
5. The code sets the status on the board. A "confirmed" that the code checks
   fault becomes "cannot test", with the findings.

Nothing starts on its own yet: each check and each round of the generator is
a click. Pause stops new checks; running ones finish. The project's chat gets
a short message for the passport and for every verdict.

## Clients: plugins and other models

A client is a program that talks to Prophet for you: a voice plugin,
another model (Claude, an agent) over MCP, a script. Clients live in their
own repositories; the core knows nothing about what a client does. Nodes
are the other way round: Prophet calls their tools.

1. In Omniscient, Settings → Clients → New key. Name the client (it shows
   in the chats as `client:<name>` next to what it sends) and pick its
   scopes:
   - `chat`: send messages to the general or a project's chat, read them,
     answer Prophet's questions, cancel a chat run;
   - `tasks`: start tasks, read their status and report, cancel them;
   - `goals`: start goals and read their hypotheses;
   - `memory`: put texts into long-term memory (a messenger's messages,
     mail) and take its own texts out again.

   The key (`pk_…`) is shown once; the core keeps only its SHA-256.
   Revoke shuts the client out at its next request.
2. A key never opens the owner's API (`/api/…`, the browser's cookie):
   settings, sources, models, machines, approvals and the vault stay
   yours. A client cannot approve an agent's call or switch a tool on.
   Everything it starts is traced like your own work.
3. The client sends `Authorization: Bearer <key>`:
   - `/api/v1` is the HTTP API (scope in brackets). `GET me` (the key's
     name and scopes), `GET projects`; `POST chat` `{"text", "project"?}` →
     `{"run_id"}`, `GET runs/{id}?wait=60` (status, answer, open
     questions), `POST runs/{id}/cancel`, `GET messages?project=&limit=`,
     `GET questions`, `POST questions/{id}/answer` `{"text"}` [chat];
     `POST tasks` `{"goal", "project"?, "kind"?}`, `GET tasks/{id}`,
     `POST tasks/{id}/cancel` [tasks]; `POST goals` `{"project", "goal",
     "search", "holdout", "criterion"?}`, `GET goals/{id}` [goals]. A
     project is named by its name or number; none is the general chat.
     `POST memory` `{"key", "text", "title"?, "happened_at"?, "project"?,
     "news"?}` → `{"key", "changed"}` and `DELETE memory?key=` or
     `?prefix=` → `{"forgotten"}` [memory]: the client's own texts, each
     under its own key (letters, digits, `. _ : / @ -`, up to 200; the same
     key replaces the text), at most 100 000 characters, dated by
     `happened_at` (ISO with a time zone; now if left out). They are found
     by `search_memory` like a chat answer. With `"news": true` (the
     default) the Memory role also reads them for facts, when proposals
     are on; send old history with `"news": false` so that it is only
     searched. Revoking the key takes its texts out of memory.
     Refusals answer `{"detail"}` with 403 (scope), 404, 409 or 422.
     The full schema is at `/openapi.json`.
   - `GET /api/v1/events` [chat] is a Server-Sent Events stream: one open
     connection, and the core writes each event as it happens:
     `message` (a new message in any chat, including task cards and
     reports) and `question` (Prophet asks you something). With `?run=<id>`
     also `step` (each model or tool call of that run) and `run` (its
     status when it changes), and the stream ends with the run; it starts
     at the run's beginning, so nothing is lost between `POST chat` and
     connecting. Reconnect with the last event's id in `Last-Event-ID` to
     go on where you were. A voice plugin: `POST chat`, then listen to
     `events?run=`, say the steps briefly and the answer in full.
   - `/mcp` is Prophet as an MCP server (Streamable HTTP). Tools:
     `prophet_projects`, `prophet_chat` (sends and waits up to 120 s for
     the answer), `prophet_run`, `prophet_messages`, `prophet_questions`,
     `prophet_answer`, `prophet_cancel_run`, `prophet_start_task`,
     `prophet_task`, `prophet_cancel_task`, `prophet_start_goal`,
     `prophet_goal`. For example, in an MCP client's config:
     `{"type": "http", "url": "http://<core>:8770/mcp", "headers": {"Authorization": "Bearer pk_…"}}`.

The core has no open port to the internet: clients reach it on the LAN or
over ZeroTier. To write a plugin, run your own core (`make dev`), make a
key there and point the plugin at it; nothing in this repository changes.

### Plugins in Omniscient

A plugin is a client that also adds to Omniscient: a button by the message
field, a page in the menu, a section in Settings, its own settings. It lives
in its own repository, often with a small server of its own, and describes
itself in a manifest, `prophet-plugin.json`, in the folder with its script:

```json
{"id": "voice", "name": "Voice", "version": "0.1.0", "api_version": 1,
 "description": "Talk to Prophet with your voice", "homepage": "https://…",
 "scopes": ["chat"], "script": "/omniscient.js", "connect": "/prophet/connect",
 "settings": {"type": "object", "properties": {
   "language": {"type": "string", "enum": ["ru", "en"], "default": "ru", "title": "Language"}}}}
```

- `id`: lowercase letters, digits and dashes; it is also the name of the
  plugin's client key and channel (`client:voice`).
- `api_version`: the version of Omniscient's plugin API it needs (now 1).
- `scopes`: the key's scopes, as for any client (none: no key).
- `script`: an ES module Omniscient loads; it runs with the owner's rights.
- `connect`: where Omniscient hands the plugin its key once:
  `POST {"prophet": "<core address>", "key": "pk_…"}`. Without it, the
  key is shown once to copy.
- `settings`: a JSON Schema object of string, number, integer and boolean
  settings (`title`, `description`, `default`, `enum`, `minimum`,
  `maximum`, `maxLength`); no secrets: those stay on the plugin's machine.

The owner adds it in Settings → Plugins by its folder on GitHub,
`https://github.com/<owner>/<repo>` (the root of the default branch) or
`https://github.com/<owner>/<repo>/tree/<branch or tag>/<folder>`, and the
node that installs it. The core reads `raw.githubusercontent.com`, with the
GitHub token of the repository's owner (Settings → GitHub) when there is
one, so private repositories work too. The node clones the repository into
`~/Prophet/Plugins/<id>` at the approved commit and runs the manifest's `run`
command there while the plugin is on; its secrets stay in the node's config
(`"plugins": {"<id>": {"env": {…}}}`). The clone moves only when the owner
approves a new version and goes when the plugin is removed. The server's
address is the manifest's `server` (its key goes there).
Prophet shows what the plugin asks for, checks the manifest in code and
keeps it with a copy of the script and its SHA-256. Every day (Settings →
Plugins, "Look for new versions every … minutes"; 0 never) the core reads
the sources of the plugins that are on again. A changed manifest or script
waits as "new version" until the owner approves it, and until then the
approved copy is the one in use. A new version puts a dot by Settings in the
menu and by Plugins; "Later" takes the dot away until another version comes.
Switching a plugin off or removing it (which revokes its key) is one click.
Plugins added before, by their server's address, are still read by the
owner's browser there.

The owner changes a plugin's settings with its Settings button; the
plugin's server reads them with its key:
`GET /api/v1/plugin/settings` → `{"plugin", "enabled", "settings"}`.
Settings that no longer fit a newer manifest fall back to its defaults.

### Writing a plugin

The full contract (every manifest rule, what the server must do, the API,
a checklist) is [docs/plugins.md](docs/plugins.md).

`examples/plugin/` is a whole plugin to copy: a manifest, a script and a
small server with no dependencies. Add
`https://github.com/<owner>/<repo>/tree/main/examples/plugin` in
Settings → Plugins with your node (a private repository needs a GitHub
token for its owner in Settings → GitHub), or run its server by hand next to a dev core:

```
python3 examples/plugin/server.py --omniscient http://127.0.0.1:8770
```

Omniscient loads each enabled plugin's approved script once, when the page
opens (a change takes effect after a reload), imports it as an ES module
and calls its `activate(prophet)`. A script that throws shows "failed to
start" in Settings; the rest of the page keeps working. Open Omniscient with
`?safe` (`http://127.0.0.1:8770/?safe`) to load no plugin at all.

`prophet` is the plugin API, version 1:

| What | Does |
|---|---|
| `prophet.version`, `prophet.plugin` | `1`; `{name, version, address}` of this plugin |
| `prophet.ui.composerButton({icon, title, label, onClick})` | a button by the message field; icons `mic`, `wave`, `spark`, `plus`; returns `{button, remove}` |
| `prophet.ui.page({id, title, icon, render})` | a page of its own in the menu, under Plugins (the group shows only when a plugin has a page); `id` is lowercase letters, digits and dashes; `render(body)` fills it the first time it opens; icons as above plus `list`, `chart`, `puzzle`; returns `{section, body, open, remove}` |
| `prophet.ui.settingsSection({title, render})` | a section in Settings below Plugins; `render(body)` fills it; returns `{section, body, remove}` |
| `prophet.composer.text`, `.insert(text)`, `.send(text)` | the message field: read it, add text for the owner to send, or send as the owner |
| `prophet.on(event, fn)` | `sent {runId, text, project}`, `message {id, role, content, runId, taskId, project}`, `page {tab}`, `theme {dark}`, `settings {…}`; returns a function that stops it |
| `prophet.context()` | `{tab, project, dark}`; on a plugin's page `tab` is `plugin:<name>:<id>` |
| `prophet.settings()` | this plugin's settings now |
| `prophet.api(path, opts)` | the owner's API (`/api/…`), parsed JSON |

Use Omniscient's classes (`btn`, `input`, `hint`, the zinc colours) so a
plugin matches both themes. A plugin's server keeps its key and secrets on
its own machine and talks to `/api/v1` or `/mcp` like any client; only the
script runs in the page.
