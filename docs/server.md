# Running Prophet on a server

The Prophet core runs on one Linux machine (Ubuntu Server 24.04 or Debian),
installed from a clone of the `release` branch. Development and tests happen
on the Mac (README, Develop on the Mac); a server only runs tested releases.
Nodes are separate: any machine, the server too, joins as a node from Nodes in
Omniscient (README, Nodes).

What runs on the server, all as one normal user (not root):

| What | How |
|---|---|
| PostgreSQL with pgvector | the system's own, local socket, peer authentication (no password) |
| The core and Omniscient | `prophet.service` (systemd `--user`), port 8770 |
| Nightly backup at 03:30 | `prophet-backup.timer` into `~/prophet-backups`, the newest 14 |
| Looking for a new release, hourly | `prophet-release-check.timer`: `git fetch` of `release` |
| The owner's Update | `prophet-update.service`: `deploy/upgrade.sh` |
| Monitoring, when set up | `monitoring-prometheus.service` (127.0.0.1:9090) and `monitoring-grafana.service` (port 3000) |

The settings are in `~/.config/prophet/env`, the key that encrypts stored
passwords and tokens in `~/.config/prophet/secret.key`. Both stay on the
server and never go into the repository.

## A new server

1. Install Ubuntu Server 24.04 with OpenSSH, and a user with `sudo`. Give
   the machine a fixed address on the LAN (the router's DHCP reservation).
2. As that user:
   ```
   sudo apt-get install -y git
   git clone -b release https://github.com/Creylok/Prophet ~/prophet
   ~/prophet/deploy/setup.sh
   ```
   A private repository needs a read-only token for the clone: a
   fine-grained token with Contents: Read-only on this repository, kept by
   git (`git config --global credential.helper store`, then the first clone
   asks for it). The release check uses the same.
3. Set the Omniscient password (the script prints the command) and open
   `http://<server>:8770`.
4. Add the model servers under Models and join the nodes (Nodes → Connect a
   machine).

`setup.sh` is safe to run again; it never touches `~/.config/prophet/env`
once it exists.

## Moving Prophet to a new server

Everything Prophet knows is in its database plus `secret.key`. A move is a
fresh backup and the key, restored on the new machine before its core first
starts (a core that starts without the key makes a new one, and every stored
password and token must then be entered again).

1. On the old machine, stop the core so nothing changes after the backup,
   then make one:
   ```
   systemctl --user stop prophet            # a server
   uv run prophet backup --out ~/prophet-move   # with PROPHET_DATABASE_URL set
   ```
   On the Mac (`make dev`), stop `make dev` and run the backup with
   `PROPHET_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/prophet`.
   It needs the PostgreSQL client tools (`brew install libpq`).
2. Copy three files to the new server: the `.dump`, its `.sha256`, and
   `~/.config/prophet/secret.key`:
   ```
   ssh <server> 'mkdir -p -m 700 ~/.config/prophet ~/prophet-move'
   scp ~/prophet-move/prophet-<time>.dump* <server>:prophet-move/
   scp ~/.config/prophet/secret.key <server>:.config/prophet/
   ```
3. On the new server, from the clone of `release`:
   ```
   ~/prophet/deploy/setup.sh --restore ~/prophet-move/prophet-<time>.dump
   ```
   Before installing anything it checks that the backup, its checksum and
   the key are there. It restores into a new database, runs
   `prophet check-key` (the key must open every stored secret; if it does
   not, the core is not started and the script says what to do), then runs
   the migrations of a newer release, installs the services and starts the
   core. Sign in with the old password.
4. Point the nodes at the new core. On each node machine, in
   `~/.config/prophet-node/config.json`, change `"core"` to
   `http://<server>:8770` and restart the node (`prophet-node service
   install` restarts it). The node keeps its name, token, tools and grants,
   since they are in the restored database.
5. Point the other things at the new address: the Mac's backup copy
   (`deploy/mac-backup-install.sh <server>` again), Telegram needs nothing
   (the bot polls), clients and plugins use the new URL.
6. Keep the old machine's database until the new one has run for a while.

## Memory and Postgres

`setup.sh` sizes Postgres by the machine's RAM
(`/etc/postgresql/<version>/main/conf.d/prophet.conf`): shared buffers an
eighth of RAM (4 GB at most), the planner's cache half of it, `work_mem` and
`maintenance_work_mem` from RAM, 50 connections, SSD costs. Run it again
after changing the RAM.

The core's own memory is capped by systemd at `PROPHET_MEMORY_MAX` (an eighth
of RAM, 512 MB to 4 GB; `~/.config/prophet/env`), its database connections at
`PROPHET_DB_POOL` (10). After changing either, run `deploy/update.sh`. Heavy
work (models, embeddings, big SQL) still runs on nodes.

## Updates

Settings, Version shows a new release within an hour (**Check now** looks at
once: it starts `prophet-release-check.service`), with its CHANGELOG, and **Update to …** takes it (README, Releases). By hand: `git pull` in
`~/prophet` deploys through a git hook (`deploy/update.sh`). Logs:

```
journalctl --user -u prophet -f            # the core
cat ~/.local/state/prophet/update.log      # the last Update
```

## Backups

Every night at 03:30 into `~/prophet-backups` (README, Backups); the Mac
pulls copies. A backup by hand: `systemctl --user start prophet-backup`.
Restore only ever writes into a new, empty database.

## Monitoring

Prometheus keeps the history of every machine's load and Grafana draws it.
Both run as services of the same user, like the core: official builds at the
versions pinned in `deploy/monitoring/up.sh` (checked by sha256), in
`~/.local/share/monitoring`, with no root and no Docker.

1. In Omniscient, Settings, Telemetry, **Make a key**. Save it on the server
   as `~/.config/prophet/telemetry.key`.
2. On the server: `~/prophet/deploy/monitoring/up.sh`. It installs both,
   prints Grafana's admin password once (kept in
   `~/.config/monitoring/grafana.env`) and starts them.
3. Open `http://<server>:3000`: the home dashboard is Prophet / Machines
   (whether each machine is online, CPU, RAM, load, swap, GPUs with
   temperature and power, disks, network, the model servers).

What Prometheus reads:

- **The Prophet core**, `127.0.0.1:8770/metrics` with the key: every
  Prophet node (they report their load to the core every few seconds) and
  the model servers. A machine becomes visible by joining as a node.
- **Anything else**, one file per thing in `~/.config/monitoring/targets/`,
  picked up within a minute without a restart. For a machine that is not a
  node, run node_exporter on it and add, say, `home.yml`:
  ```
  - targets: ["192.168.1.20:9100"]
    labels: {machine: home}
  ```
  Grafana can then show it on a dashboard of your own (made in Grafana; it
  is kept in Grafana's data).

History is kept 90 days. Prometheus listens on this machine only; Grafana
on the LAN and ZeroTier, like Omniscient. Once `up.sh` has run, every deploy
(`deploy/update.sh`, so also Update in Settings) runs it again, so a release
that pins newer versions installs them. A new key in Settings stops the old
one: save the new one over the file. Logs:
`journalctl --user -u monitoring-prometheus` and `-u monitoring-grafana`.

## When the machine boots into another system

The core is down while the machine runs something else (Windows on a
dual-boot disk): nodes show the core offline and reconnect by themselves,
Telegram messages wait at Telegram, and a backup missed at 03:30 runs soon
after the server is back (`Persistent=true`).

## Network

Omniscient and the nodes use port 8770 (`PROPHET_HOST=0.0.0.0`): reachable
on the LAN and over ZeroTier, never forwarded to the internet. Every `/api`
route needs a sign-in. Nodes dial out to the core, so they need no open port.
