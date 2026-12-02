#!/usr/bin/env bash
# One-time setup of the Prophet core on a Linux server (Ubuntu or Debian).
#
# Run as your normal user from a clone of the release branch:
#   git clone -b release https://github.com/Creylok/Prophet ~/prophet
#   ~/prophet/deploy/setup.sh                       # a new, empty Prophet
#   ~/prophet/deploy/setup.sh --restore <dump>      # move Prophet here from a backup
#
# --restore: copy the old machine's ~/.config/prophet/secret.key here first
# (mode 600). The backup goes into a new database, the key is checked against
# the secrets in it, and only then do migrations run and the core start.
#
# Postgres and the core's memory cap are sized by this machine's RAM. After
# this, every `git pull` in the clone deploys (deploy/update.sh), and so does
# Update in Settings, Version. Safe to run again (without --restore).
# docs/server.md has the whole procedure.
set -euo pipefail

usage() { echo "usage: $0 [--restore <prophet-*.dump>]" >&2; exit 2; }
dump=""
while [ $# -gt 0 ]; do
  case "$1" in
    --restore) [ $# -ge 2 ] || usage; dump="$(realpath "$2")"; shift 2 ;;
    *) usage ;;
  esac
done

repo="$(cd "$(dirname "$0")/.." && pwd)"
me="$(id -un)"
key=~/.config/prophet/secret.key

if [ -n "${dump}" ]; then
  # Everything that can stop a restore is checked before anything is installed.
  [ -f "${dump}" ] || { echo "no such backup: ${dump}" >&2; exit 1; }
  [ -f "${dump}.sha256" ] || { echo "${dump}.sha256 is missing: copy it with the backup" >&2; exit 1; }
  if [ ! -f "${key}" ]; then
    echo "${key} is missing. Copy it from the old machine first:" >&2
    echo "  mkdir -p ~/.config/prophet && chmod 700 ~/.config/prophet" >&2
    echo "  scp <old machine>:.config/prophet/secret.key ${key} && chmod 600 ${key}" >&2
    echo "Without it the core makes a new key and every stored password must be entered again." >&2
    exit 1
  fi
  chmod 600 "${key}"
fi

mib() { awk '/^MemTotal:/ { print int($2 / 1024) }' /proc/meminfo; }
clamp() { local v=$1; [ "$v" -lt "$2" ] && v=$2; [ "$v" -gt "$3" ] && v=$3; echo "$v"; }
ram="$(mib)"

echo "== packages"
sudo apt-get update -qq
sudo apt-get install -y -qq git curl rsync postgresql
pg="$(ls /usr/lib/postgresql | sort -n | tail -1)"
sudo apt-get install -y -qq "postgresql-${pg}-pgvector"

echo "== postgres sized for ${ram} MB of RAM"
sudo tee "/etc/postgresql/${pg}/main/conf.d/prophet.conf" >/dev/null <<CONF
# Written by deploy/setup.sh for a machine with ${ram} MB of RAM; run it
# again after changing the RAM.
shared_buffers = $(clamp $((ram / 8)) 128 4096)MB
effective_cache_size = $(clamp $((ram / 2)) 256 65536)MB
work_mem = $(clamp $((ram / 512)) 4 64)MB
maintenance_work_mem = $(clamp $((ram / 32)) 64 1024)MB
# The core's pool (PROPHET_DB_POOL, 10), its backups and a few psql sessions.
max_connections = 50
# An SSD: random reads cost about as much as sequential ones.
random_page_cost = 1.1
checkpoint_timeout = 15min
max_wal_size = 1GB
wal_compression = on
CONF
sudo systemctl restart postgresql

echo "== database (local socket, peer auth: no password to store)"
sudo -u postgres psql -qtc "SELECT 1 FROM pg_roles WHERE rolname = '${me}'" | grep -q 1 \
  || sudo -u postgres createuser "${me}"
if sudo -u postgres psql -qtc "SELECT 1 FROM pg_database WHERE datname = 'prophet'" | grep -q 1; then
  if [ -n "${dump}" ]; then
    tables="$(sudo -u postgres psql -qtA -d prophet -c \
      "SELECT count(*) FROM pg_tables WHERE schemaname NOT IN ('pg_catalog', 'information_schema')")"
    if [ "${tables}" != "0" ]; then
      echo "the database prophet already holds data; --restore only writes into a new one" >&2
      exit 1
    fi
  fi
else
  sudo -u postgres createdb -O "${me}" prophet
fi
# As the superuser: the restore and the migrations then find it in place.
sudo -u postgres psql -q -d prophet -c "CREATE EXTENSION IF NOT EXISTS vector"

echo "== settings"
mkdir -p ~/.config/prophet
chmod 700 ~/.config/prophet
# Written once: a re-run must not wipe a Telegram token added by hand.
if [ ! -f ~/.config/prophet/env ]; then
  cat > ~/.config/prophet/env <<ENV
PROPHET_DATABASE_URL=postgresql:///prophet?host=/var/run/postgresql
# Reachable from the LAN and ZeroTier; every /api route needs a sign-in.
PROPHET_HOST=0.0.0.0
PROPHET_PORT=8770
# The core's memory cap (systemd MemoryMax) and its database connections.
PROPHET_MEMORY_MAX=$(clamp $((ram / 8)) 512 4096)M
PROPHET_DB_POOL=10
# Telegram: set it up in Settings → Telegram. Or here: token from
# @BotFather, owner id from @userinfobot.
# PROPHET_TELEGRAM_TOKEN=
# PROPHET_TELEGRAM_OWNER_ID=
ENV
  chmod 600 ~/.config/prophet/env
fi

echo "== uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
(cd "${repo}" && uv sync --frozen --no-dev --quiet)

if [ -n "${dump}" ]; then
  echo "== restore $(basename "${dump}")"
  set -a
  # shellcheck disable=SC1090
  . ~/.config/prophet/env
  set +a
  (cd "${repo}" && uv run --no-sync prophet restore "${dump}" --into "${PROPHET_DATABASE_URL}")
  if ! (cd "${repo}" && PROPHET_KEY_FILE="${key}" uv run --no-sync prophet check-key); then
    echo "The core was not started. Put the right key at ${key} and run:" >&2
    echo "  cd ${repo} && uv run prophet check-key && deploy/update.sh" >&2
    exit 1
  fi
fi

echo "== services (units are installed by update.sh on every deploy)"
sudo loginctl enable-linger "${me}"

echo "== deploy on git pull"
git -C "${repo}" config core.hooksPath deploy/hooks

"${repo}/deploy/update.sh"

echo
if [ -z "${dump}" ]; then
  echo "Next: set the Omniscient password:"
  echo "  cd ${repo} && set -a && . ~/.config/prophet/env && set +a && uv run prophet set-password"
else
  echo "Prophet is back with its data; sign in with the old password."
fi
echo "Omniscient: http://$(hostname):8770"
