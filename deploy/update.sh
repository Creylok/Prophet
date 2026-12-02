#!/usr/bin/env bash
# Deploy the checked-out commit: dependencies, migrations, restart, health.
# Runs from the post-merge hook after `git pull` on the server, and from
# deploy/upgrade.sh (Update in Settings, Version).
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "${repo}"
export PATH="$HOME/.local/bin:$PATH"
set -a
# shellcheck disable=SC1090
. ~/.config/prophet/env
set +a

echo "prophet: deploying $(git rev-parse --short HEAD)"
uv sync --frozen --no-dev --quiet
# A release with new migrations backs the database up first: going back to the
# previous release is that release's tag plus this backup (README, Releases).
uv run --no-sync prophet migrate --backup-to ~/prophet-backups

# Units come from the repo, so a pull also updates them.
mkdir -p ~/.config/systemd/user
for unit in prophet.service prophet-backup.service prophet-backup.timer \
  prophet-release-check.service prophet-release-check.timer prophet-update.service; do
  sed -e "s|@REPO@|${repo}|g" -e "s|@MEMORY_MAX@|${PROPHET_MEMORY_MAX:-1G}|g" \
    "deploy/${unit}" > ~/.config/systemd/user/${unit}
done
systemctl --user daemon-reload
systemctl --user enable --quiet prophet prophet-backup.timer prophet-release-check.timer
systemctl --user start prophet-backup.timer prophet-release-check.timer
systemctl --user restart prophet
# Prometheus and Grafana follow the release once they were set up by hand.
if [ -f ~/.config/systemd/user/monitoring-prometheus.service ]; then
  deploy/monitoring/up.sh || echo "prophet: monitoring not updated; run deploy/monitoring/up.sh" >&2
fi

for _ in $(seq 30); do
  if curl -fsS "http://127.0.0.1:${PROPHET_PORT}/health" >/dev/null 2>&1; then
    echo "prophet: up, $(curl -fsS "http://127.0.0.1:${PROPHET_PORT}/health")"
    exit 0
  fi
  sleep 1
done
echo "prophet: not healthy after 30 s; see: journalctl --user -u prophet -n 50" >&2
exit 1
