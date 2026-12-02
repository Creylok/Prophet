#!/usr/bin/env bash
# The owner's Update button in Omniscient (prophet-update.service).
#
# Takes the release the timer fetched, then deploy/update.sh: dependencies,
# a backup when there are new migrations, the migrations, restart, /health.
# If that fails and the release added no migrations (its last migration file
# is the same), it goes back to the code it came from. With new migrations
# it stays and says so: going back then needs the backup (README, Releases).
#
# Its state goes to update.json, which Omniscient reads.
set -uo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
state="${XDG_STATE_HOME:-$HOME/.local/state}/prophet"
mkdir -p "${state}"
log="${state}/update.log"
step="${PROPHET_UPDATE_STEP:-${repo}/deploy/update.sh}"  # tests use a stand-in
cd "${repo}"

version() { git show "$1:pyproject.toml" | sed -n 's/^version = "\(.*\)"$/\1/p' | head -1; }
migrations() { git ls-tree --name-only "$1" src/prophet/migrations/ | grep '\.sql$' | tail -1; }
status() {
  printf '{"state": "%s", "from": "%s", "to": "%s", "at": "%s", "note": "%s"}\n' \
    "$1" "${from}" "${to}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$2" > "${state}/update.json.part"
  mv "${state}/update.json.part" "${state}/update.json"
}

old="$(git rev-parse HEAD)"
from="$(version "${old}")"
to="$(version origin/release)"
: > "${log}"
status running "Taking ${to}"

# Hooks off: the post-merge hook would run update.sh a second time.
if ! git -c core.hooksPath=/dev/null merge --ff-only --quiet origin/release >> "${log}" 2>&1; then
  status failed "Could not take the release (local changes or another history); nothing changed. See ${log}"
  exit 1
fi
if "${step}" >> "${log}" 2>&1; then
  status done "Updated to ${to}"
  exit 0
fi

if [ "$(migrations "${old}")" = "$(migrations HEAD)" ]; then
  git -c core.hooksPath=/dev/null reset --quiet --hard "${old}" >> "${log}" 2>&1
  if "${step}" >> "${log}" 2>&1; then
    status rolled_back "${to} did not start; back on ${from}. See ${log}"
  else
    status failed "${to} did not start and ${from} did not start again. See ${log}"
  fi
  exit 1
fi
status failed "${to} applied new migrations and did not start; it stays. Going back needs the backup (README, Releases). See ${log}"
exit 1
