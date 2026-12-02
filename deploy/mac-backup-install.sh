#!/usr/bin/env bash
# Run deploy/mac-backup-pull.sh every day at 09:00 on this Mac (launchd).
# A run missed while the Mac slept happens when it wakes.
#
#   deploy/mac-backup-install.sh <server-ssh-host>
#
# Remove with: launchctl bootout gui/$(id -u)/com.prophet.backup-pull
set -euo pipefail

host="${1:?usage: mac-backup-install.sh <server-ssh-host>}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
label=com.prophet.backup-pull
plist="$HOME/Library/LaunchAgents/${label}.plist"
logs="$HOME/Library/Logs/prophet-backup-pull.log"

ssh -o BatchMode=yes -o ConnectTimeout=10 "${host}" true \
  || { echo "cannot ssh to ${host} without a password; set up a key first (ssh-copy-id ${host})" >&2; exit 1; }

mkdir -p "$(dirname "${plist}")"
cat > "${plist}" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${label}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${repo}/deploy/mac-backup-pull.sh</string>
    <string>${host}</string>
  </array>
  <key>StartCalendarInterval</key>
  <dict><key>Hour</key><integer>9</integer><key>Minute</key><integer>0</integer></dict>
  <key>StandardOutPath</key><string>${logs}</string>
  <key>StandardErrorPath</key><string>${logs}</string>
</dict>
</plist>
PLIST

launchctl bootout "gui/$(id -u)/${label}" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "${plist}"
echo "installed: every day at 09:00 from ${host}, log ${logs}"
echo "first copy now:"
"${repo}/deploy/mac-backup-pull.sh" "${host}"
