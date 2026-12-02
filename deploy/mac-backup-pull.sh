#!/usr/bin/env bash
# Copy the server's nightly backups to this Mac and check every checksum.
#
#   deploy/mac-backup-pull.sh <server-ssh-host> [dest]
#
# Needs key-based SSH to the server (`ssh <server-ssh-host>` with no password).
# Keeps the newest 60 backups in dest (default ~/Backups/Prophet).
set -euo pipefail

host="${1:?usage: mac-backup-pull.sh <server-ssh-host> [dest]}"
dest="${2:-$HOME/Backups/Prophet}"
mkdir -p "${dest}"
chmod 700 "${dest}"

# Backups never change once written: never overwrite a copy already here.
rsync -a --ignore-existing --timeout=60 -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
  --include='prophet-*.dump' --include='prophet-*.dump.sha256' --exclude='*' \
  "${host}:prophet-backups/" "${dest}/"

cd "${dest}"
shopt -s nullglob
dumps=(prophet-*.dump)
if [ ${#dumps[@]} -eq 0 ]; then
  echo "prophet backup: nothing on ${host} yet" >&2
  exit 1
fi
for f in prophet-*.dump.sha256; do
  shasum -a 256 -c --quiet "${f}" || { echo "prophet backup: ${f%.sha256} is damaged" >&2; exit 1; }
done

# Oldest first by name; drop all but the newest 60.
old=$(( ${#dumps[@]} - 60 ))
for ((i = 0; i < old; i++)); do
  rm -f "${dumps[$i]}" "${dumps[$i]}.sha256"
done
kept=$(( ${#dumps[@]} < 60 ? ${#dumps[@]} : 60 ))
echo "prophet backup: ${kept} on this Mac, newest ${dumps[${#dumps[@]}-1]}"
