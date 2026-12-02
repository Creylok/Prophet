#!/usr/bin/env bash
# Fetch the release branch, so Omniscient can say that a new release waits.
# Runs from prophet-release-check.timer, outside the core: the core itself
# never goes out; it only reads this clone (src/prophet/release.py).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
git -C "${repo}" fetch --quiet origin release
