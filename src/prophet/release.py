"""New releases on a server, and the owner's Update button.

The core never goes out to the internet. A server installed by `deploy/`
runs a timer (`prophet-release-check`) that fetches the `release` branch into
the clone; this module only reads that clone with local git commands. The
owner's Update button starts `prophet-update.service`, which runs
`deploy/upgrade.sh` outside the core: it takes the release, backs up and
migrates (`deploy/update.sh`), restarts the core and goes back to the old
code when the new one fails and the schema did not change. The script writes
its state to `update.json`, which the page shows.

Only the owner's `/api/release/update` starts it; no model, agent or client
can (CLAUDE.md, rule 6). The owner's Check now (`/api/release/check`) starts the
timer's own `prophet-release-check.service` at once; the fetch still runs
outside the core.
"""

import json
import os
import re
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import prophet

BRANCH = "origin/release"
UNIT = "prophet-update.service"
CHECK_UNIT = "prophet-release-check.service"

_HEADING = re.compile(r"^## (.+)$", re.M)


def repo() -> Path:
    """The clone the core runs from (src/prophet/ is two levels below it)."""
    return Path(prophet.__file__).resolve().parents[2]


def state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(base) / "prophet"


def unit_file() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "systemd" / "user" / UNIT


def _git(where: Path, *args: str) -> str | None:
    """A local git command (never fetch or anything that goes out); None when it fails."""
    try:
        done = subprocess.run(  # noqa: S603 - fixed program, our own arguments
            ["git", "-C", str(where), *args],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def parse_version(text: str) -> tuple[int, ...] | None:
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", text.strip())
    return tuple(int(x) for x in match.groups()) if match else None


def notes(changelog: str, since: str) -> str:
    """The CHANGELOG sections of the releases after `since`, newest first, without Unreleased."""
    parts = _HEADING.split(changelog)
    # parts: [preamble, heading1, body1, heading2, body2, ...]
    out = []
    for heading, body in zip(parts[1::2], parts[2::2], strict=True):
        if heading.strip() == "Unreleased":
            continue
        if heading.strip() == since:
            break
        out.append(f"## {heading.strip()}\n\n{body.strip()}".strip())
    return "\n\n".join(out)


def available(where: Path, current: str) -> dict | None:
    """The release waiting on the `release` branch the timer fetched, newer than `current`."""
    head, target = _git(where, "rev-parse", "HEAD"), _git(where, "rev-parse", BRANCH)
    if not head or not target or head.strip() == target.strip():
        return None
    project = _git(where, "show", f"{BRANCH}:pyproject.toml")
    if project is None:
        return None
    try:
        version = tomllib.loads(project)["project"]["version"]
    except (tomllib.TOMLDecodeError, KeyError):
        return None
    new, now = parse_version(version), parse_version(current)
    if new is None or now is None or new <= now:
        return None
    changelog = _git(where, "show", f"{BRANCH}:CHANGELOG.md") or ""
    return {"version": version, "commit": target.strip()[:12], "notes": notes(changelog, current)}


def checked_at(where: Path) -> str | None:
    """When the timer last fetched the release branch."""
    fetched = where / ".git" / "FETCH_HEAD"
    if not fetched.exists():
        return None
    return datetime.fromtimestamp(fetched.stat().st_mtime, UTC).isoformat()


def update_status() -> dict | None:
    """What the last Update did, as deploy/upgrade.sh wrote it."""
    try:
        return json.loads((state_dir() / "update.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None


def info() -> dict:
    where = repo()
    deployed = (where / ".git").exists() and unit_file().exists()
    return {
        "version": prophet.__version__,
        "deployed": deployed,
        "available": available(where, prophet.__version__) if deployed else None,
        "checked_at": checked_at(where) if deployed else None,
        "update": update_status() if deployed else None,
    }


def start(unit: str = UNIT) -> None:
    """Start the update outside the core; it restarts the core when it is done.
    With CHECK_UNIT: look for a new release now instead of at the next hour."""
    subprocess.run(  # noqa: S603
        ["systemctl", "--user", "start", "--no-block", unit],  # noqa: S607
        check=True,
        capture_output=True,
        timeout=10,
    )
