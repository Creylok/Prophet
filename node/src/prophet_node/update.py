"""Updating this node from its core, when the owner presses Update in Omniscient.

The core names the package it serves (a file name, never a URL); the node
fetches it from the core it is joined to, installs it with uv as the
installer does (`curl …/node/install | sh`), and, when it runs as a service,
stops so that the service manager starts the new code. Run by hand, it
installs and says to restart.

Only the core's Update button calls this (owner's decision, 2026-11-11): no
model or agent has it, and it installs only the core's own node package.
"""

import asyncio
import os
import re
import shutil
from pathlib import Path

WHEEL = re.compile(r"prophet_node-[0-9A-Za-z.+_-]+-py3-none-any\.whl")
TIMEOUT = 600


class UpdateError(Exception):
    pass


def as_service() -> bool:
    """Whether a service manager runs this node and starts it again when it stops."""
    # systemd sets INVOCATION_ID for its services; launchd names the job.
    return bool(os.environ.get("INVOCATION_ID")) or (
        os.environ.get("XPC_SERVICE_NAME") == "com.prophet.node"
    )


def uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (Path.home() / ".local" / "bin" / "uv", Path.home() / ".cargo" / "bin" / "uv"):
        if candidate.is_file():
            return str(candidate)
    raise UpdateError("uv is not found on this machine: update it with the curl command")


def command(core: str, wheel: str) -> list[str]:
    if not WHEEL.fullmatch(wheel or ""):
        raise UpdateError(f"not a node package: {wheel!r}")
    url = f"{core.rstrip('/')}/node/{wheel}"
    return [uv(), "tool", "install", "--force", "--python", "3.12", f"prophet-node @ {url}"]


async def install(core: str, wheel: str) -> dict:
    """Install the package; returns what happened. The caller restarts the node."""
    proc = await asyncio.create_subprocess_exec(
        *command(core, wheel),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), TIMEOUT)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise UpdateError(f"the install took over {TIMEOUT} s") from None
    text = out.decode(errors="replace")[-2000:]
    if proc.returncode != 0:
        raise UpdateError(f"the install failed (exit {proc.returncode}):\n{text}")
    restart = as_service()
    return {
        "installed": wheel,
        "restart": restart,
        "note": "the node restarts on the new code"
        if restart
        else "installed; restart prophet-node on this machine to run the new code",
        "output": text,
    }
