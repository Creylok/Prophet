"""Running prophet-node as a service of the user who installed it.

    prophet-node service install   # start now, at login/boot, and after a crash
    prophet-node service restart   # after an update; does nothing without a service
    prophet-node service remove

On macOS this is a launchd agent (~/Library/LaunchAgents), which starts
when the user logs in. On Linux it is a systemd user service
(~/.config/systemd/user); with "linger" on, it starts at boot without a
login, and install tries to turn linger on. The service runs
`prophet-node run` with the PATH of the shell that installed it, so
`uvx` for MCP servers is found. Nothing needs root.
"""

import getpass
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

LABEL = "com.prophet.node"
UNIT = "prophet-node.service"


def _exe() -> str:
    found = shutil.which("prophet-node")
    return str(Path(found or sys.argv[0]).absolute())


def _env() -> dict[str, str]:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    for key in ("PROPHET_NODE_CONFIG", "PROPHET_NODE_DATA"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def unit_path(system: str, home: Path) -> Path:
    if system == "Darwin":
        return home / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    if system == "Linux":
        return home / ".config" / "systemd" / "user" / UNIT
    raise SystemExit(f"no service for {system}: run `prophet-node run` yourself")


def unit_text(system: str, home: Path, exe: str, env: dict[str, str]) -> str:
    if system == "Darwin":
        log = escape(str(home / "Library" / "Logs" / "prophet-node.log"))
        variables = "".join(
            f"\n    <key>{escape(k)}</key><string>{escape(v)}</string>" for k, v in env.items()
        )
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array><string>{escape(exe)}</string><string>run</string></array>
  <key>EnvironmentVariables</key>
  <dict>{variables}
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict>
</plist>
"""
    lines = "".join(f'Environment="{k}={v}"\n' for k, v in env.items())
    return f"""[Unit]
Description=prophet-node: this machine's tools for the Prophet core
After=network-online.target
Wants=network-online.target

[Service]
ExecStart="{exe}" run
{lines}Restart=always
RestartSec=10

[Install]
WantedBy=default.target
"""


def _commands(system: str, action: str, path: Path) -> list[list[str]]:
    if system == "Darwin":
        domain = f"gui/{os.getuid()}"
        stop = ["launchctl", "bootout", domain, str(path)]
        start = ["launchctl", "bootstrap", domain, str(path)]
        return {"install": [stop, start], "restart": [stop, start], "remove": [stop]}[action]
    ctl = ["systemctl", "--user"]
    return {
        "install": [[*ctl, "daemon-reload"], [*ctl, "enable", UNIT], [*ctl, "restart", UNIT]],
        "restart": [[*ctl, "restart", UNIT]],
        "remove": [[*ctl, "disable", "--now", UNIT]],
    }[action]


def _run(cmd: list[str]) -> bool:
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    return done.returncode == 0


def service(action: str, *, system: str | None = None, home: Path | None = None, run=_run) -> str:
    """Install, restart or remove the service; returns what happened, for the user."""
    system = system or platform.system()
    home = home or Path.home()
    path = unit_path(system, home)
    if action == "install":
        if system == "Linux" and run(["systemctl", "is-active", "--quiet", UNIT]):
            raise SystemExit(
                "a system-wide prophet-node service already runs here: stop and disable it"
                " (sudo systemctl disable --now prophet-node) before installing this one"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(unit_text(system, home, _exe(), _env()))
    elif not path.exists():
        return "no prophet-node service on this machine"
    for cmd in _commands(system, action, path):
        if run(cmd) or "bootout" in cmd or "disable" in cmd:
            continue  # stopping a service that is not loaded fails; that is fine
        time.sleep(2)  # launchd may still be unloading the old one
        if not run(cmd):
            raise SystemExit(f"`{' '.join(cmd)}` failed: see {path}")
    if action == "remove":
        path.unlink(missing_ok=True)
        return "the prophet-node service is removed"
    note = ""
    if system == "Linux" and action == "install":
        if not run(["loginctl", "enable-linger", getpass.getuser()]):
            note = (
                "\nIt starts when you log in. To start it at boot without a login, run:"
                f" sudo loginctl enable-linger {getpass.getuser()}"
            )
    where = (
        "~/Library/Logs/prophet-node.log"
        if system == "Darwin"
        else "journalctl --user -u prophet-node -f"
    )
    verb = "runs as a service" if action == "install" else "is restarted"
    return f"prophet-node {verb} ({path}). Log: {where}{note}"
