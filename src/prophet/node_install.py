"""Installing prophet-node from the core.

The core serves the node package it runs itself, so a new machine needs no
clone and no access to the repository:

    curl -fsSL http://<core>:8770/node/install | sh -s -- <join code>

The script installs `uv` if it is missing, installs the node package from
the core as a uv tool, joins the machine with the code and runs the node as
a service of the user (`prophet_node/service.py`). Run without a code, it
updates the package and restarts the service. The wheel is
built here from the installed `prophet_node` package, in memory, with its
version marked by the package's build id; nothing is downloaded from
elsewhere apart from uv and the package's dependencies from PyPI.

Only code the core runs itself is served, and only when the owner asks: by
running the command on a machine, or by pressing Update at a node in
Omniscient (the node then installs this package itself, `prophet_node/update.py`;
owner's decision 2026-11-11). The core never updates a node on its own, no
model or agent can ask for it, and MCP servers come to a node from GitHub,
never from the core.
"""

import base64
import hashlib
import io
import shlex
import zipfile
from functools import cache
from importlib import metadata

import prophet_node

NAME = "prophet_node"
DIST = "prophet-node"
SCRIPT = "prophet-node = prophet_node.daemon:main"
# A fixed time inside the wheel, so the same code always gives the same bytes.
STAMP = (2026, 1, 1, 0, 0, 0)


def version() -> str:
    """The served version: the package's version plus its build id."""
    return f"{metadata.version(DIST)}+{prophet_node.build_id()}"


def wheel_name() -> str:
    return f"{NAME}-{version()}-py3-none-any.whl"


def _digest(data: bytes) -> str:
    raw = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return "sha256=" + raw.decode()


@cache
def wheel() -> bytes:
    """The node package as a wheel, built from the code this core runs."""
    info = f"{NAME}-{version()}.dist-info"
    requires = "".join(f"Requires-Dist: {r}\n" for r in metadata.requires(DIST) or [])
    files: dict[str, bytes] = {}
    for path in sorted(prophet_node.HERE.glob("*.py")):
        files[f"{NAME}/{path.name}"] = path.read_bytes()
    files[f"{info}/METADATA"] = (
        f"Metadata-Version: 2.1\nName: {DIST}\nVersion: {version()}\n"
        f"Requires-Python: >=3.12\n{requires}"
    ).encode()
    files[f"{info}/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: prophet\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    files[f"{info}/entry_points.txt"] = f"[console_scripts]\n{SCRIPT}\n".encode()
    record = "".join(f"{name},{_digest(data)},{len(data)}\n" for name, data in files.items())
    files[f"{info}/RECORD"] = (record + f"{info}/RECORD,,\n").encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(zipfile.ZipInfo(name, STAMP), data, zipfile.ZIP_DEFLATED)
    return out.getvalue()


def script(core: str) -> str:
    """The shell script behind `curl …/node/install | sh -s -- <code>`."""
    core = core.rstrip("/")
    url = f"{core}/node/{wheel_name()}"
    return f"""#!/bin/sh
# Installs prophet-node {version()} from the Prophet core at {core}
# and joins this machine with the code given as the first argument.
set -eu
CORE={shlex.quote(core)}
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv (https://docs.astral.sh/uv/)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  PATH="$HOME/.local/bin:$PATH"
fi
uv tool install --force --python 3.12 {shlex.quote(f"prophet-node @ {url}")}
PATH="$(uv tool dir --bin):$PATH"
# So that new terminals find prophet-node too (adds the uv tool folder to PATH).
uv tool update-shell >/dev/null 2>&1 || true
if [ "${{1:-}}" != "" ]; then
  prophet-node join "$CORE" "$1"
  echo
  prophet-node service install || echo "No service here: start the node with: prophet-node run"
else
  # An update: a node that runs as a service restarts on the new code.
  prophet-node service restart || true
  echo
  echo "Installed. A new machine joins with: prophet-node join $CORE <code>"
  echo "then: prophet-node service install"
fi
echo "(This terminal may not find prophet-node yet: open a new one.)"
"""
