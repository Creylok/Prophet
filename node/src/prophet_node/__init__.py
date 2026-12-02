"""prophet-node: the daemon that joins a machine to Prophet."""

import hashlib
from functools import cache
from pathlib import Path

HERE = Path(__file__).parent


@cache
def build_id() -> str:
    """A short digest of this package's code: the core compares it with the
    node package it serves, to show which machines run an older node."""
    digest = hashlib.sha256()
    for path in sorted(HERE.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]
