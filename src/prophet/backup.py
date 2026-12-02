"""Database backups: `prophet backup` and `prophet restore`.

A backup is one `pg_dump` custom-format file plus a `.sha256` beside it.
It is written under a temporary name, checked with `pg_restore --list`
and only then renamed, so a half-written file never looks like a backup.

The database password, if the URL has one, goes to pg_dump through the
environment, never on the command line where `ps` would show it.
"""

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from psycopg.conninfo import conninfo_to_dict

NAME = re.compile(r"^prophet-\d{8}-\d{6}Z\.dump$")

# libpq keywords and the environment variables pg_dump reads them from.
_ENV = {
    "host": "PGHOST",
    "hostaddr": "PGHOSTADDR",
    "port": "PGPORT",
    "user": "PGUSER",
    "password": "PGPASSWORD",
    "dbname": "PGDATABASE",
    "sslmode": "PGSSLMODE",
}


class BackupError(Exception):
    pass


def _env(database_url: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    for key, value in conninfo_to_dict(database_url).items():
        if key not in _ENV:
            raise BackupError(f"unsupported connection parameter: {key}")
        env[_ENV[key]] = str(value)
    return env


def _tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise BackupError(f"{name} not found; install the PostgreSQL client tools")
    return path


def _run(args: list[str], env: dict[str, str]) -> str:
    # Fixed tools (pg_dump, pg_restore) with our own arguments; no shell.
    result = subprocess.run(args, env=env, capture_output=True, text=True, check=False)  # noqa: S603
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()[-3:]
        raise BackupError(f"{Path(args[0]).name} failed: " + " / ".join(tail))
    return result.stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backup(database_url: str, out_dir: Path, keep: int, now: datetime | None = None) -> Path:
    """Dump the database into out_dir, check it, keep the newest `keep`."""
    if keep < 1:
        raise BackupError("keep must be at least 1")
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%SZ")
    final = out_dir / f"prophet-{stamp}.dump"
    if final.exists():
        raise BackupError(f"{final.name} already exists")
    partial = out_dir / f".{final.name}.partial"
    env = _env(database_url)
    try:
        _run(
            [
                _tool("pg_dump"),
                "--format=custom",
                "--no-owner",
                "--no-privileges",
                f"--file={partial}",
            ],
            env,
        )
        _run([_tool("pg_restore"), "--list", str(partial)], env)
        digest = sha256(partial)
        os.chmod(partial, 0o600)
        partial.rename(final)
    finally:
        partial.unlink(missing_ok=True)
    side = final.with_name(final.name + ".sha256")
    side.write_text(f"{digest}  {final.name}\n")
    os.chmod(side, 0o600)
    prune(out_dir, keep)
    return final


def backups(out_dir: Path) -> list[Path]:
    """Finished backups in out_dir, oldest first (the name sorts by time)."""
    return sorted(p for p in out_dir.iterdir() if NAME.match(p.name))


def prune(out_dir: Path, keep: int) -> list[Path]:
    """Delete all but the newest `keep` backups. Touches only our own files."""
    old = backups(out_dir)[:-keep]
    for path in old:
        path.unlink()
        path.with_name(path.name + ".sha256").unlink(missing_ok=True)
    return old


def verify(dump: Path) -> None:
    """Check a backup against its .sha256 file."""
    side = dump.with_name(dump.name + ".sha256")
    if not side.exists():
        raise BackupError(f"{side.name} is missing")
    expected = side.read_text().split()[0]
    if sha256(dump) != expected:
        raise BackupError(f"{dump.name} does not match its checksum")


def restore(dump: Path, database_url: str) -> None:
    """Restore a backup into an empty database. Refuses any other.

    Extensions are not restored from the dump: only a superuser may create
    pgvector or comment on it, and a server's database user is not one. The
    target gets the extension first (deploy/setup.sh creates it as the
    superuser; here only when the user may), then everything else."""
    verify(dump)
    with psycopg.connect(database_url, autocommit=True) as conn:
        tables = conn.execute(
            "SELECT count(*) FROM pg_tables"
            " WHERE schemaname NOT IN ('pg_catalog', 'information_schema')"
        ).fetchone()[0]
        if tables:
            raise BackupError("the target database is not empty; restore only into a new one")
        try:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        except psycopg.Error:
            raise BackupError(
                "the target database has no vector extension and this user may not create it:"
                " run CREATE EXTENSION vector in it as the postgres superuser"
            ) from None
    env = _env(database_url)
    if "PGDATABASE" not in env:
        raise BackupError("the target URL must name a database")
    listing = _run([_tool("pg_restore"), "--list", str(dump)], env)
    # "2; 3079 16385 EXTENSION - vector" and "4478; 0 0 COMMENT - EXTENSION vector"
    keep = [
        line
        for line in listing.splitlines()
        if not re.search(r" (EXTENSION|COMMENT - EXTENSION) ", line)
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".list", delete=False) as f:
        f.write("\n".join(keep) + "\n")
    items = Path(f.name)
    try:
        _run(
            [
                _tool("pg_restore"),
                "--no-owner",
                "--no-privileges",
                "--exit-on-error",
                f"--use-list={items}",
                f"--dbname={env['PGDATABASE']}",
                str(dump),
            ],
            env,
        )
    finally:
        items.unlink(missing_ok=True)
