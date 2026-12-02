"""Schema migrations: numbered SQL files applied in order.

Each file `NNNN_name.sql` in `prophet/migrations` runs once, in its own
transaction, and is recorded in `schema_migrations` with a checksum. A
released migration is never edited: if the checksum of an applied file
changes, `migrate` refuses to run. Fix mistakes with a new migration.

The first file is `0090_baseline.sql`: the whole schema of 1.0.0. The 90
migrations that built it are in the archived repository Prophet_v2. A
database they built (it has migration 90) already has this schema, so the
baseline counts as applied there and only the migrations after it run.
"""

import hashlib
import re
from dataclasses import dataclass
from importlib import resources

import psycopg

_NAME = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")
_LOCK_KEY = 0x50524F50  # "PROP": one migrator at a time
BASELINE = 90


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode()).hexdigest()


def available() -> list[Migration]:
    found = []
    for entry in resources.files("prophet.migrations").iterdir():
        match = _NAME.match(entry.name)
        if match:
            found.append(Migration(int(match[1]), match[2], entry.read_text("utf-8")))
    found.sort(key=lambda m: m.version)
    versions = [m.version for m in found]
    if versions != list(range(BASELINE, BASELINE + len(found))):
        raise RuntimeError(f"migration numbers must be {BASELINE}..N without gaps: {versions}")
    return found


def latest_version() -> int:
    return available()[-1].version


def current_version(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT to_regclass('schema_migrations') IS NOT NULL").fetchone()
    if not row[0]:
        return 0
    row = conn.execute("SELECT coalesce(max(version), 0) FROM schema_migrations").fetchone()
    return row[0]


def pending(database_url: str) -> int:
    """How many migrations this code has that the database has not applied yet."""
    with psycopg.connect(database_url) as conn:
        have = current_version(conn)
    return sum(1 for m in available() if m.version > have)


def migrate(database_url: str) -> list[int]:
    """Apply pending migrations. Returns the versions applied."""
    applied_now = []
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK_KEY,))
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version integer PRIMARY KEY,"
                " name text NOT NULL,"
                " checksum text NOT NULL,"
                " applied_at timestamptz NOT NULL DEFAULT now())"
            )
            rows = conn.execute("SELECT version, name, checksum FROM schema_migrations").fetchall()
            done = {version: checksum for version, _, checksum in rows}
            names = {version: name for version, name, _ in rows}
            if done and BASELINE not in done:
                raise RuntimeError(
                    f"this database is at migration {max(done)}: update it to the last"
                    f" release of Prophet_v2 (migration {BASELINE}) first"
                )
            for migration in available():
                if migration.version == BASELINE and names.get(BASELINE, "baseline") != "baseline":
                    continue  # built by Prophet_v2's migrations: the same schema
                if migration.version in done:
                    if done[migration.version] != migration.checksum:
                        raise RuntimeError(
                            f"migration {migration.version} was edited after it was applied"
                        )
                    continue
                with conn.transaction():
                    conn.execute(migration.sql)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, checksum)"
                        " VALUES (%s, %s, %s)",
                        (migration.version, migration.name, migration.checksum),
                    )
                applied_now.append(migration.version)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_KEY,))
    return applied_now
