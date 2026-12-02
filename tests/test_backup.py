import shutil
import subprocess
import uuid
from datetime import UTC, datetime

import psycopg
import pytest
from conftest import ADMIN_URL
from psycopg.conninfo import make_conninfo

from prophet.backup import BackupError, backup, backups, restore, verify
from prophet.migrate import latest_version, migrate

pytestmark = pytest.mark.skipif(
    shutil.which("pg_dump") is None, reason="needs the PostgreSQL client tools"
)


@pytest.fixture
def empty_url():
    name = f"prophet_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield make_conninfo(ADMIN_URL, dbname=name)
    finally:
        with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def at(day):
    return datetime(2026, 10, day, 3, 30, tzinfo=UTC)


def test_backup_restores_into_a_new_database(database_url, empty_url, tmp_path):
    migrate(database_url)
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, channel)"
            " VALUES (1, 'user', 'backup check', 'web')"
        )
    dump = backup(database_url, tmp_path, keep=3)
    assert dump.name.startswith("prophet-") and dump.stat().st_mode & 0o077 == 0
    verify(dump)

    restore(dump, empty_url)
    with psycopg.connect(empty_url) as conn:
        assert conn.execute("SELECT max(version) FROM schema_migrations").fetchone()[0] == (
            latest_version()
        )
        assert conn.execute("SELECT content FROM messages").fetchall() == [("backup check",)]


def test_a_server_user_restores_with_the_extension_made_by_the_superuser(database_url, tmp_path):
    """deploy/setup.sh: the database belongs to the server's user, who is no
    superuser; the postgres superuser made the vector extension beforehand."""
    migrate(database_url)
    dump = backup(database_url, tmp_path, keep=1)
    role, name = f"prophet_user_{uuid.uuid4().hex[:8]}", f"prophet_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f"CREATE ROLE {role} LOGIN PASSWORD 'pw'")
        admin.execute(f'CREATE DATABASE "{name}" OWNER {role}')
    try:
        url = make_conninfo(ADMIN_URL, dbname=name, user=role, password="pw")
        with pytest.raises(BackupError, match="no vector extension"):
            restore(dump, url)
        with psycopg.connect(make_conninfo(ADMIN_URL, dbname=name)) as conn:
            conn.execute("CREATE EXTENSION vector")
        restore(dump, url)  # the dump's COMMENT ON EXTENSION would need the owner
        with psycopg.connect(url) as conn:
            assert conn.execute("SELECT max(version) FROM schema_migrations").fetchone()[0] == (
                latest_version()
            )
    finally:
        with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            admin.execute(f"DROP ROLE IF EXISTS {role}")


def test_keeps_only_the_newest(database_url, tmp_path):
    migrate(database_url)
    (tmp_path / "notes.txt").write_text("not ours")
    for day in (20, 21, 22, 23):
        backup(database_url, tmp_path, keep=2, now=at(day))
    names = [p.name for p in backups(tmp_path)]
    assert names == ["prophet-20261022-033000Z.dump", "prophet-20261023-033000Z.dump"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "notes.txt",
        "prophet-20261022-033000Z.dump",
        "prophet-20261022-033000Z.dump.sha256",
        "prophet-20261023-033000Z.dump",
        "prophet-20261023-033000Z.dump.sha256",
    ]


def test_restore_refuses_a_database_with_tables(database_url, tmp_path):
    migrate(database_url)
    dump = backup(database_url, tmp_path, keep=1)
    with pytest.raises(BackupError, match="not empty"):
        restore(dump, database_url)


def test_restore_refuses_a_damaged_file(database_url, empty_url, tmp_path):
    migrate(database_url)
    dump = backup(database_url, tmp_path, keep=1)
    with dump.open("ab") as f:
        f.write(b"x")
    with pytest.raises(BackupError, match="checksum"):
        restore(dump, empty_url)


def test_failed_dump_leaves_nothing(tmp_path):
    missing = make_conninfo(ADMIN_URL, dbname=f"prophet_test_missing_{uuid.uuid4().hex[:8]}")
    with pytest.raises(BackupError, match="pg_dump failed"):
        backup(missing, tmp_path, keep=1)
    assert list(tmp_path.iterdir()) == []


def test_password_never_reaches_the_command_line(database_url, tmp_path, monkeypatch):
    migrate(database_url)
    password = psycopg.conninfo.conninfo_to_dict(database_url)["password"]
    seen = []
    real = subprocess.run

    def spy(args, **kwargs):
        seen.append(args)
        return real(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)
    backup(database_url, tmp_path, keep=1)
    # The program itself is left out: CI's password "postgres" is part of its
    # path (/usr/lib/postgresql/16/bin/pg_dump).
    assert seen and all(password not in " ".join(args[1:]) for args in seen)


def test_migrate_backs_up_first_only_when_something_is_pending(database_url, tmp_path, monkeypatch):
    from prophet.cli import main

    monkeypatch.setenv("PROPHET_DATABASE_URL", database_url)
    out = tmp_path / "backups"
    main(["migrate", "--backup-to", str(out)])  # a new database: tables come with the backup
    first = backups(out)
    assert len(first) == 1
    main(["migrate", "--backup-to", str(out)])  # nothing to apply: no new backup
    assert backups(out) == first
