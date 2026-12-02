import psycopg
import pytest

from prophet import migrate as m


def test_numbers_start_at_the_baseline_and_have_no_gaps():
    versions = [x.version for x in m.available()]
    assert versions == list(range(m.BASELINE, m.BASELINE + len(versions)))
    assert m.available()[0].name == "baseline"


def test_applies_everything_then_nothing(database_url):
    assert m.pending(database_url) == len(m.available())
    assert m.migrate(database_url) == list(range(m.BASELINE, m.latest_version() + 1))
    assert m.pending(database_url) == 0
    assert m.migrate(database_url) == []
    with psycopg.connect(database_url) as conn:
        assert m.current_version(conn) == m.latest_version()


def test_pgvector_is_available(database_url):
    m.migrate(database_url)
    with psycopg.connect(database_url) as conn:
        row = conn.execute("SELECT '[1,2,3]'::vector <-> '[1,2,4]'::vector").fetchone()
    assert row[0] == pytest.approx(1.0)


def test_refuses_an_edited_migration(database_url):
    m.migrate(database_url)
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "UPDATE schema_migrations SET checksum = 'x' WHERE version = %s", (m.BASELINE,)
        )
    with pytest.raises(RuntimeError, match="edited"):
        m.migrate(database_url)


def test_unmigrated_database_is_version_zero(database_url):
    with psycopg.connect(database_url) as conn:
        assert m.current_version(conn) == 0


def test_fresh_install_gets_only_general_skills(database_url):
    m.migrate(database_url)
    with psycopg.connect(database_url) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM skills")}
    assert "analyst" in names and not any("telephony" in n for n in names)


def _as_built_by_prophet_v2(database_url, version):
    """A database Prophet_v2's migrations built: the schema, and their rows 1..version."""
    m.migrate(database_url)
    with psycopg.connect(database_url) as conn:
        conn.execute("DELETE FROM schema_migrations")
        for v in range(1, version + 1):
            conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, 'old')",
                (v, f"old_{v}"),
            )


def test_a_database_of_prophet_v2_counts_the_baseline_as_applied(database_url):
    _as_built_by_prophet_v2(database_url, m.BASELINE)
    assert m.pending(database_url) == m.latest_version() - m.BASELINE
    assert m.migrate(database_url) == list(range(m.BASELINE + 1, m.latest_version() + 1))
    assert m.migrate(database_url) == []


def test_an_older_database_of_prophet_v2_is_refused(database_url):
    _as_built_by_prophet_v2(database_url, m.BASELINE - 1)
    with pytest.raises(RuntimeError, match="last release of Prophet_v2"):
        m.migrate(database_url)
