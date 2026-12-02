"""The key that encrypts stored secrets, and `prophet check-key` after a restore."""

import psycopg
import pytest
from cryptography.fernet import Fernet
from psycopg.types.json import Jsonb

from prophet.migrate import migrate
from prophet.vault import Vault, VaultError, check_key


def test_check_key_opens_what_the_key_encrypted(database_url, tmp_path):
    migrate(database_url)
    key = tmp_path / "secret.key"
    vault = Vault(key)
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO sources (name, kind, url, username, secret)"
            " VALUES ('sales', 'clickhouse', 'http://db:8123', 'ro', %s)",
            (vault.encrypt("pw"),),
        )
        token = vault.encrypt("123:abc").decode()
        conn.execute(
            "INSERT INTO settings (key, value) VALUES ('telegram', %s), ('github', %s)",
            (Jsonb({"secret": token, "hint": "…abc"}), Jsonb([{"value": {"secret": token}}])),
        )
    assert check_key(database_url, key) == (3, 3)

    other = tmp_path / "other.key"
    other.write_bytes(Fernet.generate_key())
    assert check_key(database_url, other) == (3, 0)

    missing = tmp_path / "missing.key"
    with pytest.raises(VaultError, match="does not exist"):
        check_key(database_url, missing)
    assert not missing.exists()  # never made, unlike the core's first start


def test_check_key_on_a_database_without_secrets(database_url, tmp_path):
    migrate(database_url)
    key = tmp_path / "secret.key"
    key.write_bytes(Fernet.generate_key())
    assert check_key(database_url, key) == (0, 0)
