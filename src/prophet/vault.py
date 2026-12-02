"""Encryption of stored secrets, such as a data source's password.

The key is a file next to the core's settings, outside the database, so a
copy of the database or a backup holds only ciphertext. The core creates
the key on first use (mode 600). Moving the core to another machine means
moving this file too; without it, stored passwords must be entered again.
"""

import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class VaultError(Exception):
    pass


class Vault:
    def __init__(self, key_file: Path):
        self.key_file = key_file
        self._fernet: Fernet | None = None

    def _key(self) -> Fernet:
        if self._fernet is None:
            if not self.key_file.exists():
                self.key_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                fd = os.open(self.key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(Fernet.generate_key())
            self._fernet = Fernet(self.key_file.read_bytes().strip())
        return self._fernet

    def encrypt(self, secret: str) -> bytes:
        return self._key().encrypt(secret.encode())

    def decrypt(self, token: bytes) -> str:
        try:
            return self._key().decrypt(bytes(token)).decode()
        except InvalidToken:
            raise VaultError(
                f"the stored password cannot be decrypted with {self.key_file}: enter it again"
            ) from None


def _secrets_in(value) -> list[str]:
    """Every "secret" string inside a setting's JSON value (Telegram, GitHub tokens)."""
    if isinstance(value, dict):
        found = [value["secret"]] if isinstance(value.get("secret"), str) else []
        return found + [s for v in value.values() for s in _secrets_in(v)]
    if isinstance(value, list):
        return [s for v in value for s in _secrets_in(v)]
    return []


def check_key(database_url: str, key_file: Path) -> tuple[int, int]:
    """How many stored secrets there are and how many this key opens.

    Used after restoring a backup on a new machine, before the core starts:
    the core would make a new key when the file is missing, and the secrets
    would stay unreadable. It never creates the key."""
    import psycopg

    if not key_file.exists():
        raise VaultError(f"{key_file} does not exist")
    try:
        fernet = Fernet(key_file.read_bytes().strip())
    except ValueError:
        raise VaultError(f"{key_file} is not a key") from None
    with psycopg.connect(database_url) as conn:
        tokens = [
            bytes(row[0])
            for table in ("sources", "llm_nodes")
            for row in conn.execute(f"SELECT secret FROM {table} WHERE secret IS NOT NULL")  # noqa: S608
        ]
        for (value,) in conn.execute("SELECT value FROM settings"):
            tokens += [s.encode() for s in _secrets_in(value)]
    opened = 0
    for token in tokens:
        try:
            fernet.decrypt(token)
            opened += 1
        except InvalidToken:
            pass
    return len(tokens), opened
