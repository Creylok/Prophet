"""Settings, read from the environment once at start-up.

Only `PROPHET_DATABASE_URL` is required. Secrets (the Telegram bot token)
come from the environment so they never land in the database or its
backups; passwords entered in Omniscient are stored encrypted with the
key in `PROPHET_KEY_FILE`. Everything else a person changes lives in the database and is
edited in Omniscient.
"""

import os
from dataclasses import dataclass
from pathlib import Path

KEY_FILE = "~/.config/prophet/secret.key"


@dataclass(frozen=True)
class Settings:
    database_url: str
    host: str = "127.0.0.1"
    port: int = 8770
    telegram_token: str | None = None
    telegram_owner_id: int | None = None
    key_file: Path = Path(KEY_FILE).expanduser()  # encrypts stored secrets (vault.py)
    db_pool: int = 10  # database connections the core keeps at most


def load_settings(env: dict[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    url = env.get("PROPHET_DATABASE_URL", "").strip()
    if not url:
        raise SystemExit("PROPHET_DATABASE_URL is not set")
    return Settings(
        database_url=url,
        host=env.get("PROPHET_HOST", "127.0.0.1"),
        port=int(env.get("PROPHET_PORT", "8770")),
        telegram_token=env.get("PROPHET_TELEGRAM_TOKEN") or None,
        telegram_owner_id=_int_or_none(env.get("PROPHET_TELEGRAM_OWNER_ID")),
        key_file=Path(env.get("PROPHET_KEY_FILE") or KEY_FILE).expanduser(),
        db_pool=_pool(env.get("PROPHET_DB_POOL")),
    )


def _pool(value: str | None) -> int:
    if not value:
        return 10
    try:
        size = int(value)
    except ValueError:
        size = 0
    if not 2 <= size <= 100:
        raise SystemExit("PROPHET_DB_POOL must be a number from 2 to 100")
    return size


def _int_or_none(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        raise SystemExit("PROPHET_TELEGRAM_OWNER_ID must be a number") from None
