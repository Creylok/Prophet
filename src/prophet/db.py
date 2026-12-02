"""Connection pool shared by the web app and the agent runtime.

Importing this module also makes every string and JSON value Prophet sends
to Postgres safe to store: Postgres text and jsonb cannot hold the NUL
character (U+0000), and tool, command and file output can carry it (a PDF
printed to the terminal, say). Such a value used to fail the whole step with
"unsupported Unicode escape sequence"; now NUL is dropped on the way in.
"""

import json
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types import string
from psycopg.types.json import set_json_dumps
from psycopg_pool import AsyncConnectionPool

NUL = "\x00"


def clean(value: Any) -> Any:
    """The value with NUL dropped from every string in it (keys too)."""
    if isinstance(value, str):
        return value.replace(NUL, "") if NUL in value else value
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    return value


def json_text(value: Any, **kw) -> str:
    """json.dumps for a value stored as JSON from a string parameter."""
    return json.dumps(clean(value), **kw)


def _dumps(value: Any) -> str:
    text = json.dumps(value)
    # NUL comes out as the escape \u0000, which jsonb refuses.
    return json_text(value) if "\\u0000" in text else text


class _TextDumper(string.StrDumperUnknown):
    def dump(self, obj: str):
        return super().dump(obj.replace(NUL, "") if NUL in obj else obj)


class _BinaryDumper(string.StrBinaryDumper):
    def dump(self, obj: str):
        return super().dump(obj.replace(NUL, "") if NUL in obj else obj)


# For every connection made from now on. The last dumper registered for str
# is the default one: text format, as in psycopg itself.
psycopg.adapters.register_dumper(str, _BinaryDumper)
psycopg.adapters.register_dumper(str, _TextDumper)
set_json_dumps(_dumps)


def make_pool(database_url: str, max_size: int = 10) -> AsyncConnectionPool:
    # PROPHET_DB_POOL (config.py); deploy/setup.sh gives Postgres room for it.
    return AsyncConnectionPool(
        database_url,
        min_size=1,
        max_size=max_size,
        open=False,
        kwargs={"row_factory": dict_row},
    )
