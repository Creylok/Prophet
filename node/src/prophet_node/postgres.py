"""PostgreSQL sources on a node: one SELECT, with evidence, never a write.

The core sends the connection with each call (`prophet/sources.py`); the
node runs the query here. Four guards, each enough on its own for most
mistakes:

- the role: before the first query the node refuses a superuser, a role
  that may read or write server files or run server programs, and a role
  that may change any table (INSERT, UPDATE, DELETE or TRUNCATE). Make a
  role with SELECT grants only (README, "PostgreSQL");
- every query runs in a READ ONLY transaction that is rolled back;
- every query is one unnamed statement of the extended protocol, so
  PostgreSQL itself refuses two statements in one call;
- the text must start with SELECT, WITH, SHOW, EXPLAIN or VALUES.

Limits: statement_timeout is max_execution_time; more rows than
max_result_rows is an error, never a silently cut result.

The server may sit behind pgbouncer in transaction pooling, where session
state does not last from one transaction to the next and the `options`
startup parameter is refused. So the limits are set with SET LOCAL inside
each query's own transaction, and statements are never named (prepared):
each query is a single unnamed statement.
"""

import datetime
import decimal
import json
import re
import time
from pathlib import Path

import psycopg

from prophet_node.clickhouse import (
    MAX_RESPONSE,
    PREVIEW_ROWS,
    QueryError,
    digest,
    keep_result,
)

DESCRIPTION = (
    "Run one SELECT in PostgreSQL (read-only) and get the result. "
    "Prefer one statement per call. Several statements separated by ; are run one "
    "by one (at most 5), each saved as its own query. "
    "To learn tables and columns, query information_schema.tables and "
    "information_schema.columns (WHERE table_schema = '...' AND table_name = '...'). "
    "Write the table with its schema (schema.table). "
    "Write the query so that it computes the totals itself (GROUP BY, aggregates) "
    "instead of pulling raw rows. "
    "PostgreSQL dialect: count(*) FILTER (WHERE cond), percentile_cont(0.9) WITHIN GROUP "
    "(ORDER BY x), date_trunc('day', ts), ts::date, extract(hour FROM ts); window "
    "functions work (lag(x) OVER (PARTITION BY id ORDER BY d)). "
    "There are no temporary tables; every query stands alone. "
    "Every query and its result are saved as evidence."
)
PARAMETERS = {
    "type": "object",
    "properties": {"sql": {"type": "string", "description": "One SELECT or WITH ... SELECT query"}},
    "required": ["sql"],
}

_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_STRINGS = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\$(\w*)\$.*?\$\1\$", re.S)
_START = re.compile(r"^\s*\(*\s*(SELECT|WITH|SHOW|EXPLAIN|VALUES|TABLE)\b", re.I)
_SERVER_ROLES = ("pg_read_server_files", "pg_write_server_files", "pg_execute_server_program")


def check_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    bare = _STRINGS.sub("''", _COMMENTS.sub(" ", sql))
    if not sql or ";" in bare:
        raise QueryError(
            "one statement per call: send each query as its own call; independent "
            "queries can be several calls in the same reply"
        )
    if not _START.match(bare):
        raise QueryError("only SELECT, WITH ... SELECT, SHOW, EXPLAIN and VALUES are allowed")
    return sql


def _plain(value):
    """A value as JSON has it: numbers stay numbers, the rest becomes text."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, datetime.datetime | datetime.date | datetime.time):
        return value.isoformat()
    if isinstance(value, bytes | memoryview):
        return bytes(value).hex()
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return str(value)


class _ExtendedCursor(psycopg.AsyncCursor):
    """A cursor that always uses the extended protocol, with an unnamed statement.

    psycopg sends a query without parameters as a simple query, where
    "SELECT 1; COMMIT; DELETE ..." runs all three statements and the COMMIT
    ends the read-only transaction. Over the extended protocol PostgreSQL
    refuses a second statement. tests/test_postgres_source.py checks this.
    """

    def _execute_send(self, query, *, force_extended=False, binary=None):
        super()._execute_send(query, force_extended=True, binary=binary)


class Postgres:
    def __init__(self, config: dict, results_dir: Path):
        self.url = config["url"]
        self.user = config["user"]
        self.password = config.get("password", "")
        self.max_time = int(config.get("max_execution_time", 120))
        self.max_rows = int(config.get("max_result_rows", 10000))
        self.max_bytes = min(int(config.get("max_result_bytes", 50_000_000)), MAX_RESPONSE)
        self.results_dir = results_dir

    async def _connect(self) -> psycopg.AsyncConnection:
        return await psycopg.AsyncConnection.connect(
            self.url,
            user=self.user,
            password=self.password,
            connect_timeout=10,
            application_name="prophet-node",
            # Named prepared statements break under pgbouncer's transaction
            # pooling: never prepare, not even after repeated queries.
            prepare_threshold=None,
            cursor_factory=_ExtendedCursor,
        )

    async def close(self) -> None:
        """Nothing to close: every query has its own connection."""

    async def _run(self, sql: str, *, limit: int | None = None):
        # One connection per query: parallel steps query the same source at
        # once, and a shared connection would nest their transactions; one
        # query's broken connection would also break every later one.
        try:
            conn = await self._connect()
        except psycopg.OperationalError as exc:
            raise QueryError(f"PostgreSQL is unavailable: {exc}".strip()) from None
        try:
            async with conn.transaction(force_rollback=True):
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = {self.max_time * 1000}")
                await conn.execute("SET LOCAL idle_in_transaction_session_timeout = 60000")
                cur = conn.cursor()
                await cur.execute(sql, prepare=False)
                if cur.description is None:
                    raise QueryError("the statement returned no rows")
                rows = await cur.fetchmany(limit + 1) if limit else await cur.fetchall()
                columns = [
                    {"name": d.name, "type": _type_name(conn, d.type_code)} for d in cur.description
                ]
                return columns, rows
        except QueryError:
            raise
        except psycopg.OperationalError as exc:
            raise QueryError(f"PostgreSQL is unavailable: {exc}".strip()) from None
        except psycopg.Error as exc:
            # The text is in the server's language (lc_messages needs a superuser to
            # change), so the error's English name and SQLSTATE go first.
            kind = f" {type(exc).__name__}" if type(exc) is not psycopg.Error else ""
            code = f" {exc.sqlstate}" if exc.sqlstate else ""
            raise QueryError(f"PostgreSQL{kind}{code}: {str(exc).strip()[:1000]}") from None
        finally:
            await conn.close()

    async def check_readonly(self) -> None:
        """Refuse to work unless the role can only read."""
        _, rows = await self._run(
            "SELECT r.rolsuper,"
            " (SELECT array_agg(s.rolname::text) FROM pg_roles s"
            "   WHERE s.rolname IN ('pg_read_server_files', 'pg_write_server_files',"
            "   'pg_execute_server_program') AND pg_has_role(r.oid, s.oid, 'USAGE')),"
            " (SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
            "   WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f')"
            "   AND n.nspname NOT IN ('pg_catalog', 'information_schema')"
            "   AND n.nspname NOT LIKE 'pg_toast%'"
            "   AND has_table_privilege(c.oid, 'INSERT, UPDATE, DELETE, TRUNCATE'))"
            " FROM pg_roles r WHERE r.rolname = current_user"
        )
        superuser, server_roles, writable = rows[0]
        if superuser:
            raise QueryError("the PostgreSQL user is a superuser: use a role with SELECT only")
        if server_roles:
            raise QueryError(
                f"the PostgreSQL user may use server files or programs ({', '.join(server_roles)}):"
                " use a role with SELECT only"
            )
        if writable:
            raise QueryError(
                f"the PostgreSQL user can change {writable} tables: use a role with SELECT only"
                " (see the README, section PostgreSQL)"
            )

    async def query(self, args: dict) -> dict:
        sql = check_sql(str(args.get("sql", "")))
        started = time.monotonic()
        columns, raw = await self._run(sql, limit=self.max_rows)
        if len(raw) > self.max_rows:
            raise QueryError(
                f"the result is over {self.max_rows} rows: aggregate more or add a LIMIT"
            )
        rows = [[_plain(v) for v in row] for row in raw]
        if len(json.dumps(rows, ensure_ascii=False)) > self.max_bytes:
            raise QueryError(
                f"the result is over {self.max_bytes // 2**20} MB: aggregate more "
                "or select fewer columns"
            )
        sha = digest(columns, rows)
        keep_result(self.results_dir, sha, sql, columns, rows)
        return {
            "kind": "sql_result",
            "sql": sql,
            "columns": columns,
            "rows": rows[:PREVIEW_ROWS],
            "row_count": len(rows),
            "sha256": sha,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
            "rows_read": None,
            "bytes_read": None,
        }


def _type_name(conn, oid: int) -> str:
    info = conn.adapters.types.get(oid)
    return info.name if info else str(oid)
