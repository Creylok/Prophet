"""MS SQL Server sources on a node: one SELECT, with evidence, never a write.

The core sends the connection with each call (`prophet/sources.py`); the
node runs the query here with pymssql (FreeTDS is inside its wheel, so no
ODBC driver is installed). SQL Server has no read-only transaction and
runs several statements in one batch without any `;` between them, so
the guards differ from PostgreSQL's. Each is enough on its own for most
mistakes:

- the login: before the first query the node refuses a sysadmin, a login
  with CONTROL SERVER, a user that may change the database (db_owner,
  ALTER, INSERT, UPDATE or DELETE on it) and a user that may change any
  table or view. Make a user with SELECT grants only (README, "MS SQL
  Server");
- the text: it must start with SELECT or WITH, and outside strings,
  comments and [names] it may not hold `;` or any word that writes, runs
  code or ends the transaction (INSERT, EXEC, INTO, COMMIT, ...);
- every query runs in a transaction that is rolled back;
- a second result set is an error: one statement per call.

Limits: the query timeout and LOCK_TIMEOUT are max_execution_time; more
rows than max_result_rows is an error, never a silently cut result.

The address is mssql://host[:port]/database, or mssql://host/instance/database
for a named instance found through SQL Server Browser. `?encryption=off`
(or `require`) sets how the login is encrypted: an old server (2008 R2)
whose TLS the node's OpenSSL refuses may need `off` on a trusted network.
"""

import asyncio
import datetime
import decimal
import json
import re
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from prophet_node.clickhouse import (
    MAX_RESPONSE,
    PREVIEW_ROWS,
    QueryError,
    digest,
    keep_result,
)

DESCRIPTION = (
    "Run one SELECT in Microsoft SQL Server (read-only) and get the result. "
    "One statement per call: no ; inside, no DECLARE, no temporary tables, no INTO. "
    "To learn tables and columns, query INFORMATION_SCHEMA.TABLES and "
    "INFORMATION_SCHEMA.COLUMNS (WHERE TABLE_SCHEMA = '...' AND TABLE_NAME = '...'). "
    "Write the table with its schema (dbo.table); put names that are keywords or hold "
    "spaces in [brackets]. "
    "Write the query so that it computes the totals itself (GROUP BY, aggregates) "
    "instead of pulling raw rows. "
    "T-SQL dialect: TOP (n) instead of LIMIT; SUM(CASE WHEN cond THEN 1 ELSE 0 END) for "
    "conditional counts; CAST(x AS date), DATEPART(hour, ts), DATEADD(day, 1, d), "
    "DATEDIFF(day, a, b); N'text' for Unicode literals; integer division truncates, so "
    "multiply by 1.0 first. Old servers (2008) lack IIF, FORMAT, CONCAT, TRY_CONVERT, "
    "EOMONTH, OFFSET/FETCH and ROWS frames: use CASE, CONVERT and ROW_NUMBER() OVER "
    "(PARTITION BY g ORDER BY v). "
    "Every query and its result are saved as evidence."
)

DEFAULT_PORT = 1433
ENCRYPTION = ("off", "request", "require")

# Strings (N'..' too), "quoted" and [bracketed] names, and comments: their text
# is never a keyword. One pass from the left, so "--" inside a string is text
# and a quote inside a comment is too.
_QUOTED = re.compile(
    r"N?'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\[(?:[^\]]|\]\])*\]|--[^\n]*|/\*.*?\*/", re.S
)
_START = re.compile(r"^\s*\(*\s*(SELECT|WITH)\b", re.I)
# Words that write, run code, change the session or end the transaction. A
# column of such a name is written in [brackets].
_REFUSED = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|TRUNCATE|DROP|ALTER|CREATE|GRANT|REVOKE|DENY|"
    r"EXEC|EXECUTE|INTO|BULK|OPENROWSET|OPENQUERY|OPENDATASOURCE|OPENXML|"
    r"BACKUP|RESTORE|DBCC|SHUTDOWN|KILL|RECONFIGURE|CHECKPOINT|USE|SET|SETUSER|REVERT|"
    r"DECLARE|BEGIN|COMMIT|ROLLBACK|SAVE|WAITFOR|GO|READTEXT|WRITETEXT|UPDATETEXT|"
    r"ENABLE|DISABLE)\b",
    re.I,
)


def check_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    bare = _QUOTED.sub(lambda m: " " if m[0][0] in "-/" else "''", sql)
    if not sql or ";" in bare:
        raise QueryError(
            "one statement per call: send each query as its own call; independent "
            "queries can be several calls in the same reply"
        )
    if not _START.match(bare):
        raise QueryError("only SELECT and WITH ... SELECT are allowed")
    word = _REFUSED.search(bare)
    if word:
        raise QueryError(
            f"{word[1].upper()} is not allowed: only one SELECT per call "
            "(a column of that name goes in [brackets])"
        )
    return sql


def parse_url(url: str) -> dict:
    """mssql://host[:port]/database or mssql://host/instance/database, ?encryption=."""
    parts = urlsplit(url)
    path = [unquote(p) for p in parts.path.split("/") if p]
    if parts.scheme not in ("mssql", "sqlserver") or not parts.hostname or len(path) not in (1, 2):
        raise QueryError("the address is mssql://host:1433/database")
    encryption = (parse_qs(parts.query).get("encryption") or ["request"])[0]
    if encryption not in ENCRYPTION:
        raise QueryError("encryption is off, request or require")
    host = parts.hostname
    if len(path) == 2:  # a named instance: SQL Server Browser gives its port
        return {"server": f"{host}\\{path[0]}", "database": path[1], "encryption": encryption}
    return {
        "server": host,
        "port": str(parts.port or DEFAULT_PORT),
        "database": path[0],
        "encryption": encryption,
    }


def _plain(value):
    """A value as JSON has it: numbers stay numbers, the rest becomes text."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, datetime.datetime | datetime.date | datetime.time):
        return value.isoformat()
    if isinstance(value, bytes | bytearray):
        return bytes(value).hex()
    if isinstance(value, uuid.UUID):
        return str(value)
    return str(value)


# pymssql gives only a coarse type per column; a value says more.
_CODES = {1: "string", 2: "binary", 3: "number", 4: "datetime", 5: "decimal"}
_TYPES = (
    (bool, "bit"),
    (int, "int"),
    (float, "float"),
    (decimal.Decimal, "decimal"),
    (datetime.datetime, "datetime"),
    (datetime.date, "date"),
    (datetime.time, "time"),
    (uuid.UUID, "uniqueidentifier"),
    (str, "string"),
    (bytes, "binary"),
)


def _type_name(code, values) -> str:
    for value in values:
        if value is None:
            continue
        for kind, name in _TYPES:
            if isinstance(value, kind):
                return name
        break
    return _CODES.get(code, str(code))


class MSSQL:
    def __init__(self, config: dict, results_dir: Path):
        self.target = parse_url(config["url"])
        self.user = config["user"]
        self.password = config.get("password", "")
        self.max_time = int(config.get("max_execution_time", 120))
        self.max_rows = int(config.get("max_result_rows", 10000))
        self.max_bytes = min(int(config.get("max_result_bytes", 50_000_000)), MAX_RESPONSE)
        self.results_dir = results_dir

    def _connect(self):
        import pymssql  # here, so that the core imports this module without the driver

        return pymssql.connect(
            **self.target,
            user=self.user,
            password=self.password,
            login_timeout=10,
            timeout=self.max_time,
            appname="prophet-node",
            autocommit=False,  # pymssql opens a transaction; it is always rolled back
        )

    async def close(self) -> None:
        """Nothing to close: every query has its own connection."""

    def _run_sync(self, sql: str, limit: int | None):
        import pymssql

        try:
            conn = self._connect()
        except pymssql.Error as exc:
            raise QueryError(f"MS SQL Server is unavailable: {_message(exc)}") from None
        try:
            cur = conn.cursor()
            cur.execute(f"SET LOCK_TIMEOUT {self.max_time * 1000}")
            cur.execute(sql)
            if cur.description is None:
                raise QueryError("the statement returned no rows")
            rows = cur.fetchmany(limit + 1) if limit else cur.fetchall()
            description = cur.description
            # (A fetchall after the last row would read on into the next result.)
            if len(rows) <= (limit or len(rows)) and cur.nextset():
                raise QueryError("one statement per call: send each query as its own call")
            columns = [
                {
                    "name": d[0] or f"column{i + 1}",
                    "type": _type_name(d[1], (r[i] for r in rows)),
                }
                for i, d in enumerate(description)
            ]
            return columns, rows
        except QueryError:
            raise
        except pymssql.OperationalError as exc:
            raise QueryError(f"MS SQL Server: {_message(exc)}") from None
        except pymssql.Error as exc:
            raise QueryError(f"MS SQL Server: {_message(exc)}") from None
        finally:
            try:
                conn.rollback()
            except Exception:  # noqa: S110  (a broken connection has nothing to roll back)
                pass
            conn.close()

    async def _run(self, sql: str, *, limit: int | None = None):
        # One connection per query, in a thread: pymssql blocks, and parallel
        # steps query the same source at once.
        return await asyncio.to_thread(self._run_sync, sql, limit)

    async def check_readonly(self) -> None:
        """Refuse to work unless the login can only read."""
        _, rows = await self._run(
            "SELECT IS_SRVROLEMEMBER('sysadmin') AS sysadmin,"
            " (SELECT COUNT(*) FROM fn_my_permissions(NULL, 'SERVER')"
            "   WHERE permission_name = 'CONTROL SERVER') AS control_server,"
            " IS_MEMBER('db_owner') AS db_owner,"
            " (SELECT COUNT(*) FROM fn_my_permissions(NULL, 'DATABASE')"
            # Rights on the database that mean the user can change it.
            "   WHERE permission_name IN ('CONTROL', 'ALTER', 'INSERT', 'UPDATE', 'DELETE',"
            "   'TAKE OWNERSHIP', 'CREATE TABLE', 'CREATE VIEW', 'CREATE PROCEDURE',"
            "   'CREATE FUNCTION', 'ALTER ANY SCHEMA')) AS db_rights,"
            " (SELECT COUNT(*) FROM sys.objects o WHERE o.type IN ('U', 'V')"
            "   AND (HAS_PERMS_BY_NAME(QUOTENAME(SCHEMA_NAME(o.schema_id)) + '.'"
            "   + QUOTENAME(o.name), 'OBJECT', 'INSERT') = 1"
            "   OR HAS_PERMS_BY_NAME(QUOTENAME(SCHEMA_NAME(o.schema_id)) + '.'"
            "   + QUOTENAME(o.name), 'OBJECT', 'UPDATE') = 1"
            "   OR HAS_PERMS_BY_NAME(QUOTENAME(SCHEMA_NAME(o.schema_id)) + '.'"
            "   + QUOTENAME(o.name), 'OBJECT', 'DELETE') = 1)) AS writable"
        )
        sysadmin, control_server, db_owner, db_rights, writable = rows[0]
        if sysadmin or control_server:
            raise QueryError("the MS SQL login is a server admin: use a user with SELECT only")
        if db_owner or db_rights:
            raise QueryError(
                "the MS SQL user may change the database (db_owner, ALTER, INSERT, UPDATE or"
                " DELETE on it): use a user with SELECT only (see the README, MS SQL Server)"
            )
        if writable:
            raise QueryError(
                f"the MS SQL user can change {writable} tables: use a user with SELECT only"
                " (see the README, section MS SQL Server)"
            )

    async def query(self, args: dict) -> dict:
        sql = check_sql(str(args.get("sql", "")))
        started = time.monotonic()
        columns, raw = await self._run(sql, limit=self.max_rows)
        if len(raw) > self.max_rows:
            raise QueryError(f"the result is over {self.max_rows} rows: aggregate more or add TOP")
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


def _message(exc: Exception) -> str:
    """pymssql's error: (number, b'text ... DB-Lib error message ...')."""
    args = getattr(exc, "args", ())
    if len(args) >= 2 and isinstance(args[1], bytes | str):
        number, text = args[0], args[1]
        text = text.decode("utf-8", "replace") if isinstance(text, bytes) else text
        text = text.split("DB-Lib error message")[0].strip().rstrip(".")
        return f"{number}: {text}"[:1000]
    return str(exc).strip()[:1000]
