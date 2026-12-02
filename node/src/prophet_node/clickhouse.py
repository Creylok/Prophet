"""ClickHouse for prophet-node: one SELECT on a source, with evidence.

The guard is ClickHouse itself: the node connects as a user whose profile
has `readonly = 2` (CONST where the server supports it) and SELECT grants
only on the allowed databases (README, "ClickHouse"). At start the node
asks the server for the user's `readonly` setting and refuses to query
unless it is 2. The SELECT-only check below is a second line, not the first.

Every result gets a SHA-256 over its columns and rows, so the core can
re-run the query later and tell whether the data is still the same. The
full result is also kept on this machine under `results/<sha>.json.gz`.

The connection, sent by the core with each query on a source:

    {
      "url": "http://127.0.0.1:8123",
      "user": "prophet_ro",
      "password": "...",
      "max_execution_time": 120,
      "max_result_rows": 10000,
      "max_result_bytes": 50000000
    }

A query that ends late or returns too much is an error, never a hang:
ClickHouse gets the limits with every query, the whole answer has a
deadline (max_execution_time + 30 s) and the response is read only up
to MAX_RESPONSE bytes.
"""

import asyncio
import gzip
import hashlib
import json
import os
import re
from pathlib import Path

import httpx

PREVIEW_ROWS = 500  # rows sent to the core; the model sees fewer
MAX_RESPONSE = 100 * 2**20  # bytes of JSON read from ClickHouse
GRACE = 30  # seconds past max_execution_time before the node gives up
MAX_BATCH = 5  # statements the core runs one by one from one call (see DESCRIPTION)
DESCRIPTION = (
    "Run one SELECT in ClickHouse (read-only) and get the result. "
    "Prefer one statement per call. Several statements separated by ; are run one "
    "by one (at most 5), each saved as its own query. "
    "To learn tables and columns, use SHOW TABLES FROM <database> "
    "and DESCRIBE TABLE <database>.<table>. "
    "Always write the table with its database (database.table, not just table). "
    "Write the query so that it computes the totals itself (GROUP BY, aggregates) "
    "instead of pulling raw rows. "
    "ClickHouse dialect: there are no correlated subqueries; use window functions "
    "(avg(x) OVER (PARTITION BY id ORDER BY d ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING)) "
    "or a JOIN on a key instead; compare numeric columns with numbers (sip_code = 603). "
    "JOIN on the full key (for example, id and day), or rows multiply. "
    "lagInFrame(x) works only with OVER (PARTITION BY ... ORDER BY ...), "
    "and the ORDER BY column must be in the selection. "
    "Before dateDiff and averages over dates, filter out NULL and empty dates, "
    "or the result is garbage. "
    "Functions: quantile(0.9)(x), stddevPop(x), uniqExact(x), countIf(cond), avgIf(x, cond), "
    "toDayOfWeek(d); there are no functions weekday and ANY. "
    "Outside a subquery or CTE only its selected columns are visible: select them there "
    "explicitly. "
    "There are no temporary tables; every query stands alone. "
    "Compute a heavy JOIN over raw rows one day at a time, or memory runs out. "
    "groupArray(x) over many rows builds huge arrays: use groupArray(10)(x), "
    "groupUniqArray(10)(x) or uniqExact(x) instead. "
    "Every query and its result are saved as evidence."
)
PARAMETERS = {
    "type": "object",
    "properties": {"sql": {"type": "string", "description": "One SELECT or WITH ... SELECT query"}},
    "required": ["sql"],
}

_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_STRINGS = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`(?:[^`\\]|\\.)*`", re.S)
_FORMAT = re.compile(r"\b(FORMAT|INTO\s+OUTFILE|SETTINGS)\b", re.I)


class QueryError(Exception):
    pass


def split_sql(sql: str) -> list[str]:
    """The statements of a text, split on ; outside strings and comments."""
    parts, start, i, n = [], 0, 0, len(sql)
    while i < n:
        c = sql[i]
        if c in "'\"`":
            i += 1
            while i < n and sql[i] != c:
                i += 2 if sql[i] == "\\" else 1
        elif sql.startswith("--", i):
            i = sql.find("\n", i)
            i = n if i < 0 else i
        elif sql.startswith("/*", i):
            i = sql.find("*/", i + 2)
            i = n if i < 0 else i + 1
        elif c == ";":
            parts.append(sql[start:i])
            start = i + 1
        i += 1
    parts.append(sql[start:])
    return [p.strip() for p in parts if _COMMENTS.sub(" ", p).strip()]


def check_sql(sql: str) -> str:
    """One SELECT (or DESCRIBE/SHOW) statement, no FORMAT/SETTINGS/OUTFILE."""
    sql = sql.strip().rstrip(";").strip()
    bare = _STRINGS.sub("''", _COMMENTS.sub(" ", sql))
    if not sql or ";" in bare:
        raise QueryError(
            "one statement per call: send each query as its own call; independent "
            "queries can be several calls in the same reply"
        )
    if not re.match(r"^\s*(SELECT|WITH|DESCRIBE|DESC|SHOW)\b", bare, re.I):
        raise QueryError("only SELECT, WITH ... SELECT, DESCRIBE and SHOW are allowed")
    if _FORMAT.search(bare):
        raise QueryError("FORMAT, SETTINGS and INTO OUTFILE are set by the node, not the query")
    return sql


def digest(columns: list, rows: list) -> str:
    canonical = json.dumps(
        {"columns": columns, "rows": rows}, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class ClickHouse:
    def __init__(self, config: dict, results_dir: Path, transport=None):
        self.url = config["url"].rstrip("/") + "/"
        # HTTP basic auth works on every ClickHouse version (19.x included).
        self.auth = httpx.BasicAuth(config["user"], config.get("password", ""))
        self.settings = {
            "max_execution_time": int(config.get("max_execution_time", 120)),
            "max_result_rows": int(config.get("max_result_rows", 10000)),
            "max_result_bytes": int(config.get("max_result_bytes", 50_000_000)),
            # Too big a result is an error, never a silently cut one.
            "result_overflow_mode": "throw",
            "timeout_overflow_mode": "throw",
        }
        self.deadline = self.settings["max_execution_time"] + GRACE
        self.results_dir = results_dir
        self.client = httpx.AsyncClient(
            transport=transport, timeout=httpx.Timeout(self.deadline, connect=10)
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def _post(self, sql: str, settings: dict) -> dict:
        params = {"default_format": "JSONCompact", "wait_end_of_query": "1", **settings}
        try:
            # httpx's timeout is per read; a response that keeps streaming
            # needs a deadline for the whole answer.
            async with asyncio.timeout(self.deadline):
                status, raw = await self._read(params, sql)
        except TimeoutError:
            raise QueryError(f"ClickHouse did not answer within {self.deadline} s") from None
        except httpx.HTTPError as exc:
            raise QueryError(f"ClickHouse is unavailable: {exc}") from None
        if status != 200:
            raise QueryError(f"ClickHouse: {raw.decode(errors='replace').strip()[:1000]}")
        body = json.loads(raw)
        if "exception" in body:
            raise QueryError(f"ClickHouse: {str(body['exception']).strip()[:1000]}")
        return body

    async def _read(self, params: dict, sql: str) -> tuple[int, bytes]:
        request = self.client.build_request("POST", self.url, params=params, content=sql.encode())
        response = await self.client.send(request, auth=self.auth, stream=True)
        try:
            chunks, size = [], 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > MAX_RESPONSE:
                    raise QueryError(
                        f"the result is over {MAX_RESPONSE // 2**20} MB: aggregate more, "
                        "limit arrays (groupArray(10)(x)) or select fewer columns"
                    )
                chunks.append(chunk)
            return response.status_code, b"".join(chunks)
        finally:
            await response.aclose()

    async def check_readonly(self) -> None:
        """Refuse to work unless the server says this user is read-only."""
        # system.settings, not getSetting(): that function is newer than
        # ClickHouse 20 and some servers are older (19.17).
        body = await self._post("SELECT value FROM system.settings WHERE name = 'readonly'", {})
        level = str(body["data"][0][0]) if body["data"] else "unknown"
        if level != "2":
            raise QueryError(
                f"the ClickHouse user must have readonly = 2, but has {level}: "
                "see the README, section ClickHouse"
            )

    async def query(self, args: dict) -> dict:
        sql = check_sql(str(args.get("sql", "")))
        body = await self._post(sql, self.settings)
        columns = [{"name": c["name"], "type": c["type"]} for c in body["meta"]]
        rows = body["data"]
        sha = digest(columns, rows)
        keep_result(self.results_dir, sha, sql, columns, rows)
        stats = body.get("statistics") or {}
        return {
            "kind": "sql_result",
            "sql": sql,
            "columns": columns,
            "rows": rows[:PREVIEW_ROWS],
            "row_count": len(rows),
            "sha256": sha,
            "elapsed_ms": round(float(stats.get("elapsed", 0)) * 1000, 1),
            "rows_read": stats.get("rows_read"),
            "bytes_read": stats.get("bytes_read"),
        }


def keep_result(results_dir: Path, sha: str, sql: str, columns: list, rows: list) -> None:
    """The full result, kept on this machine under results/<sha>.json.gz."""
    results_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = results_dir / f"{sha}.json.gz"
    if path.exists():
        return
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"sql": sql, "columns": columns, "rows": rows}, f, ensure_ascii=False)
    os.chmod(tmp, 0o600)
    tmp.replace(path)
