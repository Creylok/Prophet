"""describe_source: what a table holds, before the model writes SQL on it.

Without a table: the source's tables with their size. With a table: its
columns and types, its size and keys, and per column the share of NULLs
and empty strings, the number of distinct values, the smallest and largest
value and an example. A 27B model otherwise finds this out with many small
queries of its own and gets types and empty values wrong (task #52: 28 of
89 queries failed).

The SQL is fixed here and runs like any query of the source: through its
node, as its read-only user, with its limits. Table and column names are
checked or quoted; nothing the model writes reaches the SQL. Every query is
saved as evidence, and the result names their numbers.

The profile counts the first PROFILE_ROWS rows the database returns, not a
random sample: the result says so. Only the date range of a ClickHouse
date column in the partition or sorting key is over the whole table (it is
cheap there). A profile is kept for a day; refresh asks again.
"""

import re

from psycopg.types.json import Jsonb

from prophet import evidence
from prophet.tools import Tool, ToolError

PROFILE_ROWS = 100_000
MAX_COLUMNS = 80  # profiled; more are listed with their type only
MAX_TABLES = 200
MAX_RANGES = 2  # whole-table date ranges (ClickHouse key columns)
KEEP_HOURS = 24
VALUE_CHARS = 60
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_SKIP_DB = ("system", "INFORMATION_SCHEMA", "information_schema", "pg_catalog")

# ---- types --------------------------------------------------------------------


def _base(ch_type: str) -> str:
    """Nullable(LowCardinality(String)) -> String."""
    t = ch_type
    while True:
        m = re.match(r"^(Nullable|LowCardinality)\((.*)\)$", t)
        if not m:
            return t
        t = m[2]


def _ch_kind(ch_type: str) -> str:
    t = _base(ch_type)
    if re.match(r"^(U?Int\d+|Float\d+|Decimal)", t):
        return "number"
    if re.match(r"^(Date|Date32|DateTime|DateTime64)\b", t):
        return "date"
    if re.match(r"^(String|FixedString|Enum8|Enum16|UUID|IPv4|IPv6|Bool)\b", t):
        return "string" if t.startswith(("String", "FixedString")) else "scalar"
    return "other"  # Array, Map, Tuple, JSON: listed, not profiled


_PG_NUMBER = ("smallint", "integer", "bigint", "numeric", "real", "double precision")
_PG_DATE = ("date", "timestamp", "time")
_PG_STRING = ("text", "character varying", "character")
_PG_SCALAR = ("boolean", "uuid", "inet", "money")


def _pg_kind(pg_type: str) -> str:
    if pg_type in _PG_NUMBER:
        return "number"
    if pg_type.startswith(_PG_DATE):
        return "date"
    if pg_type in _PG_STRING:
        return "string"
    if pg_type in _PG_SCALAR:
        return "scalar"
    return "other"


_MS_NUMBER = (
    "tinyint", "smallint", "int", "bigint", "decimal", "numeric", "float", "real",
    "money", "smallmoney",
)  # fmt: skip
_MS_DATE = ("date", "datetime", "datetime2", "smalldatetime", "datetimeoffset", "time")
_MS_STRING = ("char", "varchar", "nchar", "nvarchar")
_MS_SCALAR = ("bit", "uniqueidentifier")


def _ms_kind(ms_type: str) -> str:
    """text, ntext, image, xml and the like cannot be compared: listed only."""
    if ms_type in _MS_NUMBER:
        return "number"
    if ms_type in _MS_DATE:
        return "date"
    if ms_type in _MS_STRING:
        return "string"
    if ms_type in _MS_SCALAR:
        return "scalar"
    return "other"


def _duck_kind(duck_type: str) -> str:
    """DuckDB (files sources): BIGINT, DOUBLE, DECIMAL(18,3), VARCHAR, TIMESTAMP, ..."""
    t = duck_type.upper()
    if re.match(r"^(U?(TINY|SMALL|BIG|HUGE)?INT(EGER)?|DOUBLE|FLOAT|REAL|DECIMAL|NUMERIC)\b", t):
        return "number"
    if re.match(r"^(DATE|TIME|TIMESTAMP)", t):
        return "date"
    if t == "VARCHAR":
        return "string"
    if t in ("BOOLEAN", "UUID"):
        return "scalar"
    return "other"


def _kind_of(kind: str, type_name: str) -> str:
    if kind == "files":
        return _duck_kind(type_name)
    if kind == "clickhouse":
        return _ch_kind(type_name)
    if kind == "mssql":
        return _ms_kind(type_name)
    return _pg_kind(type_name)


def _q_ms(name: str) -> str:
    return "[" + name.replace("]", "]]") + "]"


def _q_ch(name: str) -> str:
    return "`" + name.replace("\\", "\\\\").replace("`", "\\`") + "`"


def _q_pg(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def split_table(table: str) -> tuple[str, str]:
    """'db.table' -> ('db', 'table'); anything else is refused."""
    parts = table.strip().split(".")
    if len(parts) != 2 or not all(_NAME.match(p) for p in parts):
        raise ToolError(
            "table: database.table (schema.table in PostgreSQL and MS SQL), letters, digits "
            "and _ only; "
            "call describe_source without a table to list them"
        )
    return parts[0], parts[1]


# ---- the SQL --------------------------------------------------------------------


_CH_TABLES_WHERE = (
    " WHERE database NOT IN ('system', 'INFORMATION_SCHEMA', 'information_schema')"
    f" AND NOT is_temporary ORDER BY database, name LIMIT {MAX_TABLES}"
)
_CH_PARTS = (
    "(SELECT database, table AS name, sumOrNull(rows) AS total_rows,"
    " sumOrNull(bytes_on_disk) AS total_bytes FROM system.parts WHERE active"
    " GROUP BY database, table) AS p"
)


def tables_sql(kind: str) -> list[str]:
    """Candidates, first that works wins. ClickHouse before 20 (for example
    19.17) has no total_rows in system.tables; then rows come from system.parts,
    and where that is not readable either, the list has no sizes."""
    if kind == "clickhouse":
        return [
            "SELECT database, name, engine, total_rows, total_bytes FROM system.tables"
            + _CH_TABLES_WHERE,
            "SELECT database, name, engine, total_rows, total_bytes FROM system.tables"
            f" ANY LEFT JOIN {_CH_PARTS} USING (database, name)" + _CH_TABLES_WHERE,
            "SELECT database, name, engine FROM system.tables" + _CH_TABLES_WHERE,
        ]
    if kind == "mssql":
        # Works on 2008 R2. Rows from sys.partitions (no VIEW DATABASE STATE needed).
        return [
            f"SELECT TOP {MAX_TABLES} s.name AS [schema], o.name AS name,"
            " CASE o.type WHEN 'V' THEN 'v' ELSE 'r' END AS kind,"
            " (SELECT SUM(p.rows) FROM sys.partitions p WHERE p.object_id = o.object_id"
            "  AND p.index_id IN (0, 1)) AS rows_estimate, NULL AS bytes"
            " FROM sys.objects o JOIN sys.schemas s ON s.schema_id = o.schema_id"
            " WHERE o.type IN ('U', 'V') AND o.is_ms_shipped = 0"
            " AND HAS_PERMS_BY_NAME(QUOTENAME(s.name) + '.' + QUOTENAME(o.name),"
            " 'OBJECT', 'SELECT') = 1 ORDER BY s.name, o.name"
        ]
    if kind == "files":
        return [
            "SELECT schema_name AS schema, table_name AS name, 'r' AS kind,"
            " estimated_size AS rows_estimate, NULL AS bytes FROM duckdb_tables()"
            f" ORDER BY 1, 2 LIMIT {MAX_TABLES}"
        ]
    return [
        "SELECT n.nspname AS schema, c.relname AS name, c.relkind AS kind,"
        " greatest(c.reltuples, 0)::bigint AS rows_estimate,"
        " pg_total_relation_size(c.oid) AS bytes"
        " FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
        " WHERE c.relkind IN ('r', 'v', 'm', 'p', 'f')"
        " AND n.nspname NOT IN ('pg_catalog', 'information_schema')"
        " AND n.nspname NOT LIKE 'pg_toast%' AND has_table_privilege(c.oid, 'SELECT')"
        f" ORDER BY 1, 2 LIMIT {MAX_TABLES}"
    ]


def columns_sql(kind: str, db: str, table: str) -> str:
    if kind == "clickhouse":
        return (
            "SELECT name, type, comment, is_in_partition_key, is_in_sorting_key"
            # In table order; no ORDER BY position: 19.17 has no such column.
            f" FROM system.columns WHERE database = '{db}' AND table = '{table}'"
        )
    if kind == "mssql":
        return (
            "SELECT COLUMN_NAME AS name, DATA_TYPE AS type, IS_NULLABLE AS is_nullable"
            f" FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_SCHEMA = '{db}'"
            f" AND TABLE_NAME = '{table}' ORDER BY ORDINAL_POSITION"
        )
    return (
        "SELECT column_name AS name, data_type AS type, is_nullable"
        f" FROM information_schema.columns WHERE table_schema = '{db}'"
        f" AND table_name = '{table}' ORDER BY ordinal_position"
    )


def size_sql(kind: str, db: str, table: str) -> list[str]:
    """Candidates, as in tables_sql."""
    if kind == "clickhouse":
        where = f" WHERE database = '{db}' AND name = '{table}'"
        return [
            "SELECT engine, total_rows, total_bytes, partition_key, sorting_key"
            " FROM system.tables" + where,
            "SELECT engine, total_rows, total_bytes, partition_key, sorting_key"
            f" FROM system.tables ANY LEFT JOIN {_CH_PARTS} USING (database, name)" + where,
            "SELECT engine, partition_key, sorting_key FROM system.tables" + where,
        ]
    if kind == "mssql":
        return [
            "SELECT SUM(p.rows) AS rows_estimate, NULL AS bytes FROM sys.partitions p"
            f" WHERE p.object_id = OBJECT_ID('{_q_ms(db)}.{_q_ms(table)}')"
            " AND p.index_id IN (0, 1)"
        ]
    if kind == "files":  # the tables are files loaded whole: a count is cheap and exact
        return [f"SELECT count(*) AS rows_estimate, NULL AS bytes FROM {_q_pg(db)}.{_q_pg(table)}"]
    return [
        "SELECT greatest(c.reltuples, 0)::bigint AS rows_estimate,"
        " pg_total_relation_size(c.oid) AS bytes"
        " FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
        f" WHERE n.nspname = '{db}' AND c.relname = '{table}'"
    ]


def profile_sql(kind: str, db: str, table: str, columns: list[dict]) -> str:
    """One query over the first PROFILE_ROWS rows: per column pf<i>_null, _empty,
    _distinct, _min, _max, _example (only those that fit its type). The aliases
    are odd on purpose: ClickHouse puts an alias in place of a column of the
    same name anywhere in the query."""
    if kind == "mssql":
        return _profile_sql_ms(db, table, columns)
    ch = kind == "clickhouse"
    parts = ["count() AS pf_n" if ch else "count(*) AS pf_n"]
    for i, c in enumerate(columns):
        q = _q_ch(c["name"]) if ch else _q_pg(c["name"])
        k = c["kind"]
        parts.append(
            f"countIf(isNull({q})) AS pf{i}_null" if ch else f"count(*) - count({q}) AS pf{i}_null"
        )
        if k == "other":
            continue
        if k == "string":
            parts.append(
                f"countIf({q} = '') AS pf{i}_empty"
                if ch
                else f"count(*) FILTER (WHERE {q} = '') AS pf{i}_empty"
            )
        parts.append(
            f"uniq({q}) AS pf{i}_distinct" if ch else f"count(DISTINCT {q}) AS pf{i}_distinct"
        )
        if k in ("number", "date"):
            if ch:
                parts.append(f"toString(min({q})) AS pf{i}_min")
                parts.append(f"toString(max({q})) AS pf{i}_max")
            else:
                parts.append(f"min({q})::text AS pf{i}_min")
                parts.append(f"max({q})::text AS pf{i}_max")
        if ch:
            parts.append(f"toString(any({q})) AS pf{i}_example")
        else:
            parts.append(f"min(left({q}::text, {VALUE_CHARS})) AS pf{i}_example")
    source = (
        f"(SELECT * FROM {_q_ch(db)}.{_q_ch(table)} LIMIT {PROFILE_ROWS})"
        if ch
        else f"(SELECT * FROM {_q_pg(db)}.{_q_pg(table)} LIMIT {PROFILE_ROWS}) AS sample"
    )
    return f"SELECT {', '.join(parts)} FROM {source}"


def _profile_sql_ms(db: str, table: str, columns: list[dict]) -> str:
    """T-SQL that runs on SQL Server 2008 R2 too."""
    parts = ["COUNT(*) AS pf_n"]
    for i, c in enumerate(columns):
        q = _q_ms(c["name"])
        k = c["kind"]
        parts.append(f"SUM(CASE WHEN {q} IS NULL THEN 1 ELSE 0 END) AS pf{i}_null")
        if k == "other":
            continue
        if k == "string":
            parts.append(f"SUM(CASE WHEN {q} = '' THEN 1 ELSE 0 END) AS pf{i}_empty")
        parts.append(f"COUNT(DISTINCT {q}) AS pf{i}_distinct")
        if k == "date":
            parts.append(f"CONVERT(nvarchar(40), MIN({q}), 126) AS pf{i}_min")
            parts.append(f"CONVERT(nvarchar(40), MAX({q}), 126) AS pf{i}_max")
            text = f"CONVERT(nvarchar(40), {q}, 126)"
        else:
            if k == "number":
                parts.append(f"CAST(MIN({q}) AS nvarchar(60)) AS pf{i}_min")
                parts.append(f"CAST(MAX({q}) AS nvarchar(60)) AS pf{i}_max")
            text = f"CAST({q} AS nvarchar(4000))"
        parts.append(f"MIN(LEFT({text}, {VALUE_CHARS})) AS pf{i}_example")
    return (
        f"SELECT {', '.join(parts)} FROM"
        f" (SELECT TOP {PROFILE_ROWS} * FROM {_q_ms(db)}.{_q_ms(table)}) AS sample"
    )


def ranges_sql(db: str, table: str, columns: list[str]) -> str:
    """Whole-table date range of ClickHouse key columns."""
    parts = []
    for i, name in enumerate(columns):
        q = _q_ch(name)
        parts.append(f"toString(min({q})) AS pf_r{i}_min, toString(max({q})) AS pf_r{i}_max")
    return f"SELECT {', '.join(parts)} FROM {_q_ch(db)}.{_q_ch(table)}"


# ---- reading results ---------------------------------------------------------------


def _row(result: dict) -> dict:
    names = [c["name"] for c in result["columns"]]
    rows = result["rows"]
    return dict(zip(names, rows[0], strict=True)) if rows else {}


def _dicts(result: dict) -> list[dict]:
    names = [c["name"] for c in result["columns"]]
    return [dict(zip(names, r, strict=True)) for r in result["rows"]]


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _short(value) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= VALUE_CHARS else text[:VALUE_CHARS] + "…"


def _share(count, n: int) -> float | None:
    count = _int(count)
    if not n or not count:
        return None
    return round(count / n, 4)


# ---- the tool ----------------------------------------------------------------------


class Profiler:
    """Builds and keeps profiles; `run_sql(name, sql)` is Sources.run."""

    def __init__(self, db, run_sql):
        self.db = db
        self.run_sql = run_sql

    async def _query(self, node: str, source: str, sql: str, run_id: int, ids: list[int]) -> dict:
        out = await self.run_sql(source, sql)
        if not evidence.is_sql_result(out):
            raise ToolError(f"source {source} gave no query result")
        view = await evidence.record(
            self.db, run_id, None, node, "describe_source", {"sql": sql}, out, source=source
        )
        ids.append(view["query_id"])
        return out

    async def _first(self, node, source, candidates: list[str], run_id, ids) -> dict:
        """The result of the first candidate the server accepts (old servers lack
        some system columns); the last candidate's error if none works."""
        for i, sql in enumerate(candidates):
            try:
                return await self._query(node, source, sql, run_id, ids)
            except Exception:
                if i == len(candidates) - 1:
                    raise
        raise ToolError("no query to run")

    async def describe(
        self, src: dict, table: str | None, run_id: int, refresh: bool = False
    ) -> dict:
        """src: the source's name, kind and node."""
        source, kind, node = src["name"], src["kind"], src["node"]
        key = "" if table is None else ".".join(split_table(table))
        if not refresh:
            async with self.db.connection() as conn:
                kept = await (
                    await conn.execute(
                        "SELECT profile, queries, created_at FROM source_profiles"
                        " WHERE source = %s AND table_name = %s"
                        " AND created_at > now() - make_interval(hours => %s)",
                        (source, key, KEEP_HOURS),
                    )
                ).fetchone()
            if kept:
                return {
                    **kept["profile"],
                    "queries": kept["queries"],
                    "made_at": kept["created_at"].isoformat(timespec="minutes"),
                }
        ids: list[int] = []
        if table is None:
            profile = await self._tables(kind, node, source, run_id, ids)
        else:
            profile = await self._table(kind, node, source, *split_table(table), run_id, ids)
        async with self.db.connection() as conn:
            row = await (
                await conn.execute(
                    "INSERT INTO source_profiles (source, table_name, profile, queries)"
                    " VALUES (%s, %s, %s, %s) ON CONFLICT (source, table_name) DO UPDATE SET"
                    " profile = EXCLUDED.profile, queries = EXCLUDED.queries, created_at = now()"
                    " RETURNING created_at",
                    (source, key, Jsonb(profile), ids),
                )
            ).fetchone()
        return {
            **profile,
            "queries": ids,
            "made_at": row["created_at"].isoformat(timespec="minutes"),
        }

    async def _tables(self, kind: str, node: str, source: str, run_id: int, ids: list[int]) -> dict:
        out = await self._first(node, source, tables_sql(kind), run_id, ids)
        tables = []
        for r in _dicts(out):
            if kind == "clickhouse":
                item = {"table": f"{r['database']}.{r['name']}", "engine": r["engine"]}
                rows, size = _int(r.get("total_rows")), _int(r.get("total_bytes"))
            else:
                item = {"table": f"{r['schema']}.{r['name']}"}
                if r["kind"] == "v":
                    item["view"] = True
                rows, size = _int(r["rows_estimate"]), _int(r["bytes"])
            if rows is not None:
                item["rows"] = rows
            if size is not None:
                item["mb"] = round(size / 2**20, 1)
            tables.append(item)
        result = {"source": source, "tables": tables}
        if len(tables) >= MAX_TABLES:
            result["note"] = f"the first {MAX_TABLES} tables only"
        if kind == "postgres":
            result["rows_note"] = "rows are the planner's estimate, not a count"
        elif kind == "mssql":
            result["rows_note"] = "rows are from the table's metadata, close to a count"
        elif kind == "files":
            result["rows_note"] = "each table is a file (or an Excel sheet); main._files lists them"
        return result

    async def _table(
        self, kind: str, node: str, source: str, db: str, table: str, run_id: int, ids: list[int]
    ) -> dict:
        ch = kind == "clickhouse"
        cols = _dicts(await self._query(node, source, columns_sql(kind, db, table), run_id, ids))
        if not cols:
            raise ToolError(
                f"no table {db}.{table} in source {source}, or no right to read it; "
                "call describe_source without a table to list them"
            )
        for c in cols:
            c["kind"] = _kind_of(kind, c["type"])
        result: dict = {"source": source, "table": f"{db}.{table}"}
        size = _row(await self._first(node, source, size_sql(kind, db, table), run_id, ids))
        if ch:
            result["engine"] = size.get("engine")
            if "total_rows" in size:  # an old server may give no sizes
                result["rows"] = _int(size.get("total_rows"))
                result["mb"] = round((_int(size.get("total_bytes")) or 0) / 2**20, 1)
            for k in ("partition_key", "sorting_key"):
                if size.get(k):
                    result[k] = size[k]
        else:
            result["rows_estimate"] = _int(size.get("rows_estimate"))
            if _int(size.get("bytes")) is not None:
                result["mb"] = round(_int(size["bytes"]) / 2**20, 1)
        profiled = cols[:MAX_COLUMNS]
        stats = _row(
            await self._query(node, source, profile_sql(kind, db, table, profiled), run_id, ids)
        )
        n = _int(stats.get("pf_n")) or 0
        columns = []
        for i, c in enumerate(cols):
            item = {"name": c["name"], "type": c["type"]}
            if ch and c.get("comment"):
                item["comment"] = _short(c["comment"])
            if i < len(profiled) and n:
                for key in ("null", "empty"):
                    share = _share(stats.get(f"pf{i}_{key}"), n)
                    if share:
                        item[f"{key}_share"] = share
                if stats.get(f"pf{i}_distinct") is not None:
                    item["distinct"] = _int(stats[f"pf{i}_distinct"])
                for key in ("min", "max", "example"):
                    if stats.get(f"pf{i}_{key}") is not None:
                        item[key] = _short(stats[f"pf{i}_{key}"])
            columns.append(item)
        result["columns"] = columns
        result["profile_rows"] = n
        notes = [
            f"null_share, empty_share, distinct, min and max are over the first {n} rows "
            "the database returned, not a random sample and not the whole table"
        ]
        if len(cols) > MAX_COLUMNS:
            notes.append(f"only the first {MAX_COLUMNS} columns are profiled")
        if ch:
            keys = [
                c["name"]
                for c in cols
                if c["kind"] == "date"
                and (_int(c.get("is_in_partition_key")) or _int(c.get("is_in_sorting_key")))
            ][:MAX_RANGES]
            if keys:
                r = _row(await self._query(node, source, ranges_sql(db, table, keys), run_id, ids))
                result["date_range"] = {
                    name: [r.get(f"pf_r{i}_min"), r.get(f"pf_r{i}_max")]
                    for i, name in enumerate(keys)
                }
                notes.append("date_range is over the whole table")
        result["note"] = "; ".join(notes)
        return result


def describe_tool(profiler: Profiler, sources: list[dict]) -> Tool:
    """One tool for the sources a run may query (name, kind, node of each)."""
    by_name = {s["name"]: s for s in sources}

    async def run(args: dict, ctx) -> dict:
        src = by_name.get(args["source"])
        if src is None:
            raise ToolError(f"source: one of {sorted(by_name)}")
        return await profiler.describe(
            src, args.get("table"), ctx.run_id, bool(args.get("refresh"))
        )

    return Tool(
        "describe_source",
        "Learn a data source before writing SQL on it. Without table: its tables and their "
        "size. With table (database.table): the columns and types, the size and keys, and per "
        "column the share of NULLs and empty strings, the number of distinct values, min, max "
        "and an example (from the first rows), plus the date range of the date key. Use it "
        "instead of DESCRIBE and sample queries. Kept for a day; refresh: true asks again.",
        {
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": sorted(by_name)},
                "table": {"type": "string", "description": "database.table; omit to list tables"},
                "refresh": {"type": "boolean"},
            },
            "required": ["source"],
        },
        run,
    )
