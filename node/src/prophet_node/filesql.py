"""A folder of files as a SQL source on a node: CSV, Excel, Parquet and JSON in DuckDB.

The owner points a source of kind "files" at a folder granted for reading
(`prophet/sources.py` checks the grant; this node checks again with
`files.inside`, so the places a node never gives out stay closed). Each
file in the folder, and in its subfolders one level down, is a table named
from the file: `Sales 2025.csv` is `main.sales_2025`, `sub/Plan.xlsx` with
sheets "Q1" and "Q2" is `main.sub_plan_q1` and `main.sub_plan_q2`. The
table `main._files` lists every file, its table, its rows, and why a file
could not be read.

The files are loaded into a DuckDB database of this node's own (under its
data folder), loaded again when a file is added, changed or removed. Every
query then opens that database read-only, with file access switched off
and the configuration locked: a query cannot read another file, write,
attach a database or install an extension. On top, the text must be one
SELECT (or WITH, FROM, VALUES, TABLE, DESCRIBE, SHOW, SUMMARIZE, EXPLAIN).
Limits as for the other sources: max_execution_time, max_result_rows and
max_result_bytes; a bigger result is an error, never a silently cut one.

DuckDB has no wheel for 32-bit ARM: such a node does not offer this kind.
"""

import asyncio
import csv
import datetime
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from prophet_node import files
from prophet_node.clickhouse import MAX_RESPONSE, PREVIEW_ROWS, QueryError, digest, keep_result
from prophet_node.postgres import _plain

DESCRIPTION = (
    "Run one SELECT on a folder of files (CSV, Excel sheets, Parquet, JSON) in DuckDB "
    "(read-only) and get the result. Each file is a table in schema main, named from "
    "the file (Sales 2025.csv is main.sales_2025; an Excel file with several sheets is "
    "one table per sheet, main.<file>_<sheet>); main._files lists the files, their "
    "tables and rows, and files that could not be read. "
    "Prefer one statement per call. Several statements separated by ; are run one "
    "by one (at most 5), each saved as its own query. "
    "To learn tables and columns, call describe_source, or query "
    "information_schema.columns (WHERE table_name = '...'). "
    "Write the query so that it computes the totals itself (GROUP BY, aggregates) "
    "instead of pulling raw rows. "
    "DuckDB dialect (like PostgreSQL): count(*) FILTER (WHERE cond), quantile_cont(x, 0.9), "
    "date_trunc('month', d), strftime(d, '%Y-%m'), d::DATE, try_cast(x AS DOUBLE) for text "
    "that should be a number; window functions work. Names with spaces or capitals go in "
    'double quotes ("Order date"). There are no temporary tables; every query stands '
    "alone. Every query and its result are saved as evidence."
)
PARAMETERS = {
    "type": "object",
    "properties": {"sql": {"type": "string", "description": "One SELECT or WITH ... SELECT query"}},
    "required": ["sql"],
}

SUFFIXES = {
    ".csv": "csv",
    ".tsv": "csv",
    ".txt": "csv",
    ".parquet": "parquet",
    ".json": "json",
    ".jsonl": "json",
    ".ndjson": "json",
    ".xlsx": "xlsx",
    ".xlsm": "xlsx",
}
MAX_FILES = 200
MAX_TOTAL = 4 * 2**30  # bytes of files in one source
MAX_NAME = 60
RECODE_MAX = 256 * 2**20  # bytes: a bigger CSV that is not UTF-8 is not read
MEMORY = "1GB"  # DuckDB's memory limit for a query; larger work spills to disk
THREADS = 2

_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_STRINGS = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\$(\w*)\$.*?\$\1\$", re.S)
_START = re.compile(
    r"^\s*\(*\s*(SELECT|WITH|FROM|VALUES|TABLE|DESCRIBE|SHOW|SUMMARIZE|EXPLAIN)\b", re.I
)
_CYRILLIC = dict(
    zip(
        "абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґ",
        "a b v g d e e zh z i y k l m n o p r s t u f h ts ch sh sch _ y _ e yu ya i i e g".split(),
        strict=True,
    )
)


def check_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    bare = _STRINGS.sub("''", _COMMENTS.sub(" ", sql))
    if not sql or ";" in bare:
        raise QueryError(
            "one statement per call: send each query as its own call; independent "
            "queries can be several calls in the same reply"
        )
    if not _START.match(bare):
        raise QueryError("only SELECT, WITH ... SELECT, FROM, VALUES and DESCRIBE are allowed")
    return sql


def table_name(*parts: str) -> str:
    """A plain SQL name from file and sheet names: letters, digits and _."""
    text = "_".join(p for p in parts if p).lower()
    text = "".join(_CYRILLIC.get(ch, ch) for ch in text)
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")[:MAX_NAME].rstrip("_")
    if not text:
        return "table"
    return f"t_{text}" if text[0].isdigit() else text


def _found(folder: Path) -> list[tuple[Path, os.stat_result]]:
    """The files that become tables: in the folder and one level down."""
    out = []
    for path in sorted(folder.iterdir()):
        children = [path]
        if path.is_dir() and not path.name.startswith(".") and not files.never(path):
            try:
                children = sorted(path.iterdir())
            except OSError:
                continue
        for p in children:
            if p.name.startswith((".", "~$")) or p.suffix.lower() not in SUFFIXES:
                continue
            try:
                real = p.resolve(strict=True)
                # A link that leads out of the folder, or to a place never given out, is skipped.
                if folder not in real.parents or files.never(real) or not real.is_file():
                    continue
                out.append((p, real.stat()))
            except OSError:
                continue
            if len(out) >= MAX_FILES:
                return out
    return out


def _cell(value):
    if isinstance(value, datetime.datetime | datetime.date | datetime.time):
        return value.isoformat()
    return value


def _sheets(path: Path, tmp: Path) -> list[tuple[str, Path]]:
    """Each sheet with data as a CSV file in `tmp`; the first row is the header."""
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        out = []
        for sheet in book.worksheets:
            rows = sheet.iter_rows(values_only=True)
            header = None
            for row in rows:
                if any(v is not None and str(v).strip() for v in row):
                    header = row
                    break
            if header is None:
                continue
            width = max(i + 1 for i, v in enumerate(header) if v is not None and str(v).strip())
            names, seen = [], set()
            for i, v in enumerate(header[:width], start=1):
                name = str(v).strip() if v is not None and str(v).strip() else f"column{i}"
                while name in seen:
                    name += "_"
                seen.add(name)
                names.append(name)
            target = tmp / f"{len(os.listdir(tmp))}.csv"
            with target.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(names)
                for row in rows:
                    row = list(row[:width]) + [None] * (width - len(row))
                    if all(v is None for v in row):
                        continue
                    w.writerow(["" if v is None else _cell(v) for v in row])
            out.append((sheet.title, target))
        return out
    finally:
        book.close()


def _q(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


class FileSQL:
    def __init__(self, config: dict, results_dir: Path, work_dir: Path):
        self.root = str(config.get("root") or config["url"])
        self.url = str(config["url"])
        self.max_time = int(config.get("max_execution_time", 120))
        self.max_rows = int(config.get("max_result_rows", 10000))
        self.max_bytes = min(int(config.get("max_result_bytes", 50_000_000)), MAX_RESPONSE)
        self.results_dir = results_dir
        key = hashlib.sha256(f"{self.root}\n{self.url}".encode()).hexdigest()[:16]
        self.db_path = work_dir / f"{key}.duckdb"
        self.work_dir = work_dir
        self._signature: tuple | None = None
        self._lock = asyncio.Lock()

    def _folder(self) -> Path:
        try:
            _, folder = files.inside(self.root, self.url)
        except files.FileError as exc:
            raise QueryError(str(exc)) from None
        if not folder.is_dir():
            raise QueryError(f"{folder} is not a folder")
        return folder

    def _load(self, folder: Path) -> tuple:
        """Build the database from the folder's files; returns their signature."""
        import duckdb

        found = _found(folder)
        total = sum(st.st_size for _, st in found)
        if total > MAX_TOTAL:
            raise QueryError(
                f"the files are over {MAX_TOTAL // 2**30} GB: point the source at a smaller folder"
            )
        signature = tuple((str(p), st.st_size, st.st_mtime_ns) for p, st in found)
        self.work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        building = self.db_path.with_suffix(".building")
        building.unlink(missing_ok=True)
        con = duckdb.connect(str(building), config={"threads": THREADS, "memory_limit": MEMORY})
        used: set[str] = set()
        listing = []
        try:
            with tempfile.TemporaryDirectory(dir=self.work_dir) as tmp:
                for path, _ in found:
                    rel = path.relative_to(folder)
                    stem = "_".join([*rel.parts[:-1], rel.stem])
                    kind = SUFFIXES[path.suffix.lower()]
                    try:
                        if kind == "xlsx":
                            parts = _sheets(path, Path(tmp))
                            single = len(parts) == 1
                            loads = [
                                (sheet, table_name(stem, "" if single else sheet), "csv", csv_path)
                                for sheet, csv_path in parts
                            ]
                        else:
                            loads = [(None, table_name(stem), kind, path)]
                    except Exception as exc:  # noqa: BLE001 (any unreadable file is listed)
                        listing.append((str(rel), None, None, None, _why(exc)))
                        continue
                    for sheet, name, how, source in loads:
                        name = _free(name, used)
                        try:
                            rows = self._table(con, name, how, source, Path(tmp))
                            used.add(name)
                            listing.append((str(rel), sheet, f"main.{name}", rows, None))
                        except Exception as exc:  # noqa: BLE001
                            listing.append((str(rel), sheet, None, None, _why(exc)))
            con.execute(
                "CREATE TABLE main._files (file VARCHAR, sheet VARCHAR, table_name VARCHAR,"
                " rows BIGINT, error VARCHAR)"
            )
            if listing:
                con.executemany("INSERT INTO main._files VALUES (?, ?, ?, ?, ?)", listing)
            con.execute("CHECKPOINT")
        finally:
            con.close()
        os.replace(building, self.db_path)
        Path(f"{building}.wal").unlink(missing_ok=True)
        return signature

    def _table(self, con, name: str, how: str, path: Path, tmp: Path) -> int:
        reader = {
            "csv": "read_csv({}, header = true, sample_size = 20480)",
            "parquet": "read_parquet({})",
            "json": "read_json_auto({})",
        }[how]
        # `name` is made by table_name (letters, digits, _) and a path is quoted by _q.
        create = 'CREATE TABLE main."{}" AS SELECT * FROM {}'  # noqa: S608
        try:
            con.execute(create.format(name, reader.format(_q(str(path)))))
        except Exception as exc:
            text = str(exc).lower()
            if how != "csv" or ("unicode" not in text and "utf" not in text):
                raise
            if path.stat().st_size > RECODE_MAX:
                raise
            # A CSV saved by Excel in Windows-1251: written again as UTF-8.
            again = tmp / f"{len(os.listdir(tmp))}.csv"
            again.write_text(path.read_bytes().decode("cp1251"), encoding="utf-8")
            con.execute(create.format(name, reader.format(_q(str(again)))))
        return con.execute(f'SELECT count(*) FROM main."{name}"').fetchone()[0]  # noqa: S608

    async def _ready(self) -> None:
        """Load the files when the folder changed since the last load."""
        async with self._lock:
            folder = self._folder()
            now = tuple(
                (str(p), st.st_size, st.st_mtime_ns)
                for p, st in await asyncio.to_thread(_found, folder)
            )
            if now != self._signature or not self.db_path.exists():
                self._signature = await asyncio.to_thread(self._load, folder)

    async def check_readonly(self) -> None:
        """Refuse a folder outside the grant, and a node without DuckDB; load the files."""
        try:
            import duckdb  # noqa: F401
            import openpyxl  # noqa: F401
        except ImportError:
            raise QueryError("this node cannot read files as SQL: update prophet-node") from None
        await self._ready()

    async def close(self) -> None:
        """Nothing to close: every query opens the database on its own."""

    def _run(self, sql: str, holder: dict):
        import duckdb

        con = duckdb.connect(
            str(self.db_path),
            read_only=True,
            config={
                "enable_external_access": False,
                "lock_configuration": True,
                "threads": THREADS,
                "memory_limit": MEMORY,
            },
        )
        holder["con"] = con
        try:
            cur = con.execute(sql)
            if cur.description is None:
                raise QueryError("the statement returned no rows")
            columns = [{"name": d[0], "type": str(d[1])} for d in cur.description]
            return columns, cur.fetchmany(self.max_rows + 1)
        except duckdb.Error as exc:
            raise QueryError(f"DuckDB {type(exc).__name__}: {str(exc).strip()[:1000]}") from None
        finally:
            con.close()

    async def query(self, args: dict) -> dict:
        sql = check_sql(str(args.get("sql", "")))
        await self._ready()
        started = time.monotonic()
        holder: dict = {}
        work = asyncio.ensure_future(asyncio.to_thread(self._run, sql, holder))
        try:
            columns, raw = await asyncio.wait_for(asyncio.shield(work), self.max_time)
        except TimeoutError:
            con = holder.get("con")
            if con is not None:
                con.interrupt()
            raise QueryError(
                f"the query ran over {self.max_time} s (max_execution_time): aggregate more"
            ) from None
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


def _free(name: str, used: set[str]) -> str:
    if name not in used:
        return name
    n = 2
    while f"{name}_{n}" in used:
        n += 1
    return f"{name}_{n}"


def _why(exc: Exception) -> str:
    return f"{type(exc).__name__}: {str(exc).strip()[:300]}"
