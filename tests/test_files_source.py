"""A folder of CSV, Excel, Parquet and JSON files as a SQL source in DuckDB (Prophet_v2#258)."""

import asyncio
import json
import os
from pathlib import Path

import openpyxl
import psycopg
import pytest
from fake_ollama import FakeOllama, call, say
from test_folders import home  # noqa: F401  (a fixture)
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet import profile
from prophet_node import daemon, documents, filesql
from prophet_node.clickhouse import QueryError


def a_book(path, sheets: dict[str, list[list]]) -> None:
    book = openpyxl.Workbook()
    book.remove(book.active)
    for title, rows in sheets.items():
        sheet = book.create_sheet(title)
        for row in rows:
            sheet.append(row)
    book.save(path)


@pytest.fixture
def folder(home, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PROPHET_NODE_DATA", str(tmp_path / "node-data"))
    data = home / "Data"
    (data / "2025").mkdir(parents=True)
    (data / "Sales 2025.csv").write_text("region,amount\nnorth,10\nsouth,5\nnorth,7\n")
    (data / "Продажи.csv").write_bytes("город;сумма\nТбилиси;3\n".encode("cp1251"))
    a_book(
        data / "Plan.xlsx",
        {"Q1": [["Region", "Target"], ["north", 20], ["south", 9]], "Q2": [["Region", "Target"]]},
    )
    a_book(data / "2025" / "costs.xlsx", {"Sheet": [[None], ["Item", "Cost"], ["rent", 100.5]]})
    (data / "events.jsonl").write_text('{"kind": "call", "n": 2}\n{"kind": "sms", "n": 1}\n')
    (data / "broken.parquet").write_bytes(b"not a parquet file")
    (data / "notes.md").write_text("# not a table\n")
    (data / "keys.csv").symlink_to(home / ".ssh" / "id_ed25519")
    return data


def source(folder, **settings) -> filesql.FileSQL:
    spec = {"kind": "files", "url": str(folder), "root": str(folder), **settings}
    data = Path(os.environ["PROPHET_NODE_DATA"]) / "filesql"
    return filesql.FileSQL(spec, folder.parent / "results", data)


def ask(src, sql):
    return asyncio.run(src.query({"sql": sql}))


def test_each_file_and_sheet_is_a_table_named_from_it(folder):
    src = source(folder)
    asyncio.run(src.check_readonly())
    out = ask(src, "SELECT table_name, rows, error FROM main._files ORDER BY file, sheet")
    listed = {(r[0], r[1]) for r in out["rows"] if r[0]}
    assert listed == {
        ("main.t_2025_costs", 1),
        ("main.events", 2),
        ("main.plan_q1", 2),
        ("main.plan_q2", 0),  # a sheet with a header only is an empty table
        ("main.prodazhi", 1),
        ("main.sales_2025", 3),
    }
    [why] = [r[2] for r in out["rows"] if r[2]]  # the broken file is listed with why
    assert "parquet" in why.lower() or "Error" in why
    assert "keys" not in json.dumps(out)  # a link out of the folder is never read
    out = ask(src, "SELECT region, sum(amount) AS total FROM main.sales_2025 GROUP BY 1 ORDER BY 1")
    assert out["kind"] == "sql_result" and out["rows"] == [["north", 17], ["south", 5]]
    assert out["columns"][1]["name"] == "total" and out["row_count"] == 2
    assert ask(src, "FROM main.prodazhi SELECT город")["rows"] == [["Тбилиси"]]
    assert ask(src, "SELECT Target FROM plan_q1 WHERE Region = 'north'")["rows"] == [[20]]
    assert ask(src, "SELECT Cost FROM t_2025_costs")["rows"] == [[100.5]]
    assert ask(src, "SELECT sum(n) FROM events")["rows"] == [[3]]
    assert (folder.parent / "results" / f"{out['sha256']}.json.gz").exists()  # evidence


def test_a_changed_folder_is_loaded_again(folder):
    src = source(folder)
    assert ask(src, "SELECT count(*) FROM sales_2025")["rows"] == [[3]]
    (folder / "Sales 2025.csv").write_text("region,amount\nnorth,1\n")
    (folder / "new.csv").write_text("a\n1\n")
    assert ask(src, "SELECT count(*) FROM sales_2025")["rows"] == [[1]]
    assert ask(src, "SELECT a FROM new")["rows"] == [[1]]


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE sales_2025",
        "CREATE TABLE x AS SELECT 1",
        "COPY sales_2025 TO '/tmp/out.csv'",
        "ATTACH 'other.duckdb'",
        "INSTALL httpfs",
        "SET enable_external_access = true",
        "SELECT 1; DROP TABLE sales_2025",
        "PRAGMA version",
    ],
)
def test_only_one_select_is_run(folder, sql):
    with pytest.raises(QueryError):
        ask(source(folder), sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_text('~/.ssh/id_ed25519')",
        "WITH x AS (SELECT 1) SELECT * FROM read_parquet('/etc/hosts')",
    ],
)
def test_a_query_cannot_read_any_other_file(folder, sql):
    with pytest.raises(QueryError, match="Permission|disabled"):
        ask(source(folder), sql)


def test_limits_and_places_never_given_out(folder, home):  # noqa: F811
    with pytest.raises(QueryError, match="over 1 rows"):
        ask(source(folder, max_result_rows=1), "SELECT * FROM sales_2025")
    ssh = filesql.FileSQL(
        {"kind": "files", "url": str(home / ".ssh"), "root": str(home / ".ssh")},
        folder / "r",
        folder / "w",
    )
    with pytest.raises(QueryError, match="never gives out"):
        asyncio.run(ssh.check_readonly())
    outside = filesql.FileSQL(
        {"kind": "files", "url": str(home), "root": str(folder)}, folder / "r", folder / "w"
    )
    with pytest.raises(QueryError, match="outside the granted folder"):
        asyncio.run(outside.check_readonly())


def test_names_are_plain_sql_names():
    assert filesql.table_name("Sales 2025") == "sales_2025"
    assert filesql.table_name("2025", "Q1 plan") == "t_2025_q1_plan"
    assert filesql.table_name("Отчёт") == "otchet"
    assert filesql.table_name("★") == "table"
    assert profile._duck_kind("DECIMAL(18,3)") == "number"
    assert profile._duck_kind("TIMESTAMP WITH TIME ZONE") == "date"
    assert profile._duck_kind("VARCHAR") == "string"
    assert profile._duck_kind("STRUCT(a INTEGER)") == "other"


def test_the_node_offers_files_only_with_duckdb(monkeypatch):
    assert "files" in daemon.source_kinds()
    real = daemon.importlib.util.find_spec
    monkeypatch.setattr(
        daemon.importlib.util, "find_spec", lambda n: None if n == "duckdb" else real(n)
    )
    assert daemon.source_kinds() == ["clickhouse", "postgres", "mssql"]


def test_an_excel_file_reads_as_text_by_sheet(tmp_path):
    path = tmp_path / "plan.xlsx"
    a_book(path, {"Q1": [["Region", "Target"], ["north", 20]], "Empty": []})
    text = documents.text(path, path.stat().st_size)
    assert text.splitlines() == [
        "--- sheet Q1 ---",
        "Region | Target",
        "north | 20",
        "--- sheet Empty ---",
    ]


def test_the_model_queries_a_folder_granted_for_reading(live, tmp_path, folder, database_url):  # noqa: F811
    sql = "SELECT sum(amount) AS total FROM main.sales_2025"
    fake = FakeOllama(
        replies=[
            call("describe_source", source="sales", table="main.sales_2025"),
            call("query_sales", sql=sql),
            say("22 in all (query #2)."),
        ]
    )
    core = live(fake)
    config, _ = enroll(core, tmp_path)
    core.start_node(config)
    node = wait_until(lambda: connected(core))
    body = {"name": "sales", "kind": "files", "node_id": node["id"], "url": "~/Data"}
    assert core.http.post("/api/sources", json={**body, "url": "http://x"}).status_code == 422
    source_id = core.http.post("/api/sources", json=body).json()["id"]
    [listed] = core.http.get("/api/sources").json()
    assert listed["username"] == "" and listed["has_password"] is False

    # Not granted yet: the node is never asked.
    test = core.http.post(f"/api/sources/{source_id}/test").json()
    assert test["ok"] is False and "request_folder" in test["error"]

    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO node_folders (node_id, path, status) VALUES (%s, %s, 'granted')",
            (node["id"], str(folder)),
        )
    assert core.http.post(f"/api/sources/{source_id}/test").json() == {"ok": True, "error": None}

    run_id = core.http.post("/api/messages", json={"text": "Total sales?"}).json()["run_id"]
    run = wait_until(
        lambda: (r := core.http.get(f"/api/runs/{run_id}").json())["status"] == "done" and r
    )
    offered = {t["function"]["name"]: t["function"] for t in fake.chats[0]["tools"]}
    assert "DuckDB" in offered["query_sales"]["description"]
    described, queried = [s for s in run["spans"] if s["kind"] == "tool"]
    assert described["error"] is None, described
    columns = {c["name"]: c for c in described["output"]["columns"]}
    assert columns["amount"]["max"] == "10" and described["output"]["rows_estimate"] == 3
    assert queried["error"] is None
    queries = core.http.get("/api/queries", params={"run_id": run_id}).json()
    full = core.http.get(f"/api/queries/{queries[0]['id']}").json()
    assert full["sql"] == sql and full["rows"] == [[22]] and full["source"] == "sales"
    assert core.http.post(f"/api/queries/{queries[0]['id']}/recheck").json()["matched"] is True


def test_a_scanned_pdf_says_it_has_no_text(tmp_path):
    from test_documents import a_pdf

    path = tmp_path / "scan.pdf"
    a_pdf(path, "", "")
    said = documents.text(path, path.stat().st_size)
    assert said.startswith("(no text: a scan of 2 pages") and "look_at" in said
