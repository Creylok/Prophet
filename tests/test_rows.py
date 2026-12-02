"""Rows taken out of files by one form: checked by code, counted by code."""

import asyncio
import json

import psycopg
import pytest
from psycopg.rows import dict_row

from prophet import rows
from prophet.migrate import migrate
from prophet.tools import ToolError

FORM = {
    "row": "one chat with a client",
    "fields": [
        {
            "name": "stage",
            "type": "choice",
            "options": ["contact", "price", "paid"],
            "ordered": True,
            "quote": True,
        },
        {"name": "amount", "type": "number"},
        {"name": "last_at", "type": "date"},
        {"name": "product", "type": "text"},
        {"name": "repeat", "type": "yesno"},
    ],
}


def test_a_form_is_checked_by_code():
    form = rows.check_form(FORM)
    assert form["many"] is False and form["fields"][0]["ordered"] is True
    assert form["fields"][0]["quote"] is True and "quote" not in form["fields"][1]
    bad = [
        ({"fields": []}, "1 to 12 fields"),
        ({"fields": [{"name": "Stage!", "type": "text"}]}, "lowercase latin"),
        ({"fields": [{"name": "a", "type": "text"}, {"name": "a", "type": "text"}]}, "two fields"),
        ({"fields": [{"name": "a", "type": "money"}]}, "the type is one of"),
        ({"fields": [{"name": "a", "type": "choice", "options": ["x"]}]}, "2 to 20 options"),
        ({"fields": [{"name": "quotes", "type": "text"}]}, "not one of"),
    ]
    for raw, why in bad:
        with pytest.raises(rows.FormError, match=why):
            rows.check_form(raw)
    assert rows.form_hash(form) == rows.form_hash(rows.check_form(FORM))
    text = rows.describe(form)
    assert "- stage: one of: contact < price < paid (quote the words" in text
    assert "- last_at: date YYYY-MM-DD" in text


def test_a_row_keeps_what_fits_and_strikes_the_rest():
    form = rows.check_form(FORM)
    chat = "Client: how much for 500 stickers?\nMe: 450 GEL\nClient: paid, thank you"
    holds = lambda q: q in chat  # noqa: E731
    data, quotes, problems = rows.check_row(
        form,
        {
            "stage": "Paid",
            "amount": "1 200,50",
            "last_at": "2026-10-12",
            "product": "stickers",
            "repeat": "no",
            "quotes": {"stage": "paid, thank you"},
        },
        holds,
    )
    assert data == {
        "stage": "paid",
        "amount": 1200.5,
        "last_at": "2026-10-12",
        "product": "stickers",
        "repeat": False,
    }
    assert quotes == {"stage": "paid, thank you"} and problems == []
    data, quotes, problems = rows.check_row(
        form,
        {
            "stage": "paid",
            "amount": "a lot",
            "last_at": "12.10",
            "colour": "red",
            "quotes": {"stage": "we paid in full"},
        },
        holds,
    )
    assert data["stage"] is None and data["amount"] is None and data["last_at"] is None
    assert data["product"] is None  # not given: empty, not a problem
    assert "no such field: colour" in problems[0]
    assert any("amount" in p and "is not a number" in p for p in problems)
    assert any('"we paid in full" is not in the file' in p for p in problems)
    _, _, problems = rows.check_row(form, {"stage": "price"}, holds)
    assert problems == ["stage: no quote from the file backs it"]
    quoted = rows.check_form(
        {"fields": [{"name": "rejection_reason", "type": "text", "quote": True}]}
    )
    for nothing in ["none", "None.", "n/a", "нет", " - "]:
        data, _, problems = rows.check_row(quoted, {"rejection_reason": nothing}, holds)
        assert data == {"rejection_reason": None} and problems == []  # nothing to quote
    with pytest.raises(rows.FormError):
        rows.answer_rows(form, {"rows": [{}, {}]})  # one file is one row
    assert len(rows.answer_rows({**form, "many": True}, {"rows": [{}, {}]})) == 2


def _with_rows(database_url, body):
    """Run `body(conn, task_id, hash, form)` over a task with eight chats in rows."""
    migrate(database_url)
    form = rows.check_form(FORM)
    fhash = rows.form_hash(form)

    async def go():
        async with await psycopg.AsyncConnection.connect(
            database_url, row_factory=dict_row, autocommit=True
        ) as conn:
            conv = await (
                await conn.execute("INSERT INTO conversations (title) VALUES ('t') RETURNING id")
            ).fetchone()
            task = await (
                await conn.execute(
                    "INSERT INTO tasks (goal, status, conversation_id, form)"
                    " VALUES ('funnel', 'running', %s, %s) RETURNING id",
                    (conv["id"], json.dumps({"form": form, "hash": fhash})),
                )
            ).fetchone()
            chats = [
                ("contact", None, "2026-09-02", None),
                ("contact", None, "2026-09-20", None),
                ("price", 300, "2026-09-21", "flyers"),
                ("price", 120, "2026-10-01", "stickers"),
                ("paid", 450, "2026-10-12", "stickers"),
                ("paid", 900, "2026-10-15", "banners"),
                ("paid", 50, "2026-10-30", "stickers"),
                (None, None, None, None),
            ]
            for n, (stage, amount, last, product) in enumerate(chats, start=1):
                data = {
                    "stage": stage,
                    "amount": amount,
                    "last_at": last,
                    "product": product,
                    "repeat": n % 2 == 0,
                }
                await rows.save(
                    conn,
                    task["id"],
                    fhash,
                    f"E{n}",
                    f"mac:/chats/{n}.md",
                    "h",
                    [(data, {}, None, True)],
                )
            await rows.save(conn, task["id"], fhash, "E9", "mac:/chats/9.md", "h", [])  # nothing
            await rows.save(
                conn,
                task["id"],
                fhash,
                "E10",
                "mac:/chats/10.md",
                "h",
                [(None, {}, "not JSON", False)],
            )
            return await body(conn, task["id"], fhash, form)

    return asyncio.run(go())


def test_code_counts_the_rows_and_makes_a_funnel(database_url):
    async def body(conn, task_id, fhash, form):
        got = {}
        got["by_stage"] = await rows.count(conn, task_id, fhash, form, {"group_by": ["stage"]})
        got["funnel"] = await rows.count(
            conn, task_id, fhash, form, {"group_by": ["stage"], "funnel": True}
        )
        got["sum"] = await rows.count(
            conn,
            task_id,
            fhash,
            form,
            {"group_by": ["product"], "measure": "sum", "of": "amount", "where": {"stage": "paid"}},
        )
        got["month"] = await rows.count(
            conn, task_id, fhash, form, {"group_by": ["last_at:month"], "order": "group"}
        )
        got["range"] = await rows.count(
            conn, task_id, fhash, form, {"where": {"amount": {"from": 100, "to": 500}}}
        )
        got["summary"] = await rows.summary(conn, task_id, fhash)
        got["show"] = await rows.show(conn, task_id, fhash, form, {"where": {"stage": ["paid"]}})
        for bad in (
            {"group_by": ["colour"]},
            {"measure": "sum", "of": "product"},
            {"group_by": ["product"], "funnel": True},
            {"where": {"amount": "lots"}},
            {"group_by": ["stage:month"]},
        ):
            with pytest.raises(ToolError):
                await rows.count(conn, task_id, fhash, form, bad)
        return got

    got = _with_rows(database_url, body)
    by_stage = dict(map(tuple, got["by_stage"]["rows"]))
    assert by_stage == {"contact": 2, "price": 2, "paid": 3, None: 1}
    assert "extract_rows" in got["by_stage"]["sql"] and len(got["by_stage"]["sha256"]) == 64
    funnel = got["funnel"]
    assert [c["name"] for c in funnel["columns"]][1:] == [
        "stopped_here",
        "reached",
        "pct_of_first",
        "pct_of_previous",
    ]
    assert funnel["rows"][:3] == [
        ["contact", 2, 7, 100.0, 100.0],
        ["price", 2, 5, 71.4, 71.4],
        ["paid", 3, 3, 42.9, 60.0],
    ]
    assert funnel["rows"][3] == [None, 1, None, None, None]  # no stage: shown, not counted
    assert got["sum"]["rows"] == [["banners", 900, 1], ["stickers", 500, 2]]  # biggest first
    assert got["month"]["rows"][:2] == [["2026-09-01", 3], ["2026-10-01", 4]]
    assert got["range"]["rows"] == [[3]]  # 300, 120, 450
    assert got["summary"] == {
        "files": 10,
        "rows": 8,
        "empty": 1,
        "failed": 1,
        "struck": 0,
        "taken": 0,
    }
    assert got["show"]["matched"] == 3 and got["show"]["rows"][0]["file"] == "mac:/chats/5.md"


def test_count_rows_is_a_saved_query_that_can_be_rechecked(database_url):
    from prophet import evidence

    class Db:
        def __init__(self, url):
            self.url = url

        def connection(self):
            url = self.url

            class Conn:
                async def __aenter__(self):
                    self.c = await psycopg.AsyncConnection.connect(
                        url, row_factory=dict_row, autocommit=True
                    )
                    return self.c

                async def __aexit__(self, *exc):
                    await self.c.close()

            return Conn()

    async def body(conn, task_id, fhash, form):
        run = await (
            await conn.execute(
                "INSERT INTO runs (conversation_id, status, model, state)"
                " SELECT conversation_id, 'running', 'm', '{}' FROM tasks WHERE id = %s"
                " RETURNING id",
                (task_id,),
            )
        ).fetchone()
        db = Db(database_url)

        class Ctx:
            run_id = run["id"]

        Ctx.db = db
        view = await rows.COUNT_ROWS.run({"group_by": ["stage"], "funnel": True}, Ctx)
        same = await evidence.recheck(db, None, view["query_id"])
        await conn.execute(
            "UPDATE extract_rows SET data = data || '{\"stage\": \"paid\"}' WHERE unit = 'E1'"
        )
        changed = await evidence.recheck(db, None, view["query_id"])
        return view, same, changed

    view, same, changed = _with_rows(database_url, body)
    assert view["query_id"] and view["columns"][0] == "stage"
    assert view["note"].startswith("funnel: reached = rows at this stage or a later one")
    assert same["matched"] is True and same["error"] is None
    assert changed["matched"] is False
